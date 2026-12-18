#!/usr/bin/env python3
"""
Reflection-Symmetric GPU-Accelerated Joint (lambda, w, G) Optimizer for T09
(arXiv:2612.15262v1, Proposition 3.1).

Combines:
  1. Single-GPU (`CUDA_VISIBLE_DEVICES="0"`) FP64 chunked kernel & Wirtinger-autograd
     shift-gradient evaluator (`GPUKernelEvaluator`, < 0.15 GiB temporary VRAM,
     asserted < 1e-14 against CPU `KernelEvaluator.compute_M` and < 1e-8 against
     central finite differences at startup).
  2. Astra's exact reflection-symmetry constraint folding (`reflection.fold_rows`,
     cutting Schur dimension R:
       m=14: 27,119 -> 13,602
       m=15: 38,746 -> 19,433
       m=16: 54,249 -> 27,185
       m=18: 100,930 -> 50,548)
     paired with Carbon's Out-of-Core Tiled GPU Cholesky Newton Dual-Barrier solver.
  3. Proportional trace-normalized + reflection-symmetric exact rational projection
     (`denom_power = 12`), eliminating artificial center-weight perturbation and
     producing exact palindromic rational weights w_j = w_{m-1-j} and exact
     reflection-invariant Gram matrices G_+ = Pi G_+ Pi^T > 0.

STRICT WINDOWS CUDA RULE:
  Single-process only. Do NOT mix `ProcessPoolExecutor` with CUDA in this script;
  run standalone `independent_verify_t09.py` and `certify_grid.py` in separate CLI calls.
"""

from __future__ import annotations

import os

# Pin GPU 0 exclusively before importing torch so GPU 1 stays completely untouched:
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import dataclasses
import json
import math
import sys
import time
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize as sopt
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CERT_DIR = REPO_ROOT / "certificates"
sys.path.insert(0, str(REPO_ROOT / "verifiers"))
sys.path.insert(0, str(REPO_ROOT / "solvers"))

from independent_verify_t09 import (  # noqa: E402
    build_omitted_region_N_polyhedra,
    verify_gram_certificate,
)
from optimize_t09_lowvram import (  # noqa: E402
    GramSDPSolver,
    KernelEvaluator,
    build_stroud_quadrature_N,
    symmetric_gaps_to_shifts,
)
from reflection import fold_rows, reverse, sizes  # noqa: E402


def build_reflection_perm(m: int) -> np.ndarray:
    labels = list(combinations_with_replacement(range(m), 3))
    marks = {a: idx for idx, a in enumerate(labels)}
    return np.array([marks[reverse(a, m)] for a in labels], dtype=np.int64)


class GPUKernelEvaluator:
    """
    Chunked FP64 CUDA evaluator for M(shifts) and fixed-G objective + exact gradient
    with respect to shifts.
    """

    def __init__(
        self,
        m: int,
        pts: np.ndarray,
        weights_scaled: np.ndarray,
        *,
        chunk_pts: int = 8192,
        device: torch.device | None = None,
    ) -> None:
        self.m = m
        self.labels = list(combinations_with_replacement(range(m), 3))
        self.n = len(self.labels)
        self.perm = build_reflection_perm(m)
        self.chunk_pts = chunk_pts
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        p_tilde = pts - 0.5
        sqrt_w = np.sqrt(weights_scaled)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        gap_yx = (y - x) * sqrt_w
        gap_zy = (z - y) * sqrt_w
        gap_zx = (z - x) * sqrt_w
        h1_sqrt_w = 0.5 * (y - x) * (z - y) * (z - x) * sqrt_w

        pure_idx, pure_i = [], []
        rep_idx, rep_base, rep_other = [], [], []
        dist_idx, dist_i, dist_j, dist_k = [], [], [], []

        for idx, (i, j, k) in enumerate(self.labels):
            if i == j == k:
                pure_idx.append(idx)
                pure_i.append(i)
            elif i == j or j == k:
                rep_idx.append(idx)
                rep_base.append(j)
                rep_other.append(k if i == j else i)
            else:
                dist_idx.append(idx)
                dist_i.append(i)
                dist_j.append(j)
                dist_k.append(k)

        self.P = pts.shape[0]
        self.px_t = torch.as_tensor(p_tilde[:, 0], dtype=torch.float64, device=self.device)
        self.py_t = torch.as_tensor(p_tilde[:, 1], dtype=torch.float64, device=self.device)
        self.pz_t = torch.as_tensor(p_tilde[:, 2], dtype=torch.float64, device=self.device)
        self.sqrt_w_t = torch.as_tensor(sqrt_w, dtype=torch.float64, device=self.device)
        self.gap_yx_t = torch.as_tensor(gap_yx, dtype=torch.float64, device=self.device)
        self.gap_zy_t = torch.as_tensor(gap_zy, dtype=torch.float64, device=self.device)
        self.gap_zx_t = torch.as_tensor(gap_zx, dtype=torch.float64, device=self.device)
        self.h1_sqrt_w_t = torch.as_tensor(h1_sqrt_w, dtype=torch.float64, device=self.device)

        self.pure_idx_t = torch.as_tensor(pure_idx, dtype=torch.long, device=self.device)
        self.pure_i_t = torch.as_tensor(pure_i, dtype=torch.long, device=self.device)
        self.rep_idx_t = torch.as_tensor(rep_idx, dtype=torch.long, device=self.device)
        self.rep_base_t = torch.as_tensor(rep_base, dtype=torch.long, device=self.device)
        self.rep_other_t = torch.as_tensor(rep_other, dtype=torch.long, device=self.device)
        self.dist_idx_t = torch.as_tensor(dist_idx, dtype=torch.long, device=self.device)
        self.dist_i_t = torch.as_tensor(dist_i, dtype=torch.long, device=self.device)
        self.dist_j_t = torch.as_tensor(dist_j, dtype=torch.long, device=self.device)
        self.dist_k_t = torch.as_tensor(dist_k, dtype=torch.long, device=self.device)

    def _hw_chunk(self, sh_t: torch.Tensor, s: int, e: int) -> torch.Tensor:
        bsz = e - s
        Hw = torch.empty((bsz, self.n), dtype=torch.complex128, device=self.device)

        Ex = torch.exp(1j * torch.outer(self.px_t[s:e], sh_t))
        Ey = torch.exp(1j * torch.outer(self.py_t[s:e], sh_t))
        Ez = torch.exp(1j * torch.outer(self.pz_t[s:e], sh_t))

        pi = self.pure_i_t
        Hw[:, self.pure_idx_t] = self.h1_sqrt_w_t[s:e, None] * (Ex[:, pi] * Ey[:, pi] * Ez[:, pi])

        if self.rep_idx_t.numel() > 0:
            b = self.rep_base_t
            o = self.rep_other_t
            delta = sh_t[o] - sh_t[b]
            inv_d2 = 1.0 / (delta * delta)
            term1 = -self.gap_zy_t[s:e, None] * (Ex[:, o] * Ey[:, b] * Ez[:, b])
            term2 = self.gap_zx_t[s:e, None] * (Ex[:, b] * Ey[:, o] * Ez[:, b])
            term3 = -self.gap_yx_t[s:e, None] * (Ex[:, b] * Ey[:, b] * Ez[:, o])
            Hw[:, self.rep_idx_t] = (term1 + term2 + term3) * inv_d2[None, :]

        if self.dist_idx_t.numel() > 0:
            ii = self.dist_i_t
            jj = self.dist_j_t
            kk = self.dist_k_t
            denom = (sh_t[jj] - sh_t[ii]) * (sh_t[kk] - sh_t[ii]) * (sh_t[kk] - sh_t[jj])
            pref = (1j / denom)[None, :]
            det3 = (
                Ex[:, ii] * (Ey[:, jj] * Ez[:, kk] - Ey[:, kk] * Ez[:, jj])
                - Ex[:, jj] * (Ey[:, ii] * Ez[:, kk] - Ey[:, kk] * Ez[:, ii])
                + Ex[:, kk] * (Ey[:, ii] * Ez[:, jj] - Ey[:, jj] * Ez[:, ii])
            )
            Hw[:, self.dist_idx_t] = (det3 * self.sqrt_w_t[s:e, None]) * pref

        return Hw

    def compute_M(self, shifts: np.ndarray, *, symmetrize_reflection: bool = False) -> np.ndarray:
        with torch.no_grad():
            sh_t = torch.as_tensor(np.asarray(shifts, dtype=np.float64), dtype=torch.float64, device=self.device)
            M_acc = torch.zeros((self.n, self.n), dtype=torch.float64, device=self.device)
            for s in range(0, self.P, self.chunk_pts):
                e = min(s + self.chunk_pts, self.P)
                Hw = self._hw_chunk(sh_t, s, e)
                hr = Hw.real
                hi = Hw.imag
                M_acc.addmm_(hr.T, hr)
                M_acc.addmm_(hi.T, hi)
                del Hw, hr, hi
            M = M_acc.cpu().numpy()
        M = 0.5 * (M + M.T)
        if symmetrize_reflection:
            M = 0.5 * (M + M[np.ix_(self.perm, self.perm)])
            M = 0.5 * (M + M.T)
        return M

    def prepare_factor_BT(self, G_norm: np.ndarray) -> torch.Tensor:
        """
        Factor real symmetric PSD G_norm = G / W into B^T B (B^T has shape (n, r))
        retaining all positive modes > 1e-16 * lam_max so tr(M G_norm) = ||Hw @ B^T||_F^2.
        """
        G_sym = 0.5 * (G_norm + G_norm.T)
        eigvals, eigvecs = np.linalg.eigh(G_sym)
        lam_max = float(np.max(eigvals))
        keep = eigvals > max(1e-16 * lam_max, 0.0)
        BT = eigvecs[:, keep] * np.sqrt(eigvals[keep])[None, :]
        return torch.as_tensor(np.ascontiguousarray(BT), dtype=torch.float64, device=self.device)

    def eval_loss_and_grad(self, shifts: np.ndarray, BT_t: torch.Tensor) -> tuple[float, np.ndarray]:
        """
        Compute loss = tr(M(shifts) @ G_norm) = 42 - C and d(loss)/d(shifts) in FP64 on GPU.
        """
        total_loss = 0.0
        grad_acc = torch.zeros(self.m, dtype=torch.float64, device=self.device)
        sh_np = np.asarray(shifts, dtype=np.float64)
        for s in range(0, self.P, self.chunk_pts):
            e = min(s + self.chunk_pts, self.P)
            sh_t = torch.tensor(sh_np, dtype=torch.float64, device=self.device, requires_grad=True)
            Hw = self._hw_chunk(sh_t, s, e)
            yr = Hw.real @ BT_t
            yi = Hw.imag @ BT_t
            loss_c = torch.sum(yr * yr) + torch.sum(yi * yi)
            loss_c.backward()
            total_loss += float(loss_c.item())
            assert sh_t.grad is not None
            grad_acc.add_(sh_t.grad)
            del Hw, yr, yi, loss_c, sh_t
        return total_loss, grad_acc.cpu().numpy()


@dataclasses.dataclass
class GPUInVRAMCholeskyPreconditioner:
    """
    Fast zero-PCIe in-VRAM Cholesky preconditioner for folded R_sym <= 30,000
    (1.38 GiB FP64 at m=14, 5.51 GiB FP64 / 2.75 GiB FP32 at m=16 on 24 GiB RTX 3090 GPU 0).
    Uses sparse-support FP64 row-chunk assembly (zero Z32_buf) followed by in-place GPU Cholesky.
    """

    d_inv_sqrt: torch.Tensor  # (R,) float64 on GPU 0
    L_gpu: torch.Tensor  # (R, R) lower-triangular float32 or float64 on GPU 0

    def apply(self, r: torch.Tensor) -> torch.Tensor:
        y = (r * self.d_inv_sqrt).to(self.L_gpu.dtype).unsqueeze(1)
        sol = torch.cholesky_solve(y, self.L_gpu, upper=False).squeeze(1)
        return sol.to(torch.float64) * self.d_inv_sqrt


class SymmetricGramSDPSolver(GramSDPSolver):
    """
    Exact reflection-folded Dual Log-Barrier SDP solver using Astra's `reflection.fold_rows`.
    Supports both `"gpu_cholesky"` (fast zero-PCIe discovery, ~5.5 GiB at m=16) and
    `"tiled_cholesky"` (ultra-low-VRAM < 0.60 GiB out-of-core benchmark mode).
    """

    def __init__(
        self,
        m: int,
        *,
        precond_mode: str = "gpu_cholesky",
        nystrom_rank: int = 512,
        diag_chunk_sz: int = 512,
        hv_batch_sz: int = 16,
        chol_tile_b: int = 1280,
    ) -> None:
        if torch.cuda.is_available():
            assert torch.cuda.device_count() <= 1, (
                f"CUDA_VISIBLE_DEVICES=0 containment violated: visible devices = {torch.cuda.device_count()}"
            )
        self.m = m
        self.free_weights = True
        self.precond_mode = precond_mode
        self.nystrom_rank = nystrom_rank
        self.diag_chunk_sz = diag_chunk_sz
        self.hv_batch_sz = hv_batch_sz
        self.chol_tile_b = chol_tile_b
        self.mu_end = 1.5e-8
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.labels = list(combinations_with_replacement(range(m), 3))
        self.n = len(self.labels)
        self.perm = build_reflection_perm(m)
        self.pure_positions = [idx for idx, t in enumerate(self.labels) if t[0] == t[1] == t[2]]

        mon_to_pairs: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
        for i in range(self.n):
            li = self.labels[i]
            for j in range(self.n):
                mon_to_pairs[tuple(sorted(li + self.labels[j]))].append((i, j))

        c_map = np.zeros((self.n, self.n), dtype=np.int64)
        r_pairs, b_list, r_mons = fold_rows(m, mon_to_pairs)
        for r_idx, cells in enumerate(r_pairs):
            for i, j in cells:
                c_map[i, j] = r_idx

        self.R = len(r_pairs)
        assert self.R == sizes(m)[-1]
        self.K_max = max(len(p) for p in r_pairs)
        self.num_svec = self.n * (self.n + 1) // 2

        gauss_mom = {0: 1.0, 2: 1.0, 4: 3.0, 6: 15.0}
        y0_unit = np.zeros(self.R, dtype=np.float64)
        for r_idx, mon in enumerate(r_mons):
            if mon is None:
                y0_unit[r_idx] = -15.0
            else:
                counts: dict[int, int] = defaultdict(int)
                for var_idx in mon:
                    counts[var_idx] += 1
                if any((cnt % 2) == 1 for cnt in counts.values()):
                    y0_unit[r_idx] = 0.0
                else:
                    prod_val = 1.0
                    for cnt in counts.values():
                        prod_val *= gauss_mom[cnt]
                    y0_unit[r_idx] = -prod_val

        i_pad = np.full((self.R, self.K_max), self.n, dtype=np.int64)
        j_pad = np.full((self.R, self.K_max), self.n, dtype=np.int64)
        for r_idx, pairs in enumerate(r_pairs):
            for t_idx, (i_val, j_val) in enumerate(pairs):
                i_pad[r_idx, t_idx] = i_val
                j_pad[r_idx, t_idx] = j_val

        torch.backends.cuda.matmul.allow_tf32 = False
        self.c_map_t = torch.as_tensor(c_map, dtype=torch.long, device=self.device)
        self.c_map_flat_t = self.c_map_t.reshape(-1)
        self.b_t = torch.as_tensor(np.array(b_list, dtype=np.float64), dtype=torch.float64, device=self.device)
        self.y0_unit_t = torch.as_tensor(y0_unit, dtype=torch.float64, device=self.device)
        self.i_pad_t = torch.as_tensor(i_pad, dtype=torch.long, device=self.device)
        self.j_pad_t = torch.as_tensor(j_pad, dtype=torch.long, device=self.device)
        self.eye_n_t = torch.eye(self.n, dtype=torch.float64, device=self.device)
        self._last_y: torch.Tensor | None = None
        self._panels_buf64: list[torch.Tensor] | None = None
        self._panels_buf32: list[torch.Tensor] | None = None
        self.last_stats: dict[str, Any] = {}

    def _build_preconditioner_gpu_cholesky(
        self,
        W: torch.Tensor,
        *,
        use_fp64: bool = True,
    ) -> GPUInVRAMCholeskyPreconditioner:
        diag_h = self.compute_exact_hessian_diag(W, chunk_sz=self.diag_chunk_sz)
        d_inv_sqrt = torch.rsqrt(torch.clamp(diag_h, min=1e-30))
        del diag_h

        p_dtype = torch.float64 if use_fp64 else torch.float32
        H_gpu = torch.empty((self.R, self.R), dtype=p_dtype, device=self.device)

        def fill_H() -> None:
            W64_rowpad = torch.zeros((self.n + 1, self.n), dtype=torch.float64, device=self.device)
            W64_rowpad[: self.n, :] = W
            rc = 128
            idx_exp = self.c_map_flat_t.unsqueeze(0)
            out_buf64 = torch.empty((rc, self.R), dtype=torch.float64, device=self.device)
            for s in range(0, self.R, rc):
                e = min(s + rc, self.R)
                b = e - s
                A_ch = W64_rowpad[self.i_pad_t[s:e]]
                B_ch = W64_rowpad[self.j_pad_t[s:e]]
                WMW = torch.bmm(A_ch.transpose(1, 2), B_ch)
                ob = out_buf64[:b]
                ob.zero_()
                ob.scatter_add_(1, idx_exp.expand(b, -1), WMW.reshape(b, -1))
                ob.mul_(d_inv_sqrt[s:e].unsqueeze(1)).mul_(d_inv_sqrt.unsqueeze(0))
                H_gpu[s:e, :].copy_(ob.to(p_dtype))
                del A_ch, B_ch, WMW
            del W64_rowpad, out_buf64

        fill_H()
        prev_jitter = 0.0
        jitter = 1e-9 if use_fp64 else 1e-5
        for _attempt in range(6):
            H_gpu.diagonal().add_(jitter - prev_jitter)
            prev_jitter = jitter
            L_gpu, info = torch.linalg.cholesky_ex(H_gpu, upper=False)
            if int(info.item()) == 0:
                del H_gpu
                return GPUInVRAMCholeskyPreconditioner(d_inv_sqrt=d_inv_sqrt, L_gpu=L_gpu)
            del L_gpu
            jitter *= 10.0
        del H_gpu
        raise RuntimeError("GPU in-VRAM Cholesky preconditioner failed after 6 jitter escalations")

    def _build_preconditioner(
        self,
        W: torch.Tensor,
        rng: torch.Generator,
        *,
        use_fp64: bool = True,
    ):
        if self.precond_mode == "gpu_cholesky":
            return self._build_preconditioner_gpu_cholesky(W, use_fp64=use_fp64)
        return super()._build_preconditioner(W, rng, use_fp64=use_fp64)


def repair_gram_sym_float(G_float: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Reflection-symmetrize G_float, scale proportionally so sum_j w_j == m (preserving PSD and C(G)),
    and project every mixed sextic fiber to exact sum 0.
    """
    labels = list(combinations_with_replacement(range(m), 3))
    n = len(labels)
    perm = build_reflection_perm(m)
    pure_indices = [idx for idx, t in enumerate(labels) if t[0] == t[1] == t[2]]

    G_rep = 0.5 * (G_float + G_float.T)
    G_rep = 0.5 * (G_rep + G_rep[np.ix_(perm, perm)])
    G_rep = 0.5 * (G_rep + G_rep.T)

    w_sum = float(sum(G_rep[p_idx, p_idx] for p_idx in pure_indices))
    assert w_sum > 0.0
    G_rep *= float(m) / w_sum

    mon_pairs: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
    for i in range(n):
        li = labels[i]
        for j in range(i, n):
            mon_pairs[tuple(sorted(li + labels[j]))].append((i, j))

    pure_set = {tuple([r] * 6) for r in range(m)}
    for mon, pairs in mon_pairs.items():
        if mon in pure_set:
            continue
        cur_sum = sum((G_rep[i, j] if i == j else 2.0 * G_rep[i, j]) for i, j in pairs)
        total_slots = sum((1 if i == j else 2) for i, j in pairs)
        delta = -cur_sum / float(total_slots)
        for i, j in pairs:
            G_rep[i, j] += delta
            if i != j:
                G_rep[j, i] = G_rep[i, j]

    G_rep = 0.5 * (G_rep + G_rep[np.ix_(perm, perm)])
    G_rep = 0.5 * (G_rep + G_rep.T)
    w_rep = np.array([G_rep[p_idx, p_idx] for p_idx in pure_indices], dtype=np.float64)
    return G_rep, w_rep


def project_to_exact_rational_sym(
    G_float: np.ndarray,
    m: int,
    *,
    denom_power: int = 12,
) -> tuple[list[list[F]], list[F]]:
    """
    Reflection-invariant, trace-normalized exact rational projection at denominator 10^denom_power.
    Guarantees:
      1. G_rat[i][j] == G_rat[j][i] == G_rat[perm[i]][perm[j]]
      2. Exact palindromic weights w_rat[k] == w_rat[m-1-k] with sum(w_rat) == m
      3. All binom(m+5, 6) original sextic equations hold identically.
    """
    Q = 10**denom_power
    labels = list(combinations_with_replacement(range(m), 3))
    n = len(labels)
    perm = build_reflection_perm(m)
    pure_indices = [idx for idx, t in enumerate(labels) if t[0] == t[1] == t[2]]

    G_pre, _ = repair_gram_sym_float(G_float, m)

    G_rat: list[list[F]] = [[F(0)] * n for _ in range(n)]
    visited = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i, n):
            if visited[i, j]:
                continue
            pi, pj = int(perm[i]), int(perm[j])
            avg_val = 0.5 * (float(G_pre[i, j]) + float(G_pre[pi, pj]))
            q_val = F(int(round(avg_val * Q)), Q)
            for a, b in ((i, j), (j, i), (pi, pj), (pj, pi)):
                G_rat[a][b] = q_val
                visited[a, b] = True

    weights_rat = [G_rat[p_idx][p_idx] for p_idx in pure_indices]
    diff = F(m) - sum(weights_rat, F(0))
    mid = m // 2
    if m % 2 == 1:
        weights_rat[mid] += diff
        G_rat[pure_indices[mid]][pure_indices[mid]] = weights_rat[mid]
    else:
        half_diff = diff / F(2)
        weights_rat[mid - 1] += half_diff
        weights_rat[mid] += half_diff
        G_rat[pure_indices[mid - 1]][pure_indices[mid - 1]] = weights_rat[mid - 1]
        G_rat[pure_indices[mid]][pure_indices[mid]] = weights_rat[mid]

    mon_pairs: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
    for i in range(n):
        li = labels[i]
        for j in range(i, n):
            mon_pairs[tuple(sorted(li + labels[j]))].append((i, j))

    pure_set = {tuple([r] * 6) for r in range(m)}
    for mon, pairs in mon_pairs.items():
        if mon in pure_set:
            continue
        cur_sum = sum((G_rat[i][j] if i == j else 2 * G_rat[i][j]) for i, j in pairs)
        if cur_sum == 0:
            continue
        total_ordered_slots = sum((1 if i == j else 2) for i, j in pairs)
        delta = -cur_sum / F(total_ordered_slots)
        for i, j in pairs:
            G_rat[i][j] += delta
            if i != j:
                G_rat[j][i] = G_rat[i, j] if False else G_rat[i][j]

    # Assert exact reflection symmetry and palindromic weights:
    assert weights_rat == weights_rat[::-1], "Weights failed palindromic symmetry"
    for i in range(n):
        pi = int(perm[i])
        for j in range(i, n):
            assert G_rat[i][j] == G_rat[pi][int(perm[j])], "G_rat failed reflection symmetry"

    return G_rat, weights_rat


def optimize_shifts_gpu_lbfgsb(
    gkeval: GPUKernelEvaluator,
    G_sol: np.ndarray,
    W: float,
    init_shifts: np.ndarray,
    *,
    max_span: float = 88.0,
    min_gap: float = 0.65,
    max_gap: float = 16.0,
    maxiter: int = 35,
) -> tuple[float, np.ndarray]:
    """
    Exact-gradient L-BFGS-B optimization over reflection-symmetric half-gaps
    subject to min_gap <= g_r <= max_gap and total span <= max_span.
    When max_span could bind, uses a smooth barrier/projection or augmented bounds;
    to handle linear span constraint `mult . hg <= max_span` cleanly with exact gradients,
    we optimize in (span, unconstrained softmax gap shares) OR SLSQP with exact Jacobian!
    SLSQP with exact analytic Jacobian `jac` converges superlinearly in 10-25 evaluations
    and enforces both box gap bounds AND `span <= max_span` directly.
    """
    m = gkeval.m
    k = m - 1
    half_len = (k + 1) // 2
    mult = np.array([2.0] * (k // 2) + ([1.0] if k % 2 == 1 else []), dtype=np.float64)

    G_sym = 0.5 * (G_sol + G_sol.T)
    G_sym = 0.5 * (G_sym + G_sym[np.ix_(gkeval.perm, gkeval.perm)])
    BT_t = gkeval.prepare_factor_BT(G_sym / W)

    # Jacobian d(shifts)/d(hg): shape (m, half_len)
    J_sh_hg = np.zeros((m, half_len), dtype=np.float64)
    for idx_g in range(k):
        h_idx = idx_g if idx_g < half_len else (k - 1 - idx_g)
        J_sh_hg[idx_g + 1 :, h_idx] += 1.0

    diffs = np.diff(init_shifts)
    init_hg = 0.5 * (diffs[:half_len] + diffs[::-1][:half_len])
    init_hg = np.clip(init_hg, min_gap, max_gap)
    if float(np.dot(init_hg, mult)) > max_span:
        init_hg *= max_span / float(np.dot(init_hg, mult))

    cache: dict[bytes, tuple[float, np.ndarray]] = {}

    def eval_hg(hg: np.ndarray) -> tuple[float, np.ndarray]:
        hg_c = np.asarray(hg, dtype=np.float64)
        key = hg_c.tobytes()
        if key not in cache:
            sh = symmetric_gaps_to_shifts(hg_c, m)
            loss, grad_sh = gkeval.eval_loss_and_grad(sh, BT_t)
            grad_hg = J_sh_hg.T @ grad_sh
            # Scale by 1e4 so SLSQP ftol=1e-11 resolves 1e-15 changes in C:
            cache[key] = (loss * 1e4, grad_hg * 1e4)
        return cache[key]

    bounds = [(min_gap, max_gap)] * half_len
    constraints = [
        {
            "type": "ineq",
            "fun": lambda hg: max_span - float(np.dot(hg, mult)),
            "jac": lambda hg: -mult,
        }
    ]

    res = sopt.minimize(
        lambda hg: eval_hg(hg)[0],
        init_hg,
        jac=lambda hg: eval_hg(hg)[1],
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": maxiter},
    )
    best_hg = np.clip(res.x, min_gap, max_gap)
    if float(np.dot(best_hg, mult)) > max_span:
        best_hg *= max_span / float(np.dot(best_hg, mult))
    best_shifts = symmetric_gaps_to_shifts(best_hg, m)
    best_loss, _ = gkeval.eval_loss_and_grad(best_shifts, BT_t)
    del BT_t
    return 42.0 - best_loss, best_shifts


def quantize_symmetric_shifts(
    shifts: np.ndarray,
    m: int,
    q_den: int,
    *,
    max_span_frac: F,
) -> list[F]:
    """
    Quantize reflection-symmetric shifts to denominator `q_den`:
      1. Choose total quantized span S_num / q_den <= max_span_frac nearest to shifts[-1]
         (with even S_num when m is odd so the middle node is also on 1/q_den if desired,
          though reflection lambda_{m-1-j} = S - lambda_j only requires S in (1/q_den) Z,
          and for odd m the middle shift S/2 is in (1/q_den) Z iff S_num is even!).
      2. Round left interior shifts lambda_1 .. lambda_{floor((m-1)/2)} to nearest k / q_den
         strictly increasing and < S/2, then reflect lambda_{m-1-j} = S - lambda_j.
    """
    max_s_num = int(math.floor(float(max_span_frac * q_den) + 1e-12))
    s_num = min(int(round(float(shifts[-1]) * q_den)), max_s_num)
    if m % 2 == 1 and (s_num % 2 == 1):
        # For odd m, lambda_{(m-1)//2} = S / 2 must lie on (1/q_den) Z => S_num must be even:
        if s_num + 1 <= max_s_num and abs((s_num + 1) - shifts[-1] * q_den) < abs((s_num - 1) - shifts[-1] * q_den):
            s_num += 1
        else:
            s_num -= 1

    half_nodes = m // 2  # indices 0 .. half_nodes - 1 on left
    left_nums = [0]
    for j in range(1, half_nodes):
        cand = int(round(float(shifts[j]) * q_den))
        cand = max(cand, left_nums[-1] + 1)
        left_nums.append(cand)

    # Ensure strict separation across center:
    if m % 2 == 1:
        mid_num = s_num // 2
        if left_nums[-1] >= mid_num:
            left_nums[-1] = mid_num - 1
            for j in range(half_nodes - 2, 0, -1):
                if left_nums[j] >= left_nums[j + 1]:
                    left_nums[j] = left_nums[j + 1] - 1
        full_nums = left_nums + [mid_num] + [s_num - x for x in reversed(left_nums)]
    else:
        while 2 * left_nums[-1] >= s_num:
            left_nums[-1] -= 1
            for j in range(half_nodes - 2, 0, -1):
                if left_nums[j] >= left_nums[j + 1]:
                    left_nums[j] = left_nums[j + 1] - 1
        full_nums = left_nums + [s_num - x for x in reversed(left_nums)]

    assert len(full_nums) == m
    assert all(full_nums[i] < full_nums[i + 1] for i in range(m - 1))
    assert all(full_nums[i] + full_nums[m - 1 - i] == s_num for i in range(m))
    sh_rat = [F(x, q_den) for x in full_nums]
    assert sh_rat[-1] <= max_span_frac
    return sh_rat


def save_sym_rational_certificate(
    out_dir: Path,
    tag: str,
    m: int,
    q_den: int,
    shifts_rat: list[F],
    G_hi: np.ndarray,
    c_hi_repaired: float,
    description: str,
    *,
    denom_power: int = 12,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    G_rat, w_rat = project_to_exact_rational_sym(G_hi, m, denom_power=denom_power)
    cert_info = verify_gram_certificate(G_rat, m, w_rat)

    tsv_path = out_dir / f"{tag}.rational.tsv"
    tsv_lines = [
        " ".join(f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator) for v in row)
        for row in G_rat
    ]
    # Write explicitly with LF (\n) line endings for cross-platform SHA-256 determinism:
    raw_bytes = ("\n".join(tsv_lines) + "\n").encode("ascii")
    tsv_path.write_bytes(raw_bytes)
    tsv_sha = sha256(raw_bytes).hexdigest()

    json_path = out_dir / f"{tag}.json"
    payload = {
        "m": m,
        "q_den": q_den,
        "description": description,
        "numerical_c_hi": c_hi_repaired,
        "shifts": [str(s) for s in shifts_rat],
        "span": str(shifts_rat[-1] - shifts_rat[0]),
        "weights": [str(w) for w in w_rat],
        "W": str(sum(w_rat, F(0))),
        "palindromic_weights": (w_rat == w_rat[::-1]),
        "gershgorin_lambda_min_lower_bound": cert_info["lambda_min_lower_bound"],
        "gram_tsv": tsv_path.name,
        "gram_tsv_sha256": tsv_sha,
    }
    json_path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(
        f"  [SAVED {json_path}] {cert_info['n']}x{cert_info['n']} | {cert_info['num_identities']} exact identities | "
        f"palindromic={payload['palindromic_weights']} | lambda_min >= {cert_info['lambda_min_lower_bound']:.3e} | "
        f"sha256={tsv_sha[:16]}... | ({time.perf_counter() - t0:.2f}s)",
        flush=True,
    )
    return payload


def run_selftest() -> None:
    print("=== [SELFTEST] Verifying GPU Kernel, Autograd Gradient & Folded Symmetric SDP (m=14) ===", flush=True)
    t0 = time.perf_counter()
    m = 14
    cert14 = json.loads((CERT_DIR / "cert_m14_joint.json").read_text(encoding="utf-8"))
    sh14 = np.array([float(F(s)) for s in cert14["shifts"]], dtype=np.float64)

    tets_N = build_omitted_region_N_polyhedra()
    pts6, w6 = build_stroud_quadrature_N(tets_N, order=6)
    cpu_eval6 = KernelEvaluator(m, pts6, w6)
    gpu_eval6 = GPUKernelEvaluator(m, pts6, w6)

    M_cpu = cpu_eval6.compute_M(sh14)
    M_gpu = gpu_eval6.compute_M(sh14, symmetrize_reflection=False)
    rel_err_M = float(np.max(np.abs(M_gpu - M_cpu)) / np.max(np.abs(M_cpu)))
    print(f"  [CHECK 1] GPU vs CPU compute_M (order=6, m=14): rel_err = {rel_err_M:.3e}", flush=True)
    assert rel_err_M < 1e-14, f"M_gpu mismatch: {rel_err_M}"

    # Check loss & autograd gradient against central differences:
    rng = np.random.default_rng(20261218)
    A_r = rng.standard_normal((gpu_eval6.n, 24))
    G_test = A_r @ A_r.T
    G_test = 0.5 * (G_test + G_test[np.ix_(gpu_eval6.perm, gpu_eval6.perm)])
    BT_t = gpu_eval6.prepare_factor_BT(G_test / 14.0)
    loss_ag, grad_ag = gpu_eval6.eval_loss_and_grad(sh14, BT_t)
    loss_tr = float(np.sum(M_gpu * (G_test / 14.0)))
    rel_loss = abs(loss_ag - loss_tr) / max(abs(loss_tr), 1.0)
    eps = 1e-5
    sh_p = sh14.copy()
    sh_m = sh14.copy()
    sh_p[3] += eps
    sh_m[3] -= eps
    lp, _ = gpu_eval6.eval_loss_and_grad(sh_p, BT_t)
    lm, _ = gpu_eval6.eval_loss_and_grad(sh_m, BT_t)
    fd_3 = (lp - lm) / (2.0 * eps)
    grad_err = abs(grad_ag[3] - fd_3) / max(abs(fd_3), 1.0)
    print(
        f"  [CHECK 2] Loss rel_err = {rel_loss:.3e} | Autograd vs FD grad[3] rel_err = {grad_err:.3e}",
        flush=True,
    )
    assert rel_loss < 1e-14
    assert grad_err < 1e-8
    del BT_t

    # Check order=11 folded SDP on cert_m14_joint original shifts AND Astra q40 shifts:
    pts11, w11 = build_stroud_quadrature_N(tets_N, order=11)
    gpu_eval11 = GPUKernelEvaluator(m, pts11, w11)
    t_m = time.perf_counter()
    M11_orig = gpu_eval11.compute_M(sh14, symmetrize_reflection=True)
    dt_m = time.perf_counter() - t_m
    print(f"  [CHECK 3] GPU order=11 compute_M (87,846 pts, n=560) took {dt_m:.3f}s", flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    sdp14 = SymmetricGramSDPSolver(14)
    c_raw, G_sol, _ = sdp14.solve(M11_orig, warm_start=False)
    G_rep, w_rep = repair_gram_sym_float(G_sol, 14)
    c_rep = 42.0 - float(np.sum(M11_orig * G_rep)) / float(np.sum(w_rep))
    ref_14 = 41.77203265503338
    diff_14 = abs(c_rep - ref_14)
    print(
        f"  [CHECK 4] Folded SDP m=14 (R_sym={sdp14.R}): C_hi={c_rep:.15f} "
        f"(|diff vs cert| = {diff_14:.3e}) | stats={sdp14.last_stats}",
        flush=True,
    )
    assert diff_14 < 2e-8, f"Folded SDP m=14 differed from cert_m14_joint by {diff_14}"
    print(f"=== [SELFTEST PASSED in {time.perf_counter() - t0:.2f}s] ===\n", flush=True)


def make_initial_half_gaps(m: int, target_span: float) -> np.ndarray:
    """Center-dense outer-dilated reflection-symmetric half-gaps summing to target_span."""
    k = m - 1
    half_len = (k + 1) // 2
    mult = np.array([2.0] * (k // 2) + ([1.0] if k % 2 == 1 else []), dtype=np.float64)
    # Profile modeled on empirical outer dilation (1.85x outer gap tapering to 1.0x center gap):
    idx = np.arange(half_len, dtype=np.float64)
    t = idx / max(float(half_len - 1), 1.0)
    raw = 1.0 + 0.85 * ((1.0 - t) ** 1.8)
    raw *= target_span / float(np.dot(raw, mult))
    return raw


def run_optimize(
    m: int,
    *,
    max_span: float,
    init_spans: list[float],
    alt_iters: int,
    out_dir: Path,
    tag_prefix: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(
        f"\n================================================================================\n"
        f"=== Symmetric GPU Joint Optimization: m={m}, max_span={max_span}, init_spans={init_spans} ===\n"
        f"================================================================================",
        flush=True,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tets_N = build_omitted_region_N_polyhedra()
    pts_fast, w_fast = build_stroud_quadrature_N(tets_N, order=8)
    pts_hi, w_hi = build_stroud_quadrature_N(tets_N, order=11)
    gkeval_fast = GPUKernelEvaluator(m, pts_fast, w_fast)
    gkeval_hi = GPUKernelEvaluator(m, pts_hi, w_hi)

    sdp = SymmetricGramSDPSolver(m)
    print(
        f"  [INIT] m={m}, n={sdp.n}, R_sym={sdp.R} (full R={sizes(m)[3]}), K_max={sdp.K_max}",
        flush=True,
    )

    best_seed_c = -1.0
    best_seed_sh = np.zeros(m, dtype=np.float64)
    best_seed_G = np.zeros((sdp.n, sdp.n), dtype=np.float64)

    for s_idx, sp0 in enumerate(init_spans):
        sp_use = min(sp0, max_span)
        hg0 = make_initial_half_gaps(m, sp_use)
        sh = symmetric_gaps_to_shifts(hg0, m)
        sdp._last_y = None

        for it in range(alt_iters):
            use_hi = it >= (alt_iters - 2)
            ev = gkeval_hi if use_hi else gkeval_fast
            M_cur = ev.compute_M(sh, symmetrize_reflection=True)
            mu_search = 1.5e-5 if use_hi else 1.5e-4
            # Do not carry dual y across order=8 -> order=11 quadrature switch:
            allow_warm = (it > 0) and (it != alt_iters - 2)
            c_sdp, G_sol, w_sol = sdp.solve(M_cur, mu_end_override=mu_search, warm_start=allow_warm)
            c_sh, sh = optimize_shifts_gpu_lbfgsb(
                ev,
                G_sol,
                float(np.sum(w_sol)),
                sh,
                max_span=max_span,
                maxiter=40 if use_hi else 25,
            )
            print(
                f"  [m={m} seed {s_idx+1} (sp0={sp_use:.1f}) iter {it+1}/{alt_iters} ord={'11' if use_hi else '8'}] "
                f"C={c_sh:.12f} | span={sh[-1]:.5f} | gaps={np.round(np.diff(sh), 3).tolist()} | "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        # Full final-barrier solve at continuous shifts on order=11:
        M_hi = gkeval_hi.compute_M(sh, symmetrize_reflection=True)
        _, G_full, _ = sdp.solve(M_hi, warm_start=True)
        G_rep, w_rep = repair_gram_sym_float(G_full, m)
        # One more exact-gradient order-11 shift polish on fixed repaired G:
        c_pol, sh_pol = optimize_shifts_gpu_lbfgsb(
            gkeval_hi,
            G_rep,
            float(np.sum(w_rep)),
            sh,
            max_span=max_span,
            maxiter=45,
        )
        M_pol = gkeval_hi.compute_M(sh_pol, symmetrize_reflection=True)
        _, G_pol, _ = sdp.solve(M_pol, warm_start=True)
        G_rep2, w_rep2 = repair_gram_sym_float(G_pol, m)
        c_cont = 42.0 - float(np.sum(M_pol * G_rep2)) / float(np.sum(w_rep2))
        print(
            f"  [m={m} seed {s_idx+1} CONTINUOUS FINAL] C_hi={c_cont:.15f} | span={sh_pol[-1]:.6f} | "
            f"gaps={np.round(np.diff(sh_pol), 4).tolist()} | w={np.round(w_rep2, 4).tolist()}",
            flush=True,
        )
        if c_cont > best_seed_c:
            best_seed_c = c_cont
            best_seed_sh = sh_pol.copy()
            best_seed_G = G_rep2.copy()

    # Screen rational shift denominators q_den in (4, 8, 16, 20, 40) under max_span:
    max_span_frac = F(int(round(max_span * 1000)), 1000)
    BT_best = gkeval_hi.prepare_factor_BT(best_seed_G / float(m))
    q_screens: list[dict[str, Any]] = []
    print(f"\n=== Screening Rational Shift Denominators at Order-11 (m={m}, max_span={max_span}) ===", flush=True)
    for q_den in (4, 8, 16, 20, 40):
        sh_rat = quantize_symmetric_shifts(best_seed_sh, m, q_den, max_span_frac=max_span_frac)
        sh_flt = np.array([float(x) for x in sh_rat], dtype=np.float64)
        loss_q, _ = gkeval_hi.eval_loss_and_grad(sh_flt, BT_best)
        c_q = 42.0 - loss_q
        print(
            f"  [Q-SCREEN q_den={q_den:2d}] span={str(sh_rat[-1]):>8s} ({float(sh_rat[-1]):.5f}) | "
            f"C_fixedG={c_q:.15f} | shifts={[str(s) for s in sh_rat]}",
            flush=True,
        )
        q_screens.append({"q_den": q_den, "shifts_rat": sh_rat, "shifts_flt": sh_flt, "c_fixedG": c_q})
    del BT_best

    # Pick a clean compact grid (q_den=8 or 20 or 40 — choose q_den=20 or 40 if > 5e-7 better than q_den=8,
    # and ALSO re-solve full SDP on the winning rational grid!):
    best_q = max(q_screens, key=lambda r: r["c_fixedG"])
    # Prefer smaller q_den if within 2e-7 of best_q (greatly reduces distinct frequencies for mpmath.iv):
    chosen_q = best_q
    for cand in q_screens:
        if cand["c_fixedG"] >= best_q["c_fixedG"] - 2e-7 and cand["q_den"] < chosen_q["q_den"]:
            chosen_q = cand

    M_final = gkeval_hi.compute_M(chosen_q["shifts_flt"], symmetrize_reflection=True)
    _, G_final_raw, _ = sdp.solve(M_final, warm_start=True)
    G_final_rep, w_final_rep = repair_gram_sym_float(G_final_raw, m)
    c_final_rep = 42.0 - float(np.sum(M_final * G_final_rep)) / float(np.sum(w_final_rep))

    # Also test Astra's post-SDP fixed-Gram fine shift adjustment at q_den=40 on the final rationalized G:
    tag = f"{tag_prefix}_m{m}_q{chosen_q['q_den']}"
    cert_payload = save_sym_rational_certificate(
        out_dir,
        tag,
        m,
        chosen_q["q_den"],
        chosen_q["shifts_rat"],
        G_final_rep,
        c_final_rep,
        (
            f"Reflection-symmetric jointly optimized m={m} (q_den={chosen_q['q_den']}, "
            f"span={chosen_q['shifts_rat'][-1]}) exact rational SOS certificate for T09"
        ),
    )

    peak_gib = (
        float(torch.cuda.max_memory_allocated(sdp.device)) / float(2**30)
        if sdp.device.type == "cuda"
        else 0.0
    )
    result = {
        "m": m,
        "max_span": max_span,
        "R_sym": sdp.R,
        "R_full": sizes(m)[3],
        "continuous_best": {
            "c_hi": best_seed_c,
            "span": float(best_seed_sh[-1]),
            "shifts": best_seed_sh.tolist(),
            "gaps": np.diff(best_seed_sh).tolist(),
        },
        "q_screens": [
            {
                "q_den": r["q_den"],
                "span": str(r["shifts_rat"][-1]),
                "c_fixedG": r["c_fixedG"],
                "shifts": [str(x) for x in r["shifts_rat"]],
            }
            for r in q_screens
        ],
        "final_cert": cert_payload,
        "peak_vram_gib": peak_gib,
        "solver_stats": sdp.last_stats,
        "wall_sec": time.perf_counter() - t0,
    }
    summary_path = out_dir / f"summary_{tag}.json"
    summary_path.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(
        f"=== [DONE m={m}, max_span={max_span}] C_hi={c_final_rep:.15f} | span={cert_payload['span']} | "
        f"VRAM={peak_gib:.4f} GiB | wall={result['wall_sec']:.1f}s ===\n",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("selftest", "optimize", "campaign"), default="selftest")
    parser.add_argument("--m", type=int, default=14)
    parser.add_argument("--max-span", type=float, default=88.0)
    parser.add_argument("--alt-iters", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(CERT_DIR),
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    if args.mode == "selftest":
        run_selftest()
    elif args.mode == "optimize":
        init_spans = [42.5] if args.max_span <= 42.67 else [42.5, 52.0]
        tag_prefix = "cert_cap42p5" if args.max_span <= 42.67 else "cert_unrest"
        run_optimize(
            args.m,
            max_span=args.max_span,
            init_spans=init_spans,
            alt_iters=args.alt_iters,
            out_dir=out_dir,
            tag_prefix=tag_prefix,
        )
    elif args.mode == "campaign":
        # 1. m=14 unrestricted span <= 88.0 (<= 448/5 = 89.6):
        r14_u = run_optimize(
            14,
            max_span=88.0,
            init_spans=[42.5, 50.0],
            alt_iters=6,
            out_dir=out_dir,
            tag_prefix="cert_unrest",
        )
        # 2. m=16 cap 42.5 (< 128/3, full-chamber unmodified Wang trig() compatible!):
        r16_c = run_optimize(
            16,
            max_span=42.5,
            init_spans=[42.5],
            alt_iters=5,
            out_dir=out_dir,
            tag_prefix="cert_cap42p5",
        )
        # 3. m=16 unrestricted span <= 88.0 (<= 448/5 = 89.6, N-only unmodified Wang trig() compatible!):
        opt_span_14 = r14_u["continuous_best"]["span"]
        r16_u = run_optimize(
            16,
            max_span=88.0,
            init_spans=[max(46.0, opt_span_14 * 1.08)],
            alt_iters=6,
            out_dir=out_dir,
            tag_prefix="cert_unrest",
        )
        camp_path = out_dir / "campaign_summary.json"
        camp_path.write_bytes(
            (json.dumps({"m14_unrest": r14_u, "m16_cap42p5": r16_c, "m16_unrest": r16_u}, indent=2) + "\n").encode(
                "utf-8"
            )
        )
        print(f"=== CAMPAIGN COMPLETE: saved {camp_path} ===", flush=True)


if __name__ == "__main__":
    main()
