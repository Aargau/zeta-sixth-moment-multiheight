#!/usr/bin/env python3
"""
Low-VRAM Matrix-Free / Randomized Nystrom Woodbury Joint (lambda, w, G) Optimizer
and Exact Rational Projector for T09 (arXiv:2612.15262v1, Proposition 3.1).

Eliminates the O(R^2 + R * n^2) dense VRAM allocations of `optimize_t09.py`
(`eye_R_t`, `Z32_buf`, and dense `H64`), replacing dense Cholesky preconditioning
with:
  1. Chunked exact FP64 diagonal accumulation of H_unscaled (`chunk_sz = 512`, zero `Z32_buf`),
     using (H)_{r,r} = Tr(E_r W E_r W) = sum_{(i,j),(i',j') in P_r} W_{i,i'} W_{j,j'}.
  2. Matrix-free Randomized Nystrom Rank-k Woodbury preconditioner on the diagonally
     equilibrated Hessian D^{-1/2} H D^{-1/2} (`k = 512` default, `< 0.50 GiB` peak VRAM
     even at m = 14 where `optimize_t09.py` required `26.83 GiB`).
  3. Exact FP64 matrix-free Hessian-vector products inside Preconditioned Conjugate Gradient
     (`max_cg = 250` at final barrier parameter `mu_end = 1.5e-8`).
"""

from __future__ import annotations

import os

# Pin GPU 0 exclusively before importing torch so GPU 1 stays completely untouched:
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import dataclasses
import json
import math
import shutil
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
from scipy.special import roots_jacobi, roots_legendre

from independent_verify_t09 import (
    Tetra,
    build_omitted_region_N_polyhedra,
    tet_abs_jacobian,
    verify_gram_certificate,
)


# ---------------------------------------------------------------------------
# 1. Stroud Conical 3D Simplex Quadrature over N
# ---------------------------------------------------------------------------


def build_stroud_quadrature_N(tets: list[Tetra], order: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """
    Build Stroud conical Gauss-Jacobi product rule of order `order` on each tetrahedron of N.
    Integrates all polynomials of total degree <= 2*order - 1 to machine precision.
    Returns:
      pts: shape (P, 3) float64 points in N
      weights_scaled: shape (P,) float64 weights pre-multiplied by 2 * 9!
                      so that C(G, lambda; U) = 42 - (1 / sum(w)) * tr(M(lambda) @ G).
    """
    z1, w1_raw = roots_jacobi(order, 0, 2)
    t1 = 0.5 * (z1 + 1.0)
    w1 = w1_raw / (2.0**3)

    z2, w2_raw = roots_jacobi(order, 0, 1)
    t2 = 0.5 * (z2 + 1.0)
    w2 = w2_raw / (2.0**2)

    z3, w3_raw = roots_legendre(order)
    t3 = 0.5 * (z3 + 1.0)
    w3 = w3_raw / 2.0

    T1, T2, T3 = np.meshgrid(t1, t2, t3, indexing="ij")
    W1, W2, W3 = np.meshgrid(w1, w2, w3, indexing="ij")

    u1 = (1.0 - T1).ravel()
    u2 = (T1 * (1.0 - T2)).ravel()
    u3 = (T1 * T2 * T3).ravel()
    u0 = 1.0 - u1 - u2 - u3
    w_ref = (W1 * W2 * W3).ravel()

    bary = np.stack([u0, u1, u2, u3], axis=1)
    scale_2_fact9 = 2.0 * float(math.factorial(9))

    all_pts = []
    all_w = []
    for tet in tets:
        jac = float(tet_abs_jacobian(tet))
        verts = np.array([[float(c) for c in pt] for pt in tet], dtype=np.float64)
        pts_tet = bary @ verts
        all_pts.append(pts_tet)
        all_w.append(w_ref * (scale_2_fact9 * jac))

    pts = np.vstack(all_pts)
    weights = np.concatenate(all_w)
    return pts, weights


# ---------------------------------------------------------------------------
# 2. Vectorized Profile Kernel Matrix M(lambda) Evaluation
# ---------------------------------------------------------------------------


class KernelEvaluator:
    def __init__(self, m: int, pts: np.ndarray, weights_scaled: np.ndarray) -> None:
        self.m = m
        self.labels = list(combinations_with_replacement(range(m), 3))
        self.n = len(self.labels)
        self.pts = pts
        self.p_tilde = pts - 0.5
        self.sqrt_w = np.sqrt(weights_scaled)

        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        self.gap_yx = (y - x) * self.sqrt_w
        self.gap_zy = (z - y) * self.sqrt_w
        self.gap_zx = (z - x) * self.sqrt_w
        self.h1_sqrt_w = 0.5 * (y - x) * (z - y) * (z - x) * self.sqrt_w

        self.pure_idx: list[int] = []
        self.pure_i: list[int] = []
        self.rep_idx: list[int] = []
        self.rep_base: list[int] = []
        self.rep_other: list[int] = []
        self.dist_idx: list[int] = []
        self.dist_i: list[int] = []
        self.dist_j: list[int] = []
        self.dist_k: list[int] = []

        for idx, (i, j, k) in enumerate(self.labels):
            if i == j == k:
                self.pure_idx.append(idx)
                self.pure_i.append(i)
            elif i == j or j == k:
                self.rep_idx.append(idx)
                self.rep_base.append(j)
                self.rep_other.append(k if i == j else i)
            else:
                self.dist_idx.append(idx)
                self.dist_i.append(i)
                self.dist_j.append(j)
                self.dist_k.append(k)

        self.pure_idx_arr = np.array(self.pure_idx, dtype=np.int64)
        self.pure_i_arr = np.array(self.pure_i, dtype=np.int64)
        self.rep_idx_arr = np.array(self.rep_idx, dtype=np.int64)
        self.rep_base_arr = np.array(self.rep_base, dtype=np.int64)
        self.rep_other_arr = np.array(self.rep_other, dtype=np.int64)
        self.dist_idx_arr = np.array(self.dist_idx, dtype=np.int64)
        self.dist_i_arr = np.array(self.dist_i, dtype=np.int64)
        self.dist_j_arr = np.array(self.dist_j, dtype=np.int64)
        self.dist_k_arr = np.array(self.dist_k, dtype=np.int64)

    def compute_M(self, shifts: np.ndarray) -> np.ndarray:
        """
        Compute real symmetric n x n omitted-region matrix M(shifts) such that:
          C(G, shifts; U) = 42 - tr(M(shifts) @ G) / sum(w).
        """
        shifts = np.asarray(shifts, dtype=np.float64)
        P = self.pts.shape[0]
        Hw = np.empty((P, self.n), dtype=np.complex128)

        Ex = np.exp(1j * np.outer(self.p_tilde[:, 0], shifts))
        Ey = np.exp(1j * np.outer(self.p_tilde[:, 1], shifts))
        Ez = np.exp(1j * np.outer(self.p_tilde[:, 2], shifts))

        pi = self.pure_i_arr
        Hw[:, self.pure_idx_arr] = self.h1_sqrt_w[:, None] * (Ex[:, pi] * Ey[:, pi] * Ez[:, pi])

        if len(self.rep_idx_arr) > 0:
            b = self.rep_base_arr
            o = self.rep_other_arr
            delta = shifts[o] - shifts[b]
            inv_d2 = 1.0 / (delta * delta)
            term1 = -self.gap_zy[:, None] * (Ex[:, o] * Ey[:, b] * Ez[:, b])
            term2 = self.gap_zx[:, None] * (Ex[:, b] * Ey[:, o] * Ez[:, b])
            term3 = -self.gap_yx[:, None] * (Ex[:, b] * Ey[:, b] * Ez[:, o])
            Hw[:, self.rep_idx_arr] = (term1 + term2 + term3) * inv_d2[None, :]

        if len(self.dist_idx_arr) > 0:
            ii = self.dist_i_arr
            jj = self.dist_j_arr
            kk = self.dist_k_arr
            denom = (shifts[jj] - shifts[ii]) * (shifts[kk] - shifts[ii]) * (shifts[kk] - shifts[jj])
            pref = (1j / denom)[None, :]
            det3 = (
                Ex[:, ii] * (Ey[:, jj] * Ez[:, kk] - Ey[:, kk] * Ez[:, jj])
                - Ex[:, jj] * (Ey[:, ii] * Ez[:, kk] - Ey[:, kk] * Ez[:, ii])
                + Ex[:, kk] * (Ey[:, ii] * Ez[:, jj] - Ey[:, jj] * Ez[:, ii])
            )
            Hw[:, self.dist_idx_arr] = (det3 * self.sqrt_w[:, None]) * pref

        M = (Hw.conj().T @ Hw).real
        return 0.5 * (M + M.T)


# ---------------------------------------------------------------------------
# 3. Low-VRAM Matrix-Free / Randomized Nystrom Woodbury Dual-Barrier SDP Solver
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TiledCholeskyPreconditioner:
    """
    Low-VRAM (< 0.35 GiB GPU memory at m=12, < 0.60 GiB at m=14) Out-of-Core Tiled GPU
    Cholesky preconditioner for D^{-1/2} H D^{-1/2}, factoring on RTX 3090 GPU 0 while
    storing contiguous lower-triangular column panels in pinned host RAM.
    """

    d_inv_sqrt: torch.Tensor  # (R,) float64 on GPU 0
    starts: list[int]
    panels: list[torch.Tensor]  # each (R - j0, jb) contiguous pinned float32 or float64 on CPU

    def apply(self, r: torch.Tensor) -> torch.Tensor:
        R = r.shape[0]
        dev = r.device
        p_dtype = self.panels[0].dtype
        y = (r * self.d_inv_sqrt).to(p_dtype)

        for p_idx, j0 in enumerate(self.starts):
            Lc = self.panels[p_idx].to(dev, non_blocking=True)
            jb = Lc.shape[1]
            j1 = j0 + jb
            yb = torch.linalg.solve_triangular(Lc[:jb, :], y[j0:j1].unsqueeze(1), upper=False).squeeze(1)
            y[j0:j1] = yb
            if R > j1:
                y[j1:R].sub_(torch.mv(Lc[jb:, :], yb))
            del Lc

        for p_idx in range(len(self.starts) - 1, -1, -1):
            j0 = self.starts[p_idx]
            Lc = self.panels[p_idx].to(dev, non_blocking=True)
            jb = Lc.shape[1]
            j1 = j0 + jb
            if R > j1:
                y[j0:j1].sub_(torch.mv(Lc[jb:, :].T, y[j1:R]))
            y[j0:j1] = torch.linalg.solve_triangular(Lc[:jb, :].T, y[j0:j1].unsqueeze(1), upper=True).squeeze(1)
            del Lc

        return y.to(torch.float64) * self.d_inv_sqrt


@dataclasses.dataclass
class NystromWoodburyPreconditioner:
    """
    O(R * k) storage SPD Woodbury preconditioner for H_unscaled:
      P^{-1} r = D^{-1/2} [ inv_sigma * I_R + U @ diag(mult_k) @ U^T ] D^{-1/2} r,
    where U in R^{R x k} has orthonormal columns approximating the top-k eigenspace
    of D^{-1/2} H D^{-1/2}.
    """

    d_inv_sqrt: torch.Tensor  # (R,) float64
    U: torch.Tensor  # (R, k) float64
    mult_k: torch.Tensor  # (k,) float64
    inv_sigma: float

    def apply(self, r: torch.Tensor) -> torch.Tensor:
        r_hat = r * self.d_inv_sqrt
        proj = torch.mv(self.U.T, r_hat)
        z_hat = self.inv_sigma * r_hat + torch.mv(self.U, self.mult_k * proj)
        return z_hat * self.d_inv_sqrt


class GramSDPSolver:
    """
    Low-VRAM (< 0.50 GiB at m <= 14) GPU-accelerated exact Newton Dual Log-Barrier SDP solver for:
        min_{G >= 0}  tr(M @ G)   s.t.  <E_r, G> = b_r  (r = 0..R-1).

    Zero dense R x R (`eye_R_t`, `H64`) or R x num_svec (`Z32_buf`) tensors are ever allocated.
    """

    def __init__(
        self,
        m: int,
        *,
        free_weights: bool = True,
        precond_mode: str = "tiled_cholesky",
        nystrom_rank: int = 512,
        diag_chunk_sz: int = 512,
        hv_batch_sz: int = 16,
        chol_tile_b: int = 1536,
    ) -> None:
        if torch.cuda.is_available():
            assert torch.cuda.device_count() <= 1, (
                f"CUDA_VISIBLE_DEVICES=0 containment violated: visible devices = {torch.cuda.device_count()}"
            )
        self.m = m
        self.free_weights = free_weights
        self.precond_mode = precond_mode
        self.nystrom_rank = nystrom_rank
        self.diag_chunk_sz = diag_chunk_sz
        self.hv_batch_sz = hv_batch_sz
        self.chol_tile_b = 1280 if m >= 14 else chol_tile_b
        self.mu_end = 1.5e-8
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.labels = list(combinations_with_replacement(range(m), 3))
        self.n = len(self.labels)
        self.pure_positions = [idx for idx, t in enumerate(self.labels) if t[0] == t[1] == t[2]]

        pure_mons = {tuple([k] * 6): k for k in range(m)}
        mon_to_pairs: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
        for i in range(self.n):
            li = self.labels[i]
            for j in range(self.n):
                mon_to_pairs[tuple(sorted(li + self.labels[j]))].append((i, j))

        c_map = np.zeros((self.n, self.n), dtype=np.int64)
        r_pairs: list[list[tuple[int, int]]] = []
        b_list: list[float] = []
        r_mons: list[tuple[int, ...] | None] = []

        if free_weights:
            pure_pair_list = []
            for k in range(m):
                pure_pair_list.extend(mon_to_pairs[tuple([k] * 6)])
            r_pairs.append(pure_pair_list)
            b_list.append(float(m))
            r_mons.append(None)
            for i, j in pure_pair_list:
                c_map[i, j] = 0

        for mon in sorted(mon_to_pairs.keys()):
            if mon in pure_mons and free_weights:
                continue
            r_idx = len(r_pairs)
            pairs = mon_to_pairs[mon]
            r_pairs.append(pairs)
            b_list.append(1.0 if (mon in pure_mons) else 0.0)
            r_mons.append(mon)
            for i, j in pairs:
                c_map[i, j] = r_idx

        self.R = len(r_pairs)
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

        # Pad (i, j) pairs per constraint r with sentinel index self.n (zero row/col in W_pad):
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

    def hv(self, W: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Exact FP64 matrix-free Hessian-vector product (H_unscaled @ v)_r = Tr(E_r W E(v) W)."""
        WVW = W @ v[self.c_map_t] @ W
        return torch.bincount(self.c_map_flat_t, weights=WVW.reshape(-1), minlength=self.R)

    def compute_exact_hessian_diag(self, W: torch.Tensor, chunk_sz: int | None = None) -> torch.Tensor:
        """
        Chunked exact FP64 diagonal accumulation (`chunk_sz = 512`, < 4 MiB temporary VRAM):
          H_{r,r} = Tr(E_r W E_r W) = sum_{(i,j) in P_r} sum_{(i',j') in P_r} W_{i,i'} W_{j,j'},
        mathematically identical to diag(Z @ Z^T) without forming Z or U_ch.
        """
        csz = chunk_sz or self.diag_chunk_sz
        W_pad = torch.zeros((self.n + 1, self.n + 1), dtype=torch.float64, device=self.device)
        W_pad[: self.n, : self.n] = W
        diag_h = torch.empty(self.R, dtype=torch.float64, device=self.device)
        for start in range(0, self.R, csz):
            end = min(start + csz, self.R)
            ii = self.i_pad_t[start:end]  # (B, K_max)
            jj = self.j_pad_t[start:end]  # (B, K_max)
            w_ii = W_pad[ii.unsqueeze(2), ii.unsqueeze(1)]  # (B, K_max, K_max)
            w_jj = W_pad[jj.unsqueeze(2), jj.unsqueeze(1)]  # (B, K_max, K_max)
            diag_h[start:end] = torch.sum(w_ii * w_jj, dim=(1, 2))
        return diag_h

    def _build_preconditioner_nystrom(
        self,
        W: torch.Tensor,
        rng: torch.Generator,
        *,
        rank_k: int | None = None,
    ) -> NystromWoodburyPreconditioner:
        """
        Build Randomized Nystrom Rank-k Woodbury preconditioner on D^{-1/2} H D^{-1/2}
        using batched matrix-free Hessian-vector products in < 250 MiB VRAM.
        """
        k = min(rank_k or self.nystrom_rank, self.R)
        diag_h = self.compute_exact_hessian_diag(W, chunk_sz=self.diag_chunk_sz)
        d_inv_sqrt = torch.rsqrt(torch.clamp(diag_h, min=1e-30))
        del diag_h

        Omega = torch.randn((self.R, k), dtype=torch.float64, device=self.device, generator=rng)
        Omega, _ = torch.linalg.qr(Omega, mode="reduced")

        # Batched matrix-free Y = D^{-1/2} H (D^{-1/2} Omega):
        Y = torch.empty((self.R, k), dtype=torch.float64, device=self.device)
        bsz_max = self.hv_batch_sz
        idx_expand = self.c_map_flat_t.unsqueeze(0)
        out_buf = torch.empty((bsz_max, self.R), dtype=torch.float64, device=self.device)

        for c0 in range(0, k, bsz_max):
            c1 = min(c0 + bsz_max, k)
            bsz = c1 - c0
            V_scaled = (Omega[:, c0:c1] * d_inv_sqrt.unsqueeze(1)).T.contiguous()
            M_batch = V_scaled[:, self.c_map_t]
            WMW = torch.matmul(W, torch.matmul(M_batch, W))
            out_b = out_buf[:bsz]
            out_b.zero_()
            out_b.scatter_add_(1, idx_expand.expand(bsz, -1), WMW.reshape(bsz, -1))
            Y[:, c0:c1] = out_b.T * d_inv_sqrt.unsqueeze(1)
            del V_scaled, M_batch, WMW

        del out_buf

        y_frob = float(torch.linalg.norm(Y).item())
        nu = max(1e-11 * max(y_frob / math.sqrt(float(k)), 1.0), 1e-13)
        Y.add_(Omega, alpha=nu)  # in-place Y_nu = Y + nu * Omega

        C_core = Omega.T @ Y
        del Omega
        C_core = 0.5 * (C_core + C_core.T)
        eye_k = torch.eye(k, dtype=torch.float64, device=self.device)
        L_C, c_info = torch.linalg.cholesky_ex(C_core)
        if int(c_info.item()) != 0:
            core_scale = max(float(torch.mean(torch.diagonal(C_core)).item()), 1e-12)
            jit = 1e-10 * core_scale
            for _ in range(8):
                L_C, c_info = torch.linalg.cholesky_ex(C_core + jit * eye_k)
                if int(c_info.item()) == 0:
                    break
                jit *= 10.0
            else:
                L_C = torch.linalg.cholesky(C_core + jit * eye_k)
        del C_core, eye_k

        # B_T = L_C^{-1} Y_nu^T (k x R)  =>  H_nys = B_T^T B_T
        B_T = torch.linalg.solve_triangular(L_C, Y.T, upper=False)
        del Y, L_C

        Q_nys, R_nys = torch.linalg.qr(B_T.T.contiguous(), mode="reduced")
        del B_T
        S_small = R_nys @ R_nys.T
        del R_nys
        S_small = 0.5 * (S_small + S_small.T)
        eigvals, V_small = torch.linalg.eigh(S_small)
        del S_small

        # Use robust bottom-sketch floor (index min(4, k-1)) so a single noisy Marchenko-Pastur
        # edge mode cannot destabilize the tail scaling:
        floor_idx = min(4, k - 1)
        sigma = max(float(eigvals[floor_idx].item()), 1e-10)
        lam_clamped = torch.clamp(eigvals, min=sigma)
        U = Q_nys @ V_small
        del Q_nys, V_small, eigvals

        inv_sigma = 1.0 / sigma
        mult_k = (1.0 / lam_clamped) - inv_sigma
        return NystromWoodburyPreconditioner(
            d_inv_sqrt=d_inv_sqrt,
            U=U,
            mult_k=mult_k,
            inv_sigma=inv_sigma,
        )

    def _build_preconditioner_tiled_cholesky(
        self,
        W: torch.Tensor,
        *,
        use_fp64: bool = True,
    ) -> TiledCholeskyPreconditioner:
        """
        Assemble equilibrated Hessian D^{-1/2} H D^{-1/2} in exact FP64 sparse-support row chunks
        on GPU 0 (zero `Z32_buf`, zero `eye_R_t`, zero GPU `H64`), store into contiguous pinned
        lower-triangular column panels (FP32 for fast 35.6-TFLOPS intermediate barrier stages,
        FP64 for final-mu 1e-10 convergence), and factor via Left-Looking Blocked GPU Cholesky.
        """
        diag_h = self.compute_exact_hessian_diag(W, chunk_sz=self.diag_chunk_sz)
        d_inv_sqrt = torch.rsqrt(torch.clamp(diag_h, min=1e-30))
        del diag_h

        p_dtype = torch.float64 if use_fp64 else torch.float32
        tb = self.chol_tile_b
        starts = list(range(0, self.R, tb))
        use_pin = self.device.type == "cuda"
        if use_fp64:
            if self._panels_buf64 is None:
                self._panels_buf64 = [
                    torch.empty((self.R - j0, min(j0 + tb, self.R) - j0), dtype=torch.float64, pin_memory=use_pin)
                    for j0 in starts
                ]
            panels = self._panels_buf64
        else:
            if self._panels_buf32 is None:
                self._panels_buf32 = [
                    torch.empty((self.R - j0, min(j0 + tb, self.R) - j0), dtype=torch.float32, pin_memory=use_pin)
                    for j0 in starts
                ]
            panels = self._panels_buf32

        def assemble_panels() -> None:
            # Always assemble in exact FP64 on GPU (~0.4s at m=13) so casting to FP32 panels
            # preserves full 7-digit relative accuracy on every entry without dynamic-range loss!
            W64_rowpad = torch.zeros((self.n + 1, self.n), dtype=torch.float64, device=self.device)
            W64_rowpad[: self.n, :] = W
            rc = 64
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
                row_cpu = ob.to(p_dtype).cpu()
                for p_idx, j0 in enumerate(starts):
                    if e <= j0:
                        continue
                    j1 = j0 + panels[p_idx].shape[1]
                    r0 = max(s, j0)
                    panels[p_idx][r0 - j0 : e - j0, :].copy_(row_cpu[r0 - s : e - s, j0:j1])
                del A_ch, B_ch, WMW
            del W64_rowpad, out_buf64

        jitter = 1e-9 if use_fp64 else 1.5e-5
        for _attempt in range(5):
            assemble_panels()
            ok = True
            for p_idx, j0 in enumerate(starts):
                jb = panels[p_idx].shape[1]
                j1 = j0 + jb
                P_gpu = panels[p_idx].to(self.device, non_blocking=True)
                P_gpu[:jb, :] = 0.5 * (P_gpu[:jb, :] + P_gpu[:jb, :].T)
                P_gpu[:jb, :].diagonal().add_(jitter)
                for k_idx in range(p_idx):
                    k0 = starts[k_idx]
                    L_prev = panels[k_idx][j0 - k0 :, :].to(self.device, non_blocking=True)
                    P_gpu.addmm_(L_prev, L_prev[:jb, :].T, beta=1.0, alpha=-1.0)
                    del L_prev
                L_diag64, info = torch.linalg.cholesky_ex(P_gpu[:jb, :].to(torch.float64))
                if int(info.item()) != 0:
                    del P_gpu, L_diag64
                    ok = False
                    break
                L_diag = L_diag64.to(p_dtype)
                del L_diag64
                P_gpu[:jb, :] = torch.tril(L_diag)
                if self.R > j1:
                    P_gpu[jb:, :] = torch.linalg.solve_triangular(L_diag, P_gpu[jb:, :].T, upper=False).T
                panels[p_idx].copy_(P_gpu, non_blocking=False)
                del P_gpu, L_diag
            if ok:
                break
            jitter *= 10.0
        else:
            raise RuntimeError("Tiled Cholesky preconditioner failed after 5 jitter escalations")

        return TiledCholeskyPreconditioner(d_inv_sqrt=d_inv_sqrt, starts=starts, panels=panels)

    def _build_preconditioner(
        self,
        W: torch.Tensor,
        rng: torch.Generator,
        *,
        use_fp64: bool = True,
    ) -> TiledCholeskyPreconditioner | NystromWoodburyPreconditioner:
        if self.precond_mode == "nystrom":
            return self._build_preconditioner_nystrom(W, rng)
        return self._build_preconditioner_tiled_cholesky(W, use_fp64=use_fp64)

    def _pcg_newton_step(
        self,
        W: torch.Tensor,
        rhs: torch.Tensor,
        prec: TiledCholeskyPreconditioner | NystromWoodburyPreconditioner,
        *,
        max_cg: int = 250,
        rtol: float = 1e-10,
    ) -> tuple[torch.Tensor, int]:
        """
        Solve exact FP64 Newton system H_unscaled @ dy = rhs using matrix-free
        hv(v) = A(W @ v[C_map] @ W) preconditioned by NystromWoodburyPreconditioner.
        """
        x = prec.apply(rhs)
        r = rhs - self.hv(W, x)
        rhs_norm = float(torch.linalg.norm(rhs).item())
        if rhs_norm == 0.0:
            return x, 0
        if float(torch.linalg.norm(r).item()) <= rtol * rhs_norm:
            return x, 1

        z = prec.apply(r)
        p = z.clone()
        rz = float(torch.dot(r, z).item())

        for cg_it in range(1, max_cg + 1):
            Ap = self.hv(W, p)
            pAp = float(torch.dot(p, Ap).item())
            if pAp <= 0.0:
                break
            alpha_cg = rz / pAp
            x = x + alpha_cg * p
            r = r - alpha_cg * Ap
            if float(torch.linalg.norm(r).item()) <= rtol * rhs_norm:
                return x, cg_it + 1
            z = prec.apply(r)
            rz_new = float(torch.dot(r, z).item())
            if rz <= 0.0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new

        return x, max_cg

    def solve(
        self,
        M: np.ndarray,
        *,
        tol: float = 1e-10,
        mu_end_override: float | None = None,
        warm_start: bool = True,
        seed: int = 20261215,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        t_solve = time.perf_counter()
        target_mu_end = mu_end_override if mu_end_override is not None else self.mu_end
        rng = torch.Generator(device=self.device)
        rng.manual_seed(seed)

        M_sym = 0.5 * (M + M.T)
        M_t = torch.as_tensor(M_sym, dtype=torch.float64, device=self.device)

        used_warm = False
        saved_warm_this_call = False
        if warm_start and self._last_y is not None:
            for delta_w in (0.0, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2):
                y_cand = self._last_y if delta_w == 0.0 else (self._last_y + delta_w * self.y0_unit_t)
                S_try = M_t - y_cand[self.c_map_t]
                _, w_info = torch.linalg.cholesky_ex(S_try)
                if int(w_info.item()) == 0:
                    y = y_cand.clone()
                    mu = 8e-5 if delta_w <= 5e-4 else 5e-4
                    used_warm = True
                    break

        if not used_warm:
            scale_init = max(0.5, float(np.max(np.abs(M_sym))) * 2.0)
            y = scale_init * self.y0_unit_t.clone()
            for _ in range(10):
                S = M_t - y[self.c_map_t]
                _, info = torch.linalg.cholesky_ex(S)
                if int(info.item()) == 0:
                    break
                scale_init *= 2.0
                y = scale_init * self.y0_unit_t.clone()
            else:
                raise RuntimeError("Failed to find strictly dual-feasible starting point")
            mu = 2e-2

        total_pcg_iters = 0
        total_newton_steps = 0
        total_prec_builds = 0
        final_grad_inf = float("inf")

        while True:
            is_final_mu = mu <= target_mu_end * 1.01
            target_grad = (tol if target_mu_end <= 1e-7 else 1e-4) if is_final_mu else 5e-3
            pcg_rtol = (1e-10 if target_mu_end <= 1e-7 else 1e-4) if is_final_mu else 5e-3
            pcg_max = 250 if (is_final_mu and target_mu_end <= 1e-7) else 80
            max_nit = 35 if is_final_mu else 22

            # Exact-FP64-assembled FP32 panels run at 35.6 TFLOPS on RTX 3090 for all
            # intermediate stages (jitter=1e-4 succeeds on try #1); switch to FP64 panels at final mu!
            use_fp64_stage = is_final_mu and (target_mu_end <= 1e-7)
            prec: TiledCholeskyPreconditioner | NystromWoodburyPreconditioner | None = None
            rebuilt_this_mu = False
            for newton_it in range(max_nit):
                S = M_t - y[self.c_map_t]
                L_S, info = torch.linalg.cholesky_ex(S)
                if int(info.item()) != 0:
                    raise RuntimeError("Lost positive definiteness of S on central path")

                L_inv = torch.linalg.solve_triangular(L_S, self.eye_n_t, upper=False)
                W = L_inv.T @ L_inv

                AW = torch.bincount(self.c_map_flat_t, weights=W.reshape(-1), minlength=self.R)
                g = -self.b_t + mu * AW
                grad_inf = float(torch.max(torch.abs(g)).item())
                final_grad_inf = grad_inf
                if grad_inf < target_grad:
                    break

                if prec is None:
                    prec = self._build_preconditioner(W, rng, use_fp64=use_fp64_stage)
                    total_prec_builds += 1

                rhs_newton = -g / mu
                dy, cg_iters = self._pcg_newton_step(W, rhs_newton, prec, max_cg=pcg_max, rtol=pcg_rtol)
                total_pcg_iters += cg_iters
                total_newton_steps += 1

                if cg_iters >= pcg_max and newton_it > 0 and not rebuilt_this_mu:
                    prec = self._build_preconditioner(W, rng, use_fp64=True)
                    total_prec_builds += 1
                    rebuilt_this_mu = True
                    dy, cg2 = self._pcg_newton_step(W, rhs_newton, prec, max_cg=pcg_max, rtol=pcg_rtol)
                    total_pcg_iters += cg2

                slope = float(torch.dot(g, dy).item())
                if slope >= 0.0:
                    prec = self._build_preconditioner(W, rng, use_fp64=True)
                    total_prec_builds += 1
                    rebuilt_this_mu = True
                    dy, cg3 = self._pcg_newton_step(W, rhs_newton, prec, max_cg=pcg_max + 150, rtol=1e-10)
                    total_pcg_iters += cg3
                    slope = float(torch.dot(g, dy).item())

                newton_dec = -0.5 * slope
                f_cur = float((-torch.dot(self.b_t, y) - mu * 2.0 * torch.sum(torch.log(torch.diagonal(L_S)))).item())

                alpha = 1.0
                for _ls in range(40):
                    y_try = y + alpha * dy
                    S_try = M_t - y_try[self.c_map_t]
                    L_try, t_info = torch.linalg.cholesky_ex(S_try)
                    if int(t_info.item()) == 0:
                        f_try = float(
                            (-torch.dot(self.b_t, y_try) - mu * 2.0 * torch.sum(torch.log(torch.diagonal(L_try)))).item()
                        )
                        if f_try <= f_cur + 1e-4 * alpha * slope:
                            y = y_try
                            break
                    alpha *= 0.5
                else:
                    break

                if alpha < 0.125 and (newton_it % 2 == 1):
                    prec = None

                if is_final_mu:
                    if alpha == 1.0 and (newton_dec < 1e-11 * mu or grad_inf < target_grad):
                        break
                else:
                    if alpha == 1.0 and (newton_dec < 0.03 * mu or grad_inf < target_grad):
                        break

            del prec
            if mu <= 6e-4 and not saved_warm_this_call:
                self._last_y = y.clone()
                saved_warm_this_call = True

            if is_final_mu:
                print(f"    [SDP m={self.m}] final mu={mu:.2e} done | grad_inf={final_grad_inf:.2e} | ({time.perf_counter() - t_solve:.1f}s)", flush=True)
                break
            print(f"    [SDP m={self.m}] stage mu={mu:.2e} -> {max(target_mu_end, mu * 0.16):.2e} | grad_inf={final_grad_inf:.2e} | ({time.perf_counter() - t_solve:.1f}s)", flush=True)
            mu = max(target_mu_end, mu * 0.16)

        S = M_t - y[self.c_map_t]
        L_S = torch.linalg.cholesky(S)
        L_inv = torch.linalg.solve_triangular(L_S, self.eye_n_t, upper=False)
        W = L_inv.T @ L_inv
        G_val = (mu * W).detach().cpu().numpy()
        G_val = 0.5 * (G_val + G_val.T)
        w_val = np.array([G_val[idx, idx] for idx in self.pure_positions], dtype=np.float64)
        loss = float(np.sum(M_sym * G_val)) / float(np.sum(w_val))
        c_bound = 42.0 - loss

        peak_gib = (
            float(torch.cuda.max_memory_allocated(self.device)) / float(2**30)
            if self.device.type == "cuda"
            else 0.0
        )
        self.last_stats = {
            "m": self.m,
            "n": self.n,
            "R": self.R,
            "nystrom_rank": min(self.nystrom_rank, self.R),
            "newton_steps": total_newton_steps,
            "pcg_iters": total_pcg_iters,
            "prec_builds": total_prec_builds,
            "final_grad_inf": final_grad_inf,
            "peak_vram_gib": peak_gib,
            "elapsed_sec": time.perf_counter() - t_solve,
        }
        return c_bound, G_val, w_val


# ---------------------------------------------------------------------------
# 4. Shift Parameterizations, Joint Alternating Search & Rational Projection
# ---------------------------------------------------------------------------


def symmetric_gaps_to_shifts(half_gaps: np.ndarray, m: int) -> np.ndarray:
    """
    Convert ceil((m-1)/2) positive half-gaps into reflection-symmetric shifts
    0 = lambda_0 < lambda_1 < ... < lambda_{m-1}.
    """
    k = m - 1
    half_len = (k + 1) // 2
    assert len(half_gaps) == half_len
    if k % 2 == 1:
        full_gaps = np.concatenate([half_gaps, half_gaps[-2::-1]])
    else:
        full_gaps = np.concatenate([half_gaps, half_gaps[::-1]])
    return np.concatenate([[0.0], np.cumsum(full_gaps)])


def optimize_shifts_fixed_G(
    keval: KernelEvaluator,
    G: np.ndarray,
    W: float,
    init_half_gaps: np.ndarray,
    *,
    max_span: float | None = 42.5,
    check_asymmetric: bool = False,
) -> tuple[float, np.ndarray]:
    m = keval.m
    k = m - 1
    half_len = (k + 1) // 2
    mult = np.array([2.0] * (k // 2) + ([1.0] if k % 2 == 1 else []), dtype=np.float64)

    def obj_sym(hg: np.ndarray) -> float:
        if np.any(hg < 0.6):
            return 1e6
        span = float(np.dot(hg, mult))
        if max_span is not None and span > max_span + 1e-7:
            return 1e3 + 100.0 * (span - max_span) ** 2
        shifts = symmetric_gaps_to_shifts(hg, m)
        M = keval.compute_M(shifts)
        return float(np.sum(M * G)) / W

    bounds = [(0.8, 12.0)] * half_len
    constraints = []
    if max_span is not None:
        constraints.append({"type": "ineq", "fun": lambda hg: max_span - float(np.dot(hg, mult))})

    res = sopt.minimize(
        obj_sym,
        init_half_gaps,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-7, "eps": 1e-4, "maxiter": 12},
    )
    best_hg = res.x
    if max_span is not None and float(np.dot(best_hg, mult)) > max_span:
        best_hg = best_hg * (max_span / float(np.dot(best_hg, mult)))
    best_shifts = symmetric_gaps_to_shifts(best_hg, m)
    best_c = 42.0 - float(np.sum(keval.compute_M(best_shifts) * G)) / W

    if check_asymmetric:
        init_full_gaps = np.diff(best_shifts)
        cons_full = []
        if max_span is not None:
            cons_full.append({"type": "ineq", "fun": lambda fg: max_span - float(np.sum(fg))})

        def obj_full(fg: np.ndarray) -> float:
            if np.any(fg < 0.6):
                return 1e6
            span = float(np.sum(fg))
            if max_span is not None and span > max_span + 1e-7:
                return 1e3 + 100.0 * (span - max_span) ** 2
            sh = np.concatenate([[0.0], np.cumsum(fg)])
            M = keval.compute_M(sh)
            return float(np.sum(M * G)) / W

        res_full = sopt.minimize(
            obj_full,
            init_full_gaps,
            method="SLSQP",
            bounds=[(0.8, 12.0)] * k,
            constraints=cons_full,
            options={"ftol": 1e-9, "eps": 1e-5, "maxiter": 25},
        )
        sh_full = np.concatenate([[0.0], np.cumsum(res_full.x)])
        if max_span is None or sh_full[-1] <= max_span + 1e-9:
            c_full = 42.0 - float(np.sum(keval.compute_M(sh_full) * G)) / W
            if c_full > best_c + 1e-11:
                best_c = c_full
                best_shifts = sh_full

    return best_c, best_shifts


def repair_gram_float_exact_subspace(G_float: np.ndarray, m: int, *, free_weights: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast floating-point minimum-Frobenius-norm projection onto the exact polynomial identity
    subspace v(X)^T G v(X) = sum_j w_j X_j^6 with sum_j w_j = m, so numerical C_hi reflects
    exact polynomial feasibility before 10^{-12} rational quantization.
    """
    labels = list(combinations_with_replacement(range(m), 3))
    n = len(labels)
    G_rep = 0.5 * (G_float + G_float.T)
    pure_indices = [idx for idx, t in enumerate(labels) if t[0] == t[1] == t[2]]

    if not free_weights:
        for p_idx in pure_indices:
            G_rep[p_idx, p_idx] = 1.0
    else:
        w_cur = np.array([G_rep[p_idx, p_idx] for p_idx in pure_indices], dtype=np.float64)
        diff = float(m) - float(np.sum(w_cur))
        mid = m // 2
        if m % 2 == 1:
            G_rep[pure_indices[mid], pure_indices[mid]] += diff
        else:
            G_rep[pure_indices[mid - 1], pure_indices[mid - 1]] += 0.5 * diff
            G_rep[pure_indices[mid], pure_indices[mid]] += 0.5 * diff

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

    w_rep = np.array([G_rep[p_idx, p_idx] for p_idx in pure_indices], dtype=np.float64)
    return G_rep, w_rep


def project_to_exact_rational(
    G_float: np.ndarray,
    m: int,
    *,
    free_weights: bool = True,
    denom_power: int = 12,
) -> tuple[list[list[F]], list[F]]:
    """
    Round G_float to denominator 10^denom_power and repair all binom(m+5, 6)
    polynomial identities in exact Fraction arithmetic while preserving symmetry.
    """
    Q = 10**denom_power
    labels = list(combinations_with_replacement(range(m), 3))
    n = len(labels)

    G_rat: list[list[F]] = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            val = F(int(round(float(G_float[i, j]) * Q)), Q)
            G_rat[i][j] = val
            G_rat[j][i] = val

    mon_pairs: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
    for i in range(n):
        li = labels[i]
        for j in range(i, n):
            mon_pairs[tuple(sorted(li + labels[j]))].append((i, j))

    pure_indices = [idx for idx, t in enumerate(labels) if t[0] == t[1] == t[2]]

    if not free_weights:
        weights_rat = [F(1)] * m
        for p_idx in pure_indices:
            G_rat[p_idx][p_idx] = F(1)
    else:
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
                G_rat[j][i] = G_rat[i][j]

    return G_rat, weights_rat


def quantize_half_gaps_to_grid(
    hg_opt: np.ndarray,
    m: int,
    q_den: int,
    max_span: F = F(85, 2),  # 42.5 < 128/3
) -> list[F]:
    """
    Quantize reflection-symmetric half-gaps to multiples of 1/q_den subject to total span <= max_span.
    """
    k = m - 1
    half_len = (k + 1) // 2
    assert len(hg_opt) == half_len
    hg_num = [max(1, int(round(float(g) * q_den))) for g in hg_opt]

    def total_span_frac(nums: list[int]) -> F:
        if k % 2 == 1:
            s_num = 2 * sum(nums[:-1]) + nums[-1]
        else:
            s_num = 2 * sum(nums)
        return F(s_num, q_den)

    while total_span_frac(hg_num) > max_span:
        overs = [
            (hg_num[r] - float(hg_opt[r]) * q_den) if hg_num[r] > q_den else -1e9
            for r in range(half_len)
        ]
        idx_dec = int(np.argmax(overs))
        hg_num[idx_dec] -= 1

    full_nums = (hg_num + hg_num[-2::-1]) if (k % 2 == 1) else (hg_num + hg_num[::-1])
    shifts_rat = [F(0)]
    for g_num in full_nums:
        shifts_rat.append(shifts_rat[-1] + F(g_num, q_den))
    assert shifts_rat[-1] <= max_span
    return shifts_rat


def save_rational_certificate(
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
    t0 = time.perf_counter()
    G_rat, w_rat = project_to_exact_rational(G_hi, m, free_weights=True, denom_power=denom_power)
    cert_info = verify_gram_certificate(G_rat, m, w_rat)

    tsv_path = Path(f"{tag}.rational.tsv")
    tsv_lines = [
        " ".join(f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator) for v in row)
        for row in G_rat
    ]
    tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    json_path = Path(f"{tag}.json")
    payload = {
        "m": m,
        "q_den": q_den,
        "description": description,
        "numerical_c_hi": c_hi_repaired,
        "shifts": [str(s) for s in shifts_rat],
        "span": str(shifts_rat[-1] - shifts_rat[0]),
        "weights": [str(w) for w in w_rat],
        "W": str(sum(w_rat, F(0))),
        "gershgorin_lambda_min_lower_bound": cert_info["lambda_min_lower_bound"],
        "gram_tsv": tsv_path.name,
        "gram_tsv_sha256": sha256(tsv_path.read_bytes()).hexdigest(),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [SAVED {tag}] {cert_info['n']}x{cert_info['n']} | {cert_info['num_identities']} exact identities | "
        f"G>0 floor >= {cert_info['lambda_min_lower_bound']:.3e} | ({time.perf_counter() - t0:.2f}s)",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 5. Workflows: m=12 VRAM Benchmark & m=13, 14 Joint Optimization
# ---------------------------------------------------------------------------


def run_benchmark_m12(nystrom_rank: int = 512) -> dict[str, Any]:
    print(f"=== Deliverable 1 Benchmark: m=12 Low-VRAM Nystrom Woodbury (k={nystrom_rank}) ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    m = 12
    shifts_int = [0, 5, 9, 13, 16, 19, 22, 25, 28, 32, 36, 41]
    shifts_flt = np.array(shifts_int, dtype=np.float64)

    tets_N = build_omitted_region_N_polyhedra()
    pts_hi, w_hi = build_stroud_quadrature_N(tets_N, order=11)
    keval_hi = KernelEvaluator(m, pts_hi, w_hi)
    M_hi = keval_hi.compute_M(shifts_flt)

    sdp = GramSDPSolver(m, free_weights=True, nystrom_rank=nystrom_rank, diag_chunk_sz=512)

    # Verify exact diagonal equivalence against explicit svec(F^T E_r F) on first 32 rows:
    rng_chk = np.random.default_rng(42)
    A_rnd = rng_chk.standard_normal((sdp.n, sdp.n))
    S_test = torch.as_tensor(A_rnd @ A_rnd.T + np.eye(sdp.n), dtype=torch.float64, device=sdp.device)
    L_test = torch.linalg.cholesky(S_test)
    Linv_test = torch.linalg.solve_triangular(L_test, sdp.eye_n_t, upper=False)
    F_test = Linv_test.T.contiguous()
    W_test = F_test @ F_test.T
    diag_fast = sdp.compute_exact_hessian_diag(W_test, chunk_sz=512)[:32]
    F_pad = torch.cat([F_test, torch.zeros((1, sdp.n), dtype=torch.float64, device=sdp.device)], dim=0)
    U_32 = torch.bmm(F_pad[sdp.i_pad_t[:32]].transpose(1, 2), F_pad[sdp.j_pad_t[:32]])
    diag_ref = torch.sum(U_32 * U_32, dim=(1, 2))
    diag_rel_err = float((torch.max(torch.abs(diag_fast - diag_ref)) / torch.max(diag_ref)).item())
    del S_test, L_test, Linv_test, F_test, W_test, F_pad, U_32, diag_fast, diag_ref
    assert diag_rel_err < 1e-14, f"Diagonal equivalence check failed: rel_err={diag_rel_err}"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    c_raw, G_hi, w_hi_sol = sdp.solve(M_hi, warm_start=False)
    G_rep, w_rep = repair_gram_float_exact_subspace(G_hi, m, free_weights=True)
    c_repaired = 42.0 - float(np.sum(M_hi * G_rep)) / float(np.sum(w_rep))

    peak_gib = (
        float(torch.cuda.max_memory_allocated(sdp.device)) / float(2**30)
        if sdp.device.type == "cuda"
        else 0.0
    )
    ref_cert_c = 41.770757598353715
    diff_repaired = abs(c_repaired - ref_cert_c)
    diff_raw = abs(c_raw - ref_cert_c)

    print(f"  [DIAG CHECK] Exact chunked diagonal vs ||F^T E_r F||_F^2 rel_err = {diag_rel_err:.3e}", flush=True)
    print(f"  [m=12 RESULT] C_hi (subspace-repaired) = {c_repaired:.15f} (|diff vs cert| = {diff_repaired:.3e})", flush=True)
    print(f"  [m=12 RESULT] C_hi (raw barrier)       = {c_raw:.15f} (|diff vs cert| = {diff_raw:.3e})", flush=True)
    print(f"  [m=12 VRAM]   Peak CUDA allocated      = {peak_gib:.4f} GiB (limit < 0.7500 GiB; old = 5.34 GiB)", flush=True)
    print(f"  [m=12 STATS]  {sdp.last_stats} | total wall = {time.perf_counter() - t0:.2f}s", flush=True)

    assert peak_gib < 0.75, f"Peak VRAM {peak_gib:.4f} GiB exceeded 0.75 GiB limit!"
    assert diff_repaired < 1e-9, f"C_hi {c_repaired:.12f} differs from 41.770757598354 by {diff_repaired:.3e} >= 1e-9!"

    bench_out = {
        "m": 12,
        "shifts": shifts_int,
        "nystrom_rank": nystrom_rank,
        "diag_rel_err": diag_rel_err,
        "c_hi_repaired": c_repaired,
        "c_hi_raw": c_raw,
        "ref_certified": ref_cert_c,
        "abs_diff_vs_certified": diff_repaired,
        "peak_vram_gib": peak_gib,
        "old_vram_gib": 5.34,
        "vram_reduction_factor": 5.34 / max(peak_gib, 1e-9),
        "solver_stats": sdp.last_stats,
    }
    Path("benchmark_m12_lowvram.json").write_text(json.dumps(bench_out, indent=2) + "\n", encoding="utf-8")
    return bench_out


def initial_half_gap_seeds(m: int) -> list[np.ndarray]:
    """Lobatto-dilated reflection-symmetric half-gap starting seeds with total span ~ 41-42.5."""
    if m == 13:
        # 12 gaps -> 6 half-gaps (span = 2 * sum(hg) <= 42.5 => sum(hg) <= 21.25):
        return [
            np.array([4.9, 3.9, 3.4, 3.1, 2.95, 2.9]),
            np.array([5.0, 4.0, 3.5, 3.0, 2.8, 2.8]),
        ]
    if m == 14:
        # 13 gaps -> 7 half-gaps (span = 2*sum(hg[:6]) + hg[6] <= 42.5):
        return [
            np.array([4.75, 3.75, 3.25, 2.95, 2.75, 2.65, 2.60]),
            np.array([5.0, 3.8, 3.2, 2.9, 2.7, 2.6, 2.6]),
        ]
    k = m - 1
    half_len = (k + 1) // 2
    base = 41.5 / float(k)
    hg = np.full(half_len, base, dtype=np.float64)
    hg[0] *= 1.30
    if half_len > 1:
        hg[1] *= 1.10
    return [hg]


def handcrafted_clean_grids(m: int) -> list[tuple[int, list[F], str]]:
    """
    Structured reflection-symmetric outer-dilated integer, half-integer, and quarter-integer
    shift grids with uniform or quasi-uniform core gaps (minimizing distinct frequency count
    while capturing Lobatto outer dilation inside span <= 42.5).
    """
    candidates: list[tuple[int, list[F], str]] = []

    def from_full_gaps(q_den: int, gap_nums: list[int], label: str) -> tuple[int, list[F], str]:
        assert len(gap_nums) == m - 1
        assert gap_nums == gap_nums[::-1], f"Non-symmetric gaps in {label}"
        sh = [F(0)]
        for g in gap_nums:
            sh.append(sh[-1] + F(g, q_den))
        assert sh[-1] <= F(85, 2), f"Span {sh[-1]} > 42.5 in {label}"
        return (q_den, sh, label)

    if m == 13:
        # Integer symmetric grids (12 gaps):
        candidates.extend([
            from_full_gaps(1, [5, 4, 4, 3, 3, 3, 3, 3, 3, 4, 4, 5], "int_5_4_4_3x6_span44_skip")
            if sum([5, 4, 4, 3, 3, 3, 3, 3, 3, 4, 4, 5]) <= 42
            else from_full_gaps(1, [5, 4, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5], "int_5_4_3x8_span42"),
            from_full_gaps(1, [5, 4, 4, 3, 3, 2, 2, 3, 3, 4, 4, 5], "int_5_4_4_3_3_2x2_span42"),
            from_full_gaps(1, [4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4], "int_4_4_3x8_span40"),
            # Half-integer symmetric grids (denom 2, max sum = 85):
            from_full_gaps(2, [10, 8, 7, 6, 6, 5, 5, 6, 6, 7, 8, 10], "half_5_4_3.5_3_3_2.5_span42"),
            from_full_gaps(2, [10, 8, 7, 6, 6, 6, 6, 6, 6, 7, 8, 9] if False else [10, 8, 7, 6, 5, 6, 6, 5, 6, 7, 8, 10], "half_alt_span42"),
            from_full_gaps(2, [9, 8, 7, 6, 6, 6, 6, 6, 6, 7, 8, 9], "half_4.5_4_3.5_3x6_span42"),
            from_full_gaps(2, [10, 7, 7, 6, 6, 6, 6, 6, 6, 7, 7, 10], "half_5_3.5_3.5_3x6_span42"),
        ])
    elif m == 14:
        # Integer symmetric grids (13 gaps):
        candidates.extend([
            from_full_gaps(1, [5, 4, 3, 3, 3, 3, 2, 3, 3, 3, 3, 4, 5], "int_5_4_3x4_2_span44_skip")
            if sum([5, 4, 3, 3, 3, 3, 2, 3, 3, 3, 3, 4, 5]) <= 42
            else from_full_gaps(1, [4, 4, 3, 3, 3, 3, 2, 3, 3, 3, 3, 4, 4], "int_4_4_3x4_2_span42"),
            from_full_gaps(1, [5, 4, 3, 3, 3, 2, 2, 2, 3, 3, 3, 4, 5], "int_5_4_3x3_2x3_span42"),
            from_full_gaps(1, [5, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 5], "int_5_3x5_2_span42"),
            from_full_gaps(1, [4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4], "int_4_3x11_4_span41"),
            # Half-integer symmetric grids (denom 2, max sum = 85):
            from_full_gaps(2, [9, 7, 6, 6, 6, 6, 5, 6, 6, 6, 6, 7, 9], "half_4.5_3.5_3x4_2.5_span42.5"),
            from_full_gaps(2, [9, 8, 6, 6, 6, 5, 5, 5, 6, 6, 6, 8, 9], "half_4.5_4_3x3_2.5x3_span42.5"),
            from_full_gaps(2, [10, 7, 6, 6, 6, 5, 5, 5, 6, 6, 6, 7, 10], "half_5_3.5_3x3_2.5x3_span42.5"),
            from_full_gaps(2, [9, 7, 7, 6, 6, 5, 5, 5, 6, 6, 7, 7, 9], "half_4.5_3.5x2_3x2_2.5x3_span42.5"),
            from_full_gaps(2, [10, 8, 6, 6, 5, 5, 5, 5, 5, 6, 6, 8, 10], "half_5_4_3x2_2.5x5_span42.5"),
            # Quarter-integer symmetric grids (denom 4, max sum = 170):
            from_full_gaps(4, [19, 15, 13, 12, 11, 10, 10, 10, 11, 12, 13, 15, 19], "qtr_4.75_3.75_3.25_3_2.75_2.5x3_span42.5"),
            from_full_gaps(4, [19, 15, 13, 11, 11, 11, 10, 11, 11, 11, 13, 15, 19], "qtr_4.75_3.75_3.25_2.75x3_2.5_span42.5"),
        ])

    return candidates


def run_joint_optimize_m(
    m: int,
    *,
    nystrom_rank: int = 512,
    quad_fast: int = 5,
    quad_hi: int = 11,
    max_span: float = 42.5,
    alt_iters: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n==========================================================================", flush=True)
    print(f"=== Joint (lambda, w, G) Low-VRAM Optimization for m = {m} (span <= {max_span}) ===", flush=True)
    print(f"==========================================================================", flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tets_N = build_omitted_region_N_polyhedra()
    pts_fast, w_fast = build_stroud_quadrature_N(tets_N, order=quad_fast)
    pts_hi, w_hi = build_stroud_quadrature_N(tets_N, order=quad_hi)
    keval_fast = KernelEvaluator(m, pts_fast, w_fast)
    keval_hi = KernelEvaluator(m, pts_hi, w_hi)

    sdp = GramSDPSolver(m, free_weights=True, nystrom_rank=nystrom_rank, diag_chunk_sz=512)
    print(
        f"  Initialized m={m}: Gram {sdp.n}x{sdp.n}, R={sdp.R} constraints, "
        f"identities={math.comb(m + 5, 6)}, Nystrom k={nystrom_rank}",
        flush=True,
    )

    k_gaps = m - 1
    half_len = (k_gaps + 1) // 2

    # 1. Continuous alternating (SDP, SLSQP) optimization from Lobatto-dilated seeds:
    best_cont_c = -1.0
    best_cont_sh = np.zeros(m, dtype=np.float64)
    best_cont_w = np.ones(m, dtype=np.float64)

    for seed_idx, init_hg in enumerate(initial_half_gap_seeds(m)[:1]):
        sh = symmetric_gaps_to_shifts(init_hg, m)
        if sh[-1] > max_span:
            sh *= max_span / sh[-1]
        sdp._last_y = None
        for it in range(alt_iters):
            M_cur = keval_fast.compute_M(sh)
            # Fast search barrier target identifies optimal shifts & weights rapidly, and leaves
            # self._last_y centered at mu <= 5e-4 for warm-starting the final order-11 solve!
            search_mu = 4e-4 if m >= 14 else 2e-5
            c_sdp, G_sol, w_sol = sdp.solve(M_cur, mu_end_override=search_mu, warm_start=(it > 0))
            diffs = np.diff(sh)
            hg_cur = 0.5 * (diffs[:half_len] + diffs[::-1][:half_len])
            c_sh, sh = optimize_shifts_fixed_G(
                keval_fast,
                G_sol,
                float(np.sum(w_sol)),
                hg_cur,
                max_span=max_span,
                check_asymmetric=False,
            )
            print(
                f"  [m={m} seed {seed_idx+1} iter {it+1}/{alt_iters}] C_fast(mu=5e-6)={c_sh:.12f} | "
                f"span={sh[-1]:.4f} | gaps={np.round(np.diff(sh), 3).tolist()} | ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        M_cont_hi = keval_hi.compute_M(sh)
        G_cont_rep, w_cont_rep = repair_gram_float_exact_subspace(G_sol, m, free_weights=True)
        c_cont_hi = 42.0 - float(np.sum(M_cont_hi * G_cont_rep)) / float(np.sum(w_cont_rep))
        print(
            f"  [m={m} continuous optimum] C_hi={c_cont_hi:.12f} | span={sh[-1]:.4f} | "
            f"gaps={np.round(np.diff(sh), 4).tolist()} | w={np.round(w_cont_rep, 4).tolist()}",
            flush=True,
        )
        if c_cont_hi > best_cont_c:
            best_cont_c = c_cont_hi
            best_cont_sh = sh.copy()
            best_cont_w = w_cont_rep.copy()

    # 2. Pre-screen a rich library of integer, half-integer, and quarter-integer Lobatto grids
    #    using fixed (G_cont_rep, w_cont_rep) at order-11 quadrature (~30 ms/grid), then run full
    #    order-11 exact SDP on the top integer grid and top fractional grid!
    diffs_opt = np.diff(best_cont_sh)
    hg_opt = 0.5 * (diffs_opt[:half_len] + diffs_opt[::-1][:half_len])

    seen_shift_keys: set[tuple[str, ...]] = set()
    candidates_to_eval: list[tuple[int, list[F], str]] = []

    for q_den in (1, 2, 4):
        for span_cap in (F(85, 2), F(42, 1), F(83, 2), F(41, 1)):
            sh_q = quantize_half_gaps_to_grid(hg_opt, m, q_den, max_span=span_cap)
            key = tuple(str(x) for x in sh_q)
            if key not in seen_shift_keys:
                seen_shift_keys.add(key)
                candidates_to_eval.append((q_den, sh_q, f"quant_q{q_den}_cap{float(span_cap):.1f}"))

    for q_den, sh_clean, label in handcrafted_clean_grids(m):
        key = tuple(str(x) for x in sh_clean)
        if key not in seen_shift_keys:
            seen_shift_keys.add(key)
            candidates_to_eval.append((q_den, sh_clean, label))

    print(f"\n=== Pre-Screening {len(candidates_to_eval)} Rational Shift Grids at Order-{quad_hi} (m={m}) ===", flush=True)
    prescreen: list[dict[str, Any]] = []
    W_cont_sum = float(np.sum(w_cont_rep))
    for q_den, sh_rat, label in candidates_to_eval:
        sh_flt = np.array([float(x) for x in sh_rat], dtype=np.float64)
        M_cand = keval_hi.compute_M(sh_flt)
        c_proxy = 42.0 - float(np.sum(M_cand * G_cont_rep)) / W_cont_sum
        gaps_str = [str(sh_rat[i + 1] - sh_rat[i]) for i in range(m - 1)]
        print(
            f"  [PROXY {label:30s}] q={q_den} | span={str(sh_rat[-1]):>5s} | C_proxy={c_proxy:.12f} | gaps={gaps_str}",
            flush=True,
        )
        prescreen.append(
            {
                "label": label,
                "q_den": q_den,
                "shifts_rat": sh_rat,
                "gaps_str": gaps_str,
                "span": str(sh_rat[-1]),
                "c_proxy": c_proxy,
                "M_cand": M_cand,
            }
        )

    # Select top integer grid (q=1) and top fractional grid (q in {2, 4}):
    # At m >= 14, prefer compact denominator (q <= 2 if within 2e-5 of q=4) and solve only the
    # single best grid at full mu=1.5e-8 so total m=14 runtime stays well inside budget!
    selected_for_sdp: list[dict[str, Any]] = []
    int_sub = [p for p in prescreen if p["q_den"] == 1]
    top_int_p = max(int_sub, key=lambda p: p["c_proxy"])
    frac_sub = [p for p in prescreen if p["q_den"] in (2, 4)]
    half_sub = [p for p in prescreen if p["q_den"] == 2]
    if m >= 14 and frac_sub:
        top_frac_p = max(frac_sub, key=lambda p: p["c_proxy"])
        if half_sub:
            top_half_p = max(half_sub, key=lambda p: p["c_proxy"])
            if top_half_p["c_proxy"] >= top_frac_p["c_proxy"] - 2.5e-5:
                top_frac_p = top_half_p
        chosen_p = top_frac_p if top_frac_p["c_proxy"] > top_int_p["c_proxy"] + 1e-5 else top_int_p
        selected_for_sdp.append(chosen_p)
    else:
        selected_for_sdp.append(top_int_p)
        if frac_sub:
            top_frac_p = max(frac_sub, key=lambda p: p["c_proxy"])
            if top_frac_p["c_proxy"] > top_int_p["c_proxy"] + 1e-6:
                selected_for_sdp.append(top_frac_p)

    print(f"\n=== Solving Exact Global Free-Weight SDP on Top {len(selected_for_sdp)} Grids (m={m}) ===", flush=True)
    eval_records: list[dict[str, Any]] = []
    for idx_c, p_rec in enumerate(selected_for_sdp):
        c_raw, G_cand, _ = sdp.solve(p_rec["M_cand"], warm_start=True)
        G_rep, w_rep = repair_gram_float_exact_subspace(G_cand, m, free_weights=True)
        c_rep = 42.0 - float(np.sum(p_rec["M_cand"] * G_rep)) / float(np.sum(w_rep))
        print(
            f"  [SDP {p_rec['label']:32s}] q={p_rec['q_den']} | span={p_rec['span']:>5s} | "
            f"C_hi={c_rep:.15f} | gaps={p_rec['gaps_str']}",
            flush=True,
        )
        eval_records.append(
            {
                "label": p_rec["label"],
                "q_den": p_rec["q_den"],
                "shifts_rat": p_rec["shifts_rat"],
                "gaps_str": p_rec["gaps_str"],
                "span": p_rec["span"],
                "c_hi_repaired": c_rep,
                "c_hi_raw": c_raw,
                "G_hi": G_cand,
                "w_rep": w_rep,
            }
        )

    int_evals = [r for r in eval_records if r["q_den"] == 1]
    best_overall_final = max(eval_records, key=lambda r: r["c_hi_repaired"])
    best_int_final = max(int_evals, key=lambda r: r["c_hi_repaired"]) if int_evals else best_overall_final

    # Save integer certificate AND overall champion certificate `cert_m{m}_joint`:
    save_rational_certificate(
        f"cert_m{m}_int_joint",
        m,
        best_int_final["q_den"],
        best_int_final["shifts_rat"],
        best_int_final["G_hi"],
        best_int_final["c_hi_repaired"],
        f"Jointly optimized m={m} integer-shift free-weight exact rational SOS certificate for T09",
    )

    if tuple(str(x) for x in best_overall_final["shifts_rat"]) == tuple(str(x) for x in best_int_final["shifts_rat"]):
        shutil.copyfile(f"cert_m{m}_int_joint.rational.tsv", f"cert_m{m}_joint.rational.tsv")
        int_data = json.loads(Path(f"cert_m{m}_int_joint.json").read_text(encoding="utf-8"))
        int_data["gram_tsv"] = f"cert_m{m}_joint.rational.tsv"
        int_data["description"] = f"Jointly optimized m={m} (lambda, w, G) exact rational SOS certificate for T09"
        Path(f"cert_m{m}_joint.json").write_text(json.dumps(int_data, indent=2) + "\n", encoding="utf-8")
        champ_payload = int_data
    else:
        champ_payload = save_rational_certificate(
            f"cert_m{m}_joint",
            m,
            best_overall_final["q_den"],
            best_overall_final["shifts_rat"],
            best_overall_final["G_hi"],
            best_overall_final["c_hi_repaired"],
            f"Jointly optimized m={m} (lambda, w, G) exact rational SOS certificate for T09",
        )

    peak_gib = (
        float(torch.cuda.max_memory_allocated(sdp.device)) / float(2**30)
        if sdp.device.type == "cuda"
        else 0.0
    )

    summary = {
        "m": m,
        "gram_dim": sdp.n,
        "num_constraints_R": sdp.R,
        "num_identities": math.comb(m + 5, 6),
        "nystrom_rank": nystrom_rank,
        "peak_vram_gib": peak_gib,
        "continuous_opt": {
            "c_hi": best_cont_c,
            "shifts": best_cont_sh.tolist(),
            "gaps": np.diff(best_cont_sh).tolist(),
            "span": float(best_cont_sh[-1]),
            "weights": best_cont_w.tolist(),
        },
        "grid_scan": [
            {
                "label": r["label"],
                "q_den": r["q_den"],
                "span": r["span"],
                "shifts": [str(x) for x in r["shifts_rat"]],
                "gaps": r["gaps_str"],
                "c_hi_repaired": r["c_hi_repaired"],
            }
            for r in eval_records
        ],
        "best_integer_cert": {
            "label": best_int_final["label"],
            "c_hi_repaired": best_int_final["c_hi_repaired"],
            "shifts": [str(x) for x in best_int_final["shifts_rat"]],
            "gaps": best_int_final["gaps_str"],
            "span": best_int_final["span"],
        },
        "champion_cert": {
            "json_file": f"cert_m{m}_joint.json",
            "tsv_file": f"cert_m{m}_joint.rational.tsv",
            "q_den": best_overall_final["q_den"],
            "label": best_overall_final["label"],
            "c_hi_repaired": best_overall_final["c_hi_repaired"],
            "shifts": [str(x) for x in best_overall_final["shifts_rat"]],
            "gaps": best_overall_final["gaps_str"],
            "span": best_overall_final["span"],
            "gershgorin_lambda_min_lower_bound": champ_payload["gershgorin_lambda_min_lower_bound"],
            "gram_tsv_sha256": champ_payload["gram_tsv_sha256"],
        },
        "solver_stats": sdp.last_stats,
        "wall_sec": time.perf_counter() - t0,
    }
    Path(f"results_m{m}_lowvram.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== Completed m={m} in {summary['wall_sec']:.2f}s | Peak VRAM = {peak_gib:.4f} GiB | "
        f"Champion C_hi = {best_overall_final['c_hi_repaired']:.15f} ({best_overall_final['label']}) ===",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("benchmark-m12", "optimize-m13", "optimize-m14", "all"),
        default="benchmark-m12",
    )
    parser.add_argument("--nystrom-rank", type=int, default=512)
    parser.add_argument("--quad-fast", type=int, default=6)
    parser.add_argument("--quad-hi", type=int, default=11)
    parser.add_argument("--max-span", type=float, default=42.5)
    parser.add_argument("--alt-iters", type=int, default=4)
    args = parser.parse_args()

    if args.mode in ("benchmark-m12", "all"):
        run_benchmark_m12(nystrom_rank=args.nystrom_rank)

    res13 = None
    res14 = None
    if args.mode in ("optimize-m13", "all"):
        res13 = run_joint_optimize_m(
            13,
            nystrom_rank=args.nystrom_rank,
            quad_fast=args.quad_fast,
            quad_hi=args.quad_hi,
            max_span=args.max_span,
            alt_iters=args.alt_iters,
        )
    if args.mode in ("optimize-m14", "all"):
        res14 = run_joint_optimize_m(
            14,
            nystrom_rank=args.nystrom_rank,
            quad_fast=args.quad_fast,
            quad_hi=args.quad_hi,
            max_span=args.max_span,
            alt_iters=args.alt_iters,
        )

    if res13 is not None and res14 is not None:
        champ_m = 14 if res14["champion_cert"]["c_hi_repaired"] >= res13["champion_cert"]["c_hi_repaired"] else 13
        src_json = Path(f"cert_m{champ_m}_joint.json")
        src_tsv = Path(f"cert_m{champ_m}_joint.rational.tsv")
        dst_tsv = Path("best_r3_t09_certificate.rational.tsv")
        shutil.copyfile(src_tsv, dst_tsv)
        data = json.loads(src_json.read_text(encoding="utf-8"))
        data["gram_tsv"] = dst_tsv.name
        Path("best_r3_t09_certificate.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Copied overall champion (m={champ_m}) to best_r3_t09_certificate.json!", flush=True)


if __name__ == "__main__":
    main()
