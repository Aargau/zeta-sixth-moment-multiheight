#!/usr/bin/env python3
"""
Export both:
  1. A compact 14-term human-readable rational Laurent polynomial Q_compact(s, t) (den=100)
     for explicit display in the LaTeX theorem proof, and
  2. The 51-term cone-optimized rational Laurent polynomial Q_51(s, t) (den=1000)
     proving K = 7482949026469152767 / 400000000000000000 and C(G, lambda; U) < 41.929184.
Verifies both in exact zero-float integer/rational arithmetic using Astra's `ceiling.py`.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "verifiers"))
import ceiling  # noqa: E402


def fit_modes(modes: list[tuple[int, int]]) -> np.ndarray:
    G1, G2 = 40, 40
    t1 = 2.0 * np.pi * np.arange(G1)[:, None] / G1
    t2 = 2.0 * np.pi * np.arange(G2)[None, :] / G2
    base_Q = 1.0 + np.exp(1j * t1) + np.exp(1j * t2)
    basis = np.array([np.exp(1j * (a * t1 + b * t2)) for a, b in modes])

    def obj(x: np.ndarray):
        Q = base_Q + np.tensordot(x, basis, axes=(0, 0))
        q2 = Q.real**2 + Q.imag**2
        q4 = q2 * q2
        val = (5.0 / 18.0) * float(np.mean(q4 * q2))
        w = (5.0 / 18.0) * 6.0 * q4 * np.conj(Q) / float(G1 * G2)
        grad = np.real(np.tensordot(basis, w, axes=((1, 2), (0, 1))))
        return val, grad

    res = minimize(obj, np.zeros(len(modes)), jac=True, method="BFGS", options={"gtol": 1e-13, "maxiter": 500})
    return res.x


def main() -> None:
    all_modes = [
        (a, b)
        for a in range(0, 7)
        for b in range(-5, 7)
        if (a >= 2 and abs(a) + abs(b) <= 8) or (a == 0 and 2 <= b <= 6)
    ]
    x_all = fit_modes(all_modes)

    # Top 11 extra modes by magnitude -> 14-term compact polynomial, re-optimized on that 11-mode support:
    top_idx = np.argsort(-np.abs(x_all))[:11]
    compact_modes = sorted([all_modes[i] for i in top_idx])
    x_comp = fit_modes(compact_modes)

    coeff_14 = {(0, 0): 100, (1, 0): 100, (0, 1): 100}
    for val, m in zip(x_comp, compact_modes):
        iv = int(round(float(val) * 100))
        if iv != 0:
            coeff_14[m] = iv

    K_14 = ceiling.constant(coeff_14, 100)
    c_14 = F(251, 500)  # 0.502 = 502/1000
    b_14 = ceiling.cut(c_14)
    ub_14 = ceiling.upper(c_14, b_14, K_14)
    # Also evaluate at Wang's own published c = 501/1000 and Wang's b_501:
    ub_14_wang501 = ceiling.upper(F(501, 1000), ceiling.B, K_14)

    coeff_51 = {(0, 0): 1000, (1, 0): 1000, (0, 1): 1000}
    for val, m in zip(x_all, all_modes):
        iv = int(round(float(val) * 1000))
        if iv != 0:
            coeff_51[m] = iv

    K_51 = ceiling.constant(coeff_51, 1000)
    c_51 = F(5017, 10000)
    b_51 = ceiling.cut(c_51)
    ub_51 = ceiling.upper(c_51, b_51, K_51)
    ub_51_wang501 = ceiling.upper(F(501, 1000), ceiling.B, K_51)

    out = {
        "compact_14term_den100": {
            "den": 100,
            "num_terms": len(coeff_14),
            "coeffs": {f"{a},{b}": v for (a, b), v in sorted(coeff_14.items())},
            "K_exact": str(K_14),
            "K_float": float(K_14),
            "at_wang_c_501_1000": float(ub_14_wang501),
            "c_opt": str(c_14),
            "b_c_exact": str(b_14),
            "ceiling_exact": str(ub_14),
            "ceiling_float": float(ub_14),
        },
        "cone_51term_den1000": {
            "den": 1000,
            "num_terms": len(coeff_51),
            "coeffs": {f"{a},{b}": v for (a, b), v in sorted(coeff_51.items())},
            "K_exact": str(K_51),
            "K_float": float(K_51),
            "at_wang_c_501_1000": float(ub_51_wang501),
            "c_opt": str(c_51),
            "b_c_exact": str(b_51),
            "ceiling_exact": str(ub_51),
            "ceiling_float": float(ub_51),
        },
    }
    out_path = REPO_ROOT / "certificates" / "fourier_ceiling_certs.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["compact_14term_den100"], indent=2))
    print(f"51-term K = {K_51} ({float(K_51):.12f}), ceiling = {float(ub_51):.12f}, at Wang 501/1000 = {float(ub_51_wang501):.12f}")


if __name__ == "__main__":
    main()
