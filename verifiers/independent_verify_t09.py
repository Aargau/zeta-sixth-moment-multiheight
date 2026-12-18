#!/usr/bin/env python3
r"""
Independent outward-rounded interval & exact rational verifier for T09
(arXiv:2612.15262v1, Proposition 3.1: normalized sixth moment of Riemann zeta).

Architectural & Algorithmic Independence from Wang's `certify-hardysos.py` / `certify-many-hardysos.py`:
  1. Zero shared lines of code or imports with Wang's verification scripts.
  2. Independent 3D half-space convex polytope enumeration & exact rational face triangulation
     of the omitted half-region N directly from Section 4.1 (`\label{sec:region}`) in (x, y, z)
     coordinates (producing the 66-tetrahedron polyhedral decomposition vs Wang's 60-tetrahedron
     2D (k, x) trapezium decomposition).
  3. Supports general m >= 1, arbitrary rational shift vectors lambda = (lambda_0, ..., lambda_{m-1})
     with NO phase-magnitude cutoff (|phase| <= 64 is NOT required), and arbitrary positive rational
     weights w = (w_0, ..., w_{m-1}) in v(X)^T G v(X) = sum_j w_j X_j^6.
  4. Collapses H(p)^* G H(p) globally by distinct frequency vector omega into exact rational
     bivariate gap polynomials in (g1, g2) = (y - x, z - y) of degree <= 6 (at most 28 basis terms).
  5. Integrates each tetrahedron via exact 3D ordered-simplex (0 <= s3 <= s2 <= s1 <= 1) iterated
     1D integration by parts evaluated in outward-rounded `mpmath.iv` interval arithmetic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations
from pathlib import Path
from typing import Any

from mpmath import iv


# ---------------------------------------------------------------------------
# 1. Exact 3D Rational Vector & Convex Polytope Half-Space Triangulation of N
# ---------------------------------------------------------------------------

Vec3 = tuple[F, F, F]
HalfSpace = tuple[F, F, F, F]  # a_x * x + a_y * y + a_z * z <= b
Tetra = tuple[Vec3, Vec3, Vec3, Vec3]


def v_sub(u: Vec3, v: Vec3) -> Vec3:
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def v_dot(u: Vec3, v: Vec3) -> F:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def v_cross(u: Vec3, v: Vec3) -> Vec3:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def solve_3x3(h1: HalfSpace, h2: HalfSpace, h3: HalfSpace) -> Vec3 | None:
    a1, b1 = (h1[0], h1[1], h1[2]), h1[3]
    a2, b2 = (h2[0], h2[1], h2[2]), h2[3]
    a3, b3 = (h3[0], h3[1], h3[2]), h3[3]
    c23 = v_cross(a2, a3)
    det = v_dot(a1, c23)
    if det == 0:
        return None
    x = (b1 * c23[0] + a1[1] * (b3 * a2[2] - b2 * a3[2]) + a1[2] * (b2 * a3[1] - b3 * a2[1])) / det
    # Clean Cramer's rule via cross products of rows:
    c31 = v_cross(a3, a1)
    c12 = v_cross(a1, a2)
    pt = (
        (b1 * c23[0] + b2 * c31[0] + b3 * c12[0]) / det,
        (b1 * c23[1] + b2 * c31[1] + b3 * c12[1]) / det,
        (b1 * c23[2] + b2 * c31[2] + b3 * c12[2]) / det,
    )
    assert pt[0] == x
    return pt


def triangulate_convex_polytope(halfspaces: list[HalfSpace]) -> list[Tetra]:
    vertices_set: set[Vec3] = set()
    for h1, h2, h3 in combinations(halfspaces, 3):
        pt = solve_3x3(h1, h2, h3)
        if pt is None:
            continue
        if all(h[0] * pt[0] + h[1] * pt[1] + h[2] * pt[2] <= h[3] for h in halfspaces):
            vertices_set.add(pt)

    verts = sorted(vertices_set)
    if len(verts) < 4:
        return []

    nv = F(len(verts))
    centroid: Vec3 = (
        sum((v[0] for v in verts), F(0)) / nv,
        sum((v[1] for v in verts), F(0)) / nv,
        sum((v[2] for v in verts), F(0)) / nv,
    )

    # Check strictly positive 3D interior:
    if any(h[0] * centroid[0] + h[1] * centroid[1] + h[2] * centroid[2] >= h[3] for h in halfspaces):
        return []

    seen_facets: set[frozenset[Vec3]] = set()
    tets: list[Tetra] = []

    for h in halfspaces:
        normal: Vec3 = (h[0], h[1], h[2])
        rhs = h[3]
        fverts = [v for v in verts if v_dot(normal, v) == rhs]
        if len(fverts) < 3:
            continue
        fkey = frozenset(fverts)
        if fkey in seen_facets:
            continue

        # Check 2D rank (at least 3 non-collinear vertices):
        u0 = fverts[0]
        is_2d = any(
            v_cross(v_sub(fverts[i], u0), v_sub(fverts[j], u0)) != (F(0), F(0), F(0))
            for i in range(1, len(fverts))
            for j in range(i + 1, len(fverts))
        )
        if not is_2d:
            continue
        seen_facets.add(fkey)

        # Outward normal verification:
        nf = F(len(fverts))
        fcent: Vec3 = (
            sum((v[0] for v in fverts), F(0)) / nf,
            sum((v[1] for v in fverts), F(0)) / nf,
            sum((v[2] for v in fverts), F(0)) / nf,
        )
        assert v_dot(normal, v_sub(fcent, centroid)) > 0, "Facet normal is not strictly outward"

        e1 = v_sub(fverts[0], fcent)
        e2 = v_cross(normal, e1)
        assert e1 != (F(0), F(0), F(0)) and e2 != (F(0), F(0), F(0))

        ordered = sorted(
            fverts,
            key=lambda v: math.atan2(float(v_dot(v_sub(v, fcent), e2)), float(v_dot(v_sub(v, fcent), e1))),
        )
        s = len(ordered)
        # Exact rational proof of strict counter-clockwise convex ordering:
        for idx in range(s):
            va = ordered[idx]
            vb = ordered[(idx + 1) % s]
            vc = ordered[(idx + 2) % s]
            assert v_dot(v_cross(v_sub(va, fcent), v_sub(vb, fcent)), normal) > 0
            assert v_dot(v_cross(v_sub(vb, va), v_sub(vc, vb)), normal) > 0

        for m in range(1, s - 1):
            tet: Tetra = (centroid, ordered[0], ordered[m], ordered[m + 1])
            det6 = v_dot(v_sub(tet[1], tet[0]), v_cross(v_sub(tet[2], tet[0]), v_sub(tet[3], tet[0])))
            assert det6 > 0, "Degenerate or inverted tetrahedron in polytope fan"
            tets.append(tet)

    return tets


def build_omitted_region_N_polyhedra() -> list[Tetra]:
    """
    Construct the omitted half-region N directly from Section 4.1 (`\\label{sec:region}`)
    of arXiv:2612.15262v1 using 5 convex rational polytopes in (x, y, z).
    """
    base_hs: list[HalfSpace] = [
        (F(-1), F(0), F(0), F(0)),       # x >= 0
        (F(1), F(-1), F(0), F(0)),       # x <= y
        (F(0), F(1), F(-1), F(0)),       # y <= z
        (F(0), F(0), F(1), F(1)),        # z <= 1
        (F(-1), F(-1), F(-1), F(-1)),    # x + y + z >= 1
        (F(1), F(1), F(1), F(3, 2)),     # x + y + z <= 3/2
        (F(-1), F(-1), F(0), F(-1, 2)),  # k = x + y >= 1/2
        (F(-1), F(0), F(1), F(1, 2)),    # z - x <= 1/2
    ]

    # Slabs: (sigma_low, sigma_high, A, B, D, require_x_le_4k_minus_2)
    # where f(sigma) = (A + B*sigma)/D and x >= k*f(sigma) <=> (A + 2B - D)x + (A + 2B)y <= B.
    slabs = [
        (F(67, 490), F(1, 7), 67, -236, 127, True),
        (F(1, 7), F(1, 4), 391, -469, 1576, True),
        (F(1, 4), F(347, 1219), 301, -375, 1202, False),
        (F(347, 1219), F(50, 121), 25, -39, 86, False),
        (F(50, 121), F(1, 1), 0, 0, 1, False),
    ]

    all_tets: list[Tetra] = []
    for sig_lo, sig_hi, A, B, D, upper_4k in slabs:
        k_lo = F(1, 1) / (F(2, 1) - sig_lo)
        k_hi = F(1, 1) / (F(2, 1) - sig_hi)
        hs = list(base_hs)
        hs.append((F(-1), F(-1), F(0), -k_lo))  # x + y >= k_lo
        hs.append((F(1), F(1), F(0), k_hi))     # x + y <= k_hi
        hs.append((F(A + 2 * B - D), F(A + 2 * B), F(0), F(B)))  # x >= k * f(sigma)
        if upper_4k:
            hs.append((F(-3), F(-4), F(0), F(-2)))  # x <= 4(x + y) - 2
        all_tets.extend(triangulate_convex_polytope(hs))

    return all_tets


def tet_abs_jacobian(tet: Tetra) -> F:
    det6 = v_dot(v_sub(tet[1], tet[0]), v_cross(v_sub(tet[2], tet[0]), v_sub(tet[3], tet[0])))
    return abs(det6)


def exact_one_height_bound(tets: list[Tetra]) -> F:
    """
    Compute 42 - 2 * 9! * int_N h_1(x,y,z)^2 dp in 100% exact rational arithmetic
    using the Dirichlet simplex integral on each tetrahedron, cross-checking the
    66-tetrahedron partition of N against Wang's Section 4.2 scalar constant.
    """
    # h_1(p)^2 = 1/4 * (y-x)^2 * (z-y)^2 * (z-x)^2 = 1/4 * g1^2 * g2^2 * (g1 + g2)^2
    # = 1/4 * (g1^4 g2^2 + 2 g1^3 g2^3 + g1^2 g2^4).
    fact9 = math.factorial(9)
    omitted_mass = F(0)

    for tet in tets:
        g1 = [pt[1] - pt[0] for pt in tet]
        g2 = [pt[2] - pt[1] for pt in tet]

        def mul_bary(p1: dict[tuple[int, int, int, int], F], form: list[F]) -> dict[tuple[int, int, int, int], F]:
            out: dict[tuple[int, int, int, int], F] = defaultdict(F)
            for exps, c in p1.items():
                for idx, val in enumerate(form):
                    if val != 0:
                        ne = list(exps)
                        ne[idx] += 1
                        out[tuple(ne)] += c * val  # type: ignore[arg-type]
            return out

        # Build g1^2 * g2^2 * (g1 + g2)^2 in barycentric coordinates w_0..w_3:
        poly: dict[tuple[int, int, int, int], F] = {(0, 0, 0, 0): F(1, 4)}
        g12 = [a + b for a, b in zip(g1, g2)]
        for factor in (g1, g1, g2, g2, g12, g12):
            poly = mul_bary(poly, factor)

        tet_int = F(0)
        for (a0, a1, a2, a3), c in poly.items():
            if c != 0:
                # int_{Delta_3} w^alpha dw = prod(alpha_j!) / 9!
                tet_int += c * F(
                    math.factorial(a0) * math.factorial(a1) * math.factorial(a2) * math.factorial(a3),
                    fact9,
                )
        omitted_mass += tet_abs_jacobian(tet) * tet_int

    return F(42) - 2 * fact9 * omitted_mass


# ---------------------------------------------------------------------------
# 2. Exact Rational Gram & Polynomial Identity + Integer Gershgorin PD Check
# ---------------------------------------------------------------------------


def verify_gram_certificate(
    G: list[list[F]],
    m: int,
    weights: list[F],
) -> dict[str, Any]:
    """
    Verify:
      (a) w_j >= 0 and W = sum_j w_j > 0,
      (b) G is symmetric n x n with n = binom(m+2, 3),
      (c) all binom(m+5, 6) degree-6 polynomial identities v(X)^T G v(X) = sum_j w_j X_j^6 hold exactly,
      (d) G > 0 strictly via exact integer decomposition D * G = B B^T + R with symmetric strict
          diagonal dominance on R (Gershgorin lower bound > 0).
    """
    assert len(weights) == m
    assert all(w >= 0 for w in weights), "Weights must be nonnegative"
    W = sum(weights, F(0))
    assert W > 0, "Total weight W must be strictly positive"

    labels = list(combinations_with_replacement(range(m), 3))
    n = len(labels)
    assert len(G) == n and all(len(row) == n for row in G), f"Expected {n}x{n} Gram matrix"

    monomial_sums: dict[tuple[int, ...], F] = defaultdict(F)
    for i in range(n):
        a = labels[i]
        for j in range(i, n):
            assert G[i][j] == G[j][i], f"Asymmetry at ({i}, {j})"
            key = tuple(sorted(a + labels[j]))
            monomial_sums[key] += G[i][j] if i == j else 2 * G[i][j]

    expected_monomials = math.comb(m + 5, 6)
    assert len(monomial_sums) == expected_monomials, (
        f"Expected {expected_monomials} degree-6 monomials, got {len(monomial_sums)}"
    )
    for mon, total in monomial_sums.items():
        want = weights[mon[0]] if mon[0] == mon[-1] else F(0)
        if total != want:
            raise AssertionError(f"Monomial identity failed at {mon}: got {total}, expected {want}")

    # Exact integer positive-definiteness proof: D * G = B * B^T + R
    den_lcm = 1
    for row in G:
        for val in row:
            den_lcm = math.lcm(den_lcm, val.denominator)

    # Estimate minimum eigenvalue in float only to pick a safe integer shift scale;
    # soundness depends SOLELY on the exact integer Gershgorin check below.
    D = den_lcm * (10**40)
    A = [[int(val * D) for val in row] for row in G]

    # Try adaptive diagonal reserve fractions 10^-12, 10^-14, 10^-16, 10^-18 if needed:
    gersh_min = -1
    used_reserve_exp = 12
    for reserve_exp in (10, 12, 14, 16, 18, 20):
        reserve = D // (10**reserve_exp)
        B = [[0] * n for _ in range(n)]
        ok_chol = True
        for j in range(n):
            rad = A[j][j] - reserve - sum(B[j][k] * B[j][k] for k in range(j))
            if rad <= 0:
                ok_chol = False
                break
            bj = math.isqrt(rad)
            if bj <= 0:
                ok_chol = False
                break
            B[j][j] = bj
            for i in range(j + 1, n):
                num = A[i][j] - sum(B[i][k] * B[j][k] for k in range(j))
                # Round to nearest integer to minimize off-diagonal residual |R_{ij}|:
                B[i][j] = (2 * num + bj) // (2 * bj)
        if not ok_chol:
            continue

        lo = D * 10
        for i in range(n):
            row_res = [
                A[i][j] - sum(B[i][k] * B[j][k] for k in range(min(i, j) + 1))
                for j in range(n)
            ]
            margin = 2 * row_res[i] - sum(abs(x) for x in row_res)
            if margin < lo:
                lo = margin
        if lo > 0:
            gersh_min = lo
            used_reserve_exp = reserve_exp
            break

    if gersh_min <= 0:
        raise AssertionError("Exact integer Gershgorin positive-definiteness test failed")

    return {
        "n": n,
        "num_identities": expected_monomials,
        "W": W,
        "gershgorin_margin_num": gersh_min,
        "gershgorin_margin_den": D,
        "lambda_min_lower_bound": float(F(gersh_min, D)),
        "reserve_exp": used_reserve_exp,
        "labels": labels,
    }


# ---------------------------------------------------------------------------
# 3. Profile Expansion & Global Frequency-Collapsed Bivariate Gap Polynomials
# ---------------------------------------------------------------------------

# Gap basis in (g1, g2) = (y - x, z - y):
#   gap 0: y - x = g1
#   gap 1: z - y = g2
#   gap 2: z - x = g1 + g2
PolyG12 = dict[tuple[int, int], F]


def expand_gap_tuple(gaps_idx: tuple[int, ...]) -> PolyG12:
    poly: PolyG12 = {(0, 0): F(1)}
    for g in gaps_idx:
        nxt: PolyG12 = defaultdict(F)
        if g == 0:
            for (a, b), c in poly.items():
                nxt[(a + 1, b)] += c
        elif g == 1:
            for (a, b), c in poly.items():
                nxt[(a, b + 1)] += c
        elif g == 2:
            for (a, b), c in poly.items():
                nxt[(a + 1, b)] += c
                nxt[(a, b + 1)] += c
        else:
            raise ValueError(f"Unexpected gap index {g}")
        poly = nxt
    return poly


def single_cubic_profile(shift_triple: tuple[F, F, F]) -> list[tuple[Vec3, tuple[int, ...], F, int]]:
    """
    Exact confluent Vandermonde expansion of H_{(a,b,c)}(x,y,z) from Eq. (108) of 2612.15262:
      H_{(a,b,c)}(p) = det[exp(i * lambda_r * (p_s - 1/2))] / prod_{r<s} (i * (lambda_s - lambda_r)).
    Returns list of terms (freq_vec, gap_indices, rational_coeff, imag_power_mod_4) representing:
      i^{imag_power} * rational_coeff * (prod_{g in gap_indices} gap_g(p)) * exp(i * freq_vec . (p - 1/2)).
    """
    a, b, c = sorted(shift_triple)
    if a == b == c:
        return [((a, a, a), (0, 1, 2), F(1, 2), 0)]
    if a == b or b == c:
        base = b
        delta = (c - base) if a == b else (a - base)
        d2 = delta * delta
        # Row-derivative confluent determinant expansion:
        return [
            ((base + delta, base, base), (1,), F(-1, 1) / d2, 0),
            ((base, base + delta, base), (2,), F(1, 1) / d2, 0),
            ((base, base, base + delta), (0,), F(-1, 1) / d2, 0),
        ]
    denom = (b - a) * (c - a) * (c - b)
    freqs = (a, b, c)
    out = []
    for perm in permutations(range(3)):
        inv = (perm[0] > perm[1]) + (perm[0] > perm[2]) + (perm[1] > perm[2])
        sgn = -1 if (inv % 2) else 1
        # 1 / i^3 = +i = i^1:
        out.append(((freqs[perm[0]], freqs[perm[1]], freqs[perm[2]]), (), F(sgn, 1) / denom, 1))
    return out


# Frequency-collapsed entry:
#   omega -> list of (a, b, c_cos, c_sin) meaning Re( (c_cos - i*c_sin) * exp(i * omega . (p - 1/2)) ) * g1^a g2^b
#   = (c_cos * cos(omega . (p - 1/2)) + c_sin * sin(omega . (p - 1/2))) * g1^a g2^b.
CollapsedTerm = tuple[Vec3, list[tuple[int, int, F, F]]]


def build_collapsed_gram_density(
    labels: list[tuple[int, int, int]],
    shifts: list[F],
    G: list[list[F]],
) -> list[CollapsedTerm]:
    """
    Expand H(p)^* G H(p) = sum_{u,v} G_{uv} conj(H_u(p)) H_v(p) and collapse all terms
    sharing the same frequency vector omega >= (0,0,0) into a single bivariate polynomial
    in (g1, g2) = (y - x, z - y).
    Uses exact common-denominator integer accumulation to avoid 800k per-addition GCDs.
    """
    raw_profiles = [single_cubic_profile((shifts[t[0]], shifts[t[1]], shifts[t[2]])) for t in labels]

    d_prof = 1
    for prof in raw_profiles:
        for _s, _f, c, _e in prof:
            d_prof = math.lcm(d_prof, c.denominator)

    d_gram = 1
    for row in G:
        for val in row:
            if val != 0:
                d_gram = math.lcm(d_gram, val.denominator)

    int_profiles = [
        [(s, f, int(c * d_prof), e) for s, f, c, e in prof]
        for prof in raw_profiles
    ]
    G_int = [[int(val * d_gram) for val in row] for row in G]
    total_denom = d_gram * d_prof * d_prof

    gap_cache: dict[tuple[int, ...], list[tuple[tuple[int, int], int]]] = {}
    cos_accum: dict[Vec3, dict[tuple[int, int], int]] = defaultdict(lambda: defaultdict(int))
    sin_accum: dict[Vec3, dict[tuple[int, int], int]] = defaultdict(lambda: defaultdict(int))

    zero_vec: Vec3 = (F(0), F(0), F(0))
    n = len(int_profiles)
    for u in range(n):
        pu = int_profiles[u]
        row_u = G_int[u]
        for v in range(u, n):
            guv = row_u[v]
            if guv == 0:
                continue
            mult = guv if u == v else 2 * guv
            pv = int_profiles[v]
            for su, fu, cu, eu in pu:
                mcu = mult * cu
                for sv, fv, cv, ev in pv:
                    omega: Vec3 = (sv[0] - su[0], sv[1] - su[1], sv[2] - su[2])
                    p_mod4 = (ev - eu) & 3
                    coeff = mcu * cv

                    flip = False
                    if omega < zero_vec:
                        omega = (-omega[0], -omega[1], -omega[2])
                        flip = True

                    gkey = tuple(sorted(fu + fv))
                    gpoly = gap_cache.get(gkey)
                    if gpoly is None:
                        gpoly = [(ab, int(gc)) for ab, gc in expand_gap_tuple(gkey).items() if gc != 0]
                        gap_cache[gkey] = gpoly

                    if p_mod4 == 0:
                        target = cos_accum[omega]
                        for ab, gc in gpoly:
                            target[ab] += coeff * gc
                    elif p_mod4 == 2:
                        target = cos_accum[omega]
                        for ab, gc in gpoly:
                            target[ab] -= coeff * gc
                    elif p_mod4 == 1:
                        if omega == zero_vec:
                            continue
                        target = sin_accum[omega]
                        if flip:
                            for ab, gc in gpoly:
                                target[ab] += coeff * gc
                        else:
                            for ab, gc in gpoly:
                                target[ab] -= coeff * gc
                    else:  # p_mod4 == 3
                        if omega == zero_vec:
                            continue
                        target = sin_accum[omega]
                        if flip:
                            for ab, gc in gpoly:
                                target[ab] -= coeff * gc
                        else:
                            for ab, gc in gpoly:
                                target[ab] += coeff * gc

    all_omegas = sorted(set(cos_accum.keys()) | set(sin_accum.keys()))
    collapsed: list[CollapsedTerm] = []
    for om in all_omegas:
        ca = cos_accum.get(om, {})
        sa = sin_accum.get(om, {})
        ab_keys = sorted(set(ca.keys()) | set(sa.keys()))
        entries: list[tuple[int, int, F, F]] = []
        for a, b in ab_keys:
            cc_i = ca.get((a, b), 0)
            sc_i = sa.get((a, b), 0)
            if cc_i != 0 or sc_i != 0:
                entries.append((a, b, F(cc_i, total_denom), F(sc_i, total_denom)))
        if entries:
            collapsed.append((om, entries))

    return collapsed


# ---------------------------------------------------------------------------
# 4. Outward-Rounded `mpmath.iv` Ordered-Simplex Iterated 1D Integrator
# ---------------------------------------------------------------------------


def frac_to_iv(q: F):
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def integrate_1d_exp_poly(coeffs: list[Any], alpha: F) -> tuple[list[Any], Any]:
    """
    Exact antiderivative of (sum_{m=0}^d coeffs[m] * s^m) * exp(i * alpha * s) ds from 0 to S:
      - Requires alpha != 0 (exact Fraction check).
      - Returns (Q_coeffs, Q0) such that int_0^S P(s) e^{i alpha s} ds = Q(S) e^{i alpha S} - Q0,
        computed via downward recurrence q_m = (c_m - (m+1)*q_{m+1}) / (i * alpha).
    """
    d = len(coeffs) - 1
    while d >= 0 and coeffs[d] == 0:
        d -= 1
    if d < 0:
        z = iv.mpc(0, 0)
        return [], z

    inv_i_alpha = iv.mpc(0, -1) / frac_to_iv(alpha)  # 1 / (i * alpha) = -i / alpha
    q = [iv.mpc(0, 0)] * (d + 1)
    q[d] = coeffs[d] * inv_i_alpha
    for m in range(d - 1, -1, -1):
        q[m] = (coeffs[m] - (m + 1) * q[m + 1]) * inv_i_alpha
    return q, q[0]


def integrate_1d_zero_freq(coeffs: list[Any]) -> list[Any]:
    """Exact antiderivative of sum_{m=0}^d coeffs[m] * s^m ds from 0 to S when alpha == 0."""
    d = len(coeffs) - 1
    while d >= 0 and coeffs[d] == 0:
        d -= 1
    if d < 0:
        return []
    out = [iv.mpc(0, 0)] * (d + 2)
    for m in range(d + 1):
        if coeffs[m] != 0:
            out[m + 1] = coeffs[m] / iv.mpf(m + 1)
    return out


def poly1d_add_inplace(dst: list[Any], src: list[Any], scale: Any = 1) -> list[Any]:
    if not src:
        return dst
    if len(dst) < len(src):
        dst.extend([iv.mpc(0, 0)] * (len(src) - len(dst)))
    if scale == 1:
        for idx, val in enumerate(src):
            dst[idx] += val
    elif scale == -1:
        for idx, val in enumerate(src):
            dst[idx] -= val
    else:
        for idx, val in enumerate(src):
            dst[idx] += scale * val
    return dst


def precompute_tet_basis_s123(tet: Tetra) -> dict[tuple[int, int], dict[tuple[int, int, int], F]]:
    """
    On ordered simplex 0 <= s3 <= s2 <= s1 <= 1:
      p(s1, s2, s3) = v0 + s1*(v1 - v0) + s2*(v2 - v1) + s3*(v3 - v2).
    Precompute exact rational polynomials g1(s)^a * g2(s)^b for all 0 <= a + b <= 6.
    """
    v0, v1, v2, v3 = tet
    d1 = v_sub(v1, v0)
    d2 = v_sub(v2, v1)
    d3 = v_sub(v3, v2)

    # g1 = y - x = g1_0 + g1_1*s1 + g1_2*s2 + g1_3*s3
    g1_lin = {
        (0, 0, 0): v0[1] - v0[0],
        (1, 0, 0): d1[1] - d1[0],
        (0, 1, 0): d2[1] - d2[0],
        (0, 0, 1): d3[1] - d3[0],
    }
    g2_lin = {
        (0, 0, 0): v0[2] - v0[1],
        (1, 0, 0): d1[2] - d1[1],
        (0, 1, 0): d2[2] - d2[1],
        (0, 0, 1): d3[2] - d3[1],
    }
    g1_lin = {k: v for k, v in g1_lin.items() if v != 0}
    g2_lin = {k: v for k, v in g2_lin.items() if v != 0}

    def mul3(
        p: dict[tuple[int, int, int], F],
        q: dict[tuple[int, int, int], F],
    ) -> dict[tuple[int, int, int], F]:
        res: dict[tuple[int, int, int], F] = defaultdict(F)
        for (i1, i2, i3), c1 in p.items():
            for (j1, j2, j3), c2 in q.items():
                val = c1 * c2
                if val != 0:
                    res[(i1 + j1, i2 + j2, i3 + j3)] += val
        return {k: v for k, v in res.items() if v != 0}

    g1_pows: list[dict[tuple[int, int, int], F]] = [{(0, 0, 0): F(1)}]
    g2_pows: list[dict[tuple[int, int, int], F]] = [{(0, 0, 0): F(1)}]
    for _ in range(6):
        g1_pows.append(mul3(g1_pows[-1], g1_lin))
        g2_pows.append(mul3(g2_pows[-1], g2_lin))

    basis: dict[tuple[int, int], dict[tuple[int, int, int], F]] = {}
    for a in range(7):
        for b in range(7 - a):
            basis[(a, b)] = mul3(g1_pows[a], g2_pows[b])
    return basis


def integrate_tet_chunk(args: tuple[list[Tetra], list[CollapsedTerm], int]) -> tuple[str, str]:
    """
    Worker function: integrate all collapsed frequency terms over a slice of tetrahedra
    using outward-rounded `mpmath.iv` at `dps` decimal digits of precision.
    Returns exact decimal/string bounds (lo_str, hi_str) serialized cleanly via iv.mpf._mpi_.
    """
    tets_slice, collapsed, dps = args
    iv.dps = dps
    half = F(1, 2)
    total_iv = iv.mpf(0)

    # Worker-level caches for exact rational -> outward-rounded mpmath.iv conversions & trig:
    inv_ialpha_cache: dict[F, Any] = {}
    phase_cache: dict[F, Any] = {}
    zero_mpc = iv.mpc(0, 0)

    def get_inv_ialpha(alpha: F):
        val = inv_ialpha_cache.get(alpha)
        if val is None:
            val = iv.mpc(0, -1) / (iv.mpf(alpha.numerator) / iv.mpf(alpha.denominator))
            inv_ialpha_cache[alpha] = val
        return val

    def get_exp_i(ph: F):
        val = phase_cache.get(ph)
        if val is None:
            ph_iv = iv.mpf(ph.numerator) / iv.mpf(ph.denominator)
            val = iv.mpc(iv.cos(ph_iv), iv.sin(ph_iv))
            phase_cache[ph] = val
        return val

    def int1d_exp(coeffs: list[Any], alpha: F) -> tuple[list[Any], Any]:
        d = len(coeffs) - 1
        while d >= 0 and coeffs[d] == 0:
            d -= 1
        if d < 0:
            return [], zero_mpc
        inv_ia = get_inv_ialpha(alpha)
        if d == 0:
            q0 = coeffs[0] * inv_ia
            return [q0], q0
        q = [zero_mpc] * (d + 1)
        q[d] = coeffs[d] * inv_ia
        for m in range(d - 1, -1, -1):
            q[m] = (coeffs[m] - (m + 1) * q[m + 1]) * inv_ia
        return q, q[0]

    # Convert collapsed coefficients to iv.mpc once per worker chunk:
    collapsed_iv = [
        (omega, [((a, b), iv.mpc(frac_to_iv(cc), -frac_to_iv(sc))) for a, b, cc, sc in ab_entries])
        for omega, ab_entries in collapsed
    ]

    for tet in tets_slice:
        jac_iv = frac_to_iv(tet_abs_jacobian(tet))
        basis_s = precompute_tet_basis_s123(tet)
        basis_iv: dict[tuple[int, int], list[tuple[int, int, int, Any]]] = {}
        for ab, pdict in basis_s.items():
            basis_iv[ab] = [(k1, k2, k3, frac_to_iv(c)) for (k1, k2, k3), c in pdict.items()]

        v0, v1, v2, v3 = tet
        vc0 = (v0[0] - half, v0[1] - half, v0[2] - half)
        vc1 = (v1[0] - half, v1[1] - half, v1[2] - half)
        vc2 = (v2[0] - half, v2[1] - half, v2[2] - half)
        vc3 = (v3[0] - half, v3[1] - half, v3[2] - half)

        tet_acc = iv.mpf(0)

        for omega, ab_iv_entries in collapsed_iv:
            ox, oy, oz = omega
            phi0 = ox * vc0[0] + oy * vc0[1] + oz * vc0[2]
            phi1 = ox * vc1[0] + oy * vc1[1] + oz * vc1[2]
            phi2 = ox * vc2[0] + oy * vc2[1] + oz * vc2[2]
            phi3 = ox * vc3[0] + oy * vc3[1] + oz * vc3[2]

            alpha1 = phi1 - phi0
            alpha2 = phi2 - phi1
            alpha3 = phi3 - phi2

            if len(ab_iv_entries) == 1 and ab_iv_entries[0][0] == (0, 0):
                q_s12: dict[tuple[int, int], list[Any]] = {(0, 0): [ab_iv_entries[0][1]]}
            else:
                q_s12 = {}
                for ab, z_ab in ab_iv_entries:
                    for k1, k2, k3, bval in basis_iv[ab]:
                        arr = q_s12.get((k1, k2))
                        if arr is None:
                            arr = [zero_mpc] * (k3 + 1)
                            q_s12[(k1, k2)] = arr
                        elif len(arr) <= k3:
                            arr.extend([zero_mpc] * (k3 + 1 - len(arr)))
                        arr[k3] += z_ab * bval

            # --- Step A: integrate ds3 from 0 to s2 ---
            branches_s2: dict[F, dict[int, list[Any]]] = {}
            if alpha3 == 0:
                bdict: dict[int, list[Any]] = {}
                branches_s2[alpha2] = bdict
                for (k1, k2), poly_s3 in q_s12.items():
                    int_p = integrate_1d_zero_freq(poly_s3)
                    if not int_p:
                        continue
                    shifted = ([zero_mpc] * k2) + int_p if k2 else int_p
                    dst = bdict.get(k1)
                    if dst is None:
                        bdict[k1] = shifted
                    else:
                        poly1d_add_inplace(dst, shifted)
            else:
                b_upper: dict[int, list[Any]] = {}
                b_lower: dict[int, list[Any]] = {}
                branches_s2[alpha2 + alpha3] = b_upper
                branches_s2[alpha2] = b_lower
                for (k1, k2), poly_s3 in q_s12.items():
                    q_up, q0 = int1d_exp(poly_s3, alpha3)
                    if q_up:
                        shifted_up = ([zero_mpc] * k2) + q_up if k2 else q_up
                        dst_u = b_upper.get(k1)
                        if dst_u is None:
                            b_upper[k1] = shifted_up
                        else:
                            poly1d_add_inplace(dst_u, shifted_up)
                    if q0 != 0:
                        shifted_lo = ([zero_mpc] * k2) + [-q0] if k2 else [-q0]
                        dst_l = b_lower.get(k1)
                        if dst_l is None:
                            b_lower[k1] = shifted_lo
                        else:
                            poly1d_add_inplace(dst_l, shifted_lo)

            # --- Step B: integrate ds2 from 0 to s1 ---
            branches_s1: dict[F, list[Any]] = {}
            for freq2, k1_map in branches_s2.items():
                if not k1_map:
                    continue
                if freq2 == 0:
                    dst1 = branches_s1.setdefault(alpha1, [])
                    for k1, poly_s2 in k1_map.items():
                        int_p = integrate_1d_zero_freq(poly_s2)
                        if int_p:
                            poly1d_add_inplace(dst1, ([zero_mpc] * k1) + int_p if k1 else int_p)
                else:
                    dst_u = branches_s1.setdefault(alpha1 + freq2, [])
                    dst_l = branches_s1.setdefault(alpha1, [])
                    for k1, poly_s2 in k1_map.items():
                        q_up, q0 = int1d_exp(poly_s2, freq2)
                        if q_up:
                            poly1d_add_inplace(dst_u, ([zero_mpc] * k1) + q_up if k1 else q_up)
                        if q0 != 0:
                            poly1d_add_inplace(dst_l, ([zero_mpc] * k1) + [-q0] if k1 else [-q0])

            # --- Step C: integrate ds1 from 0 to 1 and multiply by exp(i * phi0) ---
            val_complex = zero_mpc
            exp_phi0 = get_exp_i(phi0)
            for freq1, poly_s1 in branches_s1.items():
                if not poly_s1:
                    continue
                if freq1 == 0:
                    int_p = integrate_1d_zero_freq(poly_s1)
                    s_at_1 = sum(int_p, zero_mpc)
                    val_complex += s_at_1 * exp_phi0
                else:
                    q_up, q0 = int1d_exp(poly_s1, freq1)
                    s_at_1 = sum(q_up, zero_mpc)
                    val_complex += s_at_1 * get_exp_i(phi0 + freq1) - q0 * exp_phi0

            tet_acc += val_complex.real

        total_iv += jac_iv * tet_acc

    # Convert exact binary interval endpoints total_iv._mpi_ = (lo_tuple, hi_tuple) to Python Fraction:
    lo_tuple, hi_tuple = total_iv._mpi_

    def mpf_data_to_fraction(t: tuple[int, int, int, int]) -> F:
        sign, man, exp, _bc = t
        if man == 0:
            return F(0)
        val = F(man) * (F(2) ** exp)
        return -val if sign else val

    lo_f = mpf_data_to_fraction(lo_tuple)
    hi_f = mpf_data_to_fraction(hi_tuple)
    return (f"{lo_f.numerator}/{lo_f.denominator}", f"{hi_f.numerator}/{hi_f.denominator}")


def format_decimal_outward(x: F, places: int = 24, *, round_up: bool = False) -> str:
    scale = 10**places
    q, r = divmod(x.numerator * scale, x.denominator)
    if round_up and r != 0:
        q += 1
    sign = "-" if q < 0 else ""
    whole, frac = divmod(abs(q), scale)
    return f"{sign}{whole}.{frac:0{places}d}"


# ---------------------------------------------------------------------------
# 5. Top-Level Certificate Loader & End-to-End Verification Driver
# ---------------------------------------------------------------------------


def load_certificate(
    path: Path,
    shifts_arg: str | None = None,
    weights_arg: str | None = None,
) -> tuple[int, list[F], list[F], list[list[F]]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        m = int(data["m"])
        shifts = [F(str(x)) for x in data["shifts"]]
        weights = [F(str(x)) for x in data["weights"]]
        if "gram_tsv" in data and "gram" not in data:
            gpath = path.parent / data["gram_tsv"]
            G = [[F(tok) for tok in line.split()] for line in gpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            G = [[F(str(x)) for x in row] for row in data["gram"]]
    else:
        G = [[F(tok) for tok in line.split()] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if shifts_arg is None:
            raise ValueError("For TSV Gram files, --shifts must be provided")
        shifts = [F(s.strip()) for s in shifts_arg.split(",") if s.strip()]
        m = len(shifts)
        if weights_arg is None:
            weights = [F(1)] * m
        else:
            weights = [F(w.strip()) for w in weights_arg.split(",") if w.strip()]
    return m, shifts, weights, G


def verify_certificate_full(
    m: int,
    shifts: list[F],
    weights: list[F],
    G: list[list[F]],
    *,
    dps: int = 62,
    workers: int | None = None,
    check_full_chamber: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Build independent 66-tetrahedron half-space triangulation of N & check one-height constant:
    tets_N = build_omitted_region_N_polyhedra()
    one_height = exact_one_height_bound(tets_N)
    assert F("41.660868329451479258") < one_height < F("41.660868329451479259"), (
        f"One-height scalar cross-check failed: {format_decimal_outward(one_height, 20)}"
    )

    # 2. Verify Gram symmetry, all binom(m+5,6) degree-6 polynomial identities, and G > 0:
    gram_info = verify_gram_certificate(G, m, weights)
    labels = gram_info["labels"]
    W: F = gram_info["W"]

    # 3. Build frequency-collapsed bivariate gap polynomial density:
    collapsed = build_collapsed_gram_density(labels, shifts, G)
    t_prep = time.perf_counter() - t0

    n_workers = workers or min(os.cpu_count() or 8, 33)
    scale = F(math.factorial(9), 1) / W  # 9! / W

    # 4 & 5. Concurrent outward-rounded integration over full chamber Omega + 66 omitted tetrahedra of N:
    chunks = [tets_N[i::n_workers] for i in range(n_workers) if tets_N[i::n_workers]]
    omega_tet: Tetra = (
        (F(0), F(0), F(0)),
        (F(0), F(0), F(1)),
        (F(0), F(1), F(1)),
        (F(1), F(1), F(1)),
    )

    full_chamber_iv = None
    max_pool = len(chunks) + (1 if check_full_chamber else 0)
    with ProcessPoolExecutor(max_workers=max_pool) as pool:
        fut_full = pool.submit(integrate_tet_chunk, ([omega_tet], collapsed, dps)) if check_full_chamber else None
        futs_N = [pool.submit(integrate_tet_chunk, (ch, collapsed, dps)) for ch in chunks]

        if fut_full is not None:
            lo_s, hi_s = fut_full.result()
            full_lo = scale * F(lo_s)
            full_hi = scale * F(hi_s)
            assert full_lo <= F(42) <= full_hi, (
                f"Full chamber [ {format_decimal_outward(full_lo, 24)} , "
                f"{format_decimal_outward(full_hi, 24, round_up=True)} ] does not enclose 42!"
            )
            assert (full_hi - full_lo) < F("1e-24"), f"Full chamber width too large: {float(full_hi - full_lo)}"
            full_chamber_iv = (full_lo, full_hi)

        results = [f.result() for f in futs_N]

    omitted_lo = sum((F(lo_s) for lo_s, _ in results), F(0))
    omitted_hi = sum((F(hi_s) for _, hi_s in results), F(0))
    assert omitted_lo <= omitted_hi

    # Retained lower bound on U = Omega \ (N cup JN):
    # C(G, lambda; U) = 42 - 2 * (9! / W) * int_N H^* G H dp
    retained_lo = F(42) - 2 * scale * omitted_hi
    retained_hi = F(42) - 2 * scale * omitted_lo
    width = retained_hi - retained_lo
    assert F(0) <= width < F("1e-24"), f"Retained interval width too wide: {float(width)}"

    elapsed = time.perf_counter() - t0
    return {
        "m": m,
        "n": gram_info["n"],
        "num_identities": gram_info["num_identities"],
        "num_tets_N": len(tets_N),
        "num_collapsed_omegas": len(collapsed),
        "one_height_exact": one_height,
        "lambda_min_lower_bound": gram_info["lambda_min_lower_bound"],
        "gershgorin_margin_num": gram_info["gershgorin_margin_num"],
        "gershgorin_margin_den": gram_info["gershgorin_margin_den"],
        "full_chamber_iv": full_chamber_iv,
        "retained_lo": retained_lo,
        "retained_hi": retained_hi,
        "retained_lo_24": format_decimal_outward(retained_lo, 24, round_up=False),
        "retained_hi_24": format_decimal_outward(retained_hi, 24, round_up=True),
        "width_float": float(width),
        "prep_sec": t_prep,
        "total_sec": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path, help="Path to rational TSV Gram file or JSON certificate")
    parser.add_argument("--shifts", type=str, default=None, help="Comma-separated rational shifts (for TSV input)")
    parser.add_argument("--weights", type=str, default=None, help="Comma-separated rational weights (for TSV input)")
    parser.add_argument("--dps", type=int, default=62, help="mpmath.iv decimal precision (default: 62)")
    parser.add_argument("--workers", type=int, default=None, help="Worker process count")
    parser.add_argument("--expect-above", type=str, default=None, help="Assert certified lower bound > value")
    args = parser.parse_args()

    m, shifts, weights, G = load_certificate(args.certificate, args.shifts, args.weights)
    res = verify_certificate_full(m, shifts, weights, G, dps=args.dps, workers=args.workers)

    print(
        f"[INDEPENDENT VERIFIER] m={res['m']} | Gram={res['n']}x{res['n']} | "
        f"identities={res['num_identities']} EXACT | G>0 Gershgorin floor >= {res['lambda_min_lower_bound']:.3e}"
    )
    print(
        f"[GEOMETRY] Half-space polytope partition: {res['num_tets_N']} tetrahedra | "
        f"one-height exact = {format_decimal_outward(res['one_height_exact'], 18)}"
    )
    if res["full_chamber_iv"] is not None:
        flo, fhi = res["full_chamber_iv"]
        print(
            f"[FULL CHAMBER] [ {format_decimal_outward(flo, 24)} , "
            f"{format_decimal_outward(fhi, 24, round_up=True)} ] (encloses 42)"
        )
    print(
        f"[RETAINED C(G,lambda;U)] collapsed_omegas={res['num_collapsed_omegas']} | "
        f"width={res['width_float']:.3e} | elapsed={res['total_sec']:.2f}s"
    )
    print(f"  LOWER (rounded down): {res['retained_lo_24']}")
    print(f"  UPPER (rounded up)  : {res['retained_hi_24']}")

    if args.expect_above is not None:
        thresh = F(args.expect_above)
        assert res["retained_lo"] > thresh, (
            f"Certified lower bound {res['retained_lo_24']} did not exceed {args.expect_above}"
        )
        print(f"  PASS: certified lower bound strictly exceeds {args.expect_above}")


if __name__ == "__main__":
    main()
