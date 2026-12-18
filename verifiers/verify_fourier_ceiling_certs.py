#!/usr/bin/env python3
"""
Standard-library-only (`python -I -B -S`) exact rational verifier for the universal
Laurent-Fourier projection ceilings on Wang's fixed region U = Omega \\ (N u JN):
  1. Wang baseline Q_3(s, t) = 1 + s + t -> K = 155/6, ceiling < 41.934155
  2. Astra 8-term Q_8(s, t) (den=10) -> K = 71087089/3600000, ceiling < 41.929937
  3. Compact 14-term Q_14(s, t) (den=100) -> K = 6847719802129/360000000000, ceiling < 41.929450
  4. Cone-optimized 51-term Q_51(s, t) (den=1000) -> K = 7482949026469152767/400000000000000000, ceiling < 41.929184

Zero floats, zero external packages. Computes both the 3-fold Laurent convolution ||Q^3||_2^2
and the exact rational 3D convex-polytope integral b(c) = mu(U n D_c Omega) in pure Fraction arithmetic.
"""

import json
import math
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path

B_WANG_HALF = F(319451163821, 505298607407104)
B_WANG_501 = F(675216118756674932315925695965025599, 986911342592000000000000000000000000000)


def v_sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def v_dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def v_cross(u, v):
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def solve_3x3(h1, h2, h3):
    a1, b1 = h1[:3], h1[3]
    a2, b2 = h2[:3], h2[3]
    a3, b3 = h3[:3], h3[3]
    c23 = v_cross(a2, a3)
    det = v_dot(a1, c23)
    if det == 0:
        return None
    c31 = v_cross(a3, a1)
    c12 = v_cross(a1, a2)
    return (
        (b1 * c23[0] + b2 * c31[0] + b3 * c12[0]) / det,
        (b1 * c23[1] + b2 * c31[1] + b3 * c12[1]) / det,
        (b1 * c23[2] + b2 * c31[2] + b3 * c12[2]) / det,
    )


def order_polygon_ccw_exact(fverts, fcent, normal):
    """Order convex polygon vertices counter-clockwise around fcent without math.atan2 floats."""
    e1 = v_sub(fverts[0], fcent)
    e2 = v_cross(normal, e1)

    def halfplane_key(v):
        d = v_sub(v, fcent)
        x = v_dot(d, e1)
        y = v_dot(d, e2)
        # Upper half-plane (y > 0 or (y == 0 and x > 0)) comes first, ordered by -x/y;
        # Lower half-plane (y < 0 or (y == 0 and x < 0)) comes second, ordered by -x/y.
        if y > 0 or (y == 0 and x > 0):
            hp = 0
            cot = -x / y if y != 0 else F(-10**30)
        else:
            hp = 1
            cot = -x / y if y != 0 else F(-10**30)
        return (hp, cot)

    ordered = sorted(fverts, key=halfplane_key)
    s = len(ordered)
    for idx in range(s):
        va = ordered[idx]
        vb = ordered[(idx + 1) % s]
        vc = ordered[(idx + 2) % s]
        assert v_dot(v_cross(v_sub(va, fcent), v_sub(vb, fcent)), normal) > 0
        assert v_dot(v_cross(v_sub(vb, va), v_sub(vc, vb)), normal) > 0
    return ordered


def triangulate_exact(halfspaces):
    hs = [(F(a), F(b), F(c), F(d)) for a, b, c, d in halfspaces]
    vset = set()
    for h1, h2, h3 in combinations(hs, 3):
        pt = solve_3x3(h1, h2, h3)
        if pt is not None and all(h[0] * pt[0] + h[1] * pt[1] + h[2] * pt[2] <= h[3] for h in hs):
            vset.add(pt)
    verts = sorted(vset)
    if len(verts) < 4:
        return []
    nv = F(len(verts))
    centroid = tuple(sum((v[i] for v in verts), F(0)) / nv for i in range(3))
    if any(h[0] * centroid[0] + h[1] * centroid[1] + h[2] * centroid[2] >= h[3] for h in hs):
        return []
    seen = set()
    tets = []
    for h in hs:
        normal = h[:3]
        fverts = [v for v in verts if v_dot(normal, v) == h[3]]
        if len(fverts) < 3:
            continue
        fkey = frozenset(fverts)
        if fkey in seen:
            continue
        u0 = fverts[0]
        if not any(
            v_cross(v_sub(fverts[i], u0), v_sub(fverts[j], u0)) != (F(0), F(0), F(0))
            for i in range(1, len(fverts))
            for j in range(i + 1, len(fverts))
        ):
            continue
        seen.add(fkey)
        nf = F(len(fverts))
        fcent = tuple(sum((v[i] for v in fverts), F(0)) / nf for i in range(3))
        assert v_dot(normal, v_sub(fcent, centroid)) > 0
        ordered = order_polygon_ccw_exact(fverts, fcent, normal)
        for m in range(1, len(ordered) - 1):
            tets.append((centroid, ordered[0], ordered[m], ordered[m + 1]))
    return tets


def mul4(p, q):
    out = defaultdict(F)
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            v = c1 * c2
            if v:
                out[(e1[0] + e2[0], e1[1] + e2[1], e1[2] + e2[2], e1[3] + e2[3])] += v
    return {k: v for k, v in out.items() if v}


def integrate_h1_sq_tets(tets) -> F:
    """Exact rational integral of 9! * h_1(p)^2 over a union of tetrahedra using Dirichlet simplex beta formula."""
    fact9 = F(math.factorial(9))
    tot = F(0)
    for tet in tets:
        det6 = abs(v_dot(v_sub(tet[1], tet[0]), v_cross(v_sub(tet[2], tet[0]), v_sub(tet[3], tet[0]))))
        # p = sum_{r=0}^3 u_r tet[r] on standard 3-simplex {u_r >= 0, sum u_r = 1}, Jacobian = det6!
        yx = {tuple(1 if idx == r else 0 for idx in range(4)): tet[r][1] - tet[r][0] for r in range(4)}
        zy = {tuple(1 if idx == r else 0 for idx in range(4)): tet[r][2] - tet[r][1] for r in range(4)}
        zx = {tuple(1 if idx == r else 0 for idx in range(4)): tet[r][2] - tet[r][0] for r in range(4)}
        h1_2 = mul4(yx, mul4(zy, zx))  # 2 * h_1
        h1_sq_4 = mul4(h1_2, h1_2)     # 4 * h_1^2 (homogeneous degree 6 in u_0..u_3)
        # Integral over {u_r >= 0, sum u_r = 1} in R^3 of u_0^a0 u_1^a1 u_2^a2 u_3^a3 (with du_1 du_2 du_3, Jacobian det6):
        # int_{Delta_3} u^a du_1 du_2 du_3 = a0! a1! a2! a3! / (a0 + a1 + a2 + a3 + 3)! = prod(ai!) / 9!
        poly_int = F(0)
        for (a0, a1, a2, a3), coeff in h1_sq_4.items():
            assert a0 + a1 + a2 + a3 == 6
            poly_int += coeff * F(math.factorial(a0) * math.factorial(a1) * math.factorial(a2) * math.factorial(a3), math.factorial(9))
        # 9! * int_tet h_1^2 = 9! * (det6 / 4) * poly_int
        tot += fact9 * (det6 / F(4)) * poly_int
    return tot


def exact_b_cut(c: F) -> F:
    """Zero-float exact rational b(c) = mu(U n D_c Omega)."""
    common = [
        (-1, 0, 0, (c - 1) / 2),
        (0, 0, 1, (1 + c) / 2),
        (1, -1, 0, 0),
        (0, 1, -1, 0),
        (-1, -1, -1, -1),
        (1, 1, 1, F(3, 2)),
        (-1, 0, 1, F(1, 2)),
    ]
    planes = [
        (127, 405, 236),
        (1576, 547, 469),
        (1202, 449, 375),
        (86, 53, 39),
        (1, 0, 0),
    ]
    splits = [F(490, 913), F(7, 13), F(4, 7), F(1219, 2091), F(121, 192), F(1)]
    tets = []
    for j, (d, s, b) in enumerate(planes):
        faces = common + [
            (-1, -1, 0, -splits[j]),
            (1, 1, 0, splits[j + 1]),
            (-d - s, -s, 0, -b),
        ]
        if j < 2:
            faces.append((-3, -4, 0, -2))
        tets.extend(triangulate_exact(faces))
    omitted_in_box = F(2) * integrate_h1_sq_tets(tets)
    return F(42) * (c**9) - omitted_in_box


def verify_laurent_K(coeff: dict[tuple[int, int], int], den: int) -> F:
    cube = defaultdict(int)
    hits = set()
    for triple in product(coeff, repeat=3):
        key = (triple[0][0] + triple[1][0] + triple[2][0], triple[0][1] + triple[1][1] + triple[2][1])
        if key == (1, 1):
            hits.add(triple)
        cube[key] += coeff[triple[0]] * coeff[triple[1]] * coeff[triple[2]]
    units = [(1, 0), (0, 1), (0, 0)]
    assert hits == set(permutations(units)), f"Unexpected (1,1) collision hits: {hits}"
    assert all(coeff[a] == den for a in units)
    assert cube[(1, 1)] == 6 * (den**3)
    sq_sum = sum(v * v for v in cube.values())
    return F(5, 18) * F(sq_sum, den**6)


def dec_up(val: F, digits: int = 12) -> str:
    p = 10**digits
    k = -((-val * p) // 1)
    return f"{k // p}.{str(k % p).zfill(digits)}"


def main() -> None:
    if not __debug__:
        raise SystemExit("Assertions required")
    # Control 1: reproduce Wang's exact b(1/2) and b(501/1000) with zero floats!
    assert exact_b_cut(F(1, 2)) == B_WANG_HALF
    assert exact_b_cut(F(501, 1000)) == B_WANG_501
    print("[PASS] Exact zero-float 3D rational polyhedral b(1/2) and b(501/1000) match Wang Sec. 5 identically.")

    # Control 2: Wang 3-term Q = 1 + s + t -> K = 155/6:
    K_wang = verify_laurent_K({(0, 0): 1, (1, 0): 1, (0, 1): 1}, 1)
    assert K_wang == F(155, 6)
    ub_wang = F(42) * (1 - F(501, 1000) ** 9) + K_wang * B_WANG_501
    print(f"[PASS] Wang 3-term K = {K_wang} -> upper <= {dec_up(ub_wang, 12)}")

    # Control 3: Astra 8-term Q_8 (den = 10):
    q8 = {(0, 0): 10, (1, 0): 10, (0, 1): 10, (2, -1): -2, (2, 0): -2, (0, 2): -3, (3, -1): 1, (0, 3): 1}
    K_8 = verify_laurent_K(q8, 10)
    assert K_8 == F(71087089, 3600000)
    ub_8 = F(42) * (1 - F(1003, 2000) ** 9) + K_8 * exact_b_cut(F(1003, 2000))
    assert ub_8 < F("41.929937")
    print(f"[PASS] Astra 8-term K = {K_8} -> upper <= {dec_up(ub_8, 12)} (< 41.929937)")

    certs_path = Path(__file__).with_name("fourier_ceiling_certs.json")
    if not certs_path.exists():
        certs_path = Path(__file__).resolve().parents[1] / "certificates" / "fourier_ceiling_certs.json"
    data = json.loads(certs_path.read_text(encoding="utf-8"))

    for key, bound_cap in (("compact_14term_den100", F("41.929450")), ("cone_51term_den1000", F("41.929184"))):
        rec = data[key]
        cmap = {tuple(map(int, k.split(","))): int(v) for k, v in rec["coeffs"].items()}
        K_val = verify_laurent_K(cmap, int(rec["den"]))
        assert K_val == F(rec["K_exact"])
        c_val = F(rec["c_opt"])
        b_val = exact_b_cut(c_val)
        assert b_val == F(rec["b_c_exact"])
        ub_val = F(42) * (1 - c_val**9) + K_val * b_val
        assert ub_val == F(rec["ceiling_exact"])
        assert ub_val < bound_cap
        print(
            f"[PASS] {key} ({rec['num_terms']} terms, den={rec['den']}): "
            f"K = {K_val} -> upper <= {dec_up(ub_val, 12)} (< {bound_cap})"
        )


if __name__ == "__main__":
    main()
