"""Fourier test for the fixed-region ceiling. Exact arithmetic.
The optional --geometry control uses Carbon's rational polyhedron routines.
"""

import sys
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path

C = F(501, 1000)
B = F(675216118756674932315925695965025599, 986911342592000000000000000000000000000)
# Coefficient map of 10 Q(x,y). Q contains x^2/y.
FORM = {
    (0, 0): 10,
    (1, 0): 10,
    (0, 1): 10,
    (2, -1): -2,
    (2, 0): -2,
    (0, 2): -3,
    (3, -1): 1,
    (0, 3): 1,
}


def constant(coeff, den):
    """Audit both the scalar sixth moment and the target for distinct input coordinates."""
    cube = defaultdict(int)
    hits = set()
    for triple in product(coeff, repeat=3):
        key = tuple(map(sum, zip(*triple)))
        if key == (1, 1):
            hits.add(triple)
        a, b, c = triple
        cube[key] += coeff[a] * coeff[b] * coeff[c]
    units = [(1, 0), (0, 1), (0, 0)]
    assert hits == set(permutations(units))
    assert all(coeff[a] == den for a in units)
    assert cube[1, 1] == 6 * den**3
    squared = sum(v * v for v in cube.values())
    # E (Re F)^6 = (20/64) E |F|^6, using the common rotation.
    K = F(5, 18) * F(squared, den**6)
    print("squared coefficient sum", squared, "denominator", den, "K", K)
    return K


def cut(c):
    """Reconstruct b(c) by cutting each lower-trace slab independently."""
    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[1]
            / "campaign_2026_12_15"
            / "work_r3_t09_builder_carbon"
        ),
    )
    from independent_verify_t09 import (
        exact_one_height_bound,
        triangulate_convex_polytope,
    )

    # (a,b,c,d) represents ax+by+cz<=d.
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
    cells = []
    for j, (d, s, b) in enumerate(planes):
        faces = common + [
            (-1, -1, 0, -splits[j]),
            (1, 1, 0, splits[j + 1]),
            (-d - s, -s, 0, -b),
        ]
        if j < 2:
            faces.append((-3, -4, 0, -2))
        cells.extend(triangulate_convex_polytope([tuple(map(F, h)) for h in faces]))
    return 42 * c**9 - (42 - exact_one_height_bound(cells))


def upper(c, b, K):
    return 42 - 42 * c**9 + K * b


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    old = constant({(1, 0): 1, (0, 1): 1, (0, 0): 1}, 1)
    assert old == F(155, 6)
    assert upper(C, B, old) == F(
        248311757712739951925351835829279765306661,
        5921468055552000000000000000000000000000,
    )
    K = constant(FORM, 10)
    assert K == F(71087089, 3600000)
    result = upper(C, B, K)
    print("c", C, "bound", result, float(result))
    assert result < F("41.93")
    if "--geometry" in sys.argv:
        assert cut(F(1, 2)) == F(319451163821, 505298607407104)
        assert cut(C) == B
        trial = F(1003, 2000)
        trial_b = cut(trial)
        assert trial_b == F(
            363604898964082365094749603092542830617,
            505298607407104000000000000000000000000000,
        )
        assert upper(trial, trial_b, K) < F("41.929937")
        print("stronger clip", trial, trial_b, upper(trial, trial_b, K))
        from independent_verify_t09 import build_omitted_region_N_polyhedra

        points = {p for cell in build_omitted_region_N_polyhedra() for p in cell}
        peak = max((sum(abs(x - F(1, 2)) for x in p), p) for p in points)
        assert peak == (F(5, 7), (F(2, 7), F(2, 7), F(11, 14)))
        print("N phase factor and maximizing vertex", peak)
        print("Both scalar controls agree exactly")
        for x in sys.argv[sys.argv.index("--geometry") + 1 :]:
            c = F(x)
            assert 0 < c <= 1
            b = cut(c)
            print(
                "c",
                c,
                "b",
                b,
                "bound",
                upper(c, b, K),
                float(upper(c, b, K)),
                flush=True,
            )
