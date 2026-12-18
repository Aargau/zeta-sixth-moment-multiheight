"""Reflection reduction for T09. Standard library only. Use python -I -B -S reflection.py."""

import itertools
import math
from collections import defaultdict
from fractions import Fraction as F

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))


def reverse(a, m):
    return tuple(m - 1 - i for i in reversed(a))


def sizes(m):
    c = (m + 1) // 2
    n = math.comb(m + 2, 3)
    r = math.comb(m + 5, 6)
    f3 = c * (m % 2)
    f6 = math.comb(c + 2, 3)
    return (n, (n + f3) // 2, (n - f3) // 2, r - m + 1, (r + f6) // 2 - c + 1)


def fold_rows(m, mon_to_pairs):
    """Drop-in replacement for the free-weight r_pairs, b_list, r_mons loop.
    Pass all ordered cells per sextic. Requires reflection-invariant objective.
    c_map remains in the original cubic basis. Row 0 is the total pure weight."""
    pairs = [[ij for k in range(m) for ij in mon_to_pairs[(k,) * 6]]]
    b = [float(m)]
    mons = [None]
    for mon in sorted(mon_to_pairs):
        rev = reverse(mon, m)
        if mon[0] == mon[-1] or rev < mon:
            continue
        orbit = list(mon_to_pairs[mon])
        if rev != mon:
            orbit.extend(mon_to_pairs[rev])
        pairs.append(orbit)
        b.append(0.0)
        mons.append(mon)
    assert len(pairs) == sizes(m)[-1]
    return pairs, b, mons


def panels(r, b=1280):
    return 12 * sum((r - j) * min(r - j, b) for j in range(0, r, b)) / 2**30


def check_counts(m):
    n, plus, minus, r, rf = sizes(m)
    B = list(itertools.combinations_with_replacement(range(m), 3))
    marks = {a: i for i, a in enumerate(B)}
    perm = [marks[reverse(a, m)] for a in B]
    assert all(perm[j] == i for i, j in enumerate(perm))
    assert sum(i == j for i, j in enumerate(perm)) == plus - minus
    fibers = defaultdict(list)
    for i, a in enumerate(B):
        for j, b in enumerate(B):
            fibers[tuple(sorted(a + b))].append((i, j))
    assert r == len(fibers) - m + 1
    pairs, targets, mons = fold_rows(m, fibers)
    assert len(mons) == len(targets) == rf and sum(targets) == m
    cmap = [[-1] * n for _ in B]
    for k, row in enumerate(pairs):
        for i, j in row:
            assert cmap[i][j] == -1
            cmap[i][j] = k
    assert all(
        k >= 0 and k == cmap[perm[i]][perm[j]]
        for i, row in enumerate(cmap)
        for j, k in enumerate(row)
    )
    assert max(map(len, pairs)) <= max(40, m)
    print(
        f"{m:2d} {n:4d} {plus:3d} {minus:3d} {r:6d} {rf:5d} {max(map(len, pairs)):2d} {panels(r):7.3f} {panels(rf):7.3f}"
    )
    if m in (13, 14):
        from certify_grid import read

        cert, labs, shifts, G, D = read(m)
        assert labs == B and all(
            x + y == shifts[-1] for x, y in zip(shifts, reversed(shifts))
        )
        w = [F(v) * D for v in cert["weights"]]
        assert w != w[::-1] and sum(w) == m * D

        # 2 D times the new Gram, checked on EVERY original sextic, before row folding.
        def sym(i, j):
            return G[i][j] + G[perm[i]][perm[j]]

        for a, cells in fibers.items():
            want = w[a[0]] + w[m - 1 - a[0]] if a[0] == a[-1] else 0
            assert sum(sym(i, j) for i, j in cells) == want
        assert all(
            sum(sym(i, j) for i, j in row) == int(y) * 2 * D
            for row, y in zip(pairs, targets)
        )
        # A complex test vector with h[pi(i)] = conjugate(h[i]).
        x = [(i + j) % 19 - 9 for i, j in enumerate(perm)]
        y = [i - j for i, j in enumerate(perm)]
        assert (
            sum(
                (x[i] * x[j] + y[i] * y[j]) * (sym(i, j) - 2 * G[i][j])
                for i in range(n)
                for j in range(n)
            )
            == 0
        )
        print(
            "all original sextics after averaging, folded targets, quadratic form PASS",
            m,
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    print(" m    n   +   -   full  fold  K    GiB  folded")
    for m in range(13, 19):
        check_counts(m)
