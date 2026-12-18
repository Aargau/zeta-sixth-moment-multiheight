"""Integer Taylor interval check of the two source certificates and a new shift list.
Adapted from Astra VF01 full (2b304e28c519198a11c79b656cab8d2505b83614b38bbf702bbc8c70f2169583).
Use python -I -B -S certify_grid.py q40. See MECHANISM.md for the proof.
"""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "certificates"
Q = 4
CANDIDATE = None
# Pairwise symmetric moves on the existing m=14 grid. G, w, W and span stay fixed.
Q40 = (0, 188, 338, 469, 589, 699, 800, 900, 1001, 1111, 1231, 1362, 1512, 1700)


def read(m):
    stem = str(SOURCE / f"cert_m{m}_joint")
    j = json.loads(Path(stem + ".json").read_text())
    assert j["m"] == m and j["gram_tsv"] == Path(stem).name + ".rational.tsv"
    s = list(map(F, j["shifts"]))
    w = list(map(F, j["weights"]))
    W = F(j["W"])
    assert len(w) == len(s) == m and sum(w, F(0)) == W > 0 and min(w) >= 0
    assert max(s) - min(s) == F(j["span"]) and j["q_den"] == 4
    assert all((v * 4).denominator == 1 for v in s) and sorted(set(s)) == s
    if CANDIDATE is not None:
        s = list(CANDIDATE)
        assert len(s) == m and sorted(set(s)) == s
        assert max(s) - min(s) == F(j["span"]) and s[0] == 0
        k = json.loads((SOURCE / "cert_m14_regrid_q40.json").read_text())
        assert all(
            k[key] == j[key] for key in ("m", "span", "W", "weights", "gram_tsv_sha256")
        )
        assert (SOURCE / k["gram_tsv"]).resolve() == (
            SOURCE / j["gram_tsv"]
        ).resolve()
        assert k["q_den"] == Q and list(map(F, k["shifts"])) == s
        assert all(x + y == s[-1] for x, y in zip(s, reversed(s)))
        print("replacement grid", [str(v) for v in s], flush=True)
    assert all((v * Q).denominator == 1 for v in s)
    raw = Path(stem + ".rational.tsv").read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    assert h == j["gram_tsv_sha256"]
    G = [[F(v) for v in row.split()] for row in raw.decode("ascii").splitlines()]
    B = list(itertools.combinations_with_replacement(range(m), 3))
    n = len(B)
    assert len(G) == n == math.comb(m + 2, 3) and all(len(row) == n for row in G)
    assert all(G[i][k] == G[k][i] for i in range(n) for k in range(i))
    coeff = {b: F(0) for b in itertools.combinations_with_replacement(range(m), 6)}
    for a, row in zip(B, G):
        for b, g in zip(B, row):
            coeff[tuple(sorted(a + b))] += g
    failures = sum(g != (w[b[0]] if b[0] == b[-1] else 0) for b, g in coeff.items())
    assert len(coeff) == math.comb(m + 5, 6) and not failures
    D = math.lcm(*{v.denominator for row in G for v in row})
    print("exact", m, n, h, D, W, len(coeff), failures, flush=True)
    return (
        j,
        B,
        [int(v * Q) for v in s],
        [[v.numerator * (D // v.denominator) for v in row] for row in G],
        D,
    )


def pd(m):
    _j, B, _s, A, D = read(m)
    n = len(B)
    scale = D << 100
    assert scale % 10**11 == 0
    for k, row in enumerate(A):
        for i in range(k + 1):
            row[i] <<= 100
        row[k] -= 9 * (scale // 10**11)
    piv = []
    for k in range(n):
        d = A[k][k]
        assert d > 0
        piv.append(d)
        col = [row[k] for row in A]
        for i in range(k + 1, n):
            a = A[i]
            v = col[i]
            for r in range(k + 1, i + 1):
                a[r] -= v * col[r] // d
    # Each reconstructed entry has error < n/scale, hence spectral error <= n^2/scale.
    lb = F(9, 10**11) - F(n * n, scale)
    assert lb > F(89, 10**12)
    print(
        "PD", m, "min scaled pivot", min(piv), "scale", scale, "bound", lb, flush=True
    )


# t=x+y-1, u=x-1/2, h=z-1/2. Face h = A*t+B*u+C/2.
Y = (1, -1, 0)
TOP = (0, 0, 1)
TRACE = (-1, 0, 0)
SPREAD = (0, 1, 1)
BASE = (-1, 0, -1)


def geometry():
    dates = [F(67, 490), F(1, 7), F(1, 4), F(347, 1219), F(50, 121), F(1)]
    cuts = [1 / (2 - v) - 1 for v in dates]
    slabs = [
        (67, -236, 127),
        (391, -469, 1576),
        (301, -375, 1202),
        (25, -39, 86),
        (0, 0, 1),
    ]
    jumps = {}

    def emit(face, line, L, R, sign):
        j = jumps.setdefault(face, {}).setdefault(line, {})
        j[L] = j.get(L, 0) + sign
        j[R] = j.get(R, 0) - sign

    for i, (a, b, d) in enumerate(slabs):
        L, R = cuts[i : i + 2]
        slope = F(a + 2 * b, d)
        lows = [
            (F(0), F(-1, 2)),
            (slope, slope - F(b, d) - F(1, 2)),
            (F(1, 2), F(-1, 4)),
            (F(2), F(0)),
        ]
        highs = [(F(1, 2), F(0))]
        if i < 2:
            highs.append((F(4), F(3, 2)))
        switches = [(F(2), F(1, 2)), (F(-1), F(-1, 2))]
        lines = set(lows + highs + switches)
        ts = sorted(
            {L, R}
            | {
                (e - b) / (a - c)
                for (a, b), (c, e) in itertools.combinations(lines, 2)
                if a != c and L < (e - b) / (a - c) < R
            }
        )
        for left, right in itertools.pairwise(ts):
            t = (left + right) / 2

            def at(line, t=t):
                return line[0] * t + line[1]

            lo = max(lows, key=at)
            hi = min(highs, key=at)
            if at(lo) >= at(hi):
                continue
            edges = (
                [lo]
                + sorted([p for p in switches if at(lo) < at(p) < at(hi)], key=at)
                + [hi]
            )
            for l, r in itertools.pairwise(edges):
                u = (at(l) + at(r)) / 2
                bottom = Y if t - u > -t - F(1, 2) else BASE
                top = TRACE if -t < u + F(1, 2) else SPREAD
                assert max(t - u, -t - F(1, 2)) < min(-t, u + F(1, 2), F(1, 2))
                for face, sign in ((bottom, -1), (top, 1)):
                    emit(face, l, left, right, -sign)
                    emit(face, r, left, right, sign)
    for face, sign in ((Y, -1), (TOP, 1)):
        emit(face, (F(1, 2), F(0)), F(-1), F(1), sign * 100)
        emit(face, (F(0), F(-1, 2)), F(-1), F(0), -sign * 100)
        emit(face, (F(1), F(-1, 2)), F(0), F(1), -sign * 100)
    return {
        f: {
            line: [(t, -v) for t, v in j.items() if v]
            for line, j in lines.items()
            if any(j.values())
        }
        for f, lines in jumps.items()
    }


# Sparse polynomials in t,u,h
def mul(P, Q):
    out = {}
    for (a, b, c), g in P.items():
        for (d, e, f), h in Q.items():
            k = a + d, b + e, c + f
            out[k] = out.get(k, 0) + g * h
    return {k: g for k, g in out.items() if g}


one = {(0, 0, 0): 1}
gaps = [
    {(0, 0, 1): 1, (1, 0, 0): -1, (0, 1, 0): 1},
    {(0, 0, 1): 1, (0, 1, 0): -1},
    {(1, 0, 0): 1, (0, 1, 0): -2},
]


def poly(mask):
    p = one
    for i in mask:
        p = mul(p, gaps[i])
    return p


def scalar(P):
    total = [F(0), F(0)]
    for (A, B, C), lines in geometry().items():
        for (a, b, c), v in P.items():
            p = {(a, b, 0): F(v, c + 1)}
            for _ in range(c + 1):
                p = mul(p, {(1, 0, 0): A, (0, 1, 0): B, (0, 0, 0): F(C, 2)})
            for (l, r), ends in lines.items():
                for (i, j, _), w in p.items():
                    for d in range(j + 2):
                        value = (
                            w
                            * math.comb(j + 1, d)
                            * l**d
                            * r ** (j + 1 - d)
                            / ((j + 1) * (i + d + 1))
                        )
                        for t, sign in ends:
                            total[abs(sign) > 50] += (
                                value
                                * t ** (i + d + 1)
                                * (sign if abs(sign) < 50 else sign // 100)
                            )
    return total


def controls():
    n, o = scalar(one)
    assert o == F(1, 6) and 0 < 2 * n < o
    mn, mo = [v * math.factorial(9) / 4 for v in scalar(poly((0, 1, 2) * 2))]
    assert mo == 42 and F("41.66086832945147") < mo - 2 * mn < F("41.66086832945149")
    print("volume N,Omega", n, o, "mass N,Omega,U", mn, mo, mo - 2 * mn, flush=True)


def expansion(m):
    j, B, s, G, D = read(m)

    def determinant(b):
        a, c, d = [s[i] for i in b]
        if a == d:
            return [(a, a, a, 1)], (0, 1, 2), F(1, 2)
        if a == c or c == d:
            r = a if a == c else d
            q = a + d - r
            return (
                [(q, r, r, 1), (r, q, r, -1), (r, r, q, 1)],
                None,
                F(Q**2, (q - r) ** 2),
            )
        return (
            [
                (a, c, d, 1),
                (c, d, a, 1),
                (d, a, c, 1),
                (a, d, c, -1),
                (c, a, d, -1),
                (d, c, a, -1),
            ],
            (),
            F(Q**3, (c - a) * (d - a) * (d - c)),
        )

    data = list(map(determinant, B))
    M = math.lcm(*{v.denominator for _, _, v in data})
    basis = []
    for terms, mask, v in data:
        f = int(M * v)
        basis.append(
            [
                (y, x - y, z, sig * f, (i,) if mask is None else mask)
                for i, (x, y, z, sig) in enumerate(terms)
            ]
        )
    # Retain the full ordered complex expansion, including negative h frequencies.
    collect = {}
    pairs = {
        (a, b): tuple(sorted(a + b))
        for a in [(), (0,), (1,), (2,), (0, 1, 2)]
        for b in [(), (0,), (1,), (2,), (0, 1, 2)]
    }
    for row, X in zip(G, basis):
        for g, Y0 in zip(row, basis):
            if not g:
                continue
            for t, u, h, v, a in X:
                mult = g * v * (-1 if len(a) % 2 else 1)
                for r, l, z, w, b in Y0:
                    key = (z - h, pairs[a, b])
                    dest = collect.get(key)
                    if dest is None:
                        dest = collect[key] = {}
                    k = (r - t, l - u)
                    dest[k] = dest.get(k, 0) + mult * w
    print(
        "expansion",
        m,
        M.bit_length(),
        len(collect),
        sum(map(len, collect.values())),
        flush=True,
    )
    return collect, D * M * M, F(j["W"]), j


# Fixed-point enclosures. (x,y,e) represents (x+i*y)/S with complex l1 radius e/S.
BITS = 384
S = 1 << BITS
ZERO = (0, 0, 0)
UNIT = (S, 0, 0)


def add(z, w):
    return z[0] + w[0], z[1] + w[1], z[2] + w[2]


def product(z, w):
    a, b, c = z
    x, y, e = w
    return (
        (a * x - b * y) >> BITS,
        (a * y + b * x) >> BITS,
        3 + (((abs(a) + abs(b) + c) * e + (abs(x) + abs(y)) * c) >> BITS),
    )


def factor(z, p, q):
    a, b, e = z
    if p == 0:
        return ZERO
    return a * p // q, b * p // q, 3 + e * abs(p) // q


def rot(z, i):
    x, y, e = z
    return ((x, y, e), (-y, x, e), (-x, -y, e), (y, -x, e))[i % 4]


angles = {}


def phase(angle):
    if not angle:
        return UNIT
    if angle in angles:
        return angles[angle]
    # Exact integer Horner numerators over q^88 * 88!, then one outward rounding.
    n = 0
    arg = angle
    while abs(arg) > F(1, 2):
        arg /= 2
        n += 1
    assert (1 << 89) * math.factorial(89) >= 2 * S
    p, q = arg.numerator, arg.denominator
    x, y, d = 1, 0, 1
    for k in range(88, 0, -1):
        d *= q * k
        x, y = d - p * y, p * x
    v = x * S // d, y * S // d, 3
    for _ in range(n):
        v = product(v, v)
    angles[angle] = v
    return v


# Return rational coefficients times i^j for the primitive of X^d exp(i q X/Q).
def parts(d, q):
    if not q:
        yield d + 1, F(1, d + 1), 0
        return
    v = F(Q) / q
    for k in range(d + 1):
        yield d - k, v, k - 1
        v *= F(Q * (d - k)) / q


def zmap(q, mask, face):
    A, B, C = face
    e = phase(F(C * q, 2 * Q))
    h = {(1, 0, 0): A, (0, 1, 0): B, (0, 0, 0): F(C, 2)}
    powers = [one]
    for _ in range(7):
        powers.append(mul(powers[-1], h))
    result = {}
    for (a, b, c), v in poly(mask).items():
        for k, g, j in parts(c, q):
            for (r, s, _), w in powers[k].items():
                key = (a + r, b + s)
                pair = result.setdefault(key, [F(0), F(0)])
                i = (j + len(mask)) % 4
                pair[i % 2] += g * (v * w if i < 2 else -v * w)
    out = []
    for (a, b), (r, s) in result.items():
        if r or s:
            v = add(
                factor(e, r.numerator, r.denominator),
                factor(rot(e, 1), s.numerator, s.denominator),
            )
            out.append((a, b, *v))
    return out


def zreduce(collect, face):
    A, B, _C = face
    groups = {}
    for (q, mask), src in collect.items():
        dt, du = q * A, q * B
        template = zmap(q, mask, face)
        for (r, l), v in src.items():
            if not v:
                continue
            t, u = r + dt, l + du
            av = abs(v)
            for a, b, x, y, e in template:
                k = (u, b)
                dest = groups.get(k)
                if dest is None:
                    dest = groups[k] = {}
                key = (t, a)
                z = dest.get(key)
                if z is None:
                    dest[key] = [v * x, v * y, av * e]
                else:
                    z[0] += v * x
                    z[1] += v * y
                    z[2] += av * e
    return groups


def ureduce(groups, line):
    l, r = line
    L, M = l.numerator, l.denominator
    powers = [(F(1),)]
    for j in range(1, 10):
        powers.append(
            tuple(math.comb(j, k) * l**k * r ** (j - k) for k in range(j + 1))
        )
    out = {}
    for (u, b), src in groups.items():
        off = L * u
        p = phase(r * u / Q)
        co = [ZERO] * (b + 2)
        for j, v, i in parts(b, u):
            for d, w in enumerate(powers[j]):
                if not w:
                    continue
                c = w * v
                co[d] = add(co[d], factor(rot(p, i), c.numerator, c.denominator))
        co = [(d, z) for d, z in enumerate(co) if z != ZERO]
        for (t, a), z in src.items():
            freq = M * t + off
            dest = out.get(freq)
            if dest is None:
                dest = out[freq] = [ZERO] * 9
            for d, g in co:
                dest[a + d] = add(dest[a + d], product(z, g))
    return M, out


def primitive(co, q, M):
    while co and co[-1] == ZERO:
        co.pop()
    if not q:
        return [ZERO] + [factor(v, 1, i + 1) for i, v in enumerate(co)]
    a = ZERO
    for j in range(len(co) - 1, -1, -1):
        x, y, e = co[j]
        x -= (j + 1) * a[0]
        y -= (j + 1) * a[1]
        e += (j + 1) * a[2]
        a = co[j] = factor((y, -x, e), Q * M if q > 0 else -Q * M, abs(q))
    return co


def treduce(M, out, ends):
    totals = [ZERO, ZERO]
    ev = []
    for t, sign in ends:
        which = int(abs(sign) > 50)
        if which:
            sign //= 100
        ev.append((t.numerator, t.denominator, sign, which, t / (Q * M), {}, {}))
    for q, co in out.items():
        co = primitive(co, q, M)
        hi, lo = divmod(q, 512)
        for p, d, sg, which, step, H, L in ev:
            if not p:
                v = co[0]
            else:
                v = co[-1]
                for j in range(len(co) - 2, -1, -1):
                    v = add(co[j], factor(v, p, d))
                if hi not in H:
                    H[hi] = phase(hi * 512 * step)
                if lo not in L:
                    L[lo] = phase(lo * step)
                v = product(v, product(H[hi], L[lo]))
            totals[which] = add(totals[which], (sg * v[0], sg * v[1], abs(sg) * v[2]))
    return totals


def decimal(v, upper=False, d=45):
    p = 10**d
    k = -((-v * p) // 1) if upper else (v * p) // 1
    return ("-" if k < 0 else "") + str(abs(k) // p) + "." + str(abs(k) % p).zfill(d)


def replay(m):
    pd(m)
    c, D, W, j = expansion(m)
    totals = [ZERO, ZERO]
    for face, lines in geometry().items():
        g = zreduce(c, face)
        print(m, face, len(g), sum(map(len, g.values())), flush=True)
        for line, ends in lines.items():
            M, out = ureduce(g, line)
            vals = treduce(M, out, ends)
            totals = [add(a, b) for a, b in zip(totals, vals)]
            del out
        del g
        print(m, "done", face, len(angles), flush=True)

    def bounds(v):
        x, y, e = v
        assert abs(y) <= e, (y, e)
        scale = F(math.factorial(9), S * D) / W
        return (x - e) * scale, (x + e) * scale

    n, o = map(bounds, totals)
    l, h = 42 - 2 * n[1], 42 - 2 * n[0]
    a, b = map(F, (j["certified_lower_bound_24"], j["certified_upper_bound_24"]))
    checks = [
        o[0] <= 42 <= o[1],
        o[1] - o[0] < F(1, 10**40),
        (
            a <= l <= h <= b
            if CANDIDATE is None
            else b < l <= h and h - l < F(1, 10**42)
        ),
    ]
    if CANDIDATE is not None:
        k = json.loads((SOURCE / "cert_m14_regrid_q40.json").read_text())
        checks.append(
            F(k["certified_lower_bound_24"])
            <= l
            <= h
            <= F(k["certified_upper_bound_24"])
        )
    print(m, "checks", checks, flush=True)
    for name, (x, y) in [
        ("omega", o),
        ("N", n),
        ("C", (l, h)),
        ("gain", (l - b, h - a)),
        ("width", (h - l, h - l)),
    ]:
        print(m, name, decimal(x, False, 100), decimal(y, True, 100), flush=True)
    assert all(checks)
    return checks


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("13", "14", "q40"))
    args = parser.parse_args()
    if args.mode == "q40":
        Q = 40
        CANDIDATE = [F(k, Q) for k in Q40]
    controls()
    replay(13 if args.mode == "13" else 14)
