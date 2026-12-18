#!/usr/bin/env python3
"""
Certify any rational JSON certificate (m heights, rational shifts, rational weights w_j,
rational symmetric Gram matrix G) using Qihang Wang's SHA-256-pinned interval integration
routines (`certify-hardysos.py` and `certify-many-hardysos.py`) without modifying a byte
of Wang's ancillary files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

from independent_verify_t09 import verify_gram_certificate

PINNED_HASHES = [
    ("certify-hardysos.py", "bd198435ba440c2fceb6854e5ca28464579c0124a4f3f883170129938a2d56e6"),
    ("certify-many-hardysos.py", "e89243ae272783ee08c7ddb453fd131bd5b9b0c417ab2dd7467b22df5149b84f"),
]


def _worker_integrate(args: tuple[list, list]) -> tuple[F, F]:
    ts_slice, terms = args
    helper = runpy.run_path("certify-many-hardysos.py")
    tetra_fn = helper["tetra"]
    lo = hi = F(0)
    for tet in ts_slice:
        a, b = tetra_fn(tet, terms)
        assert a <= b
        lo += a
        hi += b
    return lo, hi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cert_json", type=Path, help="Path to JSON rational certificate")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--expect-above", type=str, default="41.76275647")
    args = parser.parse_args()

    t0 = time.perf_counter()
    for fname, digest in PINNED_HASHES:
        actual = sha256(Path(fname).read_bytes()).hexdigest()
        assert actual == digest, f"SHA-256 mismatch on {fname}: {actual} != {digest}"

    helper = runpy.run_path("certify-many-hardysos.py")
    reg = helper["reg"]

    data = json.loads(args.cert_json.read_text(encoding="utf-8"))
    m = int(data["m"])
    # Use integer type when denominator == 1 for fast path in Wang's tetra():
    shifts_frac = [F(str(x)) for x in data["shifts"]]
    shifts = [int(s.numerator) if s.denominator == 1 else s for s in shifts_frac]
    weights = [F(str(x)) for x in data["weights"]]
    if "gram_tsv" in data and "gram" not in data:
        gpath = args.cert_json.parent / data["gram_tsv"]
        G = [
            [F(tok) for tok in line.split()]
            for line in gpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        G = [[F(str(x)) for x in row] for row in data["gram"]]

    info = verify_gram_certificate(G, m, weights)
    labels = info["labels"]
    W: F = info["W"]
    print(
        f"[WANG VERIFIER] SHA-256 pinned OK | m={m} | {info['n']}x{info['n']} | "
        f"{info['num_identities']} exact identities | G>0 Gershgorin floor >= {info['lambda_min_lower_bound']:.3e}",
        flush=True,
    )

    shifted_labels = [tuple(shifts[j] for j in t) for t in labels]
    terms = helper["coefficients"](shifted_labels, G, 1)
    print(f"[WANG VERIFIER] shifts={ [str(s) for s in shifts_frac] } | combined terms={len(terms)}", flush=True)

    unit = [tuple(tuple(F(x) for x in pt) for pt in ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)))]
    ts = list(reg.cells("published"))
    assert len(ts) == 60

    n_workers = args.workers or min(os.cpu_count() or 8, 30)
    chunks = [ts[i::n_workers] for i in range(n_workers) if ts[i::n_workers]]

    scale = F(math.factorial(9), 1) / W
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        futs = [pool.submit(_worker_integrate, (ch, terms)) for ch in chunks]
        u_lo, u_hi = _worker_integrate((unit, terms))
        assert u_lo * scale <= F(42) <= u_hi * scale and (u_hi - u_lo) * scale < F("1e-28")
        print("[WANG VERIFIER] Full chamber encloses 42 with width < 1e-28", flush=True)
        parts = [f.result() for f in futs]

    left = F(42) - 2 * scale * sum((b for _a, b in parts), F(0))
    right = F(42) - 2 * scale * sum((a for a, _b in parts), F(0))
    assert F(0) <= right - left < F("1e-28")

    lo_str = reg.dec_bounds(left, 24)
    hi_str = reg.dec_bounds(right, 24, round_up=True)
    print(f"[WANG VERIFIER] 60 tetrahedra retained interval ({time.perf_counter() - t0:.2f}s):")
    print(f"  LOWER (rounded down): {lo_str}")
    print(f"  UPPER (rounded up)  : {hi_str}")

    if args.expect_above:
        assert left > F(args.expect_above), f"Lower bound {lo_str} <= {args.expect_above}"
        print(f"  PASS: strictly exceeds {args.expect_above}", flush=True)


if __name__ == "__main__":
    main()
