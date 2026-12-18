#!/usr/bin/env python3
"""
Certify any rational JSON certificate with shift span Lambda <= 448/5 = 89.6
using Qihang Wang's SHA-256-pinned unmodified interval integration routines
(`certify-hardysos.py` and `certify-many-hardysos.py`).

Why Lambda <= 448/5 = 89.6 works without modifying a byte of Wang's files:
  - Proposition 3.1 of arXiv:2612.15262v1 holds for arbitrary fixed real shifts.
  - The phase guard `|phase| <= 64` appears solely in `trig()` of `certify-many-hardysos.py`.
  - On the full chamber Omega, max sum_k |p_k - 1/2| = 3/2 (requiring Lambda <= 128/3),
    whereas on the 60 published tetrahedra of the omitted region N,
    max_{p in N} sum_k |p_k - 1/2| = 5/7 (attained at (2/7, 2/7, 11/14)), allowing
    Lambda <= 64 / (5/7) = 448/5 = 89.6!
  - Full-chamber mass 9! / W * int_Omega H^* G H = 42 holds identically as an algebraic
    consequence of the exact rational sextic identity v(X)^T G v(X) = sum_j w_j X_j^6
    verified below via `verify_gram_certificate` (Wang Theorem 1.2 / Section 5), and is
    also enclosed numerically to < 10^{-40} by `certify_any_pureint384.py`.
  - When Lambda <= 128/3, this script ALSO runs Wang's direct full-chamber check on Omega.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

VERIFIERS_DIR = Path(__file__).resolve().parent
if str(VERIFIERS_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFIERS_DIR))

from independent_verify_t09 import verify_gram_certificate  # noqa: E402

PINNED_HASHES = [
    ("certify-hardysos.py", "bd198435ba440c2fceb6854e5ca28464579c0124a4f3f883170129938a2d56e6"),
    ("certify-many-hardysos.py", "e89243ae272783ee08c7ddb453fd131bd5b9b0c417ab2dd7467b22df5149b84f"),
]


def _worker_integrate(args: tuple[str, list, list]) -> tuple[F, F]:
    wang_dir_str, ts_slice, terms = args
    prev_cwd = os.getcwd()
    try:
        os.chdir(wang_dir_str)
        helper = runpy.run_path("certify-many-hardysos.py")
        tetra_fn = helper["tetra"]
        lo = hi = F(0)
        for tet in ts_slice:
            a, b = tetra_fn(tet, terms)
            assert a <= b
            lo += a
            hi += b
        return lo, hi
    finally:
        os.chdir(prev_cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cert_json", type=Path, help="Path to JSON rational certificate")
    parser.add_argument(
        "--wang-dir",
        type=Path,
        default=Path("."),
        help="Directory containing LF-normalized certify-hardysos.py and certify-many-hardysos.py from arXiv:2612.15262v1",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--expect-above", type=str, default="41.76231029")
    args = parser.parse_args()

    t0 = time.perf_counter()
    wang_dir = args.wang_dir.resolve()
    for fname, digest in PINNED_HASHES:
        raw_lf = (wang_dir / fname).read_bytes().replace(b"\r\n", b"\n")
        actual = sha256(raw_lf).hexdigest()
        assert actual == digest, f"SHA-256 mismatch on LF-normalized {fname}: {actual} != {digest}"

    cert_path = args.cert_json.resolve()
    data = json.loads(cert_path.read_text(encoding="utf-8"))
    m = int(data["m"])
    shifts_frac = [F(str(x)) for x in data["shifts"]]
    span_frac = shifts_frac[-1] - shifts_frac[0]
    assert span_frac <= F(448, 5), f"Span {span_frac} exceeds 448/5 = 89.6 N-region Taylor cutoff"
    shifts = [int(s.numerator) if s.denominator == 1 else s for s in shifts_frac]
    weights = [F(str(x)) for x in data["weights"]]
    gpath = (cert_path.parent / data["gram_tsv"]).resolve()
    raw_tsv = gpath.read_bytes()
    assert sha256(raw_tsv).hexdigest() == data["gram_tsv_sha256"]
    G = [[F(tok) for tok in line.split()] for line in raw_tsv.decode("ascii").splitlines() if line.strip()]

    info = verify_gram_certificate(G, m, weights)
    labels = info["labels"]
    W: F = info["W"]
    print(
        f"[WANG VERIFIER] SHA-256 LF-pinned OK | m={m} | {info['n']}x{info['n']} | span={span_frac} "
        f"({float(span_frac):.4f}) | {info['num_identities']} exact identities | "
        f"G>0 floor >= {info['lambda_min_lower_bound']:.3e}",
        flush=True,
    )

    prev_cwd = os.getcwd()
    os.chdir(str(wang_dir))
    try:
        helper = runpy.run_path("certify-many-hardysos.py")
        reg = helper["reg"]
        shifted_labels = [tuple(shifts[j] for j in t) for t in labels]
        terms = helper["coefficients"](shifted_labels, G, 1)
        ts = list(reg.cells("published"))
        assert len(ts) == 60
    finally:
        os.chdir(prev_cwd)

    print(f"[WANG VERIFIER] combined terms={len(terms)} across 60 published N-tetrahedra", flush=True)

    n_workers = min(args.workers, 60)
    chunks = [ts[i::n_workers] for i in range(n_workers) if ts[i::n_workers]]
    scale = F(math.factorial(9), 1) / W

    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        futs = [pool.submit(_worker_integrate, (str(wang_dir), ch, terms)) for ch in chunks]
        if span_frac <= F(128, 3):
            unit = [tuple(tuple(F(x) for x in pt) for pt in ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)))]
            u_lo, u_hi = _worker_integrate((str(wang_dir), unit, terms))
            assert u_lo * scale <= F(42) <= u_hi * scale and (u_hi - u_lo) * scale < F("1e-28")
            print("[WANG VERIFIER] Direct full-chamber check encloses 42 (width < 1e-28)", flush=True)
        else:
            print(
                f"[WANG VERIFIER] 128/3 < span={span_frac} <= 448/5: max N-phase = {float(F(5,7)*span_frac):.4f} <= 64; "
                "using Theorem 1.2 exact algebraic full-chamber mass 42 from verified sextic identity.",
                flush=True,
            )
        parts = [f.result() for f in futs]

    left = F(42) - 2 * scale * sum((b for _a, b in parts), F(0))
    right = F(42) - 2 * scale * sum((a for a, _b in parts), F(0))
    assert F(0) <= right - left < F("1e-28")

    lo_str = reg.dec_bounds(left, 24)
    hi_str = reg.dec_bounds(right, 24, round_up=True)
    print(f"[WANG VERIFIER] 60-tetrahedron retained interval ({time.perf_counter() - t0:.2f}s):", flush=True)
    print(f"  LOWER (24d down): {lo_str}", flush=True)
    print(f"  UPPER (24d up)  : {hi_str}", flush=True)

    if args.expect_above:
        assert left > F(args.expect_above), f"Lower bound {lo_str} <= {args.expect_above}"
        print(f"  PASS: strictly exceeds {args.expect_above}", flush=True)


if __name__ == "__main__":
    main()
