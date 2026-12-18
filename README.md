# Multi-Height Sixth-Moment Projection Certificates ($m = 13, 14, 16$) and Laurent--Fourier Universal Ceiling

Companion verification and solver archive for:

> **Justin Bronder**, *Reflection-Reduced Tiled Cholesky Preconditioning, Certified Multi-Height Sixth-Moment Projection Bounds up to Sixteen Heights, and a Laurent--Fourier Universal Ceiling* (December 18, 2026).

Builds on Qihang Wang, *Coupling nearby heights in the sixth moment of the Riemann zeta function*, `arXiv:2612.15262v1` (Proposition 3.1, Lemma 2.1, Section 4.1, and Theorem 1.2).

---

## Scope Boundary

- **Conditional number-theoretic implication:** Lower bounds on $\liminf_{T \to \infty} R(T)$ take Proposition 3.1 and Lemma 2.1 of `arXiv:2612.15262v1` (including the analytic admissibility of the fixed test region $U = \Omega \setminus (N \cup JN)$) as cited input.
- **Unconditional finite & geometric verification:** Exact rational feasibility of all $\binom{m+5}{6}$ degree-6 polynomial identities $v(X)^\top G v(X) = \sum_{j=0}^{m-1} w_j X_j^6$, strict positive definiteness $G \succ 0$ ($\lambda_{\min}(G) > 8.9 \times 10^{-11}$), pointwise reflection invariance ($R \to R_{\mathrm{sym}}$), outward-rounded interval enclosures for $C(G, \lambda; U)$, and the universal finite-coupling ceiling $\sup_{m,\lambda,w,G} C(G,\lambda;U) < 41.929184$ are verified unconditionally in exact rational and outward-rounded interval arithmetic.

---

## Directory Layout

- `paper/` — LaTeX manuscript (`zeta_sixth_moment_multiheight.tex` and compiled `.pdf`).
- `certificates/` — Exact rational shift/weight JSON manifests, LF-terminated ASCII rational Gram matrices (`.rational.tsv`), and Laurent--Fourier ceiling polynomials (`fourier_ceiling_certs.json`).
- `verifiers/`
  - `certify_any_pureint384.py` — **Standard-library-only (`python -I -B -S`)** 384-bit pure-integer 5-slab verifier with shifted floor-rounded $LDL^\top$ positivity proof and adaptive phase halving (supports arbitrary $m$, $q_{\mathrm{den}}$, and rational span $\Lambda$; interval width $< 3 \times 10^{-99}$).
  - `verify_fourier_ceiling_certs.py` — **Standard-library-only (`python -I -B -S`, zero floats)** exact rational 3-fold Laurent convolution and 3D convex-polytope clip verifier for the $8$-, $14$-, and $51$-term universal projection ceilings ($< 41.929937$, $< 41.929450$, and $< 41.929184$).
  - `reflection.py` — **Standard-library-only (`python -I -B -S`)** exact check of reflection orbit counts $R_{\mathrm{sym}}$ and full sextic preservation under $G_+ = \frac{1}{2}(G + \Pi G \Pi^\top)$.
  - `ceiling.py` — **Standard-library-only (`python -I -B -S`)** check of the $8$-term Laurent polynomial $Q_8(s,t)$ ($K = 71087089/3600000$).
  - `independent_verify_t09.py` — Independent 66-tetrahedron 3D half-space triangulation and `mpmath.iv` outward-rounded interval verifier + integer Cholesky--Gershgorin positivity proof.
  - `wang_certify_wrapper.py` / `wang_certify_up_to_89p6.py` — SHA-256-pinned wrappers invoking Qihang Wang's unmodified LF-normalized `certify-hardysos.py` and `certify-many-hardysos.py` across the 60 published tetrahedra of $N$ (and $\Omega$ when $\Lambda \le 128/3$, or $N$-only when $128/3 < \Lambda \le 448/5 = 89.6$).
- `solvers/`
  - `optimize_t09_lowvram.py` — Out-of-core tiled-panel GPU Cholesky Newton dual-barrier SDP solver ($< 0.56\text{ GiB}$ PyTorch allocated GPU memory at $m = 14$, $R = 27{,}119$).
  - `optimize_t09_sym_gpu.py` — Reflection-folded GPU-accelerated joint $(\lambda, w, G)$ optimizer (`CUDA_VISIBLE_DEVICES="0"`) scaling to $m = 16$ ($n = 816$, $R_{\mathrm{sym}} = 27{,}185$, $54{,}264$ sextic identities).
  - `export_fourier_ceiling_certs.py` — Cone optimizer exporting the $14$-term and $51$-term Laurent--Fourier ceiling polynomials.

---

## Quick Reproduction Commands

### 1. Zero-Float Standard-Library Checks (No External Packages Required)

```powershell
# Verify all 4 Laurent-Fourier universal projection ceilings (< 41.929184):
python -I -B -S verifiers/verify_fourier_ceiling_certs.py

# Verify reflection-symmetry Schur dimension counts m = 13..18:
python -I -B -S verifiers/reflection.py

# Certify any rational SOS certificate to 100 decimal places (width < 3e-99):
python -I -B -S verifiers/certify_any_pureint384.py certificates/cert_m13_joint.json
python -I -B -S verifiers/certify_any_pureint384.py certificates/cert_m14_joint.json
python -I -B -S verifiers/certify_any_pureint384.py certificates/cert_m14_regrid_q40.json
python -I -B -S verifiers/certify_any_pureint384.py certificates/cert_unrest_m14_q40.json
python -I -B -S verifiers/certify_any_pureint384.py certificates/cert_cap42p5_m16_q40.json
python -I -B -S verifiers/certify_any_pureint384.py certificates/cert_unrest_m16_q40.json
```

### 2. Independent 66-Tetrahedron `mpmath.iv` Verification (`pip install mpmath`)

```powershell
python -B verifiers/independent_verify_t09.py certificates/cert_m13_joint.json --dps 62
python -B verifiers/independent_verify_t09.py certificates/cert_m14_joint.json --dps 62
python -B verifiers/independent_verify_t09.py certificates/cert_m14_regrid_q40.json --dps 62
```

### 3. Wang 60-Tetrahedron Ancillary Wrapper (with LF-normalized `certify-hardysos.py` & `certify-many-hardysos.py` from `arXiv:2612.15262v1`)

```powershell
python -B verifiers/wang_certify_up_to_89p6.py certificates/cert_unrest_m14_q40.json --wang-dir <path-to-wang-ancillary>
```

---

## License

Apache License 2.0 (see `LICENSE`). Wang's ancillary scripts (`certify-hardysos.py`, `certify-many-hardysos.py`) are not redistributed here; obtain them directly from the `arXiv:2612.15262v1` source bundle and normalize line endings to LF (`\n`) to match the pinned SHA-256 digests in Section 6 of the paper. All tracked repository files are listed in `SHA256SUMS`.
