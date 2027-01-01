# Preflight PCA weak-score portability

The 19 November 2026 investigation concerned Methods 1.3.13 and 1.4.1.
It compared scores from the preflight diagnostics on synthetic data.

## Scope and reproduction

The regression test isolates a 24 by 25 synthetic matrix after SNV. Its fifth component is resolved:
variance approximately 1.36535e-10, resolution approximately 2.04083e-12, and
lambda1/lambda5 approximately 1.68e11. The exact post-SNV binary64 matrix is
frozen in `parity/fixtures/preflight_pca_weak_scores_v1.json`. The fixture records
the upstream commit, original fixture hash, synthetic provenance and licence.
Its little-endian input SHA-256 is
`ac3b5248cc741c2c4e6b27b2b7d40035f089444f2e5eb624077ae3c0ac98bf39`.

## Attribution and correction

In the wide branch (`n <= p`), the smaller Gram eigenvectors gave provisional
loadings `Xc^T u / sigma`. After two-pass modified Gram-Schmidt, the published
loadings were finalised, but the scores still came from `u * sigma`. Gram
eigenvector error in weak/null directions contaminated those scores. A small
backward eigenpair residual therefore did not imply accurate weak scores.

Both branches now use the same compensated projection of the centred data onto
the final loading vectors. The solver, eigenvalues, moments, operational
resolution, unresolved flags and zero unresolved scores are unchanged. The
extra wide-branch projection is included in the guaranteed work budget; no
extra matrix buffer is allocated. Requests near the work limit can be refused.

This corrects the demonstrated weak-score defect. It does not promise relative
accuracy for arbitrarily small eigenvalues, individually portable eigenvectors
inside a nearly degenerate eigenspace, or a different solver. The generic
fitted PCA implementation is outside this change.

## Independent reference and measured results

`parity/scripts/preflight_pca_weak_scores_reference.py` checks the frozen goldens
with mpmath 1.3.0 at 100 decimal digits. It centres the exact binary64 input at
high precision and takes its direct SVD, without loading Methods. Align the sign of the fifth score vector to the reference before
computing `‖s − s_ref‖₂ / ‖s_ref‖₂`. The relative tolerance of 2 × 10⁻⁹
applies to this score vector only. Comparing two backends alone can miss
a shared projection error.

The native tests exercise both preflight entry points. They check that
the fifth component remains resolved and that unresolved scores are zero.

## Wide spectra

A separate 29 October 2026 study used four matrices with 2,151 wavelengths
from NIRS4ALL Datasets 0.3.14. Repeated sample identifiers limit what can
be inferred about independent observations. For a comparison of the fast
calculation with a full SVD on real spectra, see
`benchmarks/diagnostics/benchmark_real_pca.py`. Its timings depend on
the matrix dimensions, hardware and linear algebra backend.
