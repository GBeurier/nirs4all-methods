# Shared intrinsic diagnostic procedures

Use these six procedures to compare spectra with a reference, locate unusual
bands or rows and measure high-frequency variation. Pass one spectrum per row.
See the [input and output definitions](../intrinsic_diagnostics_contract.v1.json)
for the arrays returned by each procedure.

| ID | Native behavior |
| --- | --- |
| `diagnostics.spectral_reference_qc` | RMS, SAM in radians, OLS offset/gain, residual RMS; reference is a native per-feature dataset mean or an explicitly supplied frozen reference. |
| `diagnostics.spectral_events_qc` | Row and pooled jump/spike counts, fractions and eligible denominators; physical-axis derivatives are distinct from index differences. Clipping requires declared sensor bounds. Observed-extrema occupancy is a separate descriptive proxy. |
| `diagnostics.spectral_population_events_qc` | Jump/spike events judged against the other spectra at the same band position (median and normal-scaled MAD across spectra, floored at the median scale of that derivative order), with the same derivatives and signal names as `spectral_events_qc` plus per-band event and evaluated counts. Positions with fewer than `min_spectra` eligible spectra are not evaluated; heterogeneous populations widen the scale. |
| `diagnostics.spectral_noise_proxy` | Descriptive second-difference MAD proxy, normalization `1.4826/sqrt(6)`, amplitude ratio and `20 log10` ratio. This is neither instrumental SNR nor the existing SG residual proxy. |
| `diagnostics.local_density` | Local outlier factor (LOF) includes all neighbours at or within the k-distance by default. The `sklearn` preset takes exactly k and resolves ties by row index. Training excludes the row itself. Novelty uses the fitted reference population. |
| `diagnostics.pca_reference_qc` | Native exact Gram/Jacobi PCA fit on `X_target` only; exposes means, loadings, retained ddof-1 eigenvalues, train/query scores and Q/T² without computing exact full-spectrum moments. |

## Frozen reference PCA

The Python role constructors require the scikit-learn interface package:
`pip install nirs4all-methods scikit-learn`. The published distribution does not
declare a `sklearn` extra. The native C ABI itself does not require scikit-learn.

```python
import numpy as np
from n4m.roles import method_class

# X_train and X_test are complete finite float64 matrices. Any imputation,
# scaling and sampling protocol must have been fitted on training data alone.
procedure = method_class("diagnostics.pca_reference_qc")(n_components=5)
report = procedure.run(X_test, X_target=X_train)
assert report["exact_full_moments_status"].tolist() == [6]  # not requested

changed_test = procedure.run(100 * X_test + 7, X_target=X_train)
for key in ("reference_mean", "loadings", "eigenvalues", "reference_scores"):
    np.testing.assert_array_equal(report[key], changed_test[key])
```

Use `FlexiblePCA.fit/transform` to reuse a fitted model. The diagnostic procedure
fits the reference data for each call and returns the retained statistics.

PCA centers features and does not standardize them implicitly. Q reconstructs
only resolved retained components. T² divides score squares by the corresponding
retained sample eigenvalues and is unavailable if no component is resolved.
Resolution is `16 * max(n_train, p) * eps * lambda_1`. No p-value, confidence
limit or effective full rank is inferred from truncated eigenvalues. Use `n4m_stats_pca_monitor` for empirical limits from held-out folds.

PCA checks the estimated work and memory before allocation. The limits are
40 billion multiply-add equivalents, 1 GiB of buffers and 50 million input
values. Exceeding a limit returns `N4M_ERR_UNSUPPORTED`.

## Availability, masks and physical meaning

Each row signal exposes finite `<signal>_values` and original zero-based
`<signal>_rows`, plus one `<signal>_status` per input row. Missing values are not
inserted as numeric zeros. Median/p95/count and aggregate status are computed
natively; p95 uses type-7 linear interpolation. No eligible observation means no
value/median/p95 entry, with explicit status/count retained.

For mask-aware procedures, the adapter supplies finite X with invalid coordinates
zero-filled and an explicit row-major validity mask. Reference metrics use common
valid bands; derivatives require adjacent valid pairs/triples and do not bridge
missing bands. LOF and PCA require complete data and a declared
upstream train-fitted missingness policy.

Physical derivatives require a finite strictly monotonic `axis_values` array.
Descending and irregular spacing are supported with signed differences. The
consumer owns the declared axis unit; feature indices are not wavelengths.
True clipping requires explicit sensor bounds/tolerance. Constant spectra do not
establish sensor saturation simply because they occupy an observed extremum.
Sampling/group IDs, technical versus biological repetitions, population identity,
possible causes and calibrated confidence remain Preflight/Domains protocols.

## Examples in the other bindings

```r
reference <- matrix(c(1, 2, 4, 8), nrow = 1)
report <- n4m_run(n4m_spectral_reference_qc(reference_mode = "supplied"),
                  rbind(reference, 2 * reference + 3), X_target = reference)
```

```javascript
const Procedure = methodClass("diagnostics.spectral_reference_qc");
const report = new Procedure({reference_mode: "supplied"})
    .run(queryMatrix, undefined, {XTarget: referenceMatrix});
```

```matlab
report = n4m.procedure('diagnostics.spectral_reference_qc', X, ...
                       struct('reference_mode', 'supplied'), reference);
% Result row indices retain the native zero-based convention.
```
