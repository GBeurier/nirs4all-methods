# `correlation_weighted_snv` — n4m.transform.scatter.correlation_weighted_snv

_Namespace_: **`n4m.transform.scatter`** · _Fully-qualified_: `n4m.transform.scatter.correlation_weighted_snv` · _Catalog id_: `preprocessing.scatter.correlation_weighted_snv`

## API surface

**C ABI (ABI 2):** [`n4m_transform_vsn_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L182) · [`n4m_transform_vsn_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L183) · [`n4m_transform_vsn_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L184) · [`n4m_transform_vsn_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L189) · [`n4m_transform_vsn_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L186). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.transform.scatter import CorrelationWeightedSNV`

**Signature:** [`CorrelationWeightedSNV(*, eps = 1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5240)

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `eps` | `double` | `1e-12` | Floor for fitted wavelengths and weighted population variance, with default 1e-12. Minimum `0.0`. |

### Parameters

| Name | Type | Default |
|---|---|---|
| `eps` | `—` | `1e-12` |

## Explanations

### Bibliographic source

This is an original Methods weighting variant. The use of data-derived weights is motivated by Rabatel, G., Marini, F., Walczak, B. and Roger, J.-M. (2020). *VSN: Variable sorting for normalization*. Journal of Chemometrics 34(2), e3164. [DOI](https://doi.org/10.1002/cem.3164).

### Mathematical principle

Compute each wavelength's absolute Pearson correlation with the calibration spectra's row means, then floor and normalize the weights. Weighted SNV estimates the center and scale separately for each input spectrum.

For calibration matrix $X$ with $p$ wavelengths, let $m_i=p^{-1}\sum_j X_{ij}$ be row $i$'s mean. Define raw weights $v_j=\max(\epsilon,|\operatorname{corr}(X_{:j},m)|)$, using $\epsilon$ when the correlation denominator is at most $\epsilon$, then normalize $w_j=v_j/\sum_k v_k$. For spectrum $x$, subtract $\mu_w=\sum_j w_jx_j$ and divide by $\sqrt{\max(\epsilon,\sum_j w_j(x_j-\mu_w)^2)}$.

### Appropriate uses

Standardize each spectrum with greater weight on wavelengths that track spectral mean intensity across calibration samples.

Use when sensitivity to global brightness is a plausible scatter marker. Learn the weights on calibration folds and inspect the regions with large weights, since chemistry and batch shifts can also produce intensity correlations.

### Limits and validation

The analytic fixture uses absolute and relative tolerances of 1e-14. The independent NumPy
comparison uses absolute tolerance 2e-12 and relative tolerance 2e-11. The archived VSN
comparison with the NumPy correlation callable documents this profile.

### Implementation

Python exposes `n4m.transform.scatter.CorrelationWeightedSNV(eps=...)` and R exposes
`n4m::n4m_correlation_weighted_snv(eps=...)` through the generic estimator API.
Direct C callers continue using the historical `n4m_transform_vsn_*` symbols.
An old N4ME payload tagged with VSN and the `eps` schema loads as a correlation-weighted
SNV model. An export uses the current ID.
[Native implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp).

The analytic reference evaluates NumPy `corrcoef` and `average` on two training shapes, including
a constant column, with separate held-out rows. The closed-form test fits `[4, 4, 1]/9` and
checks the entire held-out row. No published implementation verified for these fitted weights.

### Sources and provenance

https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

No published implementation verified. This is the original Methods absolute-correlation weighting variant. Closed-form and NumPy witnesses cover the native contract.

## Catalog note

This n4m-original correlation-weighted SNV retains the historical n4m_transform_vsn_* ABI. The separate preprocessing.scatter.vsn method implements Rabatel et al. (2020).


_See also_: [methods index](index.md).