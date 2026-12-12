# `pp_msc` — Multiplicative scatter correction (MSC)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_msc_*`

## Description

Multiplicative Scatter Correction.

<details>
<summary>Full binding docstring</summary>

```text
Multiplicative Scatter Correction.

Fit learns the mean reference spectrum from the training matrix. Transform
regresses each row against that reference and applies the conventional
row-wise MSC correction used by prospectr and pls.
```
</details>

## Parameters

_No constructor parameters._

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L90) · [`n4m_transform_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L91) · [`n4m_transform_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L92) · [`n4m_transform_msc_get_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L109) · [`n4m_transform_msc_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L97) · [`n4m_transform_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L101) · [`n4m_transform_msc_reference_size`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L107) · [`n4m_transform_msc_set_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L111) · [`n4m_transform_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L94). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scatter import MSC
```

Source signature: [`MSC()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L236).

**R (source-verified):** [`msc_fit(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preprocessing.R).

```r
library(n4m)
result <- msc_fit(X)
```

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared Reflectance Spectra of Meat*, Applied Spectroscopy 39, 491–500, https://doi.org/10.1366/0003702854248656.

### Mathematical principle

Fit stores the training mean reference $r$. Each row is fit as $x_i=a_i+b_i r+e_i$ by ordinary least squares and corrected to $(x_i-a_i)/b_i$, removing row-wise additive and multiplicative scatter.

### Appropriate uses

Diffuse-reflectance calibration where particle size or path length mainly changes offset and scale.

### Limits and validation

MSC assumes a linear relation to a representative reference and becomes unstable when the fitted slope is near zero. Training-reference estimation must stay within folds, and chemical variation correlated with scatter can be altered. The selected validation reference is NumPy's training mean with SciPy `lstsq` (LAPACK `gelsd`) and an intercept, in the CLI and in SDK pipelines. R `prospectr::msc` (0.2.8) with `ref_spectrum` set to the calibration mean is measured beside it as a secondary reference: its compiled `get_msc_coeff` regresses each row on the reference, then R subtracts the offset and divides by the slope. Under a large offset (+500, reference SD 0.19) it differs from a centred two-pass least-squares solve and from QR by 6.1e-8, where n4m differs by 2.3e-13 and 8.1e-11, so it is not the reference. n4m refuses a row with a numerically zero slope.

### Implementation

`n4m.transform.scatter.MSC` uses `n4m_transform_msc_*`; reference fitting and row-wise OLS correction are in `preprocessing/scatter/msc.c`.

The ABI-2 implementation is the `n4m_transform_msc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/msc.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)