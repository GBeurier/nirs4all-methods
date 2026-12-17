# `pp_emsc` — Extended multiplicative scatter correction (EMSC)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_emsc_*`

## Description

Extended Multiplicative Scatter Correction (polynomial).

## Parameters

| Name | Type | Default |
|------|------|---------|
| `degree` | `int` | `2` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_emsc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L139) · [`n4m_transform_emsc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L141) · [`n4m_transform_emsc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L142) · [`n4m_transform_emsc_get_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L151) · [`n4m_transform_emsc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L147) · [`n4m_transform_emsc_reference_size`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L149) · [`n4m_transform_emsc_set_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L153) · [`n4m_transform_emsc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L144). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scatter import EMSC
```

Source signature: [`EMSC(degree: int = 2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L298).

**R (source-verified):** [`emsc_fit(X, degree = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preprocessing.R).

```r
library(n4m)
result <- emsc_fit(X)
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_emsc.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Martens, H. & Stark, E. (1991), *Extended multiplicative signal correction and spectral interference subtraction: new preprocessing methods for near infrared spectroscopy*, Journal of Pharmaceutical and Biomedical Analysis 9(8), 625–635, https://doi.org/10.1016/0731-7085(91)80188-F.

### Mathematical principle

Each spectrum x is regressed by least squares on the basis [r, 1, t, t², …, t^d], where r is the mean of the calibration rows, t is the channel index scaled to [-1, 1] and d is `degree`. With coefficients c, the corrected spectrum is (x − c₁ − Σ c_{k+1} t^k) / c₀: the constant and the polynomial terms are subtracted and the reference coefficient is divided out. The constant term is always part of the model, as in Martens and Stark.

### Appropriate uses

Correcting multiplicative scatter together with an additive offset and smooth baseline curvature while preserving the reference-shaped chemical contribution.

### Limits and validation

The polynomial basis can absorb broad analyte variation, and this implementation does not accept constituent or interferent spectra or channel weights. Fit the reference on training data only. Fit and reference import reject designs whose smallest singular value is at most the largest times the channel count times binary64 epsilon. A dependent reference leaves the divisor unidentified. Transform refuses a reference coefficient of magnitude at most binary64 epsilon. Methods releases before 1.7.0 omitted the constant term and differ from this definition.

### Implementation

`n4m.transform.scatter.EMSC` and the generic role use `n4m_transform_emsc_*`; the basis is factored once by Householder QR at fit time in `preprocessing/scatter/emsc.c`. Primary reference: R EMSC 0.9.4 (Liland), `EMSC::EMSC` with `EMSC::EMSC_model(calibration rows, degree)`, equivalent on the three campaign scenarios for degrees 1 to 5 (max abs difference 6.5e-11 within atol 1e-12 + rtol 1e-10). Secondary: the SciPy gelsd least-squares composition of the same basis (equivalent).

The ABI-2 implementation is the `n4m_transform_emsc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0731-7085(91)80188-F; https://CRAN.R-project.org/package=EMSC; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/emsc.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)