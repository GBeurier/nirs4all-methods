# `pp_epo` — External parameter orthogonalization (EPO)

_Group_: **Feature extraction** · _C ABI_: `n4m_domain_adaptation_epo_*`

## Description

External Parameter Orthogonalisation (Roger et al. 2003).

<details>
<summary>Full binding docstring</summary>

```text
External Parameter Orthogonalisation (Roger et al. 2003).

``transform`` removes the ``n_components`` leading principal directions of
a difference matrix D from every row; new rows need no external parameter.
``fit(X, groups=...)`` builds D from rows of the same sample under several
external conditions (X minus its group means), ``fit(X, differences=D)``
takes D directly (rows of difference spectra); ``fit(X, d)`` uses the
single regression direction of X on the measured parameter ``d``
(``n_components`` must then be 1).
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `scale` | `bool` | `True` |
| `n_components` | `int` | `1` |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_epo_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L32) · [`n4m_domain_adaptation_epo_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L33) · [`n4m_domain_adaptation_epo_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L34) · [`n4m_domain_adaptation_epo_fit_differences`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L55) · [`n4m_domain_adaptation_epo_fit_groups`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L50) · [`n4m_domain_adaptation_epo_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L45) · [`n4m_domain_adaptation_epo_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L48) · [`n4m_domain_adaptation_epo_n_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L59) · [`n4m_domain_adaptation_epo_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L37) · [`n4m_domain_adaptation_epo_transform_with_d`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.domain_adaptation.orthogonalization import epo
```

Source signature: [`epo(X, d = None, scale: bool = True, *, groups = None, n_components: int = 1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L9684).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Roger, Chauchard & Bellon-Maurel (2003), *EPO-PLS external parameter orthogonalisation of PLS application to temperature-independent measurement of sugar content of intact fruits*, Chemometrics and Intelligent Laboratory Systems 66, 191–204, https://doi.org/10.1016/S0169-7439(03)00051-0.

### Mathematical principle

EPO estimates the leading right singular vectors $P$ of a nuisance difference matrix $D$ and applies $(X-m)(I-PP^T)+m$. Here $m$ is the calibration mean when `scale` is enabled and zero otherwise. Groups mode forms $D$ by subtracting each sample's group mean from its repeated spectra. Regression mode estimates a single direction from the regression of X on a measured external parameter.

### Appropriate uses

Removing measured instrument, temperature, moisture, or batch variation before a calibration is fitted.

### Limits and validation

The nuisance experiment must span unwanted variation without confounding analyte signal. Removing too many components deletes predictive information; EPO is stateful and must be fit within validation folds.

### Implementation

The generic role accepts `differences='groups'` with group codes and optional `y`. Regression mode requires `y` and takes the measured values from `external_parameter` when supplied or a univariate `y` otherwise. The Python handle also accepts an explicit difference matrix. New rows use the fitted projection, including when a regression transform receives `external_parameter`.

The ABI-2 implementation is the `n4m_domain_adaptation_epo_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/S0169-7439(03)00051-0; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/epo.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)