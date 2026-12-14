# `factor_association` — n4m.metrics.preflight.factor_association

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.factor_association` · _Catalog id_: `diagnostics.preflight_factor_association`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_factor_association`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L449). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.preflight import factor_association`

**Signature:** [`factor_association(target: ArrayLike, groups: ArrayLike, *, categorical: bool = False, permutations: int = 0, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L373)

**R (source-verified):** [`preflight_factor_association(codes, targets, categorical = FALSE, permutations = 0L, seed = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preflight.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`preflight_factor_association(codes, targets, categorical, permutations, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/preflight_factor_association.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `target` | `ArrayLike` | `required` |
| `groups` | `ArrayLike` | `required` |
| `categorical` | `bool` | `False` |
| `permutations` | `int` | `0` |
| `seed` | `int` | `0` |

## Explanations

### Bibliographic source

Good (2005), Permutation, Parametric, and Bootstrap Tests of Hypotheses. https://doi.org/10.1007/b138696.

### Mathematical principle

Compare between-level and total variation for a continuous response or compare observed and expected contingency counts for a categorical response. For a continuous target, $\eta^2=SS_{between}/SS_{total}$. For a contingency table with $r$ rows and $c$ columns, $V=\sqrt{\chi^2/(n\min(r-1,c-1))}$.

### Appropriate uses

Screen acquisition batches or instrument identifiers for possible confounding before splitting a calibration population.

### Limits and validation

Unrestricted permutations require exchangeable units. Repeated scans of one physical specimen violate that assumption.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Quantify association between a categorical factor and the measured response.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

No published implementation verified. The independent Preflight profile in bindings/python/tests/test_catalog_preflight_references.py checks the full Factor association output by composition.

## Catalog note

Generic procedure for n4m_preflight_factor_association.


_See also_: [methods index](index.md).