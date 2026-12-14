# `repeatability` — n4m.metrics.preflight.repeatability

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.repeatability` · _Catalog id_: `diagnostics.preflight_repeatability`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_repeatability_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L121). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.preflight import repeatability`

**Signature:** [`repeatability(x: ArrayLike, groups: ArrayLike, *, valid_mask: ArrayLike | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L143)

**R (source-verified):** [`preflight_repeatability(x, groups, valid_mask = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preflight.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`preflight_repeatability(x, groups, valid_mask)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/preflight_repeatability.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `x` | `ArrayLike` | `required` |
| `groups` | `ArrayLike` | `required` |
| `valid_mask` | `ArrayLike \| None` | `None` |

## Explanations

### Bibliographic source

Shrout and Fleiss (1979), Intraclass correlations. https://doi.org/10.1037/0033-2909.86.2.420

### Mathematical principle

Pool within-group squared deviations using the residual degrees of freedom and report the intraclass correlation for balanced complete groups. For $r$ repeats and between and within mean squares $B,W$, the intraclass correlation is $(B-W)/(B+(r-1)W)$.

### Appropriate uses

Assess repeated acquisitions at each wavelength before averaging replicates.

### Limits and validation

Incomplete or unbalanced groups can make the correlation unavailable. Inspect the per-band status and complete-group counts.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Measure within-sample scatter separately from variability between physical samples.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

No published implementation verified. The independent Preflight profile in bindings/python/tests/test_catalog_preflight_references.py checks the full Spectral repeatability output by composition.

Identical replicates with distinct group means give pooled within-group SD zero and ICC one. This checks the repeatability component of the preflight protocol.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_identical_replicates_have_unit_icc`

## Catalog note

Generic procedure for n4m_preflight_repeatability_compute.


_See also_: [methods index](index.md).