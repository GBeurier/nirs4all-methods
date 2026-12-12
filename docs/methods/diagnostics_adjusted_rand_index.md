# `adjusted_rand_index` — n4m.metrics.clustering.adjusted_rand_index

_Namespace_: **`n4m.metrics.clustering`** · _Fully-qualified_: `n4m.metrics.clustering.adjusted_rand_index` · _Catalog id_: `diagnostics.adjusted_rand_index`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_adjusted_rand_index`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L243). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.diagnostics import adjusted_rand_index`

**Signature:** [`adjusted_rand_index(labels_a: ArrayLike, labels_b: ArrayLike)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L112)

**R (source-verified):** [`adjusted_rand_index(labels_a, labels_b)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostic_statistics.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`adjusted_rand_index(labels_a, labels_b)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/adjusted_rand_index.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `labels_a` | `ArrayLike` | `required` |
| `labels_b` | `ArrayLike` | `required` |

## Explanations

### Bibliographic source

Hubert & Arabie (1985), *Comparing partitions*, Journal of Classification 2, 193–218, https://doi.org/10.1007/BF01908075.

### Mathematical principle

From the contingency table $n_{ij}$ of two labelings with row sums $a_i$ and column sums $b_j$, $ARI=(\sum_{ij}\binom{n_{ij}}{2}-E)/(\tfrac12[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}]-E)$, with $E=\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}/\binom{n}{2}$. It is computed from pair-confusion counts, as scikit-learn `adjusted_rand_score`.

### Appropriate uses

Measuring the agreement of two clusterings of the same rows, for example HDBSCAN partitions on subsamples when assessing cluster stability.

### Limits and validation

Every label value, including -1, is an ordinary class: callers must filter noise first. The result is NaN for fewer than two rows or for identical trivial partitions (one class or all singletons). The generic role's `trivial_partition='perfect_match'` option uses the scikit-learn 1.9.1 convention of returning 1.0. All matched comparisons are exact. ARI can be negative. The R numeric interface accepts integer labels from −2⁵³ to 2⁵³. The binding agrees with C++ inside that range and rejects labels outside it before computing ARI. The C ABI accepts the full signed 64-bit range.

### Implementation

The ABI-2 symbol `n4m_preflight_adjusted_rand_index` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `preflightAdjustedRandIndex`. scikit-learn 1.9.1 reference values are pinned in `cpp/tests/test_hdbscan.cpp`.

### Sources and provenance

https://doi.org/10.1007/BF01908075; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_hdbscan.cpp

## Catalog note

Hubert-Arabie adjusted Rand index for int64 labels, computed using exact pair counts before division. Identical single-cluster and all-singleton partitions have a zero adjusted denominator. The native default returns NaN for these or fewer than two observations; trivial_partition=perfect_match uses the scikit-learn convention of returning 1. The dedicated C entry point uses the native convention.


_See also_: [methods index](index.md).