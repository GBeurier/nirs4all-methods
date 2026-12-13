# `transfer_metrics` — n4m.domain_adaptation.metrics.transfer_metrics

_Namespace_: **`n4m.domain_adaptation.metrics`** · _Fully-qualified_: `n4m.domain_adaptation.metrics.transfer_metrics` · _Catalog id_: `utilities.transfer_metrics`

## API surface

**C ABI (ABI 2):** [`n4m_domain_adaptation_transfer_metrics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L83) · [`n4m_domain_adaptation_transfer_metrics_compute_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L109). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.domain_adaptation.metrics import transfer_metrics`

**Signature:** [`transfer_metrics(X_source, X_target, n_components: int = 10, k_neighbors: int = 10, seed: int = 0, *, paired: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/metrics.py#L111)

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

### Parameters

| Name | Type | Default |
|---|---|---|
| `X_source` | `—` | `required` |
| `X_target` | `—` | `required` |
| `n_components` | `int` | `10` |
| `k_neighbors` | `int` | `10` |
| `seed` | `int` | `0` |
| `paired` | `bool` | `False` |

## Explanations

### Bibliographic source

Kornblith, Norouzi, Lee & Hinton (2019), *Similarity of Neural Network Representations Revisited*, PMLR 97, 3519–3529 ([ICML proceedings](https://proceedings.mlr.press/v97/kornblith19a.html)). Venna & Kaski (2001), ICANN, LNCS 2130, 485–491 ([DOI](https://doi.org/10.1007/3-540-44668-0_68)); Lee & Verleysen (2009), *Quality assessment of dimensionality reduction: Rank-based criteria*, Neurocomputing 72(7–9), 1431–1443 ([DOI](https://doi.org/10.1016/j.neucom.2008.12.017)).

### Mathematical principle

Declare equal, corresponding row order with `paired=true`. Linear CKA then compares the centered input representations. The separate-PCA covariance metric `covariance_similarity` also accepts unpaired domains. Trustworthiness compares the common-length prefix of the separately fitted PCA scores and requires `1 <= k_neighbors < min(n_source, n_target) / 2`.

### Appropriate uses

Comparing source and target representations around calibration transfer.

### Limits and validation

Unpaired and constant representations yield NaN for CKA. The SDK fits a common PCA space for several distances, including centroid distance. Native fits PCA separately. Spread subsampling depends on `seed`.

### Implementation

ABI 2.29 adds `n4m_domain_adaptation_transfer_metrics_compute_v2` and `n4m_transfer_metrics_v2_t`. The legacy layout retains its covariance value in the historical field. R exposes the paired flag through its transfer metrics procedure constructor. The authors' notebook and scikit-learn 1.9.1 agree with native CKA and trustworthiness on the three ten-row audit matrices. NumPy SVD covers the separate isometric subspace profile.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/transfer_metrics.c

## Qualification

No published implementation verified. The composite is qualified by an analytic witness. Published implementations cover individual metrics only.

## Catalog note

Declare paired rows explicitly with `paired=true`. Equal row counts and corresponding sample order are required. Linear CKA compares the centered input representations, including representations of different feature widths. A constant representation or an unpaired domain yields NaN for CKA.
`covariance_similarity` is the n4m covariance-based comparison on separately fitted PCA score matrices and also accepts unpaired domains.
Trustworthiness uses the standard rank penalty and requires `1 <= k_neighbors < min(n_source, n_target) / 2`. For unequal domain sizes it compares the common-length row prefixes of the separately fitted PCA scores.
The Python SDK uses common-space PCA for several distances (including centroid distance), whereas native fits PCA independently per domain. The older SDK covariance score and spread subsampling have separate semantics. The legacy C layout keeps its original covariance value in the historical field.


_See also_: [methods index](index.md).