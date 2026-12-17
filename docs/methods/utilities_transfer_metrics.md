# `transfer_metrics` — n4m.domain_adaptation.metrics.transfer_metrics

_Namespace_: **`n4m.domain_adaptation.metrics`** · _Fully-qualified_: `n4m.domain_adaptation.metrics.transfer_metrics` · _Catalog id_: `utilities.transfer_metrics`

## API surface

**C ABI (ABI 2):** [`n4m_domain_adaptation_transfer_metrics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L85) · [`n4m_domain_adaptation_transfer_metrics_compute_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L111). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.domain_adaptation.metrics import transfer_metrics`

**Signature:** [`transfer_metrics(X_source, X_target, n_components: int = 10, k_neighbors: int = 10, seed: int = 0, *, paired: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/metrics.py#L111)

**R** · [Usage example](https://methods.nirs4all.org/methods/utilities_transfer_metrics.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2143)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/utilities_transfer_metrics.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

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

Unpaired and constant representations yield NaN for CKA. Centroid and spread use a single PCA fitted on the stacked domains. A shared origin preserves mean shifts along the retained axes. Align features first. Unequal widths yield NaN for both distances. Spread subsampling depends on `seed`. Set `compute_trust=false` in the procedure to omit trustworthiness.

### Implementation

ABI 2.29 adds `n4m_domain_adaptation_transfer_metrics_compute_v2` and `n4m_transfer_metrics_v2_t`. The legacy layout retains its covariance value in the historical field. R exposes the paired flag through its transfer metrics procedure constructor. The authors' notebook and scikit-learn 1.9.1 agree with native CKA and trustworthiness on the three ten-row audit matrices. NumPy SVD covers the separate isometric subspace profile.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/transfer_metrics.c

## Catalog note

Declare paired rows explicitly with `paired=true`. Equal row counts and corresponding sample order are required. Linear CKA compares the centered input representations, including representations of different feature widths. A constant representation or an unpaired domain yields NaN for CKA.
`covariance_similarity` is the n4m covariance-based comparison on separately fitted PCA score matrices and also accepts unpaired domains.
Trustworthiness uses the standard rank penalty and requires `1 <= k_neighbors < min(n_source, n_target) / 2`. For unequal domain sizes it compares the common-length row prefixes of the separately fitted PCA scores.
Centroid and spread use one PCA on the stacked observations, with a common mean and axes. Align features before calling. Both distances are NaN for unequal widths. Spread subsampling uses the native seed convention. The legacy C layout keeps its original covariance value in the historical field.
Set compute_trust=false in the generic procedure to omit the neighborhood calculation and result.


_See also_: [methods index](index.md).