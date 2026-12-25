# `classification_metrics` — n4m.metrics.scoring.classification_metrics

_Namespace_: **`n4m.metrics.scoring`** · _Fully-qualified_: `n4m.metrics.scoring.classification_metrics` · _Catalog id_: `diagnostics.classification_metrics`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ClassificationMetrics(*, prediction_kind='labels')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2629).

```python
from n4m.roles import ClassificationMetrics

result = ClassificationMetrics().run(predicted_codes, observed_codes)
```

Use one column of held-out integer predictions with observed codes in the same row order.

**R (source-verified):** [`n4m_classification_metrics(prediction_kind = "labels")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L949).

```r
library(n4m)
spec <- n4m_classification_metrics()
result <- n4m_run(spec, predicted, y = observed)
```

Pair a column of held-out integer codes with observed codes in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.classification_metrics', predicted, struct(), [], observed);
```

Pair a column of held-out integer codes with observed codes in the same row order.

**JavaScript / WASM (source-verified):** [`ClassificationMetrics.run(predicted_codes, observed_codes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2805).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ClassificationMetrics().run(predicted_codes, observed_codes);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one column of held-out integer predictions with observed codes in the same row order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.classification_metrics";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let accuracy = result.scalar("accuracy")?;
let f1_macro = result.scalar("f1_macro")?;
```

Represent matrices with n4m::MatrixRef. x contains one column of held-out class codes aligned with the observed codes in y. y holds the corresponding measured responses.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `prediction_kind` | `enum` | `"labels"` | Select labels for hard class codes, binary_scores for one raw ranking column, or probabilities for one binary probability column or multiple ordered class columns. Values are `labels`, `binary_scores`, `probabilities`. |

## Explanations

### Bibliographic source

Cohen (1960), A coefficient of agreement for nominal scales, https://doi.org/10.1177/001316446002000104. Gorodkin (2004), Comparing two K-category assignments by a K-category correlation coefficient, https://doi.org/10.1016/j.compbiolchem.2004.09.006.

### Mathematical principle

For hard labels, count observed, predicted and correct rows for each class in the union of both series. Micro precision, recall and F1 equal accuracy. Macro averages weight each label equally. Weighted averages use observed support, and balanced accuracy averages recall over observed labels only. Binary ROC AUC counts correctly ranked positive-negative pairs, with half credit for ties. Multiclass probability AUC averages one-vs-rest AUC weighted by observed support and omits unobserved classes. Log loss averages the negative natural logarithm of the true-class probability, clipped to binary64 epsilon and one minus epsilon.

### Appropriate uses

Use `prediction_kind="labels"` (the default) for aligned hard class codes, including sparse integers from 0 through $2^{53}-1$. Use `binary_scores` for one column of finite raw scores with observed labels 0 and 1. Class 1 is positive. Use `probabilities` for one column of class 1 probabilities or ordered columns for observed codes 0 through K−1. For a two-column probability matrix the last column is positive.

### Limits and validation

Zero denominators give zero for per-class ratios and multiclass Matthews correlation. Cohen's kappa is NaN when the two columns agree on a single label. Binary specificity uses the lower code as the negative class. It returns 0 if the union has exactly two classes and the lower code has no observed support, and NaN if the union has any other size. ROC AUC is NaN with only one observed class. Probabilities lie in [0, 1] and rows with multiple columns must sum to 1 within 3.45e-4. The caller chooses any threshold, argmax or tie policy for converting scores to hard labels.

### Implementation

The generic procedure `diagnostics.classification_metrics` takes predictions as `X` and observed codes as `y`. The output is 17 named scalars in `labels` mode, `roc_auc` in `binary_scores` mode, and `roc_auc` and `log_loss` in `probabilities` mode. In Python, import `ClassificationMetrics` from `n4m.roles` and call `ClassificationMetrics(prediction_kind="probabilities").run(X, y)` for probability inputs. The C entry point is [`n4m_procedure_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h).

### Sources and provenance

https://doi.org/10.1177/001316446002000104; https://doi.org/10.1016/j.compbiolchem.2004.09.006; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/classification_metrics.cpp

## Qualification

Primary reference: sklearn.metrics (classification) 1.9.1.
Unweighted class codes with labels equal to the union of both columns and zero_division=0. Binary scores and class probabilities with every class observed. The multiclass ROC AUC is one-vs-rest and weighted by support. The specificity of a class is recall_score of all the other classes together.

[Package source or manual](https://scikit-learn.org/stable/api/sklearn.metrics.html)

- Secondary: yardstick (classification) 1.5.0 (`equivalent-on-domain`). Every class occurs in both columns. ROC AUC, log loss, accuracy, kappa, MCC, and the macro, micro and weighted precision, recall, F1 and specificity. The balanced accuracy of yardstick also averages the specificity, and the package has no Jaccard index and no Hamming loss.

Every output with scikit-learn. ROC AUC, log loss and the label outputs of the same definition with yardstick.

Elementwise budget 1e-12 + 1e-10 x |reference|. Maximum absolute difference 2.23e-16.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`

## Catalog note

Unweighted single-label metrics. prediction_kind declares what X holds and is never inferred. With labels, the default, X is one column of predicted class codes and y one column of observed codes, both integers in [0, 2^53 - 1]. Codes may be sparse; time is O(n log k) and memory O(k) for k distinct labels. Labels are the union of both series. Macro outputs average over that union and weighted outputs use the observed support. Zero denominators give 0, following the scikit-learn zero_division=0 convention. Balanced accuracy averages recall over observed labels only. Micro precision, recall and F1 equal accuracy. The Matthews coefficient is the multiclass R_K form, with 0 for a zero denominator. Cohen kappa is NaN when both series hold the same single label. specificity_binary takes the lowest of exactly two labels as negative, returns zero if that label has no observed support and is NaN for any other label count. specificity_macro averages one-vs-rest specificity, with 0 for a label that covers every observed row. With binary_scores, X is one column of finite raw scores of any sign and y holds codes 0 or 1. The only output is roc_auc, with class 1 positive and average ranks for ties. With probabilities, X is one column holding the probability of class 1, or K >= 2 columns for classes 0 to K-1 in that order. Values must lie in [0, 1] and each row of K columns must sum to 1 within 3.45e-4, including rows widened from float32. The multiclass ROC AUC of scikit-learn has a stricter limit and refuses some rows that are accepted here. Rows are never normalized. The outputs are roc_auc and log_loss. With two classes the last class is positive. With more, roc_auc averages one-vs-rest AUC weighted by observed support and omits unobserved classes. roc_auc is NaN when only one class is observed. log_loss is the mean negative natural logarithm of the true-class probability, clipped to [e, 1 - e] with e = 2^-52, the scikit-learn float64 convention. Inputs are float64. No threshold is applied: hard-label metrics require labels chosen by the caller.


_See also_: [methods index](index.md).