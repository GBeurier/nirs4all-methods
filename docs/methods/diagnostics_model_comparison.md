# `model_comparison` — n4m.stats.model_comparison

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.model_comparison` · _Catalog id_: `diagnostics.model_comparison`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ModelComparison(*, test='paired_t', test_train_ratio=0, zero_method='wilcox', method='auto', correction=False, mcnemar_method='exact', posthoc='none', control=-1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3001).

```python
from n4m.roles import ModelComparison

result = ModelComparison().run(scores)
```

scores holds one row per independent unit and two columns of paired scores.

**R (source-verified):** [`n4m_model_comparison(test = "paired_t", test_train_ratio = 0.0, zero_method = "wilcox", method = "auto", correction = FALSE, mcnemar_method = "exact", posthoc = "none", control = -1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1045).

```r
library(n4m)
spec <- n4m_model_comparison()
result <- n4m_run(spec, scores)
```

scores holds one row per independent unit and two columns of paired scores.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.model_comparison', scores);
```

scores holds one row per independent unit and two columns of paired scores.

**JavaScript / WASM (source-verified):** [`ModelComparison.run(scores)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3194).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ModelComparison().run(scores);
```

Use matrices with rows, cols and a row-major Float64Array named data. scores holds one row per independent unit and two columns of paired scores.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.model_comparison";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let p_value = result.scalar("p_value")?;
```

Represent matrices with n4m::MatrixRef. x holds one row per independent unit and two columns of paired scores.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test` | `enum` | `"paired_t"` | Choose paired_t (default), corrected_t, wilcoxon, mcnemar or friedman. Values are `paired_t`, `wilcoxon`, `corrected_t`, `mcnemar`, `friedman`. |
| `test_train_ratio` | `double` | `0.0` | Positive ratio of test rows to training rows for corrected_t. Minimum `0.0`. |
| `zero_method` | `enum` | `"wilcox"` | Drop zeros (wilcox), rank but omit them (pratt), or share their ranks (zsplit). Values are `wilcox`, `pratt`, `zsplit`. |
| `method` | `enum` | `"auto"` | Auto uses exact sign flips up to 50 pairs, or 13 with ties or zeros. Force exact up to 200 pairs or use asymptotic. Values are `auto`, `exact`, `asymptotic`. |
| `correction` | `bool` | `false` | Move the asymptotic signed rank statistic half a unit toward its null mean. |
| `mcnemar_method` | `enum` | `"exact"` | Choose exact, mid_p, corrected or uncorrected. Values are `exact`, `mid_p`, `corrected`, `uncorrected`. |
| `posthoc` | `enum` | `"none"` | Choose none, nemenyi or holm. The result pairs identify rows of adjusted_p_values. Values are `none`, `nemenyi`, `holm`. |
| `control` | `int` | `-1` | Zero-based control column for Holm. Minus one requests all pairs. Minimum `-1`. |

## Explanations

### Bibliographic source

Nadeau and Bengio (2003), [Inference for the Generalization Error](https://doi.org/10.1023/A:1024068626366). Demšar (2006), [Statistical Comparisons of Classifiers over Multiple Data Sets](https://www.jmlr.org/papers/v7/demsar06a.html).

### Mathematical principle

Return the statistic and two-sided p-value for paired tests. For Friedman, rank each row from smallest to largest with midranks, and report both the chi-square and Iman–Davenport F upper tails. Compare mean ranks after the omnibus test. Smaller ranks indicate smaller scores, which are preferable only for losses.

For $n$ pairs let $d_i=x_{i1}-x_{i2}$, with mean $\bar d$ and sample variance $s^2$.
The t statistic is $\bar d / [s\sqrt{1/n+q}]$ with $n-1$ degrees of freedom.
Use $q=0$ for independent pairs and $q=n_{test}/n_{train}$ for the Nadeau–Bengio correction.

Wilcoxon returns the smaller positive or negative rank sum of $|d_i|$. The exact null flips
each nonzero sign with equal probability. Otherwise standardize the positive sum about half
the rank total, with variance one quarter of the sum of squared random ranks. Pratt excludes
zero ranks from these moments. With zsplit, split their mass equally and include them in the variance.

For McNemar let $b,c$ be discordant counts and $m=b+c$. Double the lower binomial tail
at $\min(b,c)$ for $m$ fair trials and cap at one. Mid-p subtracts one point probability,
or half of it from one when $b=c$ ([Fagerland et al., 2013](https://doi.org/10.1186/1471-2288-13-91)).
The asymptotic statistic is $\max(0,|b-c|-h)^2/m$ on one degree of freedom, with $h=1$ for
continuity correction and zero otherwise.

For $k$ models let $R_j$ denote the mean rank of model $j$ and $t$ each tie group size across rows.
Divide $12n\sum_j(R_j-(k+1)/2)^2/[k(k+1)]$ by $1-\sum(t^3-t)/[n(k^3-k)]$
to get $Q$ with $k-1$ degrees of freedom. Compare $(n-1)Q/[n(k-1)-Q]$ to F with
$k-1$ and $(k-1)(n-1)$ degrees of freedom. For $z=|R_i-R_j|/\sqrt{k(k+1)/(6n)}$
use the infinite degrees of freedom studentized range tail at $\sqrt{2}z$ (Nemenyi), or
Holm's step-down adjustment of two-sided normal tails.

### Appropriate uses

Test differences between model scores measured on the same experimental units.

Supply one row per matched unit, one column per model. Compare two models by paired t for independent, approximately normal differences or Wilcoxon for symmetric differences. Folds sharing training rows are dependent. Use the approximate corrected t for repeated random splits with a common test to training size ratio. Use McNemar on two correctness indicators per independent case, and Friedman for three or more models on independent data sets. Predefine the control or family of contrasts before inspecting ranks.

### Limits and validation

Sixteen designs checked against SciPy, statsmodels and scikit-posthocs gave a largest absolute difference below 1.25 × 10⁻¹⁴. R stats also checks paired t, McNemar, Friedman and Holm. P-values depend on the sampling design and do not measure effect size.

### Implementation

Use two-sided probabilities for paired differences. Return adjusted comparisons in index order.

Compare [Nadeau and Bengio (2003)](https://doi.org/10.1023/A:1024068626366) and [Demšar (2006), Table 6](https://www.jmlr.org/papers/v7/demsar06a.html). The latter data contain ties. Midranks and the tie correction affect the omnibus statistic.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model_comparison.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/model_comparison_reference.py

## Qualification

The primary reference uses scipy.stats, statsmodels and scikit-posthocs (composed stock primitives).
Paired differences, overlapping resamples, binary correctness, independent blocks with ranks from Demsar Table 6. Sixteen designs including tied and zero signed ranks.

## Catalog note

One row per matched unit, one column per model. Choose the test according to the sampling design.


_See also_: [methods index](index.md).