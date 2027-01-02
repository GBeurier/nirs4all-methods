# `paired_relative_gain` — n4m.ranking.paired_relative_gain

_Namespace_: **`n4m.ranking`** · _Fully-qualified_: `n4m.ranking.paired_relative_gain` · _Catalog id_: `model_selection.relative_gain`

## API surface

**C ABI:** [`n4m_ranking_relative_gain_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h#L73). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RelativeGain()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4149).

```python
from n4m.roles import RelativeGain

result = RelativeGain().run(losses)
```

The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.

**R (source-verified):** [`n4m_relative_gain()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1245).

```r
library(n4m)
spec <- n4m_relative_gain()
result <- n4m_run(spec, loss_pairs)
```

The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('model_selection.relative_gain', loss_pairs);
```

The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.

**JavaScript / WASM (source-verified):** [`RelativeGain.run(losses)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4329).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.RelativeGain().run(losses);
```

Use matrices with rows, cols and a row-major Float64Array named data. The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "model_selection.relative_gain";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let mean_gain = result.scalar("mean_gain")?;
let pooled_gain = result.scalar("pooled_gain")?;
```

Represent matrices with n4m::MatrixRef. The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.

**Python function:** [`paired_relative_gain(baseline: ArrayLike, candidate: ArrayLike, *, present: ArrayLike | None = None, variances: ArrayLike | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ranking.py#L214). Import it with `from n4m.ranking import paired_relative_gain`. It has the parameters of this signature and not those of the table.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

DerSimonian and Laird (1986), Meta-analysis in clinical trials, Controlled Clinical Trials 7, 177-188, https://doi.org/10.1016/0197-2456(86)90046-2. The inverse-variance random-effects assumptions and heterogeneity quantities are described in the Cochrane Handbook, Chapter 10: https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-10.

### Mathematical principle

For each explicitly present pair of strictly positive losses, define the relative improvement $e_i=(b_i-c_i)/b_i$. The arithmetic mean and sample SD describe the paired effects. Optional caller-supplied sampling variances v_i define fixed weights w_i=1/v_i and $Q=\sum_i w_i(e_i-\bar e_w)^2$. For m studies, the DerSimonian-Laird estimate is $\tau^2=\max(0,(Q-m+1)/(\sum w_i-\sum w_i^2/\sum w_i))$. The pooled effect uses random-effects weights $u_i=1/(v_i+\tau^2)$, with standard error $1/\sqrt{\sum u_i}$. I-squared is the nonnegative fraction (Q-m+1)/Q when Q is positive, otherwise zero.

### Appropriate uses

Comparing a declared baseline and candidate through matched positive losses; optionally synthesizing independent study-level relative effects when their sampling variances, including paired covariance, are supplied in the same relative-effect units.

### Limits and validation

Losses must be finite and strictly positive on present rows. Raw-loss variances and fold spread are not valid substitutes for relative-effect sampling variances. Repeated or overlapping folds do not become independent studies by passing a variance vector. The sample SD is descriptive dispersion, not a standard error. Without variances or with fewer than two effects, pooled effect, SE, tau-squared, Q and I-squared are unavailable; no confidence interval is fabricated. Finite extremes outside representable intermediate or output ranges are explicitly refused rather than silently discarding positive weights.

### Implementation

The same dependency-free native ranking kernel supplies the n4m_ranking_relative_gain_v1 caller-buffer C ABI and Python paired_relative_gain wrapper. Explicit 0/1 masks control absence; core validation checks positive losses and supplied variances. Positive prefix cross-products evaluate the DL denominator in linear time without subtractive cancellation, and scaled/extended intermediates retain supported variance ranges. Standardized residuals and separately square-rooted SE factors avoid avoidable underflow. Tests use exact rational DL examples, dominant-weight and subnormal-variance counterexamples, and actual WASM C ABI execution.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ranking/ranking.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_ranking.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_ranking.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_ranking.mjs; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/RANKING.md

## Qualification

Primary reference: statsmodels.stats.meta_analysis.combine_effects(method_re='dl') 0.14.6.
Partial output with caller-supplied sampling variances: pooled_gain (mean_effect_re), standard_error (sd_eff_w_re), tau_squared, q and i_squared for the per-pair relative effects (baseline - candidate)/baseline. mean_gain and sample_sd are NumPy moments of the same effects.

Paired gains [0.5,0.25,0] have mean and sample SD 0.25. Statsmodels covers pooling of supplied effects on the positive tau² domain.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_ranking.py:test_relative_gain_variance_units_and_dl_reference`

## Catalog note

Paired strictly-positive loss relative gains and optional DerSimonian-Laird random effects, only with caller-supplied sampling variances of the relative effects. No fold-derived uncertainty. The generic procedure reads baseline loss and candidate loss from the first two X columns. An optional third column holds the caller-supplied sampling variance of the relative effect. The optional labels operand is a zero-or-one presence mask aligned to sample IDs.


_See also_: [methods index](index.md).