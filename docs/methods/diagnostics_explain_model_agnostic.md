# `model_agnostic` — n4m.explain.model_agnostic

_Namespace_: **`n4m.explain`** · _Fully-qualified_: `n4m.explain.model_agnostic` · _Catalog id_: `diagnostics.explain.model_agnostic`

## API surface

**C ABI:** [`n4m_explain_options_init_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L123) · [`n4m_explain_session_create_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L128) · [`n4m_explain_session_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L136) · [`n4m_explain_session_info_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L141) · [`n4m_explain_session_next_batch_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L152) · [`n4m_explain_session_submit_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L160) · [`n4m_explain_session_result_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L168) · [`n4m_explain_groups_fixed_width_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L398) · [`n4m_explain_groups_from_ranges_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L412) · [`n4m_explain_summarize_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L423) · [`n4m_explain_session_set_gradient_step_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L83) · [`n4m_explain_session_gradients_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L84) · [`n4m_explain_perturb_rows_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L209) · [`n4m_explain_summarize_std_error_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L435) · [`n4m_explain_aggregate_profile_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L459) · [`n4m_explain_compare_profiles_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L476) · [`n4m_explain_default_group_width_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L315) · [`n4m_explain_groups_by_source_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L334) · [`n4m_explain_background_rows_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L348) · [`n4m_explain_affine_probes_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L364) · [`n4m_explain_affine_form_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L381). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`explain(predict_batch: Callable[[np.ndarray], ArrayLike], X: ArrayLike, *, background: ArrayLike | None = None, feature_group: ArrayLike | None = None, n_groups: int | None = None, method: str = 'permutation_shap', baseline: str = 'background', n_outputs: int | None = None, n_permutations: int = 10, n_coalitions: int = 0, lime_kernel_width: float = 0.0, lime_ridge: float = 1.0, max_batch_rows: int = 4096, seed: int = 0, progress: Callable[[int, int], None] | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/explain.py#L271).

```python
from n4m.explain import explain

result = explain(predict_batch, X, background=background)
```

Choose representative calibration spectra for background. Supply a function that predicts one response per spectrum.

**R (source-verified):** [`model_agnostic_shap(x, background, predict_batch, method = c("permutation_shap", "exact_shap", "kernel_shap"), baseline = c("background", "mean", "interpolate"), feature_group = NULL, n_outputs = 1L, n_permutations = 10L, n_coalitions = 0L, max_batch_rows = 4096L, seed = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/model_agnostic_shap.R).

```r
library(n4m)
result <- model_agnostic_shap(X, background, predict_batch)
```

Use training spectra as the background and a prediction function that returns one value per row.

**MATLAB / Octave (source-verified):** [`n4m.model_agnostic_shap(x, background, predict_batch, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/model_agnostic_shap.m).

```matlab
addpath('bindings/matlab');
result = n4m.model_agnostic_shap(X, background, predict_batch);
```

Use training spectra as the background and a prediction function that returns one value per row.

**JavaScript / WASM (source-verified):** [`explainModel({ X, background, predictBatch })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/explain.ts).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = await n4m.explainModel({ X, background, predictBatch });
```

Use matrices with rows, cols and a row-major Float64Array named data. Choose representative calibration spectra for background. Supply a function that predicts one response per spectrum. predictBatch receives the flattened rows, row count and feature count.

**Rust (source-verified):** [`n4m::explain::model_agnostic_shap`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/explain.rs).

```rust
use n4m::explain::model_agnostic_shap;
use n4m::Context;

let ctx = Context::new()?;
let result = model_agnostic_shap(
    &ctx, x, background, None, Default::default(),
    |batch| model.predict(&ctx, batch.as_ref()),
)?;
```

Use MatrixRef views for x and a representative calibration background, and a fitted single-output regressor.

### Parameters

This table gives the parameters of the Python function `explain`.

| Name | Type | Default |
|------|------|---------|
| `predict_batch` | `Callable[[np.ndarray], ArrayLike]` | `required` |
| `X` | `ArrayLike` | `required` |
| `background` | `ArrayLike \| None` | `None` |
| `feature_group` | `ArrayLike \| None` | `None` |
| `n_groups` | `int \| None` | `None` |
| `method` | `str` | `'permutation_shap'` |
| `baseline` | `str` | `'background'` |
| `n_outputs` | `int \| None` | `None` |
| `n_permutations` | `int` | `10` |
| `n_coalitions` | `int` | `0` |
| `lime_kernel_width` | `float` | `0.0` |
| `lime_ridge` | `float` | `1.0` |
| `max_batch_rows` | `int` | `4096` |
| `seed` | `int` | `0` |
| `progress` | `Callable[[int, int], None] \| None` | `None` |

| Parameter | Meaning |
|---|---|
| `predict_batch` (required) | Return one finite prediction per row or a matrix with one column per output. |
| `X` (required) | Supply one spectrum per row. |
| `background` | Supply reference rows with the same columns as `X` unless using interpolation. |
| `feature_group` | Give one zero-based group index per column, or omit it to explain features individually. |
| `n_groups` | Set the group count or let the largest index plus one determine it. |
| `method` (default `'permutation_shap'`) | Choose `permutation_shap`, `exact_shap` (up to 16 groups), `kernel_shap`, `lime` or `occlusion`. |
| `baseline` (default `'background'`) | Average predictions over `background` rows, fill with their column `mean` or `interpolate` between retained bands. |
| `n_outputs` | Set the output count or infer it by predicting the first row. |
| `n_permutations` (default `10`) | Each draw uses a random order and its reverse. |
| `n_coalitions` (default `0`) | Zero selects up to 2G + 2048 proper coalitions for Kernel SHAP with G groups, or 1000 masks for LIME. |
| `lime_kernel_width` (default `0.0`) | A nonpositive width selects 0.75 times the square root of the group count for LIME. |
| `lime_ridge` (default `1.0`) | Set the ridge penalty of the local LIME fit. |
| `max_batch_rows` (default `4096`) | Limit the number of rows sent in one prediction batch. |
| `seed` (default `0`) | Seed the random permutations or coalition draws. |
| `progress` | Optionally receive the completed and total counts. |

## Explanations

### Bibliographic source

Shapley (1953), A Value for n-Person Games, in Contributions to the Theory of Games II, Annals of Mathematics Studies 28, 307-317, https://doi.org/10.1515/9781400881970-018. Permutation sampling: Strumbelj and Kononenko (2014), Explaining prediction models and individual predictions with feature contributions, Knowledge and Information Systems 41(3), 647-665, https://doi.org/10.1007/s10115-013-0679-x; antithetic (forward/reverse) orders: Mitchell, Cooper, Frank and Holmes (2022), Sampling Permutations for Shapley Value Estimation, Journal of Machine Learning Research 23, https://www.jmlr.org/papers/v23/21-0439.html. Kernel SHAP: Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions, NeurIPS 30, https://arxiv.org/abs/1705.07874. LIME: Ribeiro, Singh and Guestrin (2016), "Why Should I Trust You?": Explaining the Predictions of Any Classifier, KDD, 1135-1144, https://doi.org/10.1145/2939672.2939778. Occlusion: Zeiler and Fergus (2014), Visualizing and Understanding Convolutional Networks, ECCV, LNCS 8689, 818-833, https://doi.org/10.1007/978-3-319-10590-1_53. Interventional value function: Janzing, Minorics and Bloebaum (2020), Feature relevance quantification in explainable AI: A causal problem, AISTATS, PMLR 108, 2907-2916, https://proceedings.mlr.press/v108/janzing20a.html.

### Mathematical principle

Feature groups partitioning the explained features are the players of a coalition game. The value v(S) is the host model output when the groups in S keep the explained row's values and absent groups take baseline values: each background row averaged over the background (interventional), the background column mean, or a straight-line bridge across each maximal run of absent contiguous groups. Exact SHAP enumerates all $2^G$ coalitions ($G\le 16$) with Shapley weights $|S|!(G-|S|-1)!/G!$. Permutation SHAP draws uniform group orders and averages the marginal contributions of each forward chain and its antithetic reverse chain; each chain telescopes from v(empty) to v(full), so the estimate is additive by construction and its standard error is $\mathrm{sd}/\sqrt{P}$ over P draws. Kernel SHAP solves the Shapley-kernel weighted least squares with the efficiency constraint eliminated exactly; it enumerates every proper coalition when the budget allows (then equal to exact SHAP) and otherwise samples coalition sizes proportionally to their kernel mass with complement pairing. LIME fits a weighted ridge surrogate of v(z) on binary group masks with an exponential kernel of the cosine distance to the all-present mask. Occlusion reports $f(x)-v(\text{all except } g)$.

### Appropriate uses

Explaining any fitted regressor or classifier output (prediction in original units, one class probability or a decision score) whose predictions the host can compute in batches with any backend, including Python, WebAssembly, ONNX or asynchronous workers. For NIR spectra, grouped explanations over contiguous wavelength windows or chemically informed bands with the interpolation baseline, exact SHAP for a handful of bands, and permutation SHAP with standard errors for larger group counts.

### Limits and validation

At the default of 10 permutations, intervals of plus or minus 1.96 standard errors covered the true contribution in 88% of cases in one simulation. Coverage was 83% with 5 permutations and 94% with 50. Use at least 50 for decisions and check stability. Sampled Kernel SHAP reports no standard error. In one six-group test the root mean square error fell from 0.41 with 10 coalitions to 0.04 with 40. LIME and occlusion need not sum to the prediction. Masking correlated bands can produce unrealistic spectra. The contributions describe the fitted model and depend on the chosen baseline.

### Implementation

Pass a function that predicts finite outputs for batches of perturbed rows. Python `explain` accepts exact, permutation and Kernel SHAP, LIME and occlusion. Local gradients are unavailable through this function. Exact SHAP evaluates every coalition for up to 16 groups.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_session.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/grouping.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_common.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_explain.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_explain.mjs; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/EXPLAIN.md; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/explain/explanation_v1.schema.json

## Qualification

Primary reference: SHAP ExactExplainer on the empirical background 0.51.0.
Native exact_shap with one player per feature and a fully retained empirical Independent masker, on dense, scalar prediction models with three or five features. Compare attribution, base value and predictions; predictor calls use the identical input and callable.

[Package source or manual](https://shap.readthedocs.io/en/stable/generated/shap.ExactExplainer.html)

SHAP values, base values and predictions.

Two cases, maximum absolute 1.33e-15 and relative 7.01e-15. The other native estimators have their own witnesses.
`benchmarks/cross_binding/tests/test_shap_exact_reference.py:test_stock_exact_explainer`

## Catalog note

The model predicts batches of perturbed spectra. Each coalition retains a subset of the feature groups.


_See also_: [methods index](index.md).