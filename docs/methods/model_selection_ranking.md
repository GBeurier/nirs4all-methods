# `rank` — n4m.ranking.rank

_Namespace_: **`n4m.ranking`** · _Fully-qualified_: `n4m.ranking.rank` · _Catalog id_: `model_selection.ranking`

## API surface

**C ABI:** [`n4m_ranking_options_init_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h#L37) · [`n4m_ranking_compute_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h#L57). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Ranking(*, method='average_rank', higher_is_better=False, tie_tolerance=0, initial_mean=25, k_factor=32, elo_scale=400, prior_sigma=8.333333333333334, beta=4.166666666666667, dynamics=0, draw_margin=0.740466587452148, regularization=1, convergence_tolerance=1e-08, max_iterations=10000)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3930).

```python
from n4m.roles import Ranking

result = Ranking().run(scores)
```

Use one row per comparison block and one column per candidate.

**R (source-verified):** [`n4m_ranking(method = "average_rank", higher_is_better = FALSE, tie_tolerance = 0.0, initial_mean = 25.0, k_factor = 32.0, elo_scale = 400.0, prior_sigma = 8.333333333333334, beta = 4.166666666666667, dynamics = 0.0, draw_margin = 0.740466587452148, regularization = 1.0, convergence_tolerance = 1e-08, max_iterations = 10000L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1211).

```r
library(n4m)
spec <- n4m_ranking()
result <- n4m_run(spec, scores)
```

Use one row per comparison block and one column per candidate.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('model_selection.ranking', scores);
```

Use one row per comparison block and one column per candidate.

**JavaScript / WASM (source-verified):** [`Ranking.run(scores)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4184).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Ranking().run(scores);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one row per comparison block and one column per candidate.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "model_selection.ranking";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let candidates = result.double_matrix("candidates")?;
```

Represent matrices with n4m::MatrixRef. x contains scores with comparison blocks as rows and candidates as columns.

**Python function:** [`rank(scores: ArrayLike, *, method: str = 'average_rank', present: ArrayLike | None = None, higher_is_better: bool = False, tie_tolerance: float = 0.0, **method_options: Any)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ranking.py#L65). Import it with `from n4m.ranking import rank`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"average_rank"` | Choose between descriptive ranks, paired rating updates and a fitted paired likelihood. Values are `average_rank`, `elo`, `bradley_terry`, `trueskill_1v1`, `weng_lin_bradley_terry`. |
| `higher_is_better` | `bool` | `false` | Set whether large or small reported scores win comparisons. |
| `tie_tolerance` | `double` | `0.0` | Maximum absolute score difference treated as a tied outcome. Minimum `0.0`. |
| `initial_mean` | `double` | `25.0` | Starting online skill rating before observing comparisons. |
| `k_factor` | `double` | `32.0` | Elo update magnitude. |
| `elo_scale` | `double` | `400.0` | Elo rating difference corresponding to a tenfold win-odds change. |
| `prior_sigma` | `double` | `8.333333333333334` | Initial uncertainty of a candidate skill rating. |
| `beta` | `double` | `4.166666666666667` | Scale of variation in individual outcomes around a latent skill. |
| `dynamics` | `double` | `0.0` | Additional skill standard deviation allowed per pairwise update. |
| `draw_margin` | `double` | `0.740466587452148` | Width control for the outcome interval interpreted as a draw. |
| `regularization` | `double` | `1.0` | Subtract half this value times the sum of squared ratings from the Bradley–Terry log likelihood. |
| `convergence_tolerance` | `double` | `1e-08` | Maximum absolute likelihood gradient at which to stop Bradley–Terry fitting. |
| `max_iterations` | `int` | `10000` | Cap on optimization steps for the paired likelihood. Minimum `1`. Maximum `1000000`. |

## Explanations

### Bibliographic source

Weng and Lin (2011), A Bayesian Approximation Method for Online Ranking, Journal of Machine Learning Research 12, 267-300: https://www.jmlr.org/papers/v12/weng11a.html. The two-player Gaussian moment update follows Microsoft's TrueSkill1 description: https://www.microsoft.com/en-us/research/project/trueskill-ranking-system/. Friedman's available complete-block approximation is independently documented at https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html.

### Mathematical principle

Rows are matched task/dataset/split comparison blocks; columns are arbitrary candidates. Only jointly present columns produce a pair outcome, with ties inside an absolute metric tolerance. Elo updates a rating by K times observed outcome minus its base-10 logistic win probability. Batch Bradley-Terry maximizes the pairwise logistic log likelihood minus half of `regularization` times the sum of squared ratings, with ties counted as half wins. TrueSkill1 applies the two-player truncated Gaussian mean/variance update; Weng-Lin applies Algorithm 1 to two singleton teams, with gamma_i=sigma_i/c. Available-case mean ranks average within-block tied ranks. For k candidates and N complete blocks, the Friedman statistic is $12\sum_j(R_j-N(k+1)/2)^2/[Nk(k+1)C]$, where R_j is a complete-block rank sum and $C=1-\sum(t^3-t)/[N(k^3-k)]$ is the tie correction. Its reported p-value is the chi-square upper tail with k-1 degrees of freedom.

### Appropriate uses

Descriptive comparison of pipelines or host-defined model, preprocessing, parameter and split candidates. Shared candidates connect incomplete dataset panels: A/B on one dataset and B/C on another can support a transitive connected rating without a direct A/C row. The host retains identities, matching policy and dependence assumptions.

### Limits and validation

This is not a causal component attribution or a TrueSkill2, team or multiplayer factor-graph implementation. Replaying all pairs from a multi-candidate block creates correlated evidence; Bayesian posterior SDs do not account for those correlations or repeated folds. Online ratings depend on supplied row/pair order. Global ranks are unavailable for disconnected graphs or nonconverged Bradley-Terry fits. Mean ranks use every observed block while Friedman uses complete blocks only; its asymptotic p-value requires independent blocks and adequate sample size. Fewer than two complete blocks/candidates or all complete-block ties make it unavailable.

### Implementation

The two matrices use the following column order. Each row of `candidates` corresponds to one input column. The single row of `summary` describes the whole comparison.

| Column (zero-based) | `candidates` | `summary` |
|---|---|---|
| 0 | Score | Blocks |
| 1 | Posterior SD for Bayesian ratings, otherwise NaN | Complete blocks |
| 2 | Mean within-block rank | Pair comparisons |
| 3 | Observations | Connected components |
| 4 | Matches | Tie-corrected Friedman statistic |
| 5 | Connected component index from zero | Degrees of freedom |
| 6 | Wins | Converged (1 for yes, 0 for no) |
| 7 | Ties | Iterations |
| 8 | Losses | Approximate Friedman p-value |
| 9 | Global rank | — |

With incomplete blocks the average-rank method reports descriptive mean ranks and leaves global ranks undefined. The qualification below covers mean ranks and the Friedman test.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ranking/ranking.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_ranking.py; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/ranking_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/ranking_contract.v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_ranking_fixtures.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_ranking.mjs

## Qualification

Primary reference: agricolae::friedman 1.3-7.
Complete minimization blocks with three or more candidates and a defined tie correction. Read average ranks in candidate order and select the tie-corrected chi-square outputs.

[Package source or manual](https://github.com/cran/agricolae/blob/1.3-7/R/friedman.R)

Mean ranks, Friedman chi-square statistic and p-value. Rating systems use separate procedures.

3 CLI fixtures passed (maximum absolute difference 4.37e-17, maximum relative difference 2.908e-08 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Comparable-block rankings: Elo, L2 batch Bradley-Terry, pairwise TrueSkill1, pairwise Weng-Lin Bradley-Terry, mean ranks and tie-corrected complete-block Friedman chi-square approximation. Explicit missingness, connectivity, convergence and posterior approximation warnings. Comparison blocks are rows and candidates are columns. The generic procedure accepts an optional zero-or-one presence matrix in X_target with the same shape. Without it every score must be present. It returns the native candidates and summary matrices in the order documented in ranking.h. Friedman inference uses only complete blocks.


_See also_: [methods index](index.md).