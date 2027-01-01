# Native forest functional ANOVA

`n4m_fanova_fit_v1` fits a fresh bootstrap regression forest to a finite design
and scalar response. It reports descriptive surrogate variance fractions under
an explicitly supplied independent uniform product measure. Each continuous
feature has a finite increasing interval. Each categorical feature has K exact
integer codes, 0 through K-1, all assigned probability 1/K, including categories
absent from the observed sample. Bounds and category cardinality are part of the
scientific question, rather than inferred empirical weights.

For each tree t, let its response surface be f_t and its variance under that
measure be V_t. The main variance for feature j is
`Var(E[f_t | x_j])`. The pair variance for j,k is
`Var(E[f_t | x_j,x_k]) - V_j - V_k`. The adapter enumerates each tree's split
intervals and integrates the piecewise constant conditional means at interval
midpoints, weighted by interval length. It enumerates every category for
categorical axes. These are exact tree integrals, with floating-point roundoff;
they are not Monte Carlo estimates.

Each informative tree's component variance is divided by that tree's own total
variance before averaging. Constant trees are excluded and counted. The reported
sample SD measures variation between these normalized tree fractions; it is not
a confidence interval, standard error, or observation sampling uncertainty.
With one informative tree its SD is unavailable. A remainder reports the mean
fraction left after the requested main effects or main and pair effects; higher
interactions are not silently assigned to the reported pairs. This decomposition
differs from decomposing the ensemble mean surface, whose variance also contains
cross-tree covariances.

Constant responses and forests without informative trees return explicit
statistical refusal states and NaN effect buffers. Numerical violations of the
variance decomposition also withhold all effects. Technical failures, including
exhausting the exact marginal query budget, leave all caller outputs unchanged.
The caller must inspect fit state as well as the technical return status.

Training RMSE describes fit to the supplied observations. Optional validation
data yield RMSE and R-squared; validation R-squared is unavailable for constant
validation responses. No holdout, independence, generalization or causal claim
is inferred. For conditional parameter spaces or correlated inputs, an
independent product measure can include unsupported combinations and extrapolate
far from the observed design. The host must assess that limitation and surrogate
adequacy before interpreting attribution.

Resource limits are 8192 observations, 32 features, 128 trees, depth 12, and up to
10 million marginal queries, with a default budget of one million queries. The defaults are 32 trees,
depth 8, at least two samples per leaf, seed 0 and interactions up to order 2.
Continuous
coordinates are mapped to unit intervals using the declared domains, and y is
centered and range scaled internally. These affine transformations preserve the
variance fractions. Variance is reported in squared response units. Extreme cases outside representable output ranges
are statistically refused.

The backend is optional and disabled by default. Its unavailable stub retains
the versioned public C symbols and returns `N4M_ERR_BACKEND_UNAVAILABLE`, without
silently substituting another estimator. Source and license provenance are in
`cpp/backends/rfr/README.md`. The formulas follow Hutter, Hoos and Leyton-Brown
(2014), [An Efficient Approach for Assessing Hyperparameter Importance](https://proceedings.mlr.press/v32/hutter14.html),
ICML, pages 754–762. No code from the separately licensed Python `fanova`
package is used.

Targeted qualification uses `n4m_fanova_tests` against the actual shared C ABI
and `n4m_fanova_kernel_tests` for rapid execution of those same production
sources. Cases cover additive continuous functions, a categorical XOR interaction,
categorical uniform-domain variance, constant response refusal, held-out metrics,
strided views, seed reproducibility, repeated fits, invalid input atomicity and
query-budget refusal.

The independent reference is the authors' Python package
([automl/fanova](https://github.com/automl/fanova), `fanova.fANOVA` on a `pyrfr`
fANOVA forest), run unmodified at pinned versions from an optional target
directory (`N4M_FANOVA_REFERENCE_DIR`, built from
`parity/environments/fanova-references.lock`). It trains its own forest and applies its own
`quantify_importance`, so it tests training as well as integration. Both sides
receive the same complete 2×3×2 categorical factorial with 128 replicates per
cell, 16 trees, every row and feature per tree, minimum leaf size 1 and maximum
depth 8, and are compared to 2e-12 with an exact informative-tree count. The
catalog profile is `stock_fanova_forest_v1`.

The two forests can use different random draws. For a bootstrap sample
of 1,536 rows, the probability of missing a specified cell is
`(11/12)^1536`. The probability of missing any cell is at most
`12 (11/12)^1536` per tree. Even with complete coverage, the splits
must resolve the response surface. Check predictions on the complete
grid before comparing variance components.

The NumPy finite factorial integration of the planted surface
(`uniform_factorial_integration_v1`, an analytic check) trains no forest.
Replication and held-out grid predictions check that the fitted trees retain the
planted response before their variance components are compared.

The C++ standard
specifies the `std::mt19937_64` engine, but not its distributions or
`std::shuffle`. n4m therefore specifies every draw in
`cpp/src/core/component_analysis/fanova_random.hpp`:

- Bootstrap rows and Fisher–Yates feature shuffles use integers in [0, n).
  Words below 2^64 mod n are rejected, then x mod n is used.
- Split points use the top 53 bits times 2^-53.
- Unobserved categories are assigned left when that uniform value is below 1/2.

Ties sort and partition stably, from ascending row index and category code.
The adapter computes in binary64 without FMA contraction or `long double`.
Moments use the corrected two-pass algorithm, and squares are products. See
`cpp/backends/rfr/README.md`, patches 4–6. An independent Python oracle
(`benchmarks/cross_binding/qualification_drivers/fanova_draw_oracle.py`)
fixes the draw sequence. The seeded case in `n4m_fanova_tests` checks a particular fit.
Earlier implementations using standard library distributions could give
different trees across toolchains for the same seed.

The seed is a `uint64`. Use an integer in the range 0 to 2⁶⁴ − 1 in Python. npm takes a safe-integer
`number` or a `bigint`, which keeps seeds above 2^53 exact; the result `options`
echo such a value as its decimal string, and a safe value as a `number`. The
pair array is symmetric with a NaN diagonal, so the Python and npm results list
each unordered pair once, as `indices: [i, j]` with i < j.
