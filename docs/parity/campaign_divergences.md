# Reference campaign divergences

The campaign preserves a failure when any recorded output exceeds its declared budget. The maximum absolute difference and the worst budget score can occur on different samples. The table uses the **maximum absolute difference over the failed fields**, before normalization. The linked observations identify which operand and field produced each failure.

| Method | Failed comparisons | Worst budget score | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| [AOM Linear Ridge Stack](#aom-linear-ridge-stack) | 20 | 68.84 | 1.41e-10 |
| [Kernel PLS](#kernel-pls) | 8 | 42.72 | 1.11e-9 |
| [PLS GLM](#pls-glm) | 4 | 30.44 | 6.57e-9 |
| [Q Residuals](#q-residuals) | 6 | 15.15 | 2.48e-8 |
| [GPR PLS](#gpr-pls) | 16 | 6.06 | 5.83e-9 |
| [OnPLS](#onpls) | 2 | 5.76 | 2.45e-11 |
| [MomentStack](#momentstack) | 10 | 1.85 | 1.57e-11 |

The published comparison fields, values and budgets were recomputed from the archived output arrays. For every failed prediction row in the table, the RMS check passes and the worst elementwise check fails. The maximum RMS-to-budget ratio across those rows is 0.0796. These observations quantify the discrepancy in the tested operation. Each method below identifies which conclusions the evidence supports.

## Candidate replay

The table and the run details describe the archived campaign; its verdicts are unchanged. The [candidate replay receipt](campaign-failure-replay.json) executes again, on the same fixtures, sample identities and folds, every operand of the failed comparisons that runs locally. The candidate is an isolated `dev-release` build of source revision `5cea3903`: the library with SHA-256 `e5df0ff3…`, which embeds that revision, and the `n4m_standalone_role_runner` from the same build. The replay ran at source revision `414d9b13`, whose C++ sources are unchanged:

- Python operands run through the public SDK fixture drivers.
- Each R scope runs its archived three-arm job in `cli` and `sdk` modes. The R binding arm (`n4m · R`) fits the role through the R package. The C++ controller arm (`n4m C++`) sends the same role from an R controller to the candidate role runner, which must report the candidate revision and library. The R reference arm is unchanged. The `sdk` mode loads the archived nirs4all R 0.8.0 package from `$campaign_root/r-sdk-local-lib`. The receipt keys every operand by its archived run id, and the R binding and the C++ controller produce identical digests in every R scope.
- The Python stack estimators run both directly and through `nirs4all.run` on the DAG-ML engine.

Every operand whose implementation did not change reproduces its archived output digest. Every changed operand produces a new digest. The campaign comparator scores each candidate pair under the archived metric.

| Method | Correction | Candidate comparisons | Worst candidate score |
| --- | --- | ---: | ---: |
| AOM Linear Ridge Stack | Python binding delegates to Methods roles | 4 pass | 0 |
| Kernel PLS | Saturated sigmoid Gram precision in C++ | 4 pass, 4 fail | 25.59 |
| PLS GLM | IRLS follows `glm.fit` as plsRglm runs it | 4 pass | 1.57e-5 |
| Q Residuals | Refined normal quantile in C++ | 3 pass | 2.38e-5 |
| GPR PLS | Reference without sklearn's default jitter | 8 pass | 0.0112 |
| OnPLS | Reference PCA loops converge like n4m | 1 pass | 0.0966 |
| MomentStack | Python binding delegates to Methods roles | 2 pass | 0 |

The receipt lists the 36 comparisons that were not executed with the candidate. These are the 12 CLI routes of GPR PLS, Q Residuals and OnPLS, and the 24 BLAS, OpenMP and CUDA Python builds of the stacks. The stacks are compared with the archived C++ composition using the same Methods roles. A new cross-binding campaign must measure every route of the candidate.

Reproduce the receipt inside the pinned qualification environment. The pinned virtual environment lacks `six`, which the OnPLS reference imports. Its nirs4all package also needs the Core Python sources for the DAG-ML engine. Build the candidate in a separate directory so that the library embeds its source revision. The role runner is a benchmark target.

```bash
cmake --preset dev-release -B "$BUILD" -DN4M_BUILD_BENCH=ON \
  -DN4M_BUILD_GIT_REVISION="$(git rev-parse HEAD)"
cmake --build "$BUILD" --target n4m_c n4m_standalone_role_runner
source "$ARCHIVE/sdk-local/qualification-env.sh"
b=$(cat "$S/measurements/full-reference-campaign.latest")
export R_LIBS="$b/r-sdk-local-lib:$R_LIBS"
export N4M_LIB_PATH=$BUILD/cpp/src/libn4m.so.2.28.0
export PYTHONPATH="$PWD/bindings/python/src:$PWD:$PYTHONPATH:$S/core/bindings/python/src:<directory with six.py>"
python -m benchmarks.cross_binding.replay_failed_scopes \
  --campaign docs/benchmarks/anchored-campaign.json.gz --root "$b" \
  --library "$N4M_LIB_PATH" --runner "$BUILD/bench/cpp/n4m_standalone_role_runner" \
  --out docs/parity/campaign-failure-replay.json
```

## AOM Linear Ridge Stack

The shared C++ Methods roles were executed through two orchestration routes with matching calibration and held-out sample IDs. The single-response fixture yields the largest score in the out-of-fold predictions. At the worst coordinate, the anchor predicts `-0.0030337151` and the absolute difference is `8.97e-11`, which is 68.84 times its local budget. The held-out output also exceeds the elementwise limit.

The first differing intermediates are the base-learner refits inside the Python binding. `LinearRidgeStackRegressor` recomputed the alpha grid, the base refits, the base predictions and the Ridge meta-head in NumPy. The refits reused coefficients obtained from the smaller Gram matrix and the meta-head solved the normal equations. The C++ composition calls the Methods roles for each step, so the two routes rounded differently. The binding now delegates the alpha grid to `LinearRidgeGrid`, the refits to `aom_pop.aom_chain_fixed_fit`, the meta-head to `models.regularized.ridge` and the predictions to the base roles. Both candidate routes reproduce the C++ composition bitwise, with score `0`. R and Octave already called the roles. <a href="../method-results.html?method=aom_pop.linear_ridge_stack&amp;verdict=fail">Archived run details</a>

## Kernel PLS

The wide sigmoid-kernel fixture compares n4m with the Gram matrix from R kernlab and the regression from R pls. Both the held-out prediction and the calibration result exceed the elementwise budget. At the worst calibration coordinate, the reference predicts about `-0.18552` and the absolute difference is `8.35e-10`. The worst fold relative RMSE is about `5.34e-11`.

The Gram matrices of the two arms are bitwise equal. The first differing intermediate is the centred Gram matrix. On this fixture `gamma <x, z> + coef0` lies between 5.4 and 26, so every `tanh` entry rounds to within a few units in the last place of 1. Centring subtracts that common level and keeps only the rounding residue. n4m now evaluates each entry relative to the saturation level, for example `tanh(z) - 1 = -2 / (1 + exp(2 z))`, and centring removes the constant. Other kernels and unsaturated sigmoid Gram matrices are bitwise unchanged.

The receipt includes a control that evaluates the declared operation exactly. It computes the sigmoid Gram matrix, the training-mean centring and single-response PLS on the centred Gram matrix in 60-digit decimal arithmetic from the binary64 fixture values. The table gives the budget score of each binary64 arm against this exact result.

| Arm | Held-out | Fold 0 | Fold 1 |
| --- | ---: | ---: | ---: |
| Archived n4m, C++ controller and R binding | 0.699 | 0.299 | 31.63 |
| Candidate n4m, C++ controller and R binding | 2.31e-4 | 1.19e-4 | 1.51e-3 |
| R kernlab with pls (archived, reproduced) | 0.862 | 0.300 | 25.59 |

Against R, the candidate C++ controller passes the held-out prediction (score `0.862`) and fold 0 in both the `cli` and `sdk` modes. Fold 1 still fails with score `25.59`. That score is the distance of the R reference from the exact operation; the candidate is within `1.5e-3` of it. The comparison against R keeps its failed verdict. The remaining discrepancy lies in the binary64 rounding of the saturated Gram matrix that the R reference centres, not in the Methods implementation. <a href="../method-results.html?method=models.pls.kernel&amp;verdict=fail">Archived run details</a>

## PLS GLM

The failure is confined to calibration predictions on the two Poisson fixtures compared with `plsRglm::plsRglm`. The held-out comparisons pass. In the 44 × 28 fixture the worst calibration coordinate has a reference prediction of `0.53540` and an absolute difference of `1.66e-9`.

The declared method is PLS generalized linear regression as plsRglm runs it. plsRglm fits each component's GLM with `stats::glm.fit` and the default `glm.control`, which stops when the relative deviance change falls below `1e-8` or after 25 iterations. n4m iterated to full convergence. The first differing intermediates are the component weights, which inherit the GLM coefficients. n4m now runs the Poisson and binomial IRLS as `glm.fit` does. It uses the same starting means and link bounds and the relative-deviance stop, with defaults `max_iter = 25` and `tol = 1e-8`. As a control, plsRglm with every GLM fitted to convergence matches the archived n4m output within `1.5e-14`. In both the `cli` and `sdk` modes, the candidate C++ controller passes both fixtures against the unchanged plsRglm reference, with a worst fold score of `1.57e-5`. The R binding returns the same output. Gaussian fits are unchanged. <a href="../method-results.html?method=models.heads.pls_glm&amp;verdict=fail">Archived run details</a>

## Q Residuals

The archived failure concerns the Jackson–Mudholkar upper control limit. All three archived profiles are on the positive-`h₀` branch. Replacing only the reference normal quantile with the native rational approximation reproduces each archived native limit within `3.6e-14`. This isolates the discrepancy to the approximation of the normal quantile in the archived n4m build.

Current Methods source refines the rational approximation against the normal tail. In the candidate replay through the public Python SDK, the unchanged SciPy reference reproduces its archived digests. The refined native limits pass the three fixtures with a worst score of `2.38e-5`. The other bindings and CPU builds recorded the archived native result. They were not executed again, so the receipt does not carry them over. <a href="../method-results.html?method=utilities.q_residuals&amp;verdict=fail">Archived run details</a>

## GPR PLS

The tall and wide fixtures compare held-out predictions with the Python Gaussian process reference over PLS scores. The worst score occurs on the wide Student-t fixture with one component, where the reference predicts about `-2.16449` and the absolute difference is `1.32e-9`.

The PLS scores and RBF Gram matrices of both arms agree to rounding. The first differing intermediate is the dual weight vector of the covariance solve. Its relative difference equals `1e-10` divided by the noise level. The reference passed `WhiteKernel(noise_level)` to scikit-learn's `GaussianProcessRegressor`, which also adds its default `alpha = 1e-10` to the diagonal. The declared operation has a single noise term. A 50-digit mpmath evaluation of the declared operation agrees with n4m within a score of `0.011`; the archived reference is up to `6.06` from it. The reference adapter now sets `alpha = 0.0`. In the candidate replay the unchanged n4m arm reproduces its archived digests and all eight comparisons pass, with a worst score of `0.0112`. <a href="../method-results.html?method=models.specialized.gpr_pls&amp;verdict=fail">Archived run details</a>

## OnPLS

The comparison uses reconstruction of the first **calibration** block. It uses the same block widths and sample IDs as the Python OnPLS reference. At the worst coordinate the reference is `-0.017628` and the absolute difference is `1.59e-11`. The first divergent fitted quantity is the globally joint weight matrix. The archived reference stopped its NIPALS-PCA loops at `||p - p_old|| < 1e-12`. n4m stops the same loops at `1e-14`. At the looser tolerance, the reference weights lie up to `3.6e-13` from their converged values. The orthogonal loadings and joint scores carry this difference into the reconstruction. Iterating the reference to machine precision brings it within `2.5e-14` of the unchanged native output.

The current reference adapter passes `eps=1e-14` to the same `OnPLS` constructor and records that option. Replaying the archived fixture with the archived native library gives a maximum absolute difference of `2.67e-13` and a score of `0.097`. The archived verdict records the earlier reference configuration. The candidate replay reproduces the archived native digest and passes with the same score. <a href="../method-results.html?method=models.multiblock.on_pls&amp;verdict=fail">Archived run details</a>

## MomentStack

The original joint-response workflow is checked against the portable C++ composition on the same recorded fold and sample identities. Only the out-of-fold prediction exceeds the elementwise budget in the failed profile. Its worst coordinate has a reference value of `-0.074765` and an absolute difference of `1.57e-11`. The held-out prediction passes.

The cause is the one described for the [AOM Linear Ridge Stack](#aom-linear-ridge-stack). The Python `MomentStack` computed its base refits and Ridge meta-head in NumPy rather than through the Methods roles. After the binding delegates to the roles, both candidate routes reproduce the C++ composition bitwise. <a href="../method-results.html?method=models.ensembles.moment_stack&amp;verdict=fail">Archived run details</a>
