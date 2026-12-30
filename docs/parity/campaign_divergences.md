# Reference campaign divergences

## Verification runs

All 66 comparisons that previously failed were executed again. The same fixture digests, sample identities, modes and output fields were checked with the same numerical budgets. Six methods now pass. Kernel PLS carries a warning because stock R exceeds the budget on one sigmoid-kernel calibration fold and the n4m outputs agree with the 60-digit control. The [verification receipt](campaign-failure-replay.json) contains the run and build digests, the measured deltas and budget scores, and 48 additional comparisons between the freshly executed operands.

| Method | Earlier failing comparisons | Pass | Warning | Largest current score among these comparisons |
| --- | ---: | ---: | ---: | ---: |
| [AOM Linear Ridge Stack](#aom-linear-ridge-stack) | 20 | 20 | 0 | 0.0756 |
| [Kernel PLS](#kernel-pls) | 8 | 4 | 4 | 25.59 |
| [PLS GLM](#pls-glm) | 4 | 4 | 0 | 0.0000157 |
| [Q Residuals](#q-residuals) | 6 | 6 | 0 | 0.0000238 |
| [GPR PLS](#gpr-pls) | 16 | 16 | 0 | 0.0112 |
| [OnPLS](#onpls) | 2 | 2 | 0 | 0.0966 |
| [MomentStack](#momentstack) | 10 | 10 | 0 | 0.00292 |

The CLI verification uses the standalone C ABI probe for the Python reference pairs. On n4a those fixtures use the public Python SDK drivers. The R jobs fit the R binding, a C++ role runner and the stock R reference in both modes. The n4a lane runs nirs4all R 0.8.0. The Python stacks fit directly in CLI and through `nirs4all.run` on DAG-ML in n4a. Each uses the portable C++ composition for its mode and verifies the portable, BLAS, OpenMP, combined BLAS/OpenMP and CUDA builds. The CUDA label identifies the compiled variant and does not attest dispatch to the GPU.

Build the library and qualification executables with the `dev-release` preset and `N4M_BUILD_BENCH=ON`. The library and all four variants in the receipt embed source revision `5cea3903`. In the pinned campaign environment, make the current binding sources, Core Python sources and the OnPLS dependency `six` available. Point `R_LIBS` at the recorded R SDK package. Set `N4M_LIB_PATH` to the portable library and run:

```bash
python -m benchmarks.cross_binding.replay_failed_scopes \
  --campaign docs/benchmarks/anchored-campaign.json.gz --root "$CAMPAIGN_ROOT" \
  --library "$N4M_LIB_PATH" --runner "$ROLE_RUNNER" \
  --stack "$DAG_CLI" "$DAG_SOURCE" "$CPP_STACK_WORKER" "$CPP_SDK_STACK_ANCHOR" \
  --variant blas-on "$BLAS_LIBRARY" --variant omp-on "$OPENMP_LIBRARY" \
  --variant blas-omp "$BLAS_OPENMP_LIBRARY" --variant cuda-on "$CUDA_LIBRARY" \
  --out /path/to/campaign-failure-replay.json
```

## AOM Linear Ridge Stack

The shared C++ Methods roles were executed through two orchestration routes with matching calibration and held-out sample IDs. The single-response fixture yields the largest score in the out-of-fold predictions. At the worst coordinate, the anchor predicts `-0.0030337151` and the absolute difference is `8.97e-11`, which is 68.84 times its local budget. The held-out output also exceeds the elementwise limit.

The first differing intermediates are the base-learner refits inside the Python binding. `LinearRidgeStackRegressor` recomputed the alpha grid, the base refits, the base predictions and the Ridge meta-head in NumPy. The refits reused coefficients obtained from the smaller Gram matrix and the meta-head solved the normal equations. The C++ composition calls the Methods roles for each step, so the two routes rounded differently. The binding now delegates the alpha grid to `LinearRidgeGrid`, the refits to `aom_pop.aom_chain_fixed_fit`, the meta-head to `models.regularized.ridge` and the predictions to the base roles. The portable Python routes reproduce the C++ composition bitwise. All four other Python builds pass, with a worst score of `0.0756`. R and Octave already called the roles. <a href="../method-results.html?method=aom_pop.linear_ridge_stack">Run details</a>

## Kernel PLS

The wide sigmoid-kernel fixture compares n4m with the Gram matrix from R kernlab and the regression from R pls. Both the held-out prediction and the calibration result exceed the elementwise budget. At the worst calibration coordinate, the reference predicts about `-0.18552` and the absolute difference is `8.35e-10`. The worst fold relative RMSE is about `5.34e-11`.

The Gram matrices of the two arms are bitwise equal. The first differing intermediate is the centred Gram matrix. On this fixture `gamma <x, z> + coef0` lies between 5.4 and 26, so every `tanh` entry rounds to within a few units in the last place of 1. Centring subtracts that common level and keeps only the rounding residue. n4m now evaluates each entry relative to the saturation level, for example `tanh(z) - 1 = -2 / (1 + exp(2 z))`, and centring removes the constant. Other kernels and unsaturated sigmoid Gram matrices are bitwise unchanged.

The receipt includes a control that evaluates the declared operation exactly. It computes the sigmoid Gram matrix, the training-mean centring and single-response PLS on the centred Gram matrix in 60-digit decimal arithmetic from the binary64 fixture values. The table gives the budget score of each binary64 arm against this exact result.

| Arm | Held-out | Fold 0 | Fold 1 |
| --- | ---: | ---: | ---: |
| Earlier n4m, C++ controller and R binding | 0.699 | 0.299 | 31.63 |
| Current n4m, C++ controller and R binding | 2.31e-4 | 1.19e-4 | 1.51e-3 |
| R kernlab with pls (reproduced) | 0.862 | 0.300 | 25.59 |

Against R, the current C++ controller passes the held-out prediction (score `0.862`) and fold 0 in both modes. The relative RMSE on fold 1 is `4.19e-11`, and the largest absolute prediction difference is `1.09e-9`. The worst elementwise budget score is `25.59`. Against the 60-digit operation, the R score is `25.59` and the n4m score is `0.00151`. Stock `kernlab::tanhdot` rounds the near-saturated entries before centring. Those rounding errors dominate the remaining discrepancy. The CLI and n4a output digests match for all three executed arms. The catalog marks this reference limitation **Warning** and retains the out-of-budget score. <a href="../method-results.html?method=models.pls.kernel&amp;verdict=warning">Run details</a>

## PLS GLM

The failure is confined to calibration predictions on the two Poisson fixtures compared with `plsRglm::plsRglm`. The held-out comparisons pass. In the 44 × 28 fixture the worst calibration coordinate has a reference prediction of `0.53540` and an absolute difference of `1.66e-9`.

The declared method is PLS generalized linear regression as plsRglm runs it. plsRglm fits each component's GLM with `stats::glm.fit` and the default `glm.control`, which stops when the relative deviance change falls below `1e-8` or after 25 iterations. n4m iterated to full convergence. The first differing intermediates are the component weights, which inherit the GLM coefficients. n4m now runs the Poisson and binomial IRLS as `glm.fit` does. It uses the same starting means and link bounds and the relative-deviance stop, with defaults `max_iter = 25` and `tol = 1e-8`. As a control, plsRglm with every GLM fitted to convergence matches the earlier n4m output within `1.5e-14`. In both the `cli` and `sdk` modes, the current C++ controller passes both fixtures against the unchanged plsRglm reference, with a worst fold score of `1.57e-5`. The R binding returns the same output. Gaussian fits are unchanged. <a href="../method-results.html?method=models.heads.pls_glm">Run details</a>

## Q Residuals

The earlier failure concerns the Jackson–Mudholkar upper control limit. All three profiles are on the positive-`h₀` branch. Replacing only the reference normal quantile with the native rational approximation reproduces each earlier native limit within `3.6e-14`. This isolates the discrepancy to the approximation of the normal quantile in the earlier n4m build.

Current Methods source refines the rational approximation against the normal tail. The refined limits pass all three fixtures through the standalone C ABI and the public Python SDK. The largest limit score is `2.38e-5`. <a href="../method-results.html?method=utilities.q_residuals">Run details</a>

## GPR PLS

The tall and wide fixtures compare held-out predictions with the Python Gaussian process reference over PLS scores. The worst score occurs on the wide Student-t fixture with one component, where the reference predicts about `-2.16449` and the absolute difference is `1.32e-9`.

The PLS scores and RBF Gram matrices of both arms agree to rounding. The first differing intermediate is the dual weight vector of the covariance solve. Its relative difference equals `1e-10` divided by the noise level. The reference passed `WhiteKernel(noise_level)` to scikit-learn's `GaussianProcessRegressor`, which also adds its default `alpha = 1e-10` to the diagonal. The declared operation has a single noise term. A 50-digit mpmath evaluation of the declared operation gives n4m a score of `0.011` and the earlier reference a score up to `6.06`. The reference adapter now sets `alpha = 0.0`. n4m reproduces its output digests and all 16 comparisons pass with a worst score of `0.0112`. <a href="../method-results.html?method=models.specialized.gpr_pls">Run details</a>

## OnPLS

The comparison uses reconstruction of the first **calibration** block. It uses the same block widths and sample IDs as the Python OnPLS reference. At the worst coordinate the reference is `-0.017628` and the absolute difference is `1.59e-11`. The first divergent fitted quantity is the globally joint weight matrix. The earlier reference stopped its NIPALS-PCA loops at `||p - p_old|| < 1e-12`. n4m stops the same loops at `1e-14`. At the looser tolerance, the reference weights lie up to `3.6e-13` from their converged values. The orthogonal loadings and joint scores carry this difference into the reconstruction. Iterating the reference to machine precision brings it within `2.5e-14` of the unchanged native output.

The reference adapter for this campaign passes `eps=1e-14` to the same `OnPLS` constructor and records that option. Replaying the same fixture with the earlier native library gives a maximum absolute difference of `2.67e-13` and a score of `0.097`. Both CLI and n4a pass with the converged reference and reproduce the native output digest. <a href="../method-results.html?method=models.multiblock.on_pls">Run details</a>

### OnPLS at small amplitudes in Methods 1.11

The synthetic registry case `tall-normal-small-seed24570-v1` exposed a second
difference in the joint nPLS iterations. The authors’ Python code stops when
the objective changes by less than `5e-8`. Multiplying every block by the
same factor multiplies this objective by the square of that factor. On
the original 96 × 24 matrix scaled by 0.01, the upstream iterations ended
after 11 and 22 steps. The first-block reconstruction differed from the
relative-stop fit by 0.00479 relative RMSE.

Methods uses `1e-12` times the sum of squares across all centered blocks.
The comparison supplies upstream with one common scale giving a total
sum of squares of 50000 and converts the reconstruction back to the input
units. This preserves relative block weights and aligns the stopping
criteria. The two components took 19 and 48 iterations. All 12 synthetic
cases met the registered relative RMSE limit of `1e-10` in the local replay.
The raw-unit comparison remains a separate diagnostic.

## MomentStack

The original joint-response workflow is checked against the portable C++ composition on the same recorded fold and sample identities. Only the out-of-fold prediction exceeds the elementwise budget in the failed profile. Its worst coordinate has a reference value of `-0.074765` and an absolute difference of `1.57e-11`. The held-out prediction passes.

The cause is the one described for the [AOM Linear Ridge Stack](#aom-linear-ridge-stack). The Python `MomentStack` computed its base refits and Ridge meta-head in NumPy rather than through the Methods roles. After the binding delegates to the roles, the portable CLI and n4a routes reproduce the C++ composition bitwise. All four other Python builds pass, with a worst score of `0.00292`. <a href="../method-results.html?method=models.ensembles.moment_stack">Run details</a>

## Continuum regression

R JICO 0.1 calls nleqslv 3.3.7 with its default Newton stopping tolerance of
`1e-8`. The 96 matched prediction cells cover seeds 121–123, 45 calibration
rows, eight predictors, alpha values from zero to 0.9 and one to four
components. Ninety-three cells met the common budget. The maximum absolute
differences in the three remaining cells ranged from `6.4e-12` to `3.4e-10`.
On those cells a 50-digit mpmath replay of the same fit was `2e-15` to
`5e-15` from native. The declared warning retains the strict-budget failure
and is limited to the matched JICO profiles and a maximum absolute prediction
difference of `3.4e-10`.
