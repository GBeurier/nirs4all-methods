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

## AOM Linear Ridge Stack

The shared C++ Methods roles were executed through two orchestration routes with matching calibration and held-out sample IDs. The single-response fixture yields the largest score in the out-of-fold predictions. At the worst coordinate, the anchor predicts `-0.0030337151` and the absolute difference is `8.97e-11`, which is 68.84 times its local budget. The held-out output also exceeds the elementwise limit. Both arms implement the same workflow. The campaign evidence localizes the difference to the prediction paths. Its first divergent intermediate has not been established. <a href="../method-results.html?method=aom_pop.linear_ridge_stack&amp;verdict=fail">Run details</a>

## Kernel PLS

The wide sigmoid-kernel fixture compares n4m with the Gram matrix from R kernlab and the regression from R pls. Both the held-out prediction and the calibration result exceed the elementwise budget. At the worst calibration coordinate, the reference predicts about `-0.18552` and the absolute difference is `8.35e-10`. The worst fold relative RMSE is about `5.34e-11`. The archived prediction differences alone cannot identify the contribution of the Gram matrix, its centering or the regression solver. <a href="../method-results.html?method=models.pls.kernel&amp;verdict=fail">Run details</a>

## PLS GLM

The failure is confined to calibration predictions on the two Poisson fixtures compared with `plsRglm::plsRglm`. The held-out comparisons pass. In the 44 × 28 fixture the worst calibration coordinate has a reference prediction of `0.53540` and an absolute difference of `1.66e-9`. The maximum absolute difference over the failed fields is `6.57e-9`. A trace of the calibration iterations would be needed to distinguish the contributions of solver arithmetic and convergence in the two implementations. <a href="../method-results.html?method=models.heads.pls_glm&amp;verdict=fail">Run details</a>

## Q Residuals

The archived failure concerns the Jackson–Mudholkar upper control limit. All three archived profiles are on the positive-`h₀` branch. Replacing only the reference normal quantile with the native rational approximation reproduces each archived native limit within `3.6e-14`. This isolates the discrepancy to the approximation of the normal quantile in the archived n4m build.

Current Methods source refines the rational approximation against the normal tail. A portable release build of that source passes the three campaign fixtures through the public C ABI and Python binding. Its largest remaining control-limit difference from the SciPy normal-quantile calculation is `3.20e-14`, and its largest error-to-budget score is `1.08e-5`. The archived verdict records the older binary. The current source result covers the local portable build and awaits a new cross-binding campaign. <a href="../method-results.html?method=utilities.q_residuals&amp;verdict=fail">Archived run details</a>

## GPR PLS

The tall and wide fixtures compare held-out predictions with the Python Gaussian process reference over PLS scores. The worst score occurs on the wide Student-t fixture with one component, where the reference predicts about `-2.16449` and the absolute difference is `1.32e-9`. Comparing the archived prediction vectors isolates the discrepancy to this output. The respective contributions of the latent scores and covariance solve remain unresolved. <a href="../method-results.html?method=models.specialized.gpr_pls&amp;verdict=fail">Run details</a>

## OnPLS

The comparison uses reconstruction of the first **calibration** block. It uses the same block widths and sample IDs as the Python OnPLS reference. At the worst coordinate the reference is `-0.017628` and the absolute difference is `1.59e-11`. The first divergent fitted quantity is the globally joint weight matrix. The archived reference stopped its NIPALS-PCA loops at `||p - p_old|| < 1e-12`. n4m stops the same loops at `1e-14`. At the looser tolerance, the reference weights lie up to `3.6e-13` from their converged values. The orthogonal loadings and joint scores carry this difference into the reconstruction. Iterating the reference to machine precision brings it within `2.5e-14` of the unchanged native output.

The current reference adapter passes `eps=1e-14` to the same `OnPLS` constructor and records that option. Replaying the archived fixture with the archived native library gives a maximum absolute difference of `2.67e-13` and a score of `0.097`. The archived verdict records the earlier reference configuration. The corrected comparison awaits a new campaign. <a href="../method-results.html?method=models.multiblock.on_pls&amp;verdict=fail">Archived run details</a>

## MomentStack

The original joint-response workflow is checked against the portable C++ composition on the same recorded fold and sample identities. Only the out-of-fold prediction exceeds the elementwise budget in the failed profile. Its worst coordinate has a reference value of `-0.074765` and an absolute difference of `1.57e-11`. The held-out prediction passes. This discrepancy concerns execution conformance for the recorded intermediate output. <a href="../method-results.html?method=models.ensembles.moment_stack&amp;verdict=fail">Run details</a>
