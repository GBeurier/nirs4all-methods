# Qualification methodology

The following budgets diagnose individual comparisons and build differences.
The [validation protocol](protocol.md) uses a separate elementwise test for
the published verdict. A larger difference can pass the rounding review
only with independent calculations at 50 and 80 decimal digits on the same
inputs, outputs and iteration path. The register pairs each control with
the measured outputs by digest. Missing or unmatched evidence leaves a
rounding warning.

With binary64 machine epsilon ε = 2⁻⁵², n4m must have normwise backward
error at most 10ε and relative forward error at most 8κε and at most
twice the reference error. Both forward errors use the same control.
If the reference is less accurate and exceeds 8κε, the verdict identifies
a faulty reference. Labels, dimensions and discrete decisions must still match.

For the three Whittaker baselines we check the normalized residual of each
linear solve. The condition estimate uses the largest final system condition
number and allows for subtracting the fitted baseline from the spectrum.
For the other controls we estimate local sensitivity from the Jacobian of
the compared output with respect to the continuous inputs. The backward
estimate allows perturbations of both the inputs and the rounded output.
These estimates apply to the observed choices of blocks, weights and signs.

### What parity measures

The campaign checks whether implementations of the same operation agree on matched inputs, parameters and output identities. It tests agreement with an independent scientific reference where one exists. A comparison between two implementations of a predictor measures differences in their predictions. Accuracy against the observed targets is a separate measurement.

For a continuous output, let `aᵢ` be the measured value and `bᵢ` the expected value at the same coordinate. The **error-to-budget score** is the worst elementwise ratio:

```text
maxᵢ |aᵢ − bᵢ| / (atol + rtol × |bᵢ|)
```

| Output precision | Absolute tolerance | Relative tolerance |
| --- | ---: | ---: |
| Binary64 | 1e-12 | 1e-10 |
| Binary32 when an observed output is stored at this precision | 5e-7 | 1e-6 |

The absolute floor is in the units of the output. It gives a finite budget at zero, while the relative term gives larger values a proportionate budget. For example, an error of `2e-12` on an expected binary64 value of zero has a score of `2`.

Predictions also check `RMS(a − b) / (atol + rms_rtol × RMS(b))`, where `rms_rtol = max(1e-8, rtol)`. The larger of the elementwise and RMS scores governs the result. Each available calibration fold is checked separately, and the worst fold is reported. A score up to **1** passes. A small average delta can coexist with a failure if one output value exceeds its budget.

Class labels, indices, memberships and other discrete results are compared exactly under their declared structure. Designated deterministic binding checks can require bitwise agreement when the native library digest and storage type match. Statistical and structural protocols retain their own rules, such as Monte Carlo attribution uncertainty, HDBSCAN partition and tree equivalence, or covariance and likelihood agreement between independent mixed-effects optimizers. Each method declares these rules in `parity/reference_model.json` (`declared_comparators`, `rescore_upstream_failures`, `convergence_evidence`); the verdict engine applies the declarations and names no method.

### Tolerance for large smoothing penalties

#### Diagnostic tolerance for individual runs

Large smoothing penalties can amplify floating-point rounding in [AsLS](../methods/pp_asls.md), [IAsLS](../methods/pp_iasls.md), [arPLS](../methods/pp_arpls.md) and [airPLS](../methods/pp_airpls.md). The weighted polynomial correction in [VSN](../methods/pp_vsn.md) can also amplify rounding. The raw comparison tests the standard tolerance and the following scaled tolerance. This diagnostic alone cannot qualify a method.

$$
\mathrm{tol}_{\mathrm{cond}} = \min(4\kappa u,\,10^{-6})\max(\|y\|_\infty,\|\mathrm{ref}\|_\infty),
\qquad u=2^{-53}.
$$

The cap of $10^{-6}$, the binary32 relative tolerance, keeps the allowance far below the signal.
Without it, $4\kappa u$ reaches a few percent of the signal at $\kappa\approx10^{14}$, so any
output would pass. A comparison whose difference exceeds the capped allowance fails; the reference
cannot discriminate a rounding-limited result there.

Here $y$ is the input and $\mathrm{ref}$ is the reference output. For Whittaker baselines, $\kappa$ is the largest condition number of $W+\lambda D_d^\top D_d$ across the fixture's spectra. The campaign uses native final weights when available and otherwise uses the matched reference's final weights. It computes the 2-norm condition number directly for up to 4096 channels and uses $(\max(w)+\lambda4^d)/\min(w)$ for wider systems. With only a positive weight floor from the parameters, the bound is $(1+\lambda4^d)$ divided by that floor.

For BEADS the comparison uses the largest condition number across the reference normal systems, rows and updates. For VSN's polynomial replay comparisons, $\kappa$ is the 2-norm condition number of $L^\top W L$. The Vandermonde matrix $L$ uses the resolved polynomial degree and one-based channel positions. The diagonal matrix $W$ uses the native fitted effective weights normalized to sum to one. The fitted weights themselves use the strict elementwise budget.

Singular systems and unavailable or unbounded estimates use the standard tolerance. The direct computation treats $\kappa>1/u$ as singular.

When the scaled tolerance determines the raw comparison, the run details show it next to the measured difference. Bindings, build variants and reference equivalence use their standard tolerances.

### Shared fixtures

A fixture pairs the same data and settings across implementations. Small, reproducible cases make it practical to check the full outputs and to isolate a disagreement to one operation.

| Data or variation | Why it is included |
| --- | --- |
| Tall, square and wide matrices | Exercise different relationships between samples and features. |
| Normal, heavy-tailed and bounded data, plus latent reflectance spectra | Cover typical variation, outliers, bounded domains and correlated spectral features. |
| Scale, offset, wavelength units and spacing | Test numerical stability and preservation of physical axes. |
| Zero, constant or nearly degenerate inputs | Exercise numerical limits, exact invariants and expected refusals. |
| Parameter and seed changes | Exercise distinct algorithm branches and reproducible random behavior. |

The common set starts with SDK fixtures and adds independently designed CLI fixtures that cover a new domain or numerical boundary, such as zero rows for L2 normalization or the authors' BEADS waveforms. The same dataset and split can serve several scenarios with different parameters. Calibration is used for fitting, and held-out rows are reserved for evaluation.

### Inputs and outputs

Each fixture records materialized input values and precision, sample and feature identities, wavelength axis and unit where relevant, targets or groups, parameters, and the calibration and evaluation partitions. The dataset digest identifies the inputs shared across modes. When a host materializes values at a different precision, the driver also records the effective inputs. For example, R and C++ can solve in binary64 from the same calibration targets stored by the Python SDK in binary32.

The operation declares which outputs to compare. Spectral transforms can check both values and axis. Selectors can check column IDs, order and downstream predictions independently. Predictors compare held-out values and recorded calibration folds by sample identity. Stack runners reconstruct out-of-fold predictions in calibration sample order. The staged AOM drivers record three calibration folds and the held-out refit. Mixup and LocalMixup identify generated rows by ordered calibration parents and check the parent weights, spectra and mixed targets. Expected refusals have explicit evidence.

Different output dimensions, identities or non-finite masks fail the output contract. Numerical warnings require a named profile, a measured difference within its declared bound and an evidence reference. Declared conditioning comparisons record the standard budget ratio and the conditioning tolerance separately. A difference within the conditioning tolerance receives Pass when the output contract holds.
