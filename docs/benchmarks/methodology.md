# Qualification methodology

## 1. Scientific parity and fixtures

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

### Conditioning-aware tolerance

Large smoothing penalties can amplify floating-point rounding in [AsLS](../methods/pp_asls.md), [IAsLS](../methods/pp_iasls.md), [arPLS](../methods/pp_arpls.md) and [airPLS](../methods/pp_airpls.md). The weighted polynomial correction in [VSN](../methods/pp_vsn.md) can also amplify rounding. A declared primary comparison earns **Pass** if it meets the standard elementwise tolerance or its maximum absolute difference is within the scaled tolerance below. It earns **Fail** if it exceeds both applicable tolerances. Reviewed reference discrepancies retain their **Warning**.

$$
\mathrm{tol}_{\mathrm{cond}} = \min(4\kappa u,\,10^{-6})\max(\|y\|_\infty,\|\mathrm{ref}\|_\infty),
\qquad u=2^{-53}.
$$

The cap of $10^{-6}$, the binary32 relative tolerance, keeps the allowance far below the signal.
Without it, $4\kappa u$ reaches a few percent of the signal at $\kappa\approx10^{14}$, so any
output would pass. A comparison whose difference exceeds the capped allowance fails; the reference
cannot discriminate a rounding-limited result there.

Here $y$ is the input and $\mathrm{ref}$ is the reference output. For Whittaker baselines, $\kappa$ is the largest condition number of $W+\lambda D_d^\top D_d$ across the fixture's spectra. The campaign uses native final weights when available and otherwise uses the matched reference's final weights. It computes the 2-norm condition number directly for up to 4096 channels and uses $(\max(w)+\lambda4^d)/\min(w)$ for wider systems. With only a positive weight floor from the parameters, the bound is $(1+\lambda4^d)$ divided by that floor.

For VSN's polynomial replay comparisons, $\kappa$ is the 2-norm condition number of $L^\top W L$. The Vandermonde matrix $L$ uses the resolved polynomial degree and one-based channel positions. The diagonal matrix $W$ uses the native fitted effective weights normalized to sum to one. The fitted weights themselves use the strict elementwise budget.

Singular systems and unavailable or unbounded estimates use the standard tolerance. The direct computation treats $\kappa>1/u$ as singular.

When the scaled tolerance determines the result, the run details show it next to the measured difference. Bindings, build variants and reference equivalence use their standard tolerances.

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

(how-to-read-the-tables)=
### Read the results

Each card reports one independent reference when available, a mean relative difference for each execution mode, and a time ratio when comparable measurements exist. The relative RMS difference is `100 × RMS(n4m − reference) / RMS(reference)`. For a nonzero difference with `RMS(reference) ≤ atol`, the details show the absolute delta and the card excludes that percentage from the mean. This avoids inflating percentages by dividing by a residual at numerical noise scale. Calibration comparisons use the largest defined fold percentage. Discrete outputs use the percentage of differing entries when comparable counts are available. Percentages use scientific notation, with `0%` for an exact match. The error-to-budget score governs acceptance. Exploratory comparisons with a different operation or tie-break rule appear in the run details as **Outside parity scope**. Open **Run details** for the raw deltas, outputs, budgets, and clocks.

The chart and table share the run filters. Selecting a comparison anchor shows the measured comparisons for that anchor and keeps each comparison's recorded metric and budget. The fixture labels identify the data and input shape. Open their details for the recorded setup, the parameters and the property the fixture checks.

Each method has one verdict, decided by its primary, binding and build comparisons ([verdict rule](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/method_verdict.py)). A result outside its budget makes the method **Fail**. A declared justified warning gives **Warning**; it keeps the measured discrepancy and identifies the affected fixture, options, versions and threshold.

**Pass** against the primary needs at least two scored clean fixtures, at least one of them a realistic NIRS-domain fixture. A clean fixture has scored primary comparisons that all pass or carry a justified warning. A realistic NIRS-domain fixture has spectra with at least 100 smooth, correlated channels dominated by a few latent factors ([fixture domain](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/fixture_domain.py)), or operands derived from such spectra. A method below this minimum reports **Insufficient evidence**, never Pass, with its fixture counts.

A failed primary cell stays visible as **Fail** with its deltas, including when the reference is at fault. The method can still read **Pass with documented reference discrepancies** when every failed primary cell is explained by a discrepancy-register entry with a source-level mechanism in the stock reference and an independent witness that n4m is right: a second published implementation, or a control computed with at least 50 significant digits, agreeing with n4m within the budget on that cell. The method must also meet the fixture minimum on its clean fixtures. Probe fixtures, built to exhibit a reference defect, are listed in the entry and never count toward the minimum. Where a package implements a distinct scientific operation, its difference is shown outside the parity scope. Original n4m methods use recorded equation checks, invariants or independent controls where applicable.

## 2. Code, runners and evidence

### CLI and n4a

| Mode | Entry point | What the run records |
| --- | --- | --- |
| **CLI** (`out-n4a`) | A standalone executable runs portable C++ and a standalone reference command runs the independent operation. Binding checks are recorded under their own implementation. | The callable, build or package version, matched inputs and outputs, and the scope of the timer. |
| **n4a** (`in-n4a`) | A public nirs4all SDK executes a JSON or YAML pipeline in its language. Within an SDK, the paired recipes use the same materialized inputs and pipeline apart from the tested node. | The public SDK entry point, exact recipe digest, input and output identities, run results, and available sealed `.n4a` artifacts. |

The n4a route qualifies execution through the SDK. It requires a real pipeline run, with the owner operation delegated through Core for native nodes where supported. A standalone scientific control can corroborate an output. SDK coverage requires its own execution receipt.

### Primary and secondary references

Each method has one **primary reference**. It is the published implementation of the algorithm the method claims to follow: the authors' code of the cited paper when it is available, otherwise the most established package. Portable C++ and the in-n4a SDK run are validated against it, and it alone gives the verdict. Every binding, build variant and CLI binding is validated against portable C++. Methods original to n4m, such as the AOM family, have no published reference and are checked against their analytic witnesses.

Other published implementations are **secondary references**. Each is measured against portable C++ and against the other references, and each carries a declared status:

| Status | Meaning |
| --- | --- |
| **Equivalent** | Exact parity within the equivalence budget (atol `1e-12`, rtol `1e-10`). The implementation is a conversion target. |
| **Equivalent on a declared domain** | Exact parity inside the declared domain only, for example the calibration fit of a model whose stock predict method uses another held-out rule. |
| **Known divergence** | A documented scientific or numerical difference. Conversion to this implementation is refused. |
| **Unqualified** | No campaign evidence is recorded yet. |

A recorded callable must match a declaration, including its version when the declaration pins one. Runs with no match appear as unqualified measurements. They supply no coverage. If a historical fixture used a different primary, it is pending requalification until a comparison with the declared primary is available.

A secondary reference never changes the verdict. A measurement that contradicts a declared equivalence is flagged in the run details. Stochastic references are compared with injected draws: the reference's realised draws are recorded and supplied to the native external-draws input. The declarations are kept in `parity/reference_model.json`.

| Role | What it is | Numerical comparison |
| --- | --- | --- |
| **Native** | The portable n4m C++ build and public Methods operation. It is the anchor for each fixture and mode. | Its output is compared with the primary reference when one is available. |
| **Primary reference** | The published implementation selected for the method, identified by language, package, callable and version. The campaign uses the same callable in CLI and n4a. | Supplies expected values for the portable C++ comparison, the card's reference delta and the verdict. |
| **Secondary reference** | Another published implementation of the same operation. | Measured against portable C++ and against the other references. Its declared status explains the difference. No verdict. |
| **Binding** | A public language binding to n4m, identified by route and build, including linked and dynamic Rust separately. | Compared with the portable C++ anchor on the same fixture in the same mode. |
| **Variant** | A different n4m build profile, for example BLAS, OpenMP, BLAS plus OpenMP or CUDA. | Compared with portable C++ in the same mode. GPU execution claims require a dispatch trace. |

The validation matrix places the CLI mark on the left and the n4a mark on the right. **Ref** shows the primary reference comparison, and **Sec** the secondary references without a verdict. A mode published while its runs are being renewed, for example n4a cells marked **Pending: SDK update**, has no verdict and is not counted as missing coverage. The portable C++ column records the anchor run, and the other columns group implementations by build. Focus a mark for its measured deltas, budgets and available elapsed times.

### Inputs and outputs

Each fixture records materialized input values and precision, sample and feature identities, wavelength axis and unit where relevant, targets or groups, parameters, and the calibration and evaluation partitions. The dataset digest identifies the inputs shared across modes. When a host materializes values at a different precision, the driver also records the effective inputs. For example, R and C++ can solve in binary64 from the same calibration targets stored by the Python SDK in binary32.

The operation declares which outputs to compare. Spectral transforms can check both values and axis. Selectors can check column IDs, order and downstream predictions independently. Predictors compare held-out values and recorded calibration folds by sample identity. Stack runners reconstruct out-of-fold predictions in calibration sample order. The staged AOM drivers record three calibration folds and the held-out refit. Mixup and LocalMixup identify generated rows by ordered calibration parents and check the parent weights, spectra and mixed targets. Expected refusals have explicit evidence.

Different output dimensions, identities or non-finite masks fail the output contract. Numerical warnings require a named profile, a measured difference within its declared bound and an evidence reference. Declared conditioning comparisons record the standard budget ratio and the conditioning tolerance separately. A difference within the conditioning tolerance receives Pass when the output contract holds.

### Tolerance for large smoothing penalties

The conditioning tolerance is $\min(4\kappa_2 u,10^{-6})\max(\lVert X\rVert_\infty,\lVert R\rVert_\infty)$, where $u=2^{-53}$, $R$ is the reference output, and the norms are maximum entry magnitudes. Whittaker baselines use the weighted penalty system, VSN uses the weighted Gram system, and BEADS uses the largest condition number measured across the reference's normal systems over all rows and updates. Run details retain the strict comparison, condition number, $\kappa_2 u$, and conditioning tolerance.

The [verification runs](../parity/campaign_divergences.md#verification-runs) measure both operands again for every previous failure. The catalog, matrix and run details use the recomputed differences and budget scores for these comparisons.

Adapters record settings that change the meaning of the call. For instance, [Kubelka–Munk](../methods/pp_kubelka_munk.md) converts percentage reflectance and clips the declared interval before invoking `mdatools::prep.ref2km`. Raw mdatools is a separate operation. For [absorbance](../methods/pp_to_absorbance.md), the adapter applies the fractional reflectance floor before calling Astropy Dex. Optional [fANOVA](../FANOVA.md) and [Gaussian mixed-effects](../MIXED_EFFECTS.md) runs name the analysis-enabled build and compare the fields and statistical controls declared by their protocols.

### What the clocks measure

Each ratio divides the reference time by the n4m time for the same fixture and timing boundary. A card reports the geometric mean over the paired fixtures. A ratio above `1×` favors n4m. At `0.8×`, n4m took 25% more time.

The ratio describes the implementations timed on the declared fixtures. An exhaustive oracle or a convenience API can perform materially different work. **Reference call timings** gives the absolute times for those paths in the run details. When CLI uses a separate timing reference, the card names it and the receipt verifies its output against the numerical reference. The [earlier CLI audit](cli-slowdowns.md#earlier-direct-measurements) documents the previous fixture-level screen.

| Clock | Timed work |
| --- | --- |
| **CLI** | Warm standalone operation. The n4m timer runs inside the C++ executable. The reference timer covers the same declared computation on prepared inputs. Reading result handles, adapting output arrays, serialization and parity checks are outside both clocks. |
| **n4a operator** | The tested operator calls inside matching SDK runs. This includes work inside the n4m binding call. The card shows the measured operator ratio and its coverage when fewer pairs have an operator clock. When only the pipeline was timed, the card labels that ratio explicitly. |
| **n4a pipeline** | End-to-end execution of the two recipes in the same SDK. This includes SDK setup, dispatch, data adaptation and result collection. |

Run details retain the observed elapsed times and their scopes. A native prediction probe launched as a subprocess can include serialization, temporary-file I/O and process startup while the reference executes in-process. Such measurements still supply numerical evidence. A speed ratio requires a separate matched timer. The warm CLI profiles check recorded output digests and exclude package loading, process startup and export. **Paired reference timings** lists the clocks, the absolute times and the sample counts. Repeated measurements warm both arms and report their median elapsed times. CLI and n4a summaries may cover different numbers of fixtures.

The direct diagnostic operator clock starts on decoded inputs and stops when the computation returns. Diagnostic scenario generation and typed output capture occur outside that clock. A pipeline timing may still reflect the cost of the SDK or its binding, which matters when a kernel takes only a few microseconds.

A timed binding can reproduce its own recorded output and use its existing passing parity comparison against portable C++. For the additive permutation SHAP fixture, the timed Python route fits scikit-learn Ridge and then calls Methods for the permutation explanation. The portable C++ route fits Methods Ridge. Their predictions and attributions differ by at most `1.78e-15` on this fixture, and each route has its own output digest. The timing receipt names the Python route.

A pipeline that reads precomputed expected values provides elapsed times for inspection. Its comparison has no speed ratio because the two arms do different work. A reference invoked in a separate process needs a clock inside that process to measure the operator. The timing receipts retain available paired clocks, and the details expose their fixture coverage.

The [CLI slowdown audit](cli-slowdowns.md) profiles the Methods C ABI calls separately from the standalone bindings, and checks the alternative R references on the matched diagnostic fixtures.

The <a href="../validation.html#timing-review">timing review</a> shows the categories with verified samples and the exclusions for each route. Open a method's **Paired reference timings** to inspect the timer boundary and download the raw warm-up and measurement samples. Individual run clocks in the validation matrix and run details describe their own execution boundaries. The [augmentation timing audit](augmentation-timing-audit.md) documents the full protocol and the original campaign-wide boundary screen.

If the two pipelines each spend an additional time `c` around their operator calls, the pipeline ratio is `(T_ref + c) / (T_n4m + c)`. It approaches `1×` as `c` grows. The SDK profiler times the operator calls in each arm directly and checks their output digests. This avoids estimating one overhead constant to subtract from every receipt.

For example, the archived width-5 DTW SDK pair took 34.35 ms for n4m and 40.12 ms for the exhaustive reference. In an instrumented replay, the n4m `fit` and `transform` together took about 0.13 ms and the reference calls took about 3.7 ms. Both arms fitted a 1 × 5 matrix and transformed a 5 × 5 matrix. The measured SDK setup, orchestration and capture explain most of the elapsed time in each arm. The operator clock still includes binding overhead, which is proportionally larger for a kernel that takes only a few microseconds in standalone C++.

### Reproduce a comparison

Start with the [qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) for the versioned fixtures, pinned references, candidate build and language runners. The [campaign reporter](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/report_anchored_campaign.py) joins the observed runs to the portable anchor. Its [output-budget evaluator](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/qualification_validation.py) checks arrays, output coordinates and recorded comparators.

Run `python scripts/benchmark_timings.py audit` to validate and count the collected samples. Run `python scripts/benchmark_timings.py <category> --help` for the inputs to reproduce a category, and pass `--method` to select an individual method. Supply the reference interpreter and the archived inputs shown in the category's arguments. The `record` command validates a category receipt and updates its fixtures. Run `python scripts/benchmark_timings.py preview` to build and verify the updated local pages.

The timing receipts identify the built library and executable used for the run. `models --resume` reuses completed Python fixtures from the same output directory when the selected fixtures, sample counts, build and runtime match.

The downloadable campaign contains the comparison rows and recipe provenance. Use **Download JSON** or **Download YAML** next to an n4a operand when the corresponding recipe file is available. The file's SHA-256 matches the digest recorded for that run. For supported single-output prediction recipes, the browser playground can replay WebAssembly runs and compare predictions by sample ID. Where targets are available it also shows residuals and RMSE. Local fixture uploads stay in the browser and produce their own measurements.
