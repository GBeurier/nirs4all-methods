# Qualification methodology

## Shared fixtures

A fixture defines a numerical experiment for one operation. It records the input values and precision, sample and feature identities, any wavelength axis and unit, calibration and evaluation partitions, targets or groups where applicable, the method parameters, and the acceptance rule. The dataset SHA-256 identifies the materialized input used by both CLI and n4a. The run records identify the actual method and reference callables, their versions, and the parameters passed to each.

The standalone drivers also check the values the method receives after materialization. For example, the Python SDK regression fixtures store calibration targets in binary32. The matched C++ and external R calls receive those same target values and can then solve in binary64. The evidence records the effective calibration and evaluation checksums separately from the dataset checksum.

Several regression fixtures can reuse the same data and partitions with different methods or settings. The fixture count includes those individual scenarios. Mixup and LocalMixup reuse one calibration and evaluation split for three scenarios. The scenarios exercise unrestricted partners and neighborhoods of two and five using the same seed. The comparisons check parent identities and weights, the mixed spectra and targets, and which rows remain held out.

| Fixture property | What it exercises |
| --- | --- |
| Tall, square and wide matrices | Changes in the relationship between the number of samples and features. |
| Normal, heavy-tailed and bounded data, and latent reflectance spectra | Typical variation, outliers, bounded domains and correlated spectral features. |
| Changes in scale, offset, wavelength units and spacing | Numerical stability and correct handling of physical units and axes. |
| Zero, constant or nearly degenerate inputs | Exact invariants, stopping rules and expected refusals. |
| Explicit parameter and seed variations | Distinct algorithm branches and reproducible stochastic behavior. Dataset and algorithm seeds are recorded separately. |

The common set starts with the SDK fixtures and retains independent CLI fixtures when they add a domain, parameter regime or numerical boundary. Examples include exactly zero evaluation rows for L2 normalization and the BEADS waveforms on which the authors' solver is sensitive to rounding. Each retained case is executed in both modes. Within a method, a fixture applies only to operations that accept its inputs and parameters.

## CLI and n4a

The catalog exposes two independently executed modes of the same experiment. Each loads the same materialized fixture and uses the same method options, reference and output identities.

| Mode | What runs | Evidence |
| --- | --- | --- |
| **CLI** (`out-n4a`) | Direct Methods entry points, public bindings, build variants and independent libraries run on matched inputs. | Numerical deltas, explicit verdicts, real implementation and language versions, and local timing when the work is comparable. |
| **n4a** (`in-n4a`) | A nirs4all SDK executes the recipe for its language. Every alternative within that language uses the same pipeline except for the tested node. | The receipt identifies the SDK entry point, input, recipe and detailed outputs. Sealed `.n4a` artifacts support a replay from their stored inputs. |

A CLI pass qualifies the measured standalone operation and bindings. An n4a pass qualifies execution through the SDK on the same fixture. A grey mark identifies a missing comparison in the selected mode. A documented numerical warning keeps the original tolerance and the measured discrepancy visible. Use **Details** on a catalog card to open the two run tables and charts.

Launch every CLI comparison as a command that runs the declared method or library directly in its own language. For every n4a comparison, execute a JSON or YAML pipeline through the public nirs4all pipeline entry point for that language. Record the command or SDK entry point along with the exact recipe bytes, versions, input identities and output identities. A native pipeline runs through the SDK when the SDK delegates the operation to Core. An engine callback, direct binding call, or post-run archive writer alone supplies no SDK coverage. A third-party n4a run must use a pipeline in the SDK of the language in which that library runs.

## Portable C++ comparison protocol

Each fixture has a portable n4m C++ run in each mode. The CLI anchor invokes the C++ driver. The n4a anchor runs that driver at the numerical node of a public nirs4all pipeline. Both modes use the same materialized inputs and declared settings. For each method, select one independently implemented reference and run the same callable in that language in CLI and through its own nirs4all SDK. Measure the additional bindings, supported build profiles and third-party packages in both modes.

Compare the portable C++ output with the external reference output. Compare every other output with the portable C++ output from the same mode and fixture. A native-only control, including an original AOM method with no independent implementation, has no external-reference delta. A third-party package that implements a different operation has a measured difference with the difference in definition documented next to it.

Apply the acceptance rule to every output of every fixture. The catalog shows the arithmetic mean delta for the headline output. The tooltip also gives the mean for each measured output and the largest error-to-budget score. Evidence with an absent run or an unverified SDK entry point remains incomplete. CUDA build results carry that label until a dispatch trace identifies GPU execution for the fixture.

## Numerical acceptance

For continuous outputs the score is the largest elementwise error divided by `atol + rtol × abs(reference)`. A score up to one passes. The absolute floor is in the recorded units of that output. Qualification uses `atol=1e-12` and `rtol=1e-10` for binary64, and `atol=5e-7` and `rtol=1e-6` when the observed output uses binary32. Predictions also check the RMS error against `atol + rms_rtol × RMS(reference)`. The worst elementwise or RMS score determines the result. The same rule applies to each available calibration fold.

Compare class labels, indices, memberships and other discrete outputs exactly under their declared structure. Augmented rows are aligned by their original sample or ordered parent identities. Bitwise floating-point tests require a deterministic fixture, matching native library digests and the same recorded storage type. Different implementations and builds are evaluated with the numerical budget.

Protocols with a statistical or structural decision retain their reviewed output rules. Examples are Monte Carlo attribution uncertainty, HDBSCAN partition and tree equivalence, and covariance and likelihood agreement between independent mixed-effects optimizers. The details identify these rules. A documented numerical warning names the exact fixture, versions, options, threshold and discrepancy. A new violation fails the corresponding comparison and propagates to the method verdict.

The staged AOM workflows and nested stacks compose public Methods roles. The CLI drivers execute their declared training and selection schedules directly. The n4a drivers execute the corresponding SDK recipe and record its receipt. The comparison checks the held-out prediction and each requested intermediate output on its recorded sample identities. MomentStack is an SDK recipe. Its constituent kernel checks and end-to-end SDK results are recorded separately.

The staged AOM drivers measure all three declared calibration folds and the held-out refit. The nested-stack drivers reconstruct out-of-fold predictions in calibration sample order before comparing them. The SDK receipts identify the held-out recipe and each calibration recipe. The R and Octave qualification drivers run the registered host fits in-process and pass binary64 matrices through the compiled bridge. Use `octave-cli --no-gui` for the Octave measurements. The portable SDK anchors use the same C++ Methods roles through the Core pipeline. The procedure and nested-selection facades used during qualification were built from the local SDK sources.

## One reference per method

Each card identifies one native n4m C++ method and its chosen independent implementation, including the language, library and callable. An original algorithm such as an AOM method can record why an external implementation is unavailable. Equation checks, invariants and fixture replays provide scientific controls. A portable C++ run has no external delta in the absence of an independent run.

The card shows separate CLI and n4a scores against the chosen reference. The run details identify the measured implementations, versions, comparators and fixture results. The downloadable campaign report contains the recipe provenance. An absent matched run leaves the corresponding score pending.

When a reference has a technical replay limit, the method page describes the limit and the observation that could be made, such as a statistic for a hidden random state. A reproducible mismatch fails its recorded test unless the method page documents a reproduced numerical limitation. Build and binding conformance checks retain their actual comparator in the run details.

Third-party packages, bindings and compute variants are compared with portable n4m C++ on the same fixture in their own execution mode. The matrix lists linked and dynamic Rust separately and identifies each measured build variant of a binding. When a package implements a different scientific definition, the details identify the difference and the scope of the comparison.

Third-party coverage is scoped to the operation recorded in the fixture. The column L2 normalization profile freezes the calibration norms and applies them to held-out rows. The scikit-learn MinMaxScaler comparison applies to the separate affine scaling profile. Spectral encoding also has distinct operations, with NumPy SVD for LVSE and scikit-learn NMF for GCU. The SO-PLS NumPy control reproduces the rank-one held-out prediction recipe. The fitted calibration values have their own comparison with R multiblock.

In the matrix, each cell holds a CLI mark and an n4a mark, and a check means agreement within tolerance. The columns are grouped by build. The C++ column of the portable build shows the portable anchor's measured execution time. Each comparison marker's tooltip lists the metric, delta and paired elapsed times for its fixtures.

A substitution candidate requires matched pipeline runs for the original and replacement nodes, with explicit parameter mappings, the same materialized input values and aligned output identities. A standalone scientific control can check the output of a pipeline. It supplies no execution evidence for a reference SDK route. The `.n4a` container records the recipe and results for a run. Execution provenance determines whether it qualifies for the SDK matrix.

## Outputs and acceptance rules

Split identities travel with predictive inputs. Fitting uses the calibration partition and comparison uses held-out samples.

The producer declares the outputs and acceptance rule for each test. A regression comparison may measure disagreement in predictions as well as a separate measured RMSE against observed targets. A spectral transform may compare values and its wavelength axis separately. Scenarios that deliberately exercise a mathematical or input-domain refusal record the refusal explicitly.

For transforms that require a wavelength axis, the archived SDK replay supplies the recorded axis and unit to the fit. It checks the output axis reported by the fitted transform. Some SDK runs store spectral values in binary32 while a binding returns binary64. When the portable C++ run and the reference agree at the recorded storage precision on the same inputs, a matched binding can be compared at that precision. The run notes retain the maximum difference before rounding.

Mixup and LocalMixup run on one ordered calibration batch. The comparison pairs generated spectra by their ordered calibration parents and checks both weights and the mixed target. Each host keeps its own generated row IDs. LocalMixup's NumPy and SciPy reference uses squared Euclidean distances, seeded partner selection and the same beta-weighted mixture. The archived reference stores targets in binary32. The current SDK retains binary64 targets and the qualification records that storage difference separately from the spectral delta.

The R SDK feature-selection cases run the same selector and downstream SIMPLS PLS through the portable C++ role pipeline and the R binding. The independent R policy and `pls::plsr` run on the same inputs. Validation checks selected column identities, selection order and held-out predictions. A delta of zero columns can coexist with a different ranking or prediction, so the run details also expose those checks.

The optional component analyses use the analysis-enabled Methods build. [fANOVA](../FANOVA.md) checks main effects, pair interactions and held-out error against the authors' Python implementation on a complete categorical factorial, with two seeds and both bootstrap and deterministic reference controls. The qualification records the distinct forest random streams. [Gaussian mixed effects](../MIXED_EFFECTS.md) compares crossed and nested random-intercept designs under ML and REML against statsmodels MixedLM. The recorded outputs include fixed coefficients, variance components, conditional covariance and log likelihood. The SDK runs preserve calibration and validation inputs separately and seal the measured fields for replay. The standard BLAS and OpenMP presets omit both optional backends. Those variants apply to these analyses only when the corresponding build includes the backend and the native run records it.

The [Kubelka–Munk transform](../methods/pp_kubelka_munk.md) uses `mdatools::prep.ref2km` as its reference in both modes. The qualification adapter converts percent reflectance to fractions and applies the declared clipping interval before calling mdatools. Raw mdatools receives the unclipped fractions and defines a separate operation. The [inverse transform](../methods/preprocessing_signal_conversion_from_kubelka_munk.md) uses R `stats::uniroot` over the same mdatools function. The recipes also specify an analytical NumPy control. Comparisons use the fixture's held-out spectra at its declared storage precision.

[Absorbance conversion](../methods/pp_to_absorbance.md) checks both fraction and percentage input. A synthetic percentage case sets `epsilon=0.15` to exercise clipping after division by 100. The normal method default is `epsilon=1e-10` in fractional units. The adapted reference applies the declared floor before calling Astropy Dex. Raw Astropy Dex is a separate measurement, which makes the effect of the floor visible.

(how-to-read-the-tables)=
## Read a method's results

Select **Run details** on a catalog card to see the CLI and n4a tables and charts. The fixture filter shows the corresponding observations in both modes. Each fixture starts with the portable C++ timing. The following rows identify the implementation, delta and units, tolerance, elapsed time and verdict. Select a chart point to locate its row. The method documentation links to the same details from its folded comparison section.

Open **Method, reference and build settings** for the public callable and available parameters from the fixture recipes. The fixture filter also selects those parameters. Catalog defaults and declared fixture values have separate labels.

## Execution times

The catalog divides the reference time by the n4m time. For CLI this uses the comparable portable C++ direct run. For n4a it uses the corresponding n4m binding running in the same SDK as the reference, with the same fixture, pipeline configuration and timing boundary. The ratio is the geometric mean across qualified pairs. Above `1×`, n4m took less time. A ratio of `0.8×` means n4m took 25% more time.

**Same-SDK timings** lists the paired fixture times. The per-implementation tables retain the original absolute timings and identify their execution boundaries. Some recorded native C++ validation routes start an external probe inside the SDK. Their elapsed times include that process and its input and output transfer. Only the matched SDK pairs contribute to the n4a catalog ratio. A fixture without a qualified timing pair has no n4a time ratio.

A pair can reuse an original observation when both executed recipes and the common timing boundary are verified. Reruns warm both arms, alternate their order and report the median of the measured executions for each arm. The wall time covers the public SDK execution and shared observation, with process setup and measurement export outside the timed interval. The paired Python rerun command is `python -m benchmarks.cross_binding.remeasure_python_sdk_pairs`. Use the campaign, its timing receipts, the frozen fixture manifests and the pinned reference environment for that method.

## Reproduce a comparison

Use the [scientific qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) to provision the pinned reference environments, compile the candidate, generate datasets and run the direct and SDK verifiers. The Native registry command accepts `--live-reference-only` to require fresh independent outputs. The verifier combines required measurements for the exact build revision and retains failed or incomplete runs for investigation.

For SDK comparisons, the documented tools generate a recipe per alternative, execute the supported SDK route and archive the result through Core. The browser playground can replay supported single-output prediction recipes in WebAssembly and compare the predictions by sample ID. Where observed targets are available it shows residuals, differences between residuals, and RMSE. The data table exposes the exact per-sample values. A downloaded JSON input template describes the local fit and evaluation partitions. A local upload stays in the browser and establishes measurements for that input. Its predictions and available residuals are shown independently of the archived qualification case.
