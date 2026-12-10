# Qualification methodology

## Shared fixtures

A fixture defines a numerical experiment for one operation. It records the input values and precision, sample and feature identities, any wavelength axis and unit, calibration and evaluation partitions, targets or groups where applicable, the method parameters, and the acceptance rule. The dataset SHA-256 identifies the materialized input used by both CLI and n4a. The run records identify the actual method and reference callables, their versions, and the parameters passed to each.

The standalone drivers also check the values the method receives after materialization. For example, the Python SDK regression fixtures store calibration targets in binary32. The matched C++ and external R calls receive those same target values and can then solve in binary64. The evidence records the effective calibration and evaluation checksums separately from the dataset checksum.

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
| **n4a** (`in-n4a`) | A nirs4all SDK executes the recipe for its language. Every alternative within that language uses the same pipeline except for the tested node. | The `.n4a` contains the exact input, recipe, execution metadata and detailed outputs. A replay refits the recipe from those inputs. |

A CLI pass qualifies the measured standalone operation and bindings. An n4a pass qualifies execution through the SDK on the same fixture. A grey mark identifies a missing comparison in the selected mode. A documented numerical warning keeps the original tolerance and the measured discrepancy visible. Use **Details** on a catalog card to open the two run tables and charts.

Launch every CLI comparison as a command that runs the declared method or library directly in its own language. For every n4a comparison, execute a JSON or YAML pipeline through the public nirs4all pipeline entry point for that language. Record the command or SDK entry point along with the exact recipe bytes, versions, input identities and output identities. A native pipeline runs through the SDK when the SDK delegates the operation to Core. An engine callback, direct binding call, or post-run archive writer alone supplies no SDK coverage. A third-party n4a run must use a pipeline in the SDK of the language in which that library runs.

## Portable C++ comparison protocol

Each fixture has a portable n4m C++ run in each mode. The CLI anchor invokes the C++ driver. The n4a anchor runs that driver at the numerical node of a public nirs4all pipeline. Both modes use the same materialized inputs and declared settings. For each method, select one independently implemented reference and run the same callable in that language in CLI and through its own nirs4all SDK. Measure the additional bindings, supported build profiles and third-party packages in both modes.

Compare the portable C++ output with the external reference output. Compare every other output with the portable C++ output from the same mode and fixture. A native-only control, including an original AOM method with no independent implementation, has no external-reference delta. A third-party package that implements a different operation has a measured difference with the difference in definition documented next to it.

Use the tolerances of each fixture and comparison. A documented warning names the exact fixture, versions, options, threshold and magnitude of the observed discrepancy. Evidence with an absent run or an unverified SDK entry point remains incomplete. The catalog summarizes arithmetic mean delta for a single metric and the geometric mean of the paired reference-to-C++ timing ratios, separately for CLI and n4a. The per-method view gives the two elapsed times for each pair and names the timing boundary. CUDA build results carry that label until a dispatch trace identifies GPU execution for the fixture.

The staged AOM workflows and nested stacks compose public Methods roles. The CLI drivers execute their declared training and selection schedules directly. The n4a drivers execute the corresponding SDK recipe and seal the schedule and outputs for cold replay. The comparison checks the held-out prediction and each requested intermediate output on its recorded sample identities. MomentStack is an SDK recipe. Its constituent kernel checks and end-to-end SDK results are recorded separately.

## One reference per method

Each card identifies one native n4m C++ method. It shows a single scientific reference in both execution modes. An independent implementation of the same method is preferred, with its callable, language and library version recorded. For an original method or a method implemented from theory without an independent implementation, n4m C++ is the reference. Equation checks, invariants and fixture replays remain available as scientific controls. Those methods have no external delta on the card.

The reference block stays fixed when changing modes. The selected mode shows **n4m C++ vs reference**, with the measured difference and elapsed-time change for that execution path. A pipeline binding has its own row and score. If the selected mode has no matched C++ run, the card shows **Comparison pending**. The CLI and n4a tables use the same reference, followed by n4m C++, third-party implementations, bindings and compute variants. The n4a view also links to the executed pipelines. A run against another package, version or callable keeps its identity in the run details. Another release of the chosen library is marked **Other version** in the comparison table. Only measured edges to the recorded reference version contribute to the reference delta.

When a reference has a technical replay limit, the method page describes the limit and the observation that could be made, such as a statistic for a hidden random state. A reproducible mismatch fails its recorded test unless the method page documents a reproduced numerical limitation. Build and binding conformance checks retain their actual comparator in the run details.

Third-party implementations are compared with the scientific reference. A binding can qualify against the reference or a matched portable n4m result. Compute variants always use the portable n4m baseline from the same execution mode. In n4a, the table names C++ as the variant comparator when the measured portable pipeline output exactly matches the C++ archive. The table identifies the comparator for each measured result. The card displays Python, R, WASM, Octave and Rust binding families in a fixed order. The matrix lists linked and dynamic Rust separately where measured. A limited comparison uses an alternative scientific protocol or lacks a compatible acceptance rule. When a third-party output agrees within the reference tolerance on matched inputs, the table reports that numerical agreement for those cases.

Third-party coverage is scoped to the operation recorded in the fixture. The column L2 normalization profile freezes the calibration norms and applies them to held-out rows. The scikit-learn MinMaxScaler comparison applies to the separate affine scaling profile. Spectral encoding also has distinct operations, with NumPy SVD for LVSE and scikit-learn NMF for GCU. The SO-PLS NumPy control reproduces the rank-one held-out prediction recipe. The fitted calibration values have their own comparison with R multiblock.

In the matrix, a check means agreement within tolerance. The reference column compares the portable C++ output with the independently implemented reference. Binding, build and third-party columns compare against portable C++ on the matched inputs in that execution mode. Each marker's tooltip lists the measured delta and the paired elapsed times for its fixtures.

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

## How to read the tables

The popup and the method page start with one row per implementation. Select **Scope** to view all runs, one test protocol or a specific dataset and run. The same renderer supplies both pages. **Full details** lists individual runs, thresholds, notes and measured library-to-library pairs.

Each quantitative cell displays the mean and sample variance over comparable observations, with the number of observations. If measurements span different protocols, comparator identities or metrics, the cell displays the largest comparable group and identifies that other groups exist. Select a test or run to inspect its measurements. A single observation has a measured value and no sample variance. A blank value indicates missing measurements. The aggregate verdict retains recorded failures even when a different measurement group is displayed.

In the n4a explorer, **Runs by implementation** puts the archived reference, Methods, other libraries, bindings and builds on the same chart. Filter by dataset or difference metric and select a point to read its pipeline parameters or download its results archive. The chart data table lists each run's exact difference and comparator. Paired plots and residual differences require a recorded run against the same scientific reference. Other archived runs remain available for inspection. When paired local timings are unavailable, the time axis uses recorded milliseconds and the table gives the measurement boundary.

## Execution times

Timing is a secondary measurement. Read the hardware and execution details behind **?** in the Local time column. The producer records the machine, operating system, thread settings, workload boundary, repetitions and the statistic used for each run. Milliseconds describe that local measurement. The timing baseline is the independent reference when available, or a recorded native C++ run. Its relative change is 0%. For another implementation, `Δ time` is the percent change in elapsed time from a matched measurement. Positive values mean a longer elapsed time. The summary keeps groups on separate hardware, scopes or timing statistics separate. Binding checks normally report conformance and omit duration.

## Reproduce a comparison

Use the [scientific qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) to provision the pinned reference environments, compile the candidate, generate datasets and run the direct and SDK verifiers. The Native registry command accepts `--live-reference-only` to require fresh independent outputs. The verifier combines required measurements for the exact build revision and retains failed or incomplete runs for investigation.

For SDK comparisons, the documented tools generate a recipe per alternative, execute the supported SDK route and archive the result through Core. The browser playground can replay supported single-output prediction recipes in WebAssembly and compare the predictions by sample ID. Where observed targets are available it shows residuals, differences between residuals, and RMSE. The data table exposes the exact per-sample values. A downloaded JSON input template describes the local fit and evaluation partitions. A local upload stays in the browser and establishes measurements for that input. Its predictions and available residuals are shown independently of the archived qualification case.
