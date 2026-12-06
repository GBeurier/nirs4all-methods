# Qualification methodology

## CLI and n4a

Each comparison identifies an exact method, operation, implementation, version, input and expected output. The catalog exposes two independently executed modes.

| Mode | What runs | Evidence |
| --- | --- | --- |
| **CLI** (`out-n4a`) | Direct Methods entry points, public bindings, build variants and independent libraries run on matched inputs. | Numerical deltas, explicit verdicts, real implementation and language versions, and local timing when the work is comparable. |
| **n4a** (`in-n4a`) | A nirs4all SDK executes the recipe for its language. Every alternative within that language uses the same pipeline except for the tested node. | The `.n4a` contains the exact input, recipe, execution metadata and detailed outputs. A replay refits the recipe from those inputs. |

A native pass qualifies the measured native operation and bindings. An n4a pass qualifies the SDK route, method parameters and outputs in that case. The validation matrix has a Native and n4a switch. In n4a mode a grey binding mark means a matched pipeline comparison is still missing, even if a direct binding check passed. **Partially validated** identifies a measured profile with passing comparisons and a reproduced, documented numerical limit on a specific scenario. The original threshold and the out-of-tolerance result remain visible. A comparison outside the documented limit still fails. Consult the method page to decide whether that limitation affects your application. Choose the grid on a catalog card to open the corresponding comparison table. The n4a table also links to the archived runs and replay controls.

## One reference per method

Each card identifies one native n4m C++ method. It shows a single scientific reference in both execution modes. An independent implementation of the same method is preferred, with its callable, language and library version recorded. For an original method or a method implemented from theory without an independent implementation, n4m C++ is the reference. Equation checks, invariants and fixture replays remain available as scientific controls. Those methods have no external delta on the card.

The reference block stays fixed when changing modes. The selected mode shows **n4m C++ vs reference**, with the measured difference and elapsed-time change for that execution path. A pipeline binding has its own row and score. If the selected mode has no matched C++ run, the card shows **Comparison pending**. The CLI and n4a tables use the same reference, followed by n4m C++, third-party implementations, bindings and compute variants. The n4a view also links to the executed pipelines. A run against another package, version or callable keeps its identity in the run details. Another release of the chosen library is marked **Other version** in the comparison table. Only measured edges to the recorded reference version contribute to the reference delta.

When a reference has a technical replay limit, the method page describes the limit and the observation that could be made, such as a statistic for a hidden random state. A reproducible mismatch fails its recorded test unless the method page documents a reproduced numerical limitation. Build and binding conformance checks retain their actual comparator in the run details.

The scientific reference is the comparison baseline for third-party implementations, bindings and compute variants. When C++ is the scientific reference, bindings and builds are compared with portable C++ for the same operation and execution mode. The table identifies the comparator for each measured result. The card displays Python, R, WASM, Octave and Rust binding families in a fixed order. The matrix lists linked and dynamic Rust separately where measured. A limited comparison uses an alternative scientific protocol or lacks a compatible acceptance rule. When a third-party output agrees within the reference tolerance on matched inputs, the table reports that numerical agreement for those cases.

In the Native matrix, green means agreement within tolerance. The C++ column compares the standalone output with the independent reference, or records standalone evidence for an original method. Binding marks summarize their measured comparisons against the method’s scientific reference. Third-party implementations are compared with the reference when available. Each marker's tooltip gives the comparison scope.

A substitution candidate requires matched pipeline runs for the original and replacement nodes, with explicit parameter mappings, the same materialized input values and aligned output identities. A standalone scientific control can check the output of a pipeline. It supplies no execution evidence for a reference SDK route. The `.n4a` container records the recipe and results for a run. Execution provenance determines whether it qualifies for the SDK matrix.

## Synthetic datasets and metrics

A qualified scenario names its data generation and operation. The synthetic challenge covers tall, square and wide matrices, bounded and heavy-tailed distributions, and latent reflectance spectra. Some protocols vary scale, offset, random seeds or parameters with scientifically distinct behavior. Split identities travel with predictive inputs, so fitting stays within the training partition and comparison uses held-out samples. Stochastic methods distinguish dataset seeds from algorithm seeds.

The producer declares the outputs and acceptance rule for each test. A regression comparison may measure disagreement in predictions as well as a separate measured RMSE against observed targets. A spectral transform may compare values and its wavelength axis separately. Scenarios that deliberately exercise a mathematical or input-domain refusal record the refusal explicitly.

For transforms that require a wavelength axis, the archived SDK replay supplies the recorded axis and unit to the fit. It checks the output axis reported by the fitted transform. Some SDK runs store spectral values in binary32 while a binding returns binary64. When the portable C++ run and the reference agree at the recorded storage precision on the same inputs, a matched binding can be compared at that precision. The run notes retain the maximum difference before rounding.

The R SDK feature-selection cases run the same selector and downstream SIMPLS PLS through the portable C++ role pipeline and the R binding. The independent R policy and `pls::plsr` run on the same inputs. Validation checks selected column identities, selection order and held-out predictions. A delta of zero columns can coexist with a different ranking or prediction, so the run details also expose those checks.

The optional component analyses use the analysis-enabled Methods build. [fANOVA](../FANOVA.md) checks main effects, pair interactions and held-out error against the authors' Python implementation on a complete categorical factorial, with two seeds and both bootstrap and deterministic reference controls. The qualification records the distinct forest random streams. [Gaussian mixed effects](../MIXED_EFFECTS.md) compares crossed and nested random-intercept designs under ML and REML against statsmodels MixedLM. The recorded outputs include fixed coefficients, variance components, conditional covariance and log likelihood. The SDK runs preserve calibration and validation inputs separately and seal the measured fields for replay. The standard BLAS and OpenMP presets omit both optional backends. Those variants apply to these analyses only when the corresponding build includes the backend and the native run records it.

## How to read the tables

The popup and the method page start with one row per implementation. Select **Scope** to view all runs, one test protocol or a specific dataset and run. The same renderer supplies both pages. **Full details** lists individual runs, thresholds, notes and measured library-to-library pairs.

Each quantitative cell displays the mean and sample variance over comparable observations, with the number of observations. If measurements span different protocols, comparator identities or metrics, the cell displays the largest comparable group and identifies that other groups exist. Select a test or run to inspect its measurements. A single observation has a measured value and no sample variance. A blank value indicates missing measurements. The aggregate verdict retains recorded failures even when a different measurement group is displayed.

In the n4a explorer, **Runs by implementation** puts the archived reference, Methods, other libraries, bindings and builds on the same chart. Filter by dataset or difference metric and select a point to read its pipeline parameters or download its results archive. The chart data table lists each run's exact difference and comparator. Paired plots and residual differences require a recorded run against the same scientific reference. Other archived runs remain available for inspection. When paired local timings are unavailable, the time axis uses recorded milliseconds and the table gives the measurement boundary.

## Execution times

Timing is a secondary measurement. Read the hardware and execution details behind **?** in the Local time column. The producer records the machine, operating system, thread settings, workload boundary, repetitions and the statistic used for each run. Milliseconds describe that local measurement. The timing baseline is the independent reference when available, or a recorded native C++ run. Its relative change is 0%. For another implementation, `Δ time` is the percent change in elapsed time from a matched measurement. Positive values mean a longer elapsed time. The summary keeps groups on separate hardware, scopes or timing statistics separate. Binding checks normally report conformance and omit duration.

## Reproduce a comparison

Use the [scientific qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) to provision the pinned reference environments, compile the candidate, generate datasets and run the direct and SDK verifiers. The Native registry command accepts `--live-reference-only` to require fresh independent outputs. The verifier combines required measurements for the exact build revision and retains failed or incomplete runs for investigation.

For SDK comparisons, the documented tools generate a recipe per alternative, execute the supported SDK route and archive the result through Core. The browser playground can replay supported single-output prediction recipes in WebAssembly and compare the predictions by sample ID. Where observed targets are available it shows residuals, differences between residuals, and RMSE. The data table exposes the exact per-sample values. A downloaded JSON input template describes the local fit and evaluation partitions. A local upload stays in the browser and establishes measurements for that input. Its predictions and available residuals are shown independently of the archived qualification case.
