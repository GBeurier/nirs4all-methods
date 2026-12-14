# Scientific qualification receipts

Each receipt identifies a method, operation, scenario, operand, and comparison.
The evidence bundle contains the exact numerical inputs and outputs in
SHA-256-addressed NumPy arrays. A recorded scope identifies a fit output, an
independent held-out prediction or a native invariant. External launchers
execute during Native qualification. The registry sweep reports fit outputs.
Predictive RMSE and its held-out sample/target counts appear in the separate
prediction receipt.

**Reference terminology.** Each method has one primary reference, which gives
the verdict for portable C++ and the in-n4a SDK run. Other published
implementations are secondary references with a declared status (equivalent,
equivalent on a declared domain, known divergence or unqualified) and never
change the verdict; `parity/reference_model.json` declares both. Older
receipts and command-line options in this document call secondary references
"third party" (for example `--third-party`, the `third_party` archive role and
`third_party_calls`). Those identifiers are kept so sealed receipts still
verify; they denote secondary references.

## Full qualification campaign

Pin each participating owner's `main` commit before building the CLI,
bindings and SDKs. Record every package version, source commit, binary digest
and engine observed during execution. Reuse the same materialized fixtures
for every operand and preserve sample IDs, axes, train and evaluation
partitions, parameters, seeds and comparison precision.

Schedule the following for each applicable method and fixture.

| Execution mode | Implementations to measure |
| --- | --- |
| `out-n4a` | Portable Methods CLI, each direct binding, each applicable build through the CLI and bindings, the independent reference, and each eligible third-party library. |
| `in-n4a` | Actual DAG-ML execution through each eligible language SDK, including its Methods binding and applicable builds. Run the independent reference and other eligible libraries in the SDK of their language. Retain the recipe, execution metadata and ordered outputs in the archive. |

Use the strict DAG-ML engine for new SDK measurements. Legacy controller
profiles documented below describe historical evidence. If a pinned SDK
cannot execute a recipe, record the missing combination or the owner's
refusal in the campaign inventory.

Take one measured execution per implementation, context and fixture in the
initial campaign. Compare outputs aligned by identity with the same metric
and precision. Record the machine, device, thread count and timed stages.
Pair timings only for the same fixture, host and workload boundary. For
paired fixtures in one execution mode, report the mean delta, mean elapsed
time of each operand, and reference mean time divided by implementation
mean time. Keep the individual runs and their provenance accessible.

## SDK pipeline qualification

Qualification keeps two execution modes. `out-n4a` exercises the native,
binding and variant endpoints directly. `in-n4a` executes a recipe through a
host SDK and retains its exact input, recipe, execution metadata and detailed
results. A pass in either mode applies to that execution path. The SDK
archive contains no fitted-state member.

Generate the alternatives from one template per language. The template is a
JSON recipe with a `language` and a `pipeline` array of nodes. Give the
assembler the ID of the tested node and a JSON array with an `id`, a `role`
and an `implementation` object for each alternative. For sequential recipes
without node IDs, use the zero-based position of the tested node. The
assembler keeps each node's links and leaves the other nodes unchanged.

```sh
python -m benchmarks.cross_binding.pipeline_qualification plan \
  --template template.json --alternatives alternatives.json \
  --tested-node learner --out planned-recipes.json
```

Execute the generated recipes with the SDK for the declared language, using
the same materialized input and held-out sample IDs. The collector accepts a
JSON file with a catalog `method_id` and a list of `cases`. Each case carries
its `id`, the exact `inputs` grouped by `fit` and `evaluate`, and the
executed `runs`. Each run carries the `mode`, `role`, resolved `runtime`,
`recipe` and detailed `outputs`. Each output has a `name`, `sample_ids` and
`values`, plus `axis` and `axis_unit` when needed. Record the observed
runtime and implementation versions. Optional `metrics` and per-case
`comparisons` come from the measurement producer.

For JavaScript model roles, the SDK launcher executes the planned alternatives
on one materialized case and emits detailed held-out predictions. Each language
driver produces the same results structure. JavaScript recipes use sequential
`class` and `params` steps. The driver records the runtime version and digests
of the SDK entry modules and Methods WASM binary.

```sh
node benchmarks/cross_binding/run_pipeline_qualification.mjs \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --plan planned-recipes.json --dataset input.json \
  --method models.pls.pls_regression --scenario tall-synthetic > measured-runs.json
```

Run the Python SDK kernel PLS and continuum regression campaign with
`--kernel-continuum`. Each method covers tall Gaussian and wide Student-t
calibration data at one and two components. Kernel PLS uses an RBF or
polynomial kernel and compares against `kernlab::kernelMatrix` and
`pls::plsr` on the centered calibration Gram design. Set `N4M_R_ENV`
to the pinned R environment containing kernlab and pls. Continuum regression
uses two `tau` settings and compares against the independent Stone–Brooks
NumPy SVD witness. Both alternatives run through the Python SDK recipe on
shared data and fixed calibration folds.

```sh
python -m benchmarks.cross_binding.run_prediction_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --kernel-continuum \
  --out /tmp/qualification-kernel-continuum
```

Replay each archived recipe with the same driver, `--core-sdk` and
`--replay <archive>`. Kernel PLS replay checks the recorded R runtime
versions before refitting. The archives capture calibrated prediction
evidence for the declared SDK pipeline and dataset split.

The Python `--additional-models` profile exercises tensor PLS, ECR,
Gaussian and Poisson PLS-GLM, group and fused sparse PLS, weighted and robust
PLS, DI-PLS and Missing-aware NIPALS. The recipe records the fit influence and
unpaired target-domain calibration rows where applicable. Missing spectral
values remain missing in the SDK input. For original AOM, POP and multibranch
methods, the SDK comparison uses an analytical witness or the same operation
outside the SDK. It reports the tested execution path.

```sh
python -m benchmarks.cross_binding.run_prediction_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --additional-models \
  --out /tmp/qualification-additional-models
python -m benchmarks.cross_binding.run_aom_sdk_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --multibranch \
  --out /tmp/qualification-multibranch
```

The [family driver index](../benchmarks/cross_binding/README.md) lists
reference dependencies, commands and replay scopes. The typed diagnostics
profile compares numerical fields, array dimensions and declared output IDs
through a Python SDK qualification controller. A host-specific comparison
reports the exact controller and engine that ran it.

Each diagnostic run records the Methods library digest and its compiled
optional backends. fANOVA (`n4m.component_analysis.fanova`, `N4M_WITH_RFR`)
and mixed effects (`n4m.component_analysis.mixed_effects`, `N4M_WITH_MIXEFF`)
need the `analysis-fanova`, `analysis-mixed` or `analysis-all` preset. With
the default `dev-release` library both entry points return
`state: "unavailable"`, and the driver lists those cases as unsupported in
`route-scope.json` instead of running them. Qualify them with an analysis
library as a separate build. The other diagnostics and utilities run on the
default library.

```sh
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" \
  python -m benchmarks.cross_binding.run_diagnostic_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --suite extended \
  --out /tmp/qualification-diagnostics
```

The R driver qualifies SIMPLS and PCR through the R SDK's local-controller path. Its
recipe declares `language: R` and `preprocessing: legacy`. It chains an input
node and `nirs4all_snv` into a Methods learner or an independent R learner.
SIMPLS pairs `nirs4all_pls(algo = "pls_simpls")` with `pls::plsr(method = "simpls")`.
PCR pairs `nirs4all_pls(algo = "pcr_svd")` with `pls::pcr(method = "svdpc")`. The learner
node declares its library, installed version and complete parameters.
Install the R SDK and the pinned `n4m`, `pls` and `jsonlite` packages before
running it. The same command refits a saved R recipe when the plan has one
alternative and the input is the saved dataset.

```sh
Rscript benchmarks/cross_binding/run_pipeline_qualification.R \
  planned-r-recipes.json input.json models.pls.pls_regression tall-synthetic \
  > measured-r-runs.json
```

The Linux cohort runner generates tall normal, wide heavy-tailed and nearly
square bounded datasets, with ranks 3, 4 and 1 and explicit SNV and feature
scaling settings. Supply the nirs4all R 0.7.5 source snapshot, R 4.3.3, the
n4m 1.6.0 binding linked to Methods ABI 2.25.0, pls 2.8-5 and the installed
Core SDK module. Set `R_LIBS` to the linked package library.

```sh
python benchmarks/cross_binding/run_r_prediction_qualification.py \
  --rscript "$RSCRIPT" --r-sdk-source "$R_SDK_SOURCE" \
  --r-sdk-revision "$R_SDK_BASE_REVISION" --native-library "$METHODS_SO_2" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --node "$NODE" --out /tmp/qualification-r
```

Each case records two SDK pipeline runs and two direct R package runs at
absolute tolerance `1e-8`. Core writes and verifies an evidence archive for
each SDK alternative. A fresh R process refits every archive's saved recipe
on its saved calibration partition and compares predictions on the saved
held-out partition in sample order. Read-back and replay require exact
prediction equality. This profile covers local R pipeline execution and
from-scratch refitting. Its archives contain evidence records rather than
portable fitted models or R DAG entrypoints.

To qualify the MB-PLS profiles through the same R SDK and Core collector,
install `multiblock` 0.8.10 in the R 4.3.3 environment. The runner reuses the
scalar-response cases from the direct qualification bank. It fits one and
three components on normal spectra with three unequal blocks and on a
bounded uniform case with one block. It uses disjoint calibration rows and
shifted holdout data. Both recipes pass the recorded block widths as fit
inputs.

The independent standardized SIMPLS reference is `multiblock::mbpls` with
`scale = TRUE`, `blockScale = "sqrtnvar"` and `method = "simpls"`.
Prediction uses the fitted coefficients and calibration centering and
scaling. The package's bulk prediction helper recenters the held-out batch.

The Westerhuis profile uses `multiblock::mbpls` defaults, with column
centring, `blockScale = "sqrtnvar"` and the default `kernelpls` solver.
The fit uses all response columns. The two R execution routes use the
same fitted preprocessing and their archived predictions must replay.
See [MB-PLS profiles](REFERENCES.md#mb-pls-profiles).

```sh
python -m benchmarks.cross_binding.run_r_prediction_qualification \
  --method models.multiblock.mb_pls \
  --method models.multiblock.mb_pls_standardized_simpls \
  --rscript "$RSCRIPT" --r-sdk-source "$R_SDK_SOURCE" \
  --r-sdk-revision "$R_SDK_BASE_REVISION" --native-library "$METHODS_SO_2" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --node "$NODE" --out /tmp/qualification-r-mbpls
```

With a pinned nirs4all R 0.7.4 snapshot, add `--r-sdk-version 0.7.4`.
Both matched `multiblock::mbpls` profiles use a relative RMSE tolerance of `1e-8`.
Both profiles record ordered predictions and held-out RMSE and refit the
two archived recipes in fresh R processes. Pass the output directory to
`stage_spectral_sdk_preview --predictions` to validate and stage its
`index.json` and paired Core results archives. The no-option cohort continues
to select SIMPLS and PCR.

To qualify the profiles on the archived SDK scenarios of a Methods preview,
run each independent library as a real SDK pipeline in the scope's matched
carrier. `run_r_matched_libraries.py` reuses `run_pipeline_qualification.R`,
fits `multiblock`, `MBAnalysis` (2.1.1) or `ade4` (1.7.24) with the declared
block widths, held-out rows, target scaling and input digests of the archived
run, refits the archive in a fresh R process, and stages one library row per
scope. Python `mbpls` runs through `run_prediction_library_slots.py` in the
Python SDK. The standardized profile must pass for the three matched R
libraries. The Westerhuis profile gates the `multiblock::mbpls` comparison.
Its unscaled MBAnalysis and uniform-inertia ade4 comparisons carry the
measured relative RMSE and an external-variant note. Python mbpls also has
a documented scaling difference on unequal block widths.

```sh
for library in multiblock MBAnalysis ade4; do
  python -m benchmarks.cross_binding.run_r_matched_libraries measure \
    --preview "$PREVIEW" --r-sdk-source "$R_SDK_SOURCE" \
    --r-sdk-revision "$R_SDK_BASE_REVISION" --r-sdk-version "$R_SDK_VERSION" \
    --native-library "$METHODS_SO_2" \
    --core-sdk "$NIRS4ALL_SDK_MODULE" --rscript "$RSCRIPT" --node "$NODE" \
    --method models.multiblock.mb_pls \
    --method models.multiblock.mb_pls_standardized_simpls \
    --library "$library" --out "/tmp/qualification-mbpls-$library"
done
```

`mbpls` standardizes each column but has no block weight, so on the
standardized profile it matches only when all blocks have the same width.
It differs by about 0.017 relative RMSE on the `21+21+22` scope. On the
equal profile `multiblock`, `MBAnalysis` and `mbpls` agree with each other
(for a single response they are PLS of the concatenated blocks) and differ
from the native reference by 0.0056 to 0.097 relative RMSE. `ade4` differs by
0.022 to 0.118. `mbpls` 1.0.4 needs a keyword translation for scikit-learn 1.8
and later (`force_all_finite` to `ensure_all_finite`); the runtime entry
`mbpls_scikit_learn` records it.

The Octave Methods MEX profile reads the input cohort and recipes from the R
cohort archives above. It covers SIMPLS and PCR on the tall normal, wide
heavy-tailed and nearly square bounded designs. For each case, it reruns both R
pipelines in a fresh R process. They must reproduce their archived predictions
exactly with the archived R SDK, package versions and Methods library hash. The
runner preserves the archived records and sample IDs. The pinned
DAG-ML 0.7.1 Python binding drives one explicit REFIT in an Octave worker using
the public `n4m.RolePipeline` MEX. The worker receives SNV followed by
`models.pls.pls_regression` or `models.pls.pcr`, plus the case rank and
feature-scaling setting. A fresh Octave worker with no targets hydrates the
in-memory fitted package. It then predicts the held-out rows, which the host
supplies in reverse order. The runner verifies both workers' loaded library and MEX paths on Linux and
compares their output with the portable R Methods pipeline and the fresh R
reference at absolute tolerance `1e-8`. Core verifies the new results archives
on read-back.

The R and Octave processes must load the same Methods library bytes as the
archived R runs. The installed `n4m` R binding resolves `libn4m.so.2` through
its build RPATH. Both runners therefore preload `--native-library`, and the R
driver refuses any other mapped `libn4m`. Pass the R SDK snapshot and revision
that produced the R archives. Activate the Octave environment or set
`OCTAVE_HOME`; a bare conda `octave-10.3.0` cannot find its function library.
Use `--r-campaign` to run all six cases, or `--r-reference` with `--r-binding`
to run a single case.

```sh
PYTHONPATH="$DAG_PYTHON" python -m benchmarks.cross_binding.run_octave_dag_prediction_qualification \
  --r-campaign /tmp/qualification-r \
  --r-sdk-source "$R_SDK_SOURCE" --r-sdk-revision "$R_SDK_BASE_REVISION" \
  --rscript "$RSCRIPT" \
  --dag-source "$DAG_071_SOURCE" --octave "$OCTAVE" --methods-octave "$N4M_OCTAVE_ROOT" \
  --native-library "$METHODS_SO_2" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --node "$NODE" --out /tmp/qualification-dag-octave
```

Use the DAG-ML checkout at `220fb3e4fd57b729dd7a565ecd000b2ae78f461b`
and its matching Python 0.7.1 release, an Octave 10.3.0 executable, and the
candidate Methods binding directory containing
`+n4m/n4m_role_pipeline_mex.mex`. The output holds one directory per method.
Each case contains three results-only archives, and each method has a
comparison index. The fitted package stays in memory. The standardized
multiblock profile is not part of this route. Its block widths are fit inputs
of the R controller, and this runner does not pass them through the DAG
RolePipeline. This profile
measures the DAG callback route that executes the Octave MEX. The Core Octave
facade's `n4aProduce` calls the native Core CLI and has a separate execution
profile.

The matched feature-selection cohort fits `selector -> SIMPLS PLS` pipelines
from one materialized calibration partition and evaluates one held-out
partition. It covers the 17 deterministic registry selector profiles on two
correlated designs and one smooth wide design, 51 cases in total. Each
selector uses two components. Cross-validated selectors use three contiguous
calibration folds. Four pipelines run per case:

- `r-reference`: the R SDK runs the independent registry selection policy,
  written with base R and `pls` (or with `mdatools` for VIP), then
  `pls::plsr` with SIMPLS. The R SDK has no step hook for an external
  selector, so one `nirs4all_controller` holds both steps. The archived
  recipe stores the R source and its SHA-256.
- `r-methods`: `nirs4all_fit_role_recipe` fits the portable role recipe
  `n4m:<selector> -> n4m:models.pls.pls_regression`.
- `octave-dag-mex`: DAG-ML 0.7.1 drives a calibration-only REFIT of the same
  recipe through the Octave `n4m.RolePipeline` MEX. A fresh, target-free
  worker hydrates the exported states and predicts the reversed held-out rows.
  The Python binding imports the exported selector state to read its indices.
- `core-wasm`: the Core JavaScript SDK fits the recipe with
  `N4mRolePipeline.fit` on the Methods WASM binding, then transforms and
  predicts the held-out rows.

The runner compares every pair of pipelines. The comparison covers the
ascending projected column IDs, feature names and masks, the fitted selection
order and the held-out predictions at absolute tolerance `1e-8`. It requires
byte-identical N4ME selector states across the Methods pipelines. Each
projected held-out value must equal its selected input column exactly. Core
seals each pipeline in a results-only archive. A fresh R process refits each
archived R recipe and must reproduce its outputs exactly. The Methods selector
state keeps its native rank or pick order, and transform projects columns in
ascending order. The comparison records both orders.

Methods computes Wold VIP from normalized NIPALS loading weights,
weighted by explained response energy. SIMPLS uses its projection weights
after orthonormalization in component order. The registry and selector
cohort compare VIP with the matching loading-weight reference from
`plsVarSel`. The selectivity-ratio reference projects centred predictors
onto the score defined by the normalized regression vector and compares
explained energy with residual energy, following Rajalahti.

```sh
PYTHONPATH="$DAG_PYTHON:$PWD/bindings/python/src:$PWD" N4M_LIB_PATH="$METHODS_SO_2" \
python -m benchmarks.cross_binding.run_selection_pipeline_qualification \
  --r-sdk-source "$R_SDK_SOURCE" --r-sdk-revision "$R_SDK_BASE_REVISION" \
  --rscript "$RSCRIPT" --dag-source "$DAG_071_SOURCE" --octave "$OCTAVE" \
  --methods-octave "$N4M_OCTAVE_ROOT" --native-library "$METHODS_SO_2" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --node "$NODE" --out /tmp/qualification-selection
```

Use `--profile` and `--design` to run a subset. The environment is the same
as for the Octave MEX profile above. The R SDK must provide
`nirs4all_fit_role_recipe`. The output holds one directory per catalog
method with four archives per case, a `comparison-index.json`, and the
cohort-wide `campaign.json` and `comparisons.json`.

Collect the results with Node.js and the Core SDK module for the selected
test cohort. Core verifies the archived members on read-back. The index
includes both execution modes and links the SDK results to their archives. Supply
`--tested-node-for JavaScript=1` when that SDK uses a different node selector
from the default recipe language. Graph equality is checked within each
language and execution mode.

```sh
python -m benchmarks.cross_binding.pipeline_qualification archive \
  --results measured-runs.json --tested-node learner \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --out /tmp/qualification-pipelines
```

The JavaScript replay command refits a supported saved recipe with the
public SDK and compares predictions by held-out sample ID. Additional
reference archives must declare the reference role and the same method and
scenario and contain the same input bytes. The paired experimental design
defines which language-specific recipes implement that scenario. A recipe
written for another language needs an explicitly constructed SDK recipe for
JavaScript.

```sh
node benchmarks/cross_binding/replay_pipeline_archive.mjs \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --archive "$WASM_RESULT" --reference "$R_RESULT" --tolerance 1e-8
```

This replay command covers single-output SDK prediction. The pilot also
exercises spectral axes and detailed transform outputs through the Python
SDK. Model-free transform replay in the DAG SDK and adapters for the rest
of the catalog still need qualification.

The Python SDK regression campaign runs PLS, PCR, Ridge and SimplePLS from
matched recipes. Use `--extended-models` for RidgePLS, locally weighted PLS,
Gaussian process PLS and final-window RecursivePLS. Use an installed Python
SDK, the Methods binding and its matching native library, and the Core SDK
module for archive storage.

```sh
python -m benchmarks.cross_binding.run_prediction_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --out /tmp/qualification-python-prediction
python -m benchmarks.cross_binding.run_prediction_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --replay "$PYTHON_RESULT"
```

The recipes explicitly select the current Python legacy engine. The SDK
stores the design matrices in float32. Both estimators receive those exact
values in float64 and use the same calibration folds. Each archived result
comes from the final fit on the full calibration partition, with predictions
joined by held-out sample ID. The SDK receipt records the reference and binding
versions, numerical runtime and tested scenario. The archives contain the
dataset, recipe, execution receipt and prediction results.

`--third-party` adds independent libraries to the same SDK recipes for two
single-response PLS, two PCR and two multiblock scenarios. It runs in the
Python SDK environment and requires IKPLS 6.1.2 with NumPy 2.4.6, plus R 4.3.3
with pls 2.8.5, mixOmics 6.26.0 and multiblock 0.8.10. The IKPLS operand fits
`ikpls.numpy.PLS` algorithm 1 with centering and without scaling, once per
response. It refuses a fit when IKPLS keeps fewer numerically stable
components than requested. Beyond the numerical rank, IKPLS 6.1.2 repeats the
last stable coefficients, whereas IKPLS 1.2.2.post1 and scikit-learn keep
fitting rounding noise. On a float32 rank-one 32 × 80 design with three
components, IKPLS 6.1.2 stops after one component. Its relative RMSE against
scikit-learn is `2.36e-3`, and IKPLS 1.2.2.post1 gives `7.14e-4`. Staging still
reads archives that record IKPLS 1.2.2.post1 with NumPy 1.26.4 and reports that
profile. A fresh run or replay requires the current pins.

Run the same pipeline structure for preprocessing with `--profile scaling`,
`--profile spectral` or `--profile scatter-signal`. Both alternatives receive the same input values and
the observer records the complete held-out spectrum, sample IDs and axis.
Gaussian and Savitzky–Golay cover padding modes and derivative settings.
The gradient and Norris–Williams profiles exercise several step sizes,
and the scaling profiles use tall, wide and square matrices. The transform
receipt compares the stored SDK outputs at the recorded precision. It also
records the elapsed SDK call when available, including scheduling and output
capture.

The `--profile baselines` option runs pybaselines inside the paired Python
SDK recipe. In `pls-normal-tall-v1`, AirPLS agrees through the fourth solve to
`1.28e-11` in binary64. Two residuals change sign between the banded solvers,
so Methods stops after counting one negative residual and pybaselines 1.2.1
continues after counting three. The recorded maximum output difference is
`0.09337` in that scenario. The two archives replay exactly, and the standalone
C++ probe reproduces the Methods SDK result. The failed comparison remains in
the method's n4a evidence.

```sh
python -m benchmarks.cross_binding.run_transform_qualification --profile spectral \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --out /tmp/qualification-python-spectra
python -m benchmarks.cross_binding.run_transform_qualification \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --replay "$PYTHON_SPECTRAL_RESULT"
```

When a documentation build includes the relevant browser receipts, open the
method's n4a view to inspect its predictions, residuals and RMSE. The replay
page can refit the saved JavaScript recipe on the test data or a local JSON
input with separate fit and evaluation partitions. A local upload produces
measurements on that input. Archived reference comparisons pair results from
the same saved dataset by evaluation sample ID. Spectral runs show an overlay
for a selected sample, the maximum difference across the whole evaluation
partition, and both archived results.

### Rerun sealed fixtures with the current SDK

Build Methods and install the matching owners before the run. Point
`PYTHONPATH` at the selected Python SDK source and set `N4M_LIB_PATH` to the
exact Methods library. Set the OpenMP, OpenBLAS, MKL and Rayon thread limits
to one for the portable timing baseline.

```sh
python -m benchmarks.cross_binding.rerun_prediction_fixtures \
  --preview "$FIXTURE_PREVIEW" --core-sdk "$CORE_JS" --node "$NODE" \
  --out "$NEW_PREDICTION_EVIDENCE"
```

The runner opens both archived operands through Core, verifies the common
dataset digest and keeps the estimator recipes and fold parameters. It
runs the Python pair with `engine="dag-ml"` and records the engine receipt,
the fixture digest and each elapsed observation. Its timing summary divides
the reference mean by the Methods mean over the same passing pairs. Cases
requiring an R or Octave reference remain in the inventory so their
independent reference can run in its own SDK.

For CPU or CUDA build variants, use `run_sdk_prediction_variants --strict-dag`
with an index of the new sealed inputs. Each timed build now has its own
runtime and host identity. Dispatch probes run separately and produce no
timing sample. Use `run_matched_classification_routes --strict-dag` with
the sealed classifier pair. The QDA qualification captures held-out
probabilities from the estimator fitted by DAG-ML and verifies the class
and sample order of that same inference.

Use `run_wasm_fold_routes fixtures` to execute the sealed splitter cohorts
with a new pin for the Methods WASM bytes. The Core pipeline signs the
folds and runs CV or holdout followed by refit. The receipt compares the
signed folds with a fresh direct Methods splitter and audits leakage.
The pipeline and the direct splitter each retain an elapsed measurement
for their own workload.

### Matched regression cohort across C++, Python, Core WASM and Rust

Use the staged SDK index from the Python regression campaign for the input
dataset and recipes. The following command runs the standalone C++ and Python
Methods endpoints again, runs a fresh scikit-learn reference pipeline, compares
the BLAS and portable pipelines, and runs an independent Core WASM pipeline.
Build the portable and BLAS presets with benchmark targets and embed the same
clean Git revision in both native libraries and the WASM binding. The
[dispatch witness](../benchmarks/cross_binding/README.md) records eligible BLAS calls.

```sh
python -m benchmarks.cross_binding.run_matched_pls_routes \
  --preview "$N4M_SDK_EVIDENCE_ROOT" --out /tmp/qualification-matched-pls \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --revision "$(git rev-parse HEAD)" --auditor "$N4M_DISPATCH_WITNESS" \
  --build dev-release build/dev-release/bench/cpp/n4m_qualify_predict build/dev-release/cpp/src/libn4m.so \
  --build blas-on build/blas-on/bench/cpp/n4m_qualify_predict build/blas-on/cpp/src/libn4m.so
```

Select another test with `--scenario` and supply `--build` for `omp-on`
or `blas-omp` when those profiles are available. Each build uses the thread
setting of its qualification profile. The run records numerical conformance
separately from observed accelerator dispatch.

The same runner covers every regression profile whose paired recipes the
Python SDK campaign generates. These are PLS, PCR, Ridge and simple PLS on
the release designs, and the 26 registry profiles on their tall and wide
designs. The registry profiles include latent, kernel, local, ensemble,
multiblock, sparse, robust, transfer and generalized-linear models.
The runner requires both archived recipes to equal the matched
binding and reference recipes of that campaign, and the binding operator to be
the owner's `n4m.roles` class for the method. Ridge uses `alpha = 0.75`
against scikit-learn `Ridge(solver="svd")`. LW-PLS uses the recorded
neighbourhood against a query-local weighted scikit-learn `PLSRegression`.
The other references are the live R, Octave, NumPy, scikit-learn and diPLSlib
implementations named in the campaign. Their recorded versions must equal
those of the archived reference.
Only PLS and PCR have a standalone C++ prediction endpoint, so the other
methods skip that comparison. Core 0.5.0 role pipelines pass only X and y to
Methods. The Core WASM and Rust routes therefore run a method only when the
native manifest declares no other required fit input, such as `blocks`,
`feature_groups` or `target_domain`. The recipe must also have no SDK row
weights or missing spectra. The Core WASM fits of the excluded cases run
separately, with [named fit inputs](#archived-regressions-with-named-fit-inputs).
Each output directory has a `routes.json` that
lists the comparisons by kind, the reference versions and any excluded routes
with the reason. The dispatch witness may observe no BLAS or OpenMP call for a
variant. In that case the variant only shows that the compiled profile gives
the same result.

The runner verifies the exact estimator inputs at full calibration fit and
held-out prediction. For this profile, numeric targets use the binary32
storage precision of the Python SDK before binary64 fitting. The C++ operands
stay in the direct result index. Core seals each pipeline's recipe and results
in its own archive. The [Rust Core probe](../benchmarks/cross_binding/rust_pls_qualification/README.md)
runs the same final fit and prediction through the dynamic binding. The shared
comparison scope covers these operations and their ordered held-out outputs.

#### Standalone C++ and Python reference on the archived prediction inputs

The CLI campaign opens the matched pipeline archives through Core. It reruns
the recorded scikit-learn estimator directly and uses the public C ABI for the
portable and accelerated Methods builds. The exact calibration and held-out
estimator inputs must match the fingerprints of the sealed runs. The direct
reference must also reproduce its sealed SDK predictions. The output preview
keeps the original archives and adds the standalone outputs and comparisons to
the matched receipts.

```sh
python -m benchmarks.cross_binding.run_matched_prediction_cli \
  --preview "$MATCHED_PREVIEW" --out "$MATCHED_PREVIEW_WITH_CLI" \
  --build-root build --revision "$N4M_REVISION" --core-sdk "$NIRS4ALL_SDK_MODULE" \
  --method models.specialized.gpr_pls --method models.pls.pls_fit_simple
```

Use the same Python environment as the recorded reference, including its
NumPy and scikit-learn versions. For weighted fits the runner first replays
both SDK refits, verifies their predictions, and records the exact weight
vector fingerprint. It then supplies those weights to the direct C++ and
scikit-learn calls. Declared blocks, feature groups, missing data and
target-domain inputs use their own qualification protocols.

For `models.multiblock.o2pls`, use the same command with `--method models.multiblock.o2pls`
and the NumPy version in the sealed full-basis reference. The direct comparison
uses relative RMSE with a maximum of `1e-10` and checks that the independently
rerun reference reproduces every sealed prediction exactly. `--measure-timing`
runs one case at a time and records the median of three single-thread fit and
prediction measurements after a warm-up. The table shows the measured machine
and scope for the portable C++ and reference operands.

### Portable C++ executed in an nirs4all pipeline

The catalogue uses one reference identity in both execution modes. When a
method has no independent implementation, its portable n4m C++ implementation
is the reference and the card has no external delta. Analytical controls are
kept as separate evidence of the specification.

For eligible spectral pipelines, the qualification runner replaces only the
method node with an estimator that invokes the standalone C++ probe. The Python
SDK drives the pipeline and the probe calls the public C ABI. The runner
verifies the calibration and held-out inputs, compares the held-out outputs
with the binding pipeline, and seals a results-only C++ archive.
When there is an external reference, the C++ run has its own row beside the
language binding. The site recomputes its delta against the same external
archive, preserving the reference identity and measured limit. The C++ column
in the validation matrix reports that comparison for the selected execution
mode. For a method that uses C++ as its reference, the scientific control
remains available in the run details.
For a verified WASM replay of a binary32 SDK capture, the WASM output is
rounded to the capture's storage precision before comparison. The table
explains the precision and reports the unrounded difference in the run note.

```sh
python -m benchmarks.cross_binding.run_cpp_pipeline_reference \
  --preview "$MATCHED_PREVIEW" --composition "$COMPARISON_JSON" \
  --out "$MATCHED_PREVIEW_WITH_CPP" --build-root build \
  --revision "$N4M_REVISION" --core-sdk "$NIRS4ALL_SDK_MODULE"
```

This runner covers float64 spectral fit and transform with the declared
calibration features and, for supervised transforms, the numeric calibration
targets delivered by the SDK. The legacy SDK stores numeric regression targets
in binary32. The runner checks the actual values passed to C++ against that
representation. Its report counts the cases outside that profile by method. Pipelines with named axes, target domains or
other controller-specific inputs require their paired execution profile.
The SDK resampler is the exception for named axes. Its recipe archives every
native option (`target_wavelengths`, `method`, `bounds_error`, `axis_unit`) and
the controller hands over its stored binary32 matrices, which the run checks bit
for bit. The dataset axis is labelled from the axis the owner publishes, never
from the recipe.

The campaign only selects a scenario whose composition marks the C++ row as the
canonical operand; the one other way in is a verified identity proof whose archive
also attests the execution, described below, and there is no flag that widens the
choice without one. For the audited
`nirs4all.operators.transforms.Resampler` the stager and the pipeline annotation
publish the callable it runs, `scipy.interpolate.interp1d`, at the SciPy version
the archive records, and keep the wrapper in the row note. They do so only when
`benchmarks/cross_binding/wrapped_reference.py` is satisfied by the recipe
operator and options (a target grid is declared, since the wrapper is a
pass-through without one), the explicit legacy-engine route, a clean audited SDK
commit and a recorded SciPy version. A row that names the callable without that
proof is refused. The canonical reference matches on callable and exact version in
both modes, so the direct live evidence and the SDK archives must run the same
SciPy. The release gate pins the live spectral environment
(`parity/environments/spectral-live-python.lock`) and rejects direct cells
measured at another version. An SDK archive recorded at a different SciPy is
marked as another version and its C++ row is not counted as the canonical operand.

A sealed SDK reference archive records the label of the harness function that
produced it and the versions of the SDK interpreter, which can differ from the
canonical third-party reference (callable, language, package version) without
the numbers being different. `benchmarks/cross_binding/reference_identity_proof.py`
establishes by execution, for every case that lacks a C++ row, in one batch,
whether a fresh call of the canonical callable reproduces the sealed output (a
standalone witness; whether the archived run itself executed it is decided
separately, see the attestation below):

```sh
python -I benchmarks/cross_binding/reference_identity_proof.py \
  --preview "$MATCHED_PREVIEW" --composition "$COMPARISON_JSON" --out "$PROOFS" \
  --spectral-python "$SPECTRAL_PY" --r-env "$R_PREFIX" --revision "$N4M_REVISION"
python -m benchmarks.cross_binding.run_cpp_pipeline_reference --kind spectra \
  --preview "$MATCHED_PREVIEW" --composition "$COMPARISON_JSON" --reference-identity "$PROOFS" ...
```

The pinned interpreter (`reference_identity_worker.py`, run with `python -I`)
calls exactly the canonical callable on the archived input bits with the
archived options. The claim table maps one canonical symbol to the harness
labels it can attest, the distributions behind it and its call, and allows no
glue beyond a declared scalar, a tuple concatenation or a unit. A case becomes
the canonical operand only when the archive is intact, the options map without
adjustment, each distribution is at the pinned version and its loaded file
matches its install record (PyWavelets reports `__version__` 1.8.0 for 1.9.0 and
1.10.0, so the installed metadata decides), the traced callable ran, its output
equals the sealed output after rounding to the archive precision, and the
identity so formed equals the method's canonical measurement field for field.
The proof file records the input, output and archive digests, the worker,
interpreter and lock digests and the measured packages; it records no timing.
The campaign and the site re-verify each receipt against its archive, and a
receipt the archive does not support is refused. A method whose canonical
reference is native keeps C++ as the reference. Everything else keeps its
canonical control and is reported with its reason: a composite harness
function whose third-party callable is only a primitive, a reference of another
kind than the canonical one, or an output that differs (for example an epsilon
floor the third-party callable does not apply). Nothing is adapted to pass.

The claim table also holds the whole-method R functions `prospectr::msc` and
`prospectr::standardNormalVariate`, executed by `Rscript --vanilla` on raw
binary64 files so that R reads the archived bits and returns the bits it
computed, and the same named callable at the pinned version for the sealed
references that ran an older one (`numpy.gradient`, `scipy.signal.savgol_filter`,
`scipy.ndimage.gaussian_filter1d`, `sklearn.preprocessing.normalize`). The R
environment records the version and the digest of the installed code database
and of its compiled library. `prospectr::standardNormalVariate` always centers
and scales each row with the sample standard deviation: the claim maps only
`with_mean`, `with_std` and `ddof=1`, and an option set it cannot express (ddof 0,
centre-only, scale-only) is refused, not adapted. A row without spread is 0 / 0
for it, so the function returns NaN where the SDK reference and Methods give an
exact zero row. The claim declares that rule (`constant_rows`). The proof requires
the callable to return no value on exactly those rows and the sealed output to
hold the declared zero there, compares every other row element for element and
records the excluded rows in the receipt (`reproduced_defined_rows`). The receipt
verifier re-derives the rows from the archive and the published row note names
them, so the difference stays visible.

```sh
python -I benchmarks/cross_binding/reference_identity_proof.py attach \
  --preview "$MATCHED_PREVIEW_WITH_CPP" --proofs "$PROOFS" --out "$ATTACHED_PREVIEW"
```

`attach` adds the verified receipt to cases that already hold a native C++ row,
without touching that row's archive or its comparison.

A proof is a standalone witness, not an execution of the archive. The worker runs
in a separate pinned interpreter (or, for `prospectr`, in `Rscript`), so equality
with the sealed output shows what the callable computes on the archived bits and
not that the archived pipeline called it or at which version. A row therefore
takes the canonical identity, and a C++ row becomes the canonical operand of an
n4a pipeline, only when the archive's own SDK execution receipt also attests it
(`reference_identity_proof.attestation_refusal`): the archive was recorded by
`nirs4all.run` in the language of the callable, its `execution_attestation`
lists exactly the claim's callables with at least one call each, and every package
of the claim is recorded verified against its install record at the version the
witness ran. A different package version, language or callable is refused, never
mapped. Without the attestation the row keeps the identity the archive recorded,
the witness stays on it as `identityWitness` and as a note ("Standalone witness,
not executed by the archived run: …, with the reason"), the campaign does not
inject the operand (`standalone_witness_not_attested` in its report) and the case
keeps its canonical control. An R callable can never be attested by a Python SDK
archive: the R reference needs an archive recorded by the R SDK controller.
`wrapped_reference.py` is unaffected: it names the SciPy callable behind the
audited SDK Resampler from the recipe, the route, a clean audited commit and the
SciPy version the run recorded, and that path stands on its own.

The Python SDK recorder writes the attestation while `nirs4all.run` executes
(`sdk_execution_attestation.attesting`; opt-in, a run outside it records what it
always did). The SDK restores a function step by importing its `module.name`, so the
counting wrapper replaces the callable where the SDK, the public module and the
harness table find it and calls the original with the original arguments.
`run_transform_qualification --profile canonical-execution-pilot` re-runs the
`spectral` profile's Gaussian, Savitzky-Golay and first-derivative recipes this
way. Run it in the interpreter whose package versions are the canonical
reference's (`spectral-live-python.lock`, with the SDK on `PYTHONPATH`): the
archive then attests the canonical versions and `proven_cases(..., attested_only=True)`
admits it. The `elapsed_ms` of such a run includes the counting wrapper and is not a
timing result.

A recorder label that names a NumPy equation for a package never calls that
package, so its archive records zero calls and the proof refuses it. The four
astropy claims (`astropy.units` dimensionless to percent, percent to
dimensionless, dimensionless to dex, dex to dimensionless) and the
`sklearn.preprocessing.MinMaxScaler` claim of `reflectance_from_references`
therefore have SDK reference nodes that are the callable itself:
`run_transform_qualification.CLAIMED_REFERENCES` registers one `FunctionTransformer`
function per claim, and each runs the call of the proof worker's claim
(`reference_identity_worker.CLAIMS[...]["call"]`) with the node's recorded options. The
proof's standalone witness and the SDK run execute the same code, so the harness
holds no second implementation of their science and the node's label is the
one its claim attests. Both claims read the evaluation block only (a unit
conversion and the explicit white/dark pair have no state fitted on the calibration
rows), so the stateless SDK step is the same call. The canonical identity of the
projected reference stays the composition's measurement, not the node label.

The astropy dex conversion has no lower bound; the recorded `epsilon` of
`to_absorbance` is an option of the Methods operator only. Where that floor binds
(the percent variants on inputs below it) the reference and Methods differ, and
the comparison is recorded as a failure with its size (`TransformProfile.record_failure`)
instead of being asserted away or relaxed: the floor is a measured limitation until
its semantics are settled.

The same proof and attestation cover the reference of a generated calibration
batch, whose node is the augmenter instead of a transform. The sealed recipe
must declare the callable it stands for (`reference_symbol`), carry the batch
control that draws one generated row per calibration row (`count 1`,
`selection all`, `variation_scope batch`) and an augmenter seed equal to the seed
the run recorded, and the output must hold the generated rows, their origin
identities and their inherited targets in calibration order. The claim then runs
on the archived calibration rows. `scipy.interpolate.UnivariateSpline` (cubic,
unit weights, band index as abscissa, smoothing budget `1 / channel count`) is
the claim of `augmentation.splines.spline_smoothing`; SciPy owns the callable, so
the identity is that callable at the installed SciPy version, never a composite of
NumPy and SciPy, and NumPy is attested as the array library it ran on.

The augmentation harness oracle hands the spline to a child process, which an SDK
run cannot attest. `run_augmentation_qualification --shared-oracles --method
augmentation.splines.spline_smoothing --attest` therefore runs the same equation
in the SDK's own process (`spline_reference_in_process`, bit-identical to the
oracle) inside `sdk_execution_attestation.attesting`, in the interpreter that
holds the catalog's pinned versions (NumPy 1.26.4, SciPy 1.11.4; the prediction
lane's `venv-sklearn14` with the SDK dependency overlay of
`pinned_reference_runtime`). The recorded archive carries the call count (one per
calibration row) and the verified package versions. The recorder also keeps the
warnings the callable raised while it ran, with their counts, under
`execution_attestation.warnings` and raises them again unchanged; the proof records
the same table for its own call (SciPy's FITPACK "s too small" notice on a noisy
calibration row is part of what the spline computed, and is never hidden). Pass the
same interpreter and `parity/python_generator/requirements-lock.txt` (the lock that
pins those two versions) as `--spectral-python` and `--lock`.

For matched Python regression, add `--kind prediction`. The SDK runs the
recorded folds and final refit, and the estimator adapter forwards each
prediction with the corresponding calibration to the C++ probe. It verifies
the effective features, targets and held-out rows against the paired pipeline
and retains the observed calibration-weight fingerprint when the recipe uses
fit influence. The selected reference package and version stay the same.
For original methods, the native prediction is the reference for the SDK
binding. The analytical or fixture control stays linked in the run record.
Backend variants keep their declared comparison metric and tolerance when
their difference is recomputed against the C++ prediction.
For splitters (`--kind folds` with `--cpp-role-runner`), agreement also
requires exact within-fold ordering. The runner verifies the calibration
targets and the ordered group membership for supervised group splitters.
Replay C++ fold archives with
`python -m benchmarks.cross_binding.run_splitter_qualification --cpp-role-runner ... --replay ...`.
Replay C++ spectral augmentation archives with
`python -m benchmarks.cross_binding.run_augmentation_qualification --replay ...`.
Both commands require `--core-sdk`, the recorded Python SDK and
`N4M_LIB_PATH` pointing to the recorded library. Augmenters that require
wavelengths receive the coordinates supplied by the SDK from the recorded
input axis.
Probe calls include fitting and process overhead, so the comparison table
uses this route for numerical qualification. Replay a sealed C++ prediction with
`python -m benchmarks.cross_binding.run_sdk_prediction_variants --replay ...`
using the same SDK environment, probe and native library. The replay verifies
the recorded inputs, fit weights and predictions.

Use `prediction_build_conformance replay` to rerun an existing Python SDK
prediction on the CPU builds. Select the archived cases with `--case`, or pass
a list in `--cases`. Add `--cuda-library` with the CUDA library and `--device`
with an adapter index or UUID to verify the GPU on those same cases. Then use
`prediction_build_conformance attach --include-cuda` to attach the measured
builds to the original cases. The portable refit must reproduce the archived
outputs and metrics exactly. Each build receipt records the primary archive
digest, and the CUDA receipt also records the adapter and witnessed dispatch.
The recorded reference and the scenario ID stay the same for every build.
The same runner accepts multiblock observation and stack qualification recipes.
For a recipe with multiple outputs, every named output must meet tolerance.
The table reports the largest relative RMSE, with each output retained in the
archive.

For typed diagnostics, add `--kind diagnostics`. Build
`n4m_diagnostics_live_native` in the same preset as the archived SDK binding.
Run `--diagnostic-build dev-release` for TreeSHAP, the nonlinear SHAP
fixture and resolved PCA. Continue from that output with
`--diagnostic-build analysis-all` for fANOVA and mixed effects, setting
`N4M_LIB_PATH` to that preset's library. Use the Python and SDK revisions
in each source archive. The controller reads the same sample-aligned typed
arrays and executes the public C ABI through the standalone C++ probe. It
checks each field against the recorded independent implementation and
requires exact agreement with the matched binding and exact replay of the
new archive. When C++ itself is the reference, the binding must reproduce the
ordered typed outputs exactly. The results preserve the field-level
differences and tolerances.
The mixed-effects reference uses R lme4 2.0.1 with the bobyqa optimizer.
The native fit refines TrustBQ with a budgeted COBYLA pass controlled by
the requested relative objective and parameter tolerance. A final Newton
refinement uses the remaining budget to reduce the profile variance score.
The independent control in `benchmarks/campaign/optimizer_precision.py`
checks the reflectance fixtures using orthogonal variance subspaces at
50 and 80 digits, including one-sided scores at a zero variance.

The PLS monitoring comparison runs `mdatools::pls` with SIMPLS in the R SDK
on the stored centered and uncentered rank-one datasets. The stock run
publishes mdatools' T², Q and data-driven moment limits. The adapted run uses
the same mdatools scores and residuals. It divides squared scores by the
centered calibration sample variance and computes the declared empirical
type-7 limits before applying the alarm rules. The two profiles explain why
Q can agree closely while T² or the alarms differ. The archived runs keep
the exact R, SDK and mdatools versions and all ten fields.
[mdatools distance definitions](https://mda.tools/docs/pls--distances-and-outliers.html)

Run `python -m benchmarks.cross_binding.mdatools_monitoring --help` for the
batch that attaches both R SDK results to the existing C++ comparison scopes.
Use `--method diagnostics.pls_diagnostics` for the two calibration-only
datasets. Those comparisons use the same stock SIMPLS decomposition.
The R comparison derives DModX from the calibration Q values with the
rank-one residual degrees of freedom. On the uncentered fixture, the
stock mdatools T² differs by up to 6.1462. Using the centered sample
variance of the same fitted scores reproduces the n4m diagnostics to
within `6.3e-15` across the measured fields.

HDBSCAN and the PLS-Cox head have no probe fixture, so `--kind diagnostics`
skips them unless `--cpp-role-runner PATH` names `n4m_standalone_role_runner`.
With the runner, the controller makes public C calls through it instead of the
probe: `n4m_cluster_hdbscan` on the archived matrix and its four archived
arguments, and the manifest estimator `models.heads.pls_cox` fitted on the
calibration rows and predicted on the held-out rows for the linear risk. The
runner computes nothing itself. The archived parameters must equal the C ABI
arguments exactly, and the runner and the SDK must load the same `libn4m`. The
archive records the runner digest as `native_probe_sha256`, and the cold replay
refuses another runner. The HDBSCAN comparison keeps its structural checks of
the partition and the condensed tree, and the Cox linear risk keeps its
relative RMS tolerance.

For PLS-Cox, the independent reference runs the R `pls` score fit and
`survival::coxph` with Breslow ties. The in-tree NumPy control remains visible
for calibration risk only. Its `predict` method reads the fitted calibration
rows, so it cannot qualify the held-out prediction.

The two-observation PRESS checks leave one calibration row in each fold.
The predicted value is the training response, so responses `(5, 8)` and
`(-7, 1.5)` give PRESS 18 and 144.5 respectively. Scikit-learn 1.9.1
`PLSRegression` rejects a one-row fit. R `pls` 2.8-5 `plsr` rejects a
positive component count on the same folds. Those stock estimators can
compare fitted latent components on datasets with estimable folds.

The local-density fixture with five identical rows has zero reachability
distance. Methods reports undefined density for each row. Scikit-learn
1.9.1 `LocalOutlierFactor` adds a positive constant to the mean reachability
distance and returns an outlier factor of 1 for every row. The training and
novelty comparisons on nondegenerate data use the same scikit-learn class.

The model-selection diagnostic takes a matrix of fold RMSE values and
selects the first component count within one standard error of the first
minimum. R `pls::selectNcomp(method = "onesigma")` expects a fitted model
with observation-level cross-validation predictions. It uses residual
standard errors for the individual candidates. Its stock call refuses
the fold summary input, so the two boundary scopes report the actual
refusals alongside the n4m selections.

Run `python -m benchmarks.cross_binding.diagnostic_external_boundaries
--help` to reproduce the stock calls. The archives retain the same
inputs, the stock callable and runtime, and the measured availability
counts or rejection messages. Each stock result is also replayed in a
fresh process.

The fANOVA reference is the authors' package, `fanova.fANOVA` on a `pyrfr`
forest (automl/fanova commit 46eb0053, pyrfr 0.9.0, ConfigSpace 0.7.1). The
package is non-commercial, so it is not vendored. Build it into a private
target from `parity/environments/fanova-references.lock` (the lock header gives
the recipe, which needs SWIG 3.0.12 because SWIG 4.2 gives the pyrfr modules no
shared types), set `N4M_FANOVA_REFERENCE_DIR` to that directory, and run the
same recorded designs through `nirs4all.run` (`run_diagnostic_qualification
--suite initial --entry fanova`, `--replay` to verify the sealed archives) and
the CLI receipt (`diagnostics_live_evidence --entry fanova --analysis PROBE`).
Both execute the same function, versions and declared callables
(`stock_fanova.CALLABLES`). The SDK recorder attests that each ran, and the
archives hold only the numeric fields, controls and identities, no fitted model.
The training streams are not shared (`pyrfr` uses `minstd_rand0`, n4m
`std::mt19937_64`), and the receipt records that difference together with the
design guarantee that makes the exact tree integral unique. It also keeps the
stock package without bootstrap and the NumPy finite factorial integration as
controls, which are not external full-method claims. A fANOVA-only receipt names
its entries, so the release gate, which needs every scenario, still refuses it.

Replay the portable diagnostic cohort on the BLAS, OpenMP and combined CPU
builds with the same SDK and Python interpreter as the source archives:

```sh
python -m benchmarks.cross_binding.replay_sdk_cpu_builds \
  --preview "$MATCHED_PREVIEW" --out "$MATCHED_PREVIEW_WITH_DIAGNOSTIC_BUILDS" \
  --build-root build --revision "$N4M_REVISION" --core-sdk "$NIRS4ALL_SDK_MODULE"
```

The portable run must reproduce the archived typed outputs exactly before the
three build comparisons are published. Each result records the input archive
digest and the comparison of every field. This protocol measures agreement
between builds. Backend dispatch measurements use the separate runtime
witness protocols.

Run the same command after recording the portable operand of a CUDA sweep to
complete its remaining CPU builds. The portable refit must reproduce that
operand exactly. Each accelerated CPU result is compared with the original
CUDA primary using the counter protocol below and appended to the existing
build receipts.

When the site is projected, `apply_sdk_cpu_builds` re-reads each sealed build
archive once and recomputes its receipt with the same checks as the matrix
(`sdk_cpu_build_evidence.typed_row`): method, scenario, role `variant`, mode,
recipe, dataset digest, SDK and host identity, execution route, Methods
revision and build identity, the source archive digest and the typed
comparison. Each build becomes a `buildConformance` record whose comparison
names its check (`kind`). The release matrix recomputes that comparison from
both archives and credits the build without any displayed row. The raw
`partitionBuilds`, `selectionBuilds` and `diagnosticBuilds` receipts stay on
the case. A build is displayed as a variant row only when its run recorded a
backend call of that build (`backend_dispatch`) or when its comparison failed;
replays that recorded no dispatch witness show no row, and no row carries a
timing.

#### Portable operand of a CUDA primary (`sweep-backend-counters-v1`)

A scope whose primary archive ran on CUDA has no portable baseline: the five
`utilities.sweep` CUDA scopes record the device dispatcher counters of their
GPU run, and the matrix reports their portable cell as `build_cuda-on`. The
primary archive stays the scope's primary, byte for byte, with its GPU dispatch
provenance. The simplest contract that supplies the baseline is one paired
portable operand, the same archived recipe and inputs replayed with the archived
SDK on the portable library:

```sh
python -m benchmarks.cross_binding.replay_sdk_portable_operands \
  --preview "$PREVIEW" --out "$PREVIEW_WITH_PORTABLE_OPERANDS" --method utilities.sweep \
  --build-root build --revision "$N4M_REVISION" --core-sdk "$NIRS4ALL_SDK_MODULE"
```

Each replay is sealed as a results-only `variant` archive
(`<case>/cpu-builds/python-diagnostics-dev-release.n4a`) on the primary's
dataset digest and recorded as a `diagnosticBuilds` receipt. `apply_sdk_cpu_builds`
turns it into a typed `buildConformance` record of build `dev-release`, the
method's baseline, and the matrix credits the baseline cell as a *matched build
check* only when the primary archive is identified as an accelerated build, the
record names that primary by SHA-256 and its comparison replays from both
archives. Only a typed record may name the baseline build.

The comparison is the diagnostic comparison of `sdk_cpu_build_evidence`. Every
field keeps its strict check (`atol = rtol = 1e-12`, integers exactly, the
`comparison_tolerance` of the original protocol equal on both archives); the
original protocol tolerance (`atol 1e-8`) is never widened. Only when exactly one
of the two builds reports CUDA in its recorded capabilities do the five
dispatcher counters of `utilities.sweep` stop being compared against each
other, because they say where each fit ran. They become witnesses
(`comparison.backend_counters`, profile `sweep-backend-counters-v1`):

- the build without a device must record the counters that the other implies:
  the total of host and device PLS fits is conserved, no device fit or device
  batch exists, and the ridge counter is unchanged;
- `candidate`, `primary` and `expected_without_device` hold the observed and the
  implied values, and `passed` is part of the status, so a portable run that
  claims a device dispatch, loses a fit or batches on the host is a recorded
  failure, never a pass;
- the CUDA expected-counter check of the primary against the independent
  reference stays in `diagnosticFields` unchanged.

Any other operation or pair of builds, including builds without a device on
both sides or with unrecorded capabilities, keeps comparing every field. A
change of the rule changes the profile name.

Use the same command with `--kind folds` or `--kind retention` to replay
splitters or calibration filters on all three builds. For splitters, build
agreement requires identical membership and within-fold order. Comparison
with a scientific reference follows its declared membership rule and also
reports ordering differences. For calibration filters, the comparison checks
the mask and retained sample identities. The controller verifies that the
held-out test partition stays intact.

Use `--kind selection` for spectral feature selectors and column filters.
For archived R recipes, also pass `--host r --r-sdk-source "$R_SDK_SOURCE"`
with the SDK source recorded in the archive and the corresponding R package
environment. Build agreement requires the same selected columns, their order
and the held-out projection. Recipes that also predict must keep the ordered
held-out sample IDs and reproduce the predictions within a maximum absolute
difference of `1e-8`. Comparisons with independent references follow the
published rule for each recipe.

### Stock R package transforms through the R SDK

The R SDK runs a closed set of stock package callables as pipeline steps
(`nirs4all_external_transform("prospectr.msc")` and
`"prospectr.standardNormalVariate"`). Two records of this stay apart:

- The **owner proof** is the R SDK owner's sealed archive under the wire
  `nirs4all-r.external-transform-qualification`. It holds the stock callable in
  a fresh process that never loads the SDK, the same callable through
  `nirs4all_fit`, `nirs4all_predict` and `nirs4all_preprocess` with traced call
  counts, and the equivalent n4m C++ role under the rule
  `|a - b| <= 2e-12 + 2e-11 |b|`. It ran the owner's own scenarios, so it is read
  under its wire. It is linked to a Methods scope only when its blocks equal the
  scope's bit for bit and its recorded source names the scope's dataset member and
  Python reference archive (never for the prospectr scopes, always for the twelve
  Kubelka-Munk ones). Even then it is a link, not a comparison.
- The **Methods run** is a new `third_party` archive sealed under the Methods wire
  after the original R SDK entry point ran on the exact `dataset.json` of one
  scope. Only it enters a scope's comparison.

```sh
python -m benchmarks.cross_binding.run_r_external_transforms owner \
  --preview "$PREVIEW" --lane "$OWNER_LANE" --out "$OUT/owner-verification.json"
python -m benchmarks.cross_binding.run_r_external_transforms measure \
  --preview "$PREVIEW" --lane "$OWNER_LANE" --owner-report "$OUT/owner-verification.json" \
  --rscript "$RSCRIPT" --direct-libraries "$PACKAGE_ONLY_LIBS" --sdk-libraries "$SDK_FIRST_LIBS" \
  --native-library "$LIBN4M" --scratch "$SCRATCH" --out "$OUT/measure"
python -m benchmarks.cross_binding.run_r_external_transforms stage \
  --preview "$PREVIEW" --sealed "$OUT/measure/sealed" --attach --out "$OUT/mini-after"
```

For a new Methods candidate, use `measure --sdk-source "$R_SDK_CHECKOUT"`
in place of `--lane` and `--owner-report`. The command builds and installs the
clean R SDK checkout in the campaign's scratch directory. Pass its dependency
libraries through `--sdk-libraries`, including the `n4m` R binding for `LIBN4M`.
The sealed archive records the checkout revision, the package and installed-code
digests, and the original binding archive's digest. The stager checks that both
SDK runs used the same archived dataset and exact Methods library.

`owner` checks every archive against the owner's checksum list, reads it through
Core under its wire, checks the pinned SDK commit, library and package versions,
the call counts, the digest of every archived output against the direct-process
record, and the n4m comparison. It then reports which Methods scope datasets each
owner dataset equals (none does, and the report counts the rows they share: the
SNV scopes are the owner's datasets with two rows of each block replaced, a constant
row and an outlier, and the MSC scopes share no row). The one owner case outside the rule is MSC with a +500 offset:
the reference mean is 500 with a spread of 0.19 (condition number about 1.4e6), so
stock `msc` differs from the centred two-pass solve by 6.1e-8 and n4m by 2.3e-13.
It is recorded as a difference and cannot be turned into a match.

`measure` decides, from each scope's own options and rows, whether the stock
callable can stand for it. A scope it can stand for runs twice in fresh processes
on the exact dataset member (checked against the scope's digest): the callable on
its own, and the R SDK entry point on the R-native recipe exported with
`scope = "r_native"` and read back. The SDK rows must equal the stock rows bit for
bit, each routed once through the callable, with row identities kept, a fitted
reference equal to the calibration column means, and the n4m role inside the
rule above. The archive keeps the SDK's binary64 held-out rows, the recipe as an
`r_native_sdk` graph (not the Python SDK graph), the R-SDK commit and tarball
digest, the installed package's code digests, and the link to the owner proof.
The scope's reference stores binary32 rows, so the comparison rounds the R rows to
that storage and says so (`left_rounded_to_binary32`); the unrounded difference is
kept beside it. The scope tolerance is used as it is.

The archived parameters and input rows determine applicability.

| callable | scope | outcome |
| --- | --- | --- |
| `prospectr::msc` | no option, no constant row | measured third party |
| `prospectr::standardNormalVariate` | centre and scale, `ddof=1`, no constant row | measured third party |
| `prospectr::standardNormalVariate` | any other option set | refused: the callable's only formal is `X`; no numeric cell |
| `prospectr::standardNormalVariate` | a row without spread | refused: the SDK stops before the call, the callable returns NaN (0 / 0) where n4m returns a zero row; no numeric cell |

The scatter suite measures three fitted MSC and three nonconstant SNV scopes.
At binary32 storage precision they agree exactly with their SciPy and NumPy
references, respectively. The R SDK's n4m route agrees with `prospectr` within
`1.1e-14` for MSC and `2.3e-15` for SNV on the held-out rows. The nine other SNV
option sets and the three scopes with a constant row retain their refusal
reasons. The NumPy SNV reference covers the full set of options and the
constant-row convention. The R function remains an independently measured
third party on the inputs where its definition applies.

### Stock R Kubelka-Munk through the R SDK

The same two records exist for the Kubelka-Munk pair, with the R SDK owner's
profiles `mdatools.prep.ref2km` (the forward: `callable(X / scale)`, domain
`(0, scale]`, no clamp and no epsilon) and `mdatools.prep.ref2km.uniroot_inverse`
(the inverse: one `stats::uniroot(function(r) km(r) - F, c(sqrt(.Machine$double.xmin), 1), tol = 1e-16)`
per value, scaled back; a negative `F` is refused). The runtime is pinned to the SDK
commit `7926d8e8`, R 4.3.3, mdatools 0.15.0 and stats 4.3.3.

```sh
python -m benchmarks.cross_binding.run_r_external_transforms owner --family kubelka ...
python -m benchmarks.cross_binding.run_r_external_transforms measure --family kubelka ...
python -m benchmarks.cross_binding.run_r_external_transforms stage --family kubelka ... --attach \
    --sealed <out>/sealed --sealed <out>/sealed-raw-default
python -m benchmarks.cross_binding.spectral_live_evidence --out <dir> \
    --method preprocessing.signal_conversion.kubelka_munk --method preprocessing.signal_conversion.from_kubelka_munk
```

Unlike prospectr, the owner's own datasets are the Methods scope datasets: all
twelve scope blocks (`pcr-heavy-square-v1`, `pls-normal-tall-v1` and
`pls-reflectance-wide-v1`, each as `fraction` and `percent`, forward and inverse) are
equal bit for bit to an owner dataset whose source names the scope's dataset member
and Python reference archive, so the owner archive is linked from each scope's run.
The owner's three domain archives (a reflectance of 0, a percent reflectance of
100.5, a negative Kubelka-Munk value in the held-out block) are refusals: the SDK
stops before the callable runs (no traced predict call) and they are never read as numbers. The Methods run is still its own record:
the original R SDK entry point is rerun on the scope's exact `dataset.json`, once as the
stock callable in a fresh `--vanilla` process (SDK not loaded) and once through
`nirs4all_fit` / `nirs4all_predict` / `nirs4all_preprocess`. The rows must be
bit-identical, the function bodies must have the same digest in both processes,
and the traced calls must be one whole-matrix `prep.ref2km` call per matrix for the
forward and one `uniroot` solve per value for the inverse. The held-out block must
share no sample id or row with the fitted block, and the n4m role is checked under
the owner rule.

The scope's reference stores binary32 rows, so the R binary64 rows are rounded to
that storage for the comparison (`left_rounded_to_binary32`) and the unrounded
difference is kept beside it. The tolerance (`atol 5e-7`, `rtol 0`) is unchanged.

**One reference callable in both modes.** The reference of the Kubelka-Munk pair is
the stock call, in the two execution modes: the n4a mode runs it through the R SDK
pipeline (route `r-mdatools-sdk`, graph `r_native_sdk`, cells `r:mdatools` for the
forward and `r:stats` for the inverse) and the CLI mode runs it as a standalone stock
`Rscript` next to the native probe (`spectral_live_evidence`). Both call the same
`mdatools::prep.ref2km` and the same `stats::uniroot`-over-`prep.ref2km` inverse, on
R 4.3.3, mdatools 0.15.0 and stats 4.3.3, and both record the callable digests. The
NumPy equation stays what it was, the scope's analytical control (row `python:numpy`):
since the adoption described below it is the control of the reference, not its operand.

The scope options are `{is_percent, epsilon}`. The n4m role clips the reflectance to
`[epsilon, 1 - epsilon]` (`1e-10` for fraction, `0.15` for percent scopes) before
`(1 - R)^2 / (2 R)` and `mdatools::prep.ref2km` has no form for that. The clip declares
the physical domain of the observed formula, so it is applied as one explicit named
step, `epsilon_clip`, in front of the unchanged stock call and nowhere else
(`benchmarks/cross_binding/qualification_drivers/km_epsilon_clip.R`, one function: divide
by the declared scale, clip to `[epsilon, 1 - epsilon]`, count and return the mask).
Both modes `source()` that very file (file digest `26abab22...`, function digest
`bbcecd58...`, identical in the six sealed R SDK archives and the twelve CLI cells). The
stock callable receives the clipped reflectance fraction and is never ported, wrapped or
retuned; the n4m role receives the original raw input and the actual epsilon option. The
adapter's mask is recorded per block (clipped elements, the digest of the mask and of the
input bytes) for the calibration and the held-out block, recomputed independently in
Python by the verifier, and a scope that clips nothing hands the stock callable the exact
reflectance fraction (the step is then the identity).

| scope | clipped elements | R SDK (adapter + stock) vs reference, after binary32 rounding | n4m role (raw X + epsilon) |
| --- | --- | --- | --- |
| 10 scopes: the 6 inverse scopes, the 3 forward `fraction` scopes and forward `percent` `pls-reflectance-wide-v1` | none | 0.0, all elements, pass | outside the owner rule on 0 elements |
| forward `percent` `pls-normal-tall-v1` | 35 of 6250 (29 fit, 6 held-out) | 0.0, all 1250 held-out elements, pass | 0 elements outside the owner rule, p95 and max abs error 0 |
| forward `percent` `pcr-heavy-square-v1` | 202 of 720 (164 fit, 38 held-out) | 0.0, all 144 held-out elements, pass | 0 elements outside the owner rule, p95 and max abs error 0 |

All twelve scopes pass the unchanged tolerance (`atol 5e-7`, `rtol 0`); the unrounded
binary64 differences are kept beside them (at most `9.5e-7` for the inverse, `1.2e-7`
for the forward). In the CLI mode the standalone native probe agrees with the stock
rows on every element of the grouped run: the forward cells (twelve, six of them
clip-active with the raw input and the epsilon option) have a p95 absolute error of at
most `1.4e-14`, a maximum of `1.1e-13` and a p95 relative error of at most `2.4e-16`
(the clip-active cells: p95 `4.4e-16`, maximum `8.9e-16`); the six inverse cells have a
p95 absolute error of at most `1.4e-14`, a maximum of `4.3e-14` and a p95 relative error
of at most `2.3e-16`; no element leaves the owner rule.

**The raw stock default is a separate external behaviour variant.** Where the declared
epsilon clips, the stock callable on the unclipped reflectance fraction (route
`r-mdatools-sdk-raw-default`, protocol `raw-default`, the CLI edge
`mdatools_raw_default`) differs from the adapted rows exactly on the clipped elements and
nowhere else (29 and 6, 164 and 38; checked element by element). Its signed errors are the
measured ones of the previous qualification, unchanged: max abs `0.7196` (held-out, 6 of
1250 elements beyond `atol`) for `pls-normal-tall-v1` and `0.01280` (38 of 144) for
`pcr-heavy-square-v1`. Those two comparisons keep their failing verdict against the
unchanged tolerance with the signed errors and the warning that `mdatools::prep.ref2km`
has no clamp, so its rows differ there by definition; they are not matches and no
tolerance is relaxed. The variant is staged next to the adapted run, it is not a
`r:mdatools` cell of its own, and the CLI keeps it out of the row status.

**Stock reference for both execution modes.** The staged R SDK rows use `r:mdatools`
for the forward transform and `r:stats` for the inverse. The scope reference in both
modes is the same stock callable with the declared adapter. The sealer creates a
derived stage and preserves the original measurements
(`benchmarks/cross_binding/adopt_stock_reference.py`, `adopt` then `verify`):

* each scope adds `r-mdatools-reference.n4a` under the `reference` role. The archive
  preserves `dataset.json`, `recipe.json` and `result.json` from `r-mdatools-sdk.n4a`
  byte for byte. Its run record changes the role and adds a `derived_from`
  record naming the source archive and its digest. No sealed archive is edited, and the
  source archive and the NumPy `python-reference.n4a` stay in the case unchanged;
* `reference-adoption.json` binds, by digest, the previous reference (archive, identity
  proof `1109a109...`/`702d244b...` of the NumPy witness, row, comparison and the
  superseded C++ receipt) to the new one; `verify` re-checks every digest and the
  promotion itself;
* the Methods operand is compared with the stock rows rounded to the binary32 storage of
  the operand, at the scope's unchanged tolerance (`atol 5e-7`): 0.0 on all twelve
  scopes, the unrounded differences stay beside it; the NumPy control is compared with
  the same rows (0.0) and the raw stock default stays a separate external behaviour
  variant against it with its previous signed errors;
* the portable C++ pipeline campaign (`run_cpp_pipeline_reference --kind spectra`) was
  run again over that stage on the existing raw fit/evaluate export of the binding
  archive: twelve cases pass against the stock reference (0.0 after binary32 rounding of
  the stock rows, 0.0 against the binding). The ten cases that had a C++ run reproduce
  its outputs bit for bit; the two clip-active percent forward scopes have one for the
  first time, with the raw input and the epsilon option.

The scoped matrix covers the reference and native C++ on all twelve cases, including
the two forward cases with clipping. All twelve `r:mdatools` and `r:stats` cells are
covered. The matrix keeps the two measured differences against the raw stock default
visible as external warnings.

**Aggregate contract of an adoption.** A case adopted through `--adopt` that pins
`reference-adoption.json` by digest is accepted only when all of this holds, and refused
with the failing point named otherwise:

* the proof is intact and for this case and scope (it is defined for the two Kubelka-Munk
  methods only), names archives of this case directory, and the adopted archive is the
  sealed R SDK archive under the reference role (dataset, recipe and result are its
  bytes, the run record differs by the role and the `derived_from` record only);
* it describes the earlier case row for row: reference archive and digest, row,
  comparison, reference identity pin, C++ receipt. The old NumPy archive stays byte for
  byte, as the case's scientific control and an analytical-control library row; its
  identity proof file is kept and carried by the merge; every run and comparison link of
  the earlier receipt stays (a link may only gain the routing keys `left` and `right`);
* every file and archive of the earlier case stays unchanged, except the C++ archive
  measured against the old reference, which is sealed again; host, variant, build and
  library rows may only grow;
* the adopted run declares the transform parameters of the earlier reference
  (`is_percent`, `epsilon`), the declared stock callable and protocol, and for the
  forward the named `epsilon_clip` adapter with its file and function hashes (never the
  raw stock default); the proof file, the case and the adopted archive agree on the
  dataset;
* the rows are compared within the case's own typed absolute spectral tolerance (`5e-7`,
  identical in both stagings, never read from the proof, which may not state a wider
  one); the only rounding is the binary32 storage the NumPy control archive itself has,
  for the float32/float64 pair, and any other dtype pair is refused;
* the comparison states a pass only when its value gives it.

`aggregate_staged_previews.py merge --adopt` records the decision for each scope.
The aggregate `verify` re-checks the same contract on its own files, and
`stager-verify` runs it alongside the production verification of each case. The
twelve-case qualification verified 158 archives and reproduced the same matrix
from the staged and aggregated inputs.

The SNV scope uses a constant row to test the method's zero-variance behavior.
The stock `prospectr::standardNormalVariate` comparison requires rows with nonzero
variance, centered and scaled with `ddof=1`.

### MIR-PLS, fused sparse PLS and kernel PLS references

These three operations are the only matched twin scopes that differ from their
base scope in the reference (see the analysis-scope paragraph of the SDK
release matrix). The base scope's reference is the portable n4m C++
implementation. The twin's reference is an R program written in the harness
(`benchmarks/parity_timing/registry.py`). Its sealed recipe names the adapter
class and its staged row names the R function it calls. Neither is the identity
of the operation, so no twin row is an independent implementation:

| Operation | R program | What it is | Whole independent implementation |
|---|---|---|---|
| MIR-PLS | `r_reference.MIRPLS` | `pls::simpls.fit` of X on Y, then a ridge `1e-6` pseudoinverse written in the harness | none installed |
| Fused sparse PLS | `r_reference.FusedSparsePLS` | `pls::simpls.fit`, then a one-group soft threshold and four smoothing passes written in the harness | none; `penalized` fits a fused-lasso objective, a different estimator |
| Kernel PLS | `kernlab_pls_reference.KernelPLS` | `kernlab::kernelMatrix` and `pls::plsr(method = "simpls")` on a Gram matrix centred in the harness | `bigPLSR::pls_fit(algorithm = "rkhs")` 0.7.2 computes Rosipal and Trejo (2001), a different estimator |

Measured on the 12 twin scopes with the recorded portable build (R 4.3.3, `pls`
2.8.5, `kernlab` 0.9.33): the standalone C++ operation agrees with the R program
within `3e-15` relative RMSE on every scope. `pls::simpls.fit` alone, the
callable the row names, predicts 5 to 27 % differently for MIR-PLS and 17 to
57 % differently for fused sparse PLS, so the primitive does not account for the
operation. Methods and the `kernlab` + `pls` program fit ordinary PLS with the
centred Gram matrix as the design (`t = Kc w`). Rosipal and Trejo deflate `Kc`
on both sides (`t = Kc u`), which gives ordinary linear PLS for a linear kernel.
`bigPLSR` equals a NumPy transcription of that algorithm to `1e-15` and
predicts 14 to 40 % differently from Methods on every scope whose Gram matrix
is not saturated. Only a saturated RBF Gram matrix makes the two estimators
agree (`2e-7`). `benchmarks/cross_binding/kernel_pls_controls.py` reproduces
both estimators and its tests assert the difference without R.

The catalogue therefore keeps the portable C++ implementation as the one
reference of all three operations, in the CLI and in the n4a mode. The staged R
row, in both modes, is published as `implementationScope: "adapted-primitive"`
with its `adaptedPolicy`, the statement of what the primitive is and
`canonicalEligible: false`, whenever its sealed recipe names the declared
adapter of the operation (`benchmarks/cross_binding/latent_reference_scope.py`).
`canonicalEligible: false` is read by the canonical resolution
(`docs/_extras/comparison_reference.py`) and by nothing else: the row can never
become the displayed reference, whatever its measurement says. It is not an
external warning. A warning publishes a measured divergence from the canonical
reference, and these rows measure none, so a twin whose R program agrees with the
C++ operation to `1e-15` stays a passing measured row with its observed delta
and is not coloured. Whether an implementation may be canonical and what a
comparison measured are separate facts and neither decides the other. The hosted
selector references and alternatives keep their own rules below; the exclusion is
declared only by this module. The mark is a caveat, not
an identity claim: it names no version that the archive does not carry, so it
needs no execution proof and applies to archives of every vintage (all 968
archived reference archives of the three adapters are marked, 676 of them
predate the engine and entrypoint receipts). A third-party implementation
replaces the C++ reference only when it is a whole implementation of the same
estimator with the same settings and a controlled random stream, and both modes
qualify it. These operations draw no random numbers. `CANDIDATES` records every
implementation considered, and a test fails when one qualifies. No tolerance,
output or recipe changes.

```sh
python -m benchmarks.cross_binding.run_latent_reference_scope \
  --preview "$PIPELINE_PREVIEW" --build-root "$BUILD_ROOT" \
  --revision "$N4M_REVISION" --out "$evidence/latent-reference-scope.json"
```

The runner reopens each twin's sealed reference archive (the cases whose recipe
names the declared adapter), refits the standalone C++ operation through the
native probe of the recorded build and runs the R program, the plain primitive
and `bigPLSR` fresh on the archived bytes. These R runs are standalone witnesses, not sealed SDK archives. `bigPLSR` 0.7.2 needs
the `%||%` operator that only R 4.4 defines, so the runner defines it with the
base R definition, and its `predict` rejects the sigmoid kernel, which the
runner does not send to it. An agreement of an alternative on one scenario is an
observation of that scenario, never an algorithm-level claim. If the owner
changes `kernel_pls` to the Rosipal and Trejo estimator, `bigPLSR` becomes its
whole independent reference and the control above is its oracle.

The difference between Methods and `bigPLSR` is a measured divergence of a
genuinely different estimator, so it is recorded as its own scoped observation
on the kernel PLS method page (`docs/methods/kernel_pls_rbf.md`, *Limits and
validation*) and not as a row of the SDK table: the standalone result is not an
SDK archive, and the R program row above stays the passing measured comparison.

### Selector references and third-party alternatives in the Python SDK

`run_selector_qualification` runs every selector operand inside the Python SDK (legacy engine, entered through
`nirs4all.run`): the Methods binding, the canonical reference and the declared third-party alternatives. The
canonical reference and the R or Octave alternatives are Python adapter classes that write a script and run it in
a separate process, so a sealed recipe says `language: python`. The published identity comes from the archive's
receipt (`reference_versions`) and is refused when the archive does not prove it (`hosted_reference.py`).

**Canonical identity is adapted.** The R `pls` row names the fit primitive (`pls::simpls.fit`,
`pls::kernelpls.fit` or `pls::oscorespls.fit`) inside a Methods qualification selection policy. The policy is the
adapter class (`symbol`, `adaptedPolicy`); the selection algorithm around the primitive is harness R code. The row
carries `implementationScope: "adapted-primitive"` and its note states that it is not a raw R implementation of the
selector: it names the whole method as adapted. It is the declared canonical reference, so it carries neither
`externalWarning` nor a downgraded check.

**A whole independent selector replaces it only when it qualifies.** It must be a stock selector of an independent
package with the same algorithm, the same settings and a controlled random stream, and both the CLI and the n4a mode
must qualify it. An alternative whose algorithm differs stays a third-party row: `referenceCheck: informational`,
`externalWarning: true`, the declared difference as its message and `algorithmEquivalence: "not qualified"`. No
declared alternative qualifies today, because each declares a difference (different draw stream, validation folds
or selection rule). `implementationScope` is `whole-method` for a stock selector and `adapted-primitive` when only a
primitive is the package's own (pyswarms supplies the optimizer; the fitness is harness code).

**Observed agreement is not algorithm equivalence.** `referenceDelta` is the exact number of selected columns that
differ from the canonical on that scenario. When it is zero, the note says so as an observation of this scenario
and repeats the declared difference; the algorithm claim and the warning do not change. Nothing is scored as a
numeric failure because an adapter exists.

**Python alternatives and their provenance.** `auswahl` (VISSA, RandomFrog, IntervalRandomFrog, VIP_SPA) and
`pyswarms` (BinaryPSO) run in the SDK's own interpreter. The receipt must carry `reference_provenance`. auswahl was
withdrawn from PyPI and GitHub: its only identity is a clean git checkout of `LSX-UniWue/auswahl` at the revision the
all-donors audit pinned (`selector_library_evidence.PYTHON_SOURCES`), used through `PYTHONPATH` and never installed.
pyswarms is an installed distribution whose files must match its `RECORD`. Both record the numpy, scipy and
scikit-learn versions they were qualified with (`PYTHON_DEPENDENCIES`); a different version is refused. The
qualified runtime is the pinned reference interpreter (Python 3.11.14, NumPy 1.26.4, SciPy 1.11.4, scikit-learn
1.4.2, `parity/environments/env-py-sklearn-1.4`) with the SDK's own dependencies overlaid by symlink, the pyswarms
distribution symlinked beside it and the auswahl checkout on `PYTHONPATH`; nothing is installed.

**Private ports are controls, not owed third parties.** A private port (for example `sgpls_numpy_port`) is a
NumPy implementation defined in `benchmarks/parity_timing/registry.py`: no installable package carries its name and
its version is a literal of the registry class. The release matrix (`PRIVATE_PORTS` in
`scripts/sdk_release_matrix.py`) therefore neither requires them nor credits them as a third party. Their rows stay
in the composition and the matrix lists them under `private_ports` with their scope count. Only the ports named
there are set apart, and a test confirms from the code that each is defined in this repository. The set-aside rests
on the port being private, not on agreement with the binding. The former `iriv_numpy_port` was retired when
`selection.iriv` adopted libPLS 1.95 `iriv.m`, which is now its primary reference.

**Run parameters.** Archives written before this protocol carry the registry cell's `n_samples` and `n_features`
(for example 200 and 40) in third-party recipes. No adapter reads them and the sealed bytes are replayed
unchanged. A run that does not exist yet records the real fit-matrix shape, and every registry-cell default the case
does not set is named under `ambient_parameters` of the selector node. Settings fixed inside an adapter are not
recipe parameters: the auswahl adapters use three cross-validation folds and unscaled PLS, and read the thread budget
from `BENCH_SKLEARN_N_JOBS`.

```sh
python -m benchmarks.cross_binding.run_selector_qualification --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --method selection.vissa --third-party --extend "$EARLIER_RUN_ROOT" --out "$out/selection.vissa"
```

`--extend` replays the archives of the earlier run verbatim, checks that they re-seal byte for byte, and executes
only the declared alternatives that run lacks. Start the module with `-m`.

**Stock scores ranked by the harness (`plsVarSel::RC`, `VIP`, `SR`).** These plsVarSel functions return one score
per column and define no selection, so a row that ranks them is an `adapted-primitive`: "Only the score is plsVarSel
code, the top k and its tie-break are harness code". `plsVarSel::RC` is the stock counterpart of
`variable_select_coef`. Its adapter runs the canonical coefficient ranking's own R text verbatim
(`pls::simpls.fit(X, Y, ncomp, center=TRUE, stripped=TRUE)` on the same matrix, response and component count), calls
`plsVarSel::RC(fit, opt.comp)` on that fit object and takes the top k with the canonical tie-break. RC reads the first
response only, so a multi-response fit is refused instead of ranked on a protocol nobody defined. The archive's
`runtime.reference_scores` records the stock scores, the canonical magnitudes of the same fit and both rankings. The
gate recomputes both rankings from the scores (stable, descending, ties by column) and checks the callable, the fit, the
component count and the top k against the recipe; staging then requires the top k of the stock ranking to be the archived
selection and the top k of the canonical ranking of that fit to be the canonical archive's selection. The row adds
`scoreDelta` (the maximum absolute score difference and whether the two rankings are identical) as a measurement of that
fit, and keeps the declared difference, the external warning and `algorithmEquivalence: "not qualified"`. RC is a
third-party alternative and does not replace the canonical reference: it is not a selector, it fixes no top-k rule, it
reads one response and no CLI (direct C ABI) mode runs it.

**VIP and biPLS stay alternatives.** The stock selector replaces the canonical only when the existing adapter and the
receipt already specify the same recipe, settings and package versions and both the CLI and the n4a mode can run it.
Neither does. biPLS: `mdatools::ipls` validates with three Venetian-blinds segments of its own, the canonical on the shared
contiguous folds, so the two do not score the same subsets on the same samples. VIP: the stock score comes from a
`pls::plsr` kernel-PLS fit and the canonical from `pls::kernelpls.fit`, a third-party receipt records the host and
plsVarSel only (the package that did the fit is not on record), and the direct C ABI mode (`qualify_registry_selectors`)
runs the canonical reference alone. A measured zero or an equal score vector on one fit is an observation of that fit and
changes neither the warning nor `algorithmEquivalence`.

**Shape refresh.** `--extend ... --refresh-shape --shape-report FILE` re-executes, live, the archived third-party runs
whose recipe asserts a fit shape that is not the fitted one (the registry cell's 200 x 40) and replays everything else
verbatim. A refreshed run keeps the case's dataset and parameters and records the true shape. It replaces the archive only
when it selects exactly the archived output; otherwise (or when the live run fails) the archive is replayed unchanged and
the report lists it as `isolated` with the parameters it asserted. A run that already records the true shape is never
refreshed.

**Interval transform scopes.** The `IntervalGenerator` scopes of `selection.interval` (profile
`python-sdk-feature-output-v1`) slice ordered intervals without the response; `mdatools::ipls` and `pls` select intervals
by cross-validated error. The selector gate refuses a transform archive as a selector alternative, and the runner only
produces the two `interval_select` selector scopes, so no mdatools or pls run is attached to a transform scope. The
release matrix therefore does not owe either package on a proven transform scope (`missing_not_applicable`, see
*Operations of one Method id*); the two `interval_select` scopes keep their obligations.

### Matched regression through the R SDK

Use the portable Python SDK archives from the matched regression cohort.
The R SDK refits the same Methods role on the recorded calibration rows and
predicts the ordered holdout. The test verifies the effective feature and
target bytes used by both hosts, compares every response column, and checks
prediction after an in-memory round trip of fitted state. Each results-only
archive contains the R recipe, input rows and predictions.
Missing-aware NIPALS skips missing predictor entries in the calibration updates and fits complete-case responses. For weighted regressions,
the runner replays the archived Python SDK recipe with its recorded package
and binary versions, captures the ordered weights passed to the final fit, and
verifies that the R role received the same weights.

```sh
python -m benchmarks.cross_binding.run_r_matched_predictions \
  --preview "$PIPELINE_PREVIEW" --r-sdk-source "$R_SDK_SOURCE" \
  --r-sdk-revision "$R_SDK_REVISION" --rscript "$RSCRIPT" \
  --native-library "$METHODS_SO" --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --out "$evidence/r-matched-predictions"
```

This procedure covers the final fit and held-out predictions of a single
Methods role with the recorded parameters. The `summary.json` records
differences and the exact causes of exclusions, including unsupported fit
inputs, sample-influence policies and non-finite spectra. Staging attaches
the R archives to their Python SDK cases by archive digest.

```sh
python -m benchmarks.cross_binding.stage_spectral_sdk_preview \
  --preview "$PIPELINE_PREVIEW" --out "$UPDATED_PREVIEW" \
  --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --matched-hosts "$evidence/r-matched-predictions" --refresh-hosts
```

The release-matrix route accepts `--matrix "$SDK_RELEASE_MATRIX"` and
`--revision "$METHODS_REVISION"`. It selects the uncovered R prediction
cases, verifies archive identities, and reproduces the saved Python SDK
outputs and scores with the recorded dependencies before the R refit.
Two fresh R processes must reproduce the held-out results. Unsupported
recipes appear in the summary as refusals. Add verified runs to the preview
with `stage_spectral_sdk_preview --prediction-host-replays`.

### R third-party libraries on matched regression cases

Each matched case pairs the portable Python SDK pipeline with a canonical
reference archive. When that reference has an exact R `pls` counterpart,
the runner fits the external learner in the public nirs4all R SDK pipeline.
The learner is a `nirs4all_controller` fitted by `nirs4all_fit`. It uses the
calibration rows of the reference archive and predicts its ordered held-out
rows. The counterparts are:

- `PLSRegression(scale=False|True)` with one response: `pls::plsr`
  with SIMPLS, centering and the same scaling.
- Full-SVD PCA with least squares: `pls::pcr` with `svdpc`.
- Scaled PLS on the final calibration window: `pls::plsr` with SIMPLS
  and the same component count and window size. The controller takes the
  final rows in archived order after checking the calibration sample IDs.

The R SDK pipeline fits one response, so PCR fits one pipeline per response
column. PCR scores depend on X alone. PLS2 has no such decomposition and is
refused. The runner refuses other settings and cases whose reference already
runs `pls` in the R SDK.

The R driver attests the binary64 input bytes. These bytes must equal the
fingerprints of every route of the case. The controller refuses rows other
than the calibration and held-out rows. Each results-only archive names the
reference archive by digest. It is compared with the reference at relative
RMSE `1e-8`. The direct `pls` call outside the SDK, which fits PCR jointly,
must agree within `1e-12`. A fresh R process must reproduce the archived
predictions exactly. The `stage` subcommand verifies each archive with the
staged case it names. It writes only the per-case receipts, the new archives
and the resulting `libraries` rows in `catalog-delta.json`.

```sh
python -m benchmarks.cross_binding.run_r_matched_libraries measure \
  --preview "$PIPELINE_PREVIEW" --r-sdk-source "$R_SDK_SOURCE" \
  --r-sdk-revision "$R_SDK_REVISION" --r-sdk-version "$R_SDK_VERSION" \
  --native-library "$METHODS_SO" --core-sdk "$CORE_ENTRY" \
  --rscript "$RSCRIPT" --node "$NODE" --method models.pls.pls_regression \
  --method models.pls.pcr --method models.pls.pls_fit_simple \
  --out "$evidence/r-libraries"
python -m benchmarks.cross_binding.run_r_matched_libraries stage \
  --preview "$PIPELINE_PREVIEW" --results "$evidence/r-libraries" \
  --core-sdk "$CORE_ENTRY" --node "$NODE" --out "$evidence/r-libraries-staged"
```

The MB-PLS prediction slot profile uses the same driver with `--prediction-slots`.
Choose `--library multiblock`, `--library MBAnalysis` or `--library ade4` for
the Westerhuis method. Use `MBAnalysis` or `ade4` for the standardized method,
whose reference is standardized `multiblock::mbpls`. The Westerhuis multiblock
fit and the standardized profile compare against the archived external reference.
Westerhuis variants compare with the paired portable C++ archive. The runner verifies the block sizes,
effective inputs and result row identities, and repeats each R SDK fit in a
fresh process. The direct R run is retained as a separate observation.

Stage the resulting per-case R `.n4a` archives and their receipts with
`run_prediction_library_slots stage`. The catalogue prefers a verified R SDK
run when the same package previously ran through a Python SDK adapter. The
archived recipe carries the exact dependency versions and parameter settings.

### Matched regression through the DAG Octave controller

The GNU Octave controller refits the archived Methods role and parameters on
the calibration rows. A fresh worker receives the portable state in memory
and predicts the held-out rows. The runner reverses the lookup row order and
verifies sample identity and response column order before comparing with the
archived Python prediction at relative RMSE `1e-12`. Both workers attest the
binary64 matrix bytes they received. The stage verifies the archives and
attaches them by the source archive digest.

```sh
PYTHONPATH="$DAG_ML_PYTHON" python -m benchmarks.cross_binding.run_octave_matched_predictions \
  --preview "$PIPELINE_PREVIEW" --dag-source "$DAG_SOURCE" \
  --dag-adapter-revision "$DAG_REVISION" --octave "$OCTAVE" \
  --methods-octave "$METHODS_OCTAVE" --native-library "$METHODS_SO" \
  --core-sdk "$CORE_ENTRY" --node "$NODE" --out "$evidence/octave-matched-predictions"
```

Use the DAG adapter revision with exact binary64 transport, named response
columns and named calibration inputs. The runner records and compares block
sizes, feature groups and target-domain inputs when present. The missing-aware
NIPALS cohort preserves its missing spectra as NaN in the binary64 transport.
The runner writes results-only archives in `receipt/`. For methods
whose predictor needs calibration rows, pass `--allow-transient-training-rows`
on the synthetic cohort to authorize those rows in the in-memory replay state.
The same archived Python refit attests the weights used in weighted Octave
regression. Each archive contains the pipeline, input data and ordered results. The summary
records numerical failures and controller refusals by scenario and stage.
The `--matched-hosts` argument takes the `receipt/` directory.

For an older paired SDK archive, both the Octave command and
`benchmarks.cross_binding.rust_pls_qualification.replay_preview` accept
`--source-run python-binding --unmatched --attest-python-refit`. Run each
cohort in its recorded Python SDK environment and pass the pinned Methods
library with `--native-library`. A source without effective-input hashes
must reproduce its saved predictions and scores before the host result can
be admitted. For these archives use `--prediction-host-replays` with the
Octave `receipt/` directory and each Rust output directory. The stager
recomputes the named input hashes and attaches the results to the same
source archive used by the R and WASM routes.

### Alternative prediction protocols

The prediction library runner reuses the saved calibration and evaluation
rows and changes only the learner node. Each result records its own
package versions, held-out prediction difference and local pipeline time.

| Method | External library | Operation measured |
| --- | --- | --- |
| Missing-aware NIPALS | `softImpute::softImpute` 1.4.3 and `pls::plsr` 2.8.5 | Fill the calibration matrix with rank-two SVD completion with no shrinkage, then fit unscaled SIMPLS. Both recipes fill missing evaluation values with calibration column means. The direct masked-NIPALS reference uses mixOmics regression on complete-response calibration rows. |
| Continuum regression | `JICO::continuum` 0.1 and `MASS::ginv` 7.3.60.0.1 | Pass the case's tau as JICO's gamma and fit the response on the returned scores. JICO uses a different parameterization of the continuum. |
| Tensor PLS | `tensorly.decomposition.parafac` 0.9.0 | Fit unsupervised CP factors using seed zero. Recover sample scores by least-squares projection onto fixed spectral factors and predict with the fitted linear regression. N-PLS uses the response when choosing directions. |

When these procedures differ numerically, the table preserves their measured
delta and records the external protocol difference.

### Full-host batches over a staged SDK prediction cohort

`run_prediction_full_hosts` plans and batches every host over a staged SDK
prediction preview in one pass instead of one method at a time. The host
replays need the matched cohort, not the staged archives: the R, Octave, Rust
and Core WASM runners require a `python-dev-release` archive that records its
effective estimator inputs, which `run_matched_pls_routes` produces from the
same dataset and recipes.

```sh
python -m benchmarks.cross_binding.run_prediction_full_hosts plan \
  --preview "$SDK_PREDICTION_PREVIEW" --out "$evidence/plan.json" \
  --core-sdk "$CORE_ENTRY" --node "$NODE" --revision "$METHODS_REVISION" \
  --library-sha256 "$METHODS_SO_SHA256"
python -m benchmarks.cross_binding.run_prediction_full_hosts matched \
  --plan "$evidence/plan.json" --preview "$SDK_PREDICTION_PREVIEW" \
  --out "$evidence/matched" --core-sdk "$CORE_ENTRY" --methods-sdk "$METHODS_JS" \
  --node "$NODE" --revision "$METHODS_REVISION" --probe "$N4M_QUALIFY_PREDICT" \
  --library "$METHODS_SO" --jobs 6
```

`plan` reads every archive through Core and assigns each scenario to a group
of compatible parameters: the required fit inputs, sample weights, missing
values, response count and calibration rows kept by the predictor. For each
scenario it records the cause when a route is not admitted: no paired matched
recipe, another Methods build, the Core role pipelines (`X` and `y` only) and
the standalone C++ endpoint (`pls` and `pcr` only). `matched` runs the matched
route once per admitted scenario with a worker pool. It writes one log and exit
code per scenario and resumes the ones that finished. `--profile NAME` also
tries the SDK scenarios of another profile through the same runner, which keeps
its own check that the archived recipes equal the matched learner and
reference settings. Stage the matched roots over the preview that holds the C++
pipeline receipts, run each host once on the staged preview, and attach the
host roots with `--matched-hosts`. The Core WASM route of a matched case is
already part of its receipt, so the archived WASM replay is a separate check and
is not attached again.

`plan --case ID` (repeatable) reads only the named cases, which keeps a plan over
a large aggregate preview to the scopes that are actually missing. A CPU-build replay
case, `<scenario>-builds-<revision>-device-<n>`, holds the SDK archives of a matched
scenario recorded again, possibly in another runtime (for example scikit-learn 1.9.1
beside the pinned 1.4.2 originals), so the matrix keeps it as its own analysis scope.
Its host cells are covered only by hosts that replay *its* archives. The planner
therefore derives, from the scenario table, a scenario that carries the replay's
own ID: `matched` runs `run_matched_pls_routes` on the replay's archives, which
refuses another reference version than the one archived, and names the matched case
`<replay>-matched-routes`. The matched run's portable archive names the replay's
primary archive in `input_archive_sha256`, so the scope-identity rule folds the
new case into the replay's scope. The identity of the source runtime is read
through `prediction_runtime_identity`, because replay archives record
`library_revision` and `native_library_sha256` directly.

Run the Octave replay one method per process with the `octave` subcommand,
which takes the other `run_octave_matched_predictions` arguments after `--`. A
worker that fails to boot raises out of that runner before it writes any
receipt, so a single stall discards the whole batch. The subcommand runs one
shard per method, runs a shard again once when its log shows the boot timeout,
and resumes the shards that finished. Pass the shard directory to
`--matched-hosts`.

Explicit-solver witnesses (`PLS_SOLVER_WITNESSES`, `KERNEL_WITNESSES` and
`ZERO_RIDGE_WITNESSES`) are one parameter of the same versioned method, not a
separate method: the SDK scenario is the registry recipe with that parameter
overridden. `run_prediction_qualification.apply_witness_parameters` applies the
override and is the only place that does, so the SDK recorder and
`run_matched_pls_routes` build the same recipes and the archived-recipe check
keeps comparing equal settings. `n4m_qualify_predict` always fits SIMPLS for
`pls`, so `standalone_route` refuses the solver witnesses instead of running a
different algorithm under the same name.

The primary direct prediction records use scikit-learn 1.4.2 and NumPy 1.26.4.
To record the SDK side with the same reference, build an overlay of the SDK's
dependencies next to the pinned interpreter and check it before any run:

```sh
python -m benchmarks.cross_binding.pinned_reference_runtime build \
  --sdk-site-packages "$SDK_VENV/lib/python3.11/site-packages" --out "$overlay"
python -m benchmarks.cross_binding.pinned_reference_runtime check \
  --python "$PINNED_PYTHON" --overlay "$overlay" --lock "$ENV_LOCK"
```

`build` symlinks every distribution of the SDK environment except the pinned
packages (NumPy, SciPy, scikit-learn, joblib, threadpoolctl), the installer
tooling and the JAX stack, which needs NumPy 2. `check` fails when the overlay
holds a pinned package, when the interpreter reports a version other than the
lock or when an overlay path shadows a pinned module. Run the SDK recorder, the
C++ pipeline runner and the matched routes of the affected scenarios with that
interpreter and `PYTHONPATH` ending in the overlay. The C++ pipeline runner
replays the SDK source and refuses a Python, NumPy, scikit-learn or SciPy other
than the recorded one. Scenarios whose third-party route needs NumPy 2
(`libraries`, which calls ikpls) stay on the SDK's own environment and keep
their reference version split.

Re-recording a scenario in a staged preview needs its old case out of the
index, because the stager refuses duplicate case ids. `retire_preview_cases`
copies a preview with hard links minus the named cases and rewrites
`index.json`; stage the new roots over that copy and attach host roots only for
digests it holds.

`run_matched_prediction_cli` replays the SDK refit of the weighted route to read
the archived effective weights. `sdk_predictions` counts engine warnings inside
`warnings.catch_warnings`, which swaps process-wide state, so the replay holds a
lock and runs one at a time even with `--workers` above one.

### Matched classifiers across Python SDK builds, Core WASM and Rust

This cohort reuses the eight archived Python SDK classification cases: PLS-LDA,
PLS logistic, PLS-QDA and sparse PLS-DA, two cases each. The runner
regenerates each registry case and requires the archived dataset and both
recipes to equal it. Every route then fits the owner classifier on the same
binary32 spectra and integer class codes, and returns the held-out labels in
the archived class order. It also returns each per-class output that the
method's native manifest exposes: `decision_function` as decision scores and
`predict_proba` as probabilities. PLS-LDA and sparse PLS-DA expose scores only.
PLS logistic and PLS-QDA expose both. The routes are listed below.

- `python-<build>`: the archived Python SDK recipe, including stratified CV
  and the full-calibration refit, on each frozen CPU build in its own process.
  The portable run must reproduce the sealed SDK archive exactly. The other
  per-class fields come from the same full-refit inference call.
- `python-reference`: the live independent reference, compared with the
  portable run on the archived recipe's declared field only.
- `wasm-core-sdk`: Core `N4mRolePipeline` with the
  `matched-float32-class-codes-v1` input profile, through
  `pipeline.decisionFunction` and `pipeline.predictProba`.
- Rust Core: the [Rust probe](../benchmarks/cross_binding/rust_pls_qualification/README.md)
  refits each sealed build operand with the same library.

Every route records the binary64 fit and held-out inputs that its classifier
received. Labels must agree exactly. Each per-class field is compared only
with the field of the same name, so probabilities are never compared with
decision scores. Builds, Core WASM and Rust use `1e-12` against the portable
run. The reference uses the recorded case tolerance.

```sh
python -m benchmarks.cross_binding.run_matched_classification_routes \
  --preview "$N4M_SDK_EVIDENCE_ROOT" --out /tmp/qualification-matched-classifier \
  --method models.classification.pls_logistic --scenario multiclass_holdout_v1-1735 \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --revision "$(git rev-parse HEAD)" --auditor "$N4M_DISPATCH_WITNESS" \
  --standalone-cpp build/dev-release/bench/cpp/n4m_qualify_predict \
  --build dev-release build/dev-release/cpp/src/libn4m.so \
  --build blas-on build/blas-on/cpp/src/libn4m.so
```

Set `N4M_LIB_PATH` to the portable library. The standalone C++ prediction
endpoint has no classifier request or label output. With `--standalone-cpp`,
the runner sends it a minimal classifier request and records the refusal in
`routes.json` as an excluded route. Replay a saved Core WASM archive with
`replay_pipeline_archive.mjs --operation classify --tolerance 0`.
`verify_matched_classification_routes` reopens every sealed SDK, WASM, reference
and Rust archive of a sweep through Core. It checks the dataset, revision,
library bytes, binary64 inputs, held-out order, class order and fields, and
requires every comparison and exact WASM replay to pass.

`stage_spectral_sdk_preview --matched-classification <root>` stages a sweep
(`full/` and `host-sweep/`) into the `.n4a` preview as `<scenario>-matched-routes`
beside the original case. The stager reopens and recomputes every route, then
attaches three kinds of control: the live reference, sealed separately as
`<scenario>-reference` with only its declared field; the preview's sealed SDK
binding; and one Rust result per build. The portable Python SDK pipeline is a
binding. The portable C++ pipeline supplies the native row where executed.
Accelerated builds appear as variants and Core WASM and Rust as bindings.
The Rust results for the other builds are listed as host checks. The browser
compares only the reference's declared field and selects the field with the
same name from the binding outputs.

For classifier scopes already staged in an SDK preview,
`run_classification_third_party` reuses the archived rows, fold plan and
observed fields. Choose the declared profile and its pinned package versions.
For example, the PLS-QDA profile below runs the stock scikit-learn 1.4.2
composition and the independent R `pls::simpls.fit` chain with the same
scikit-learn classifier head.

```sh
python -m benchmarks.cross_binding.run_classification_third_party \
  --preview "$PIPELINE_PREVIEW" --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --method models.classification.pls_qda \
  --profile python-third-party-scikit-learn \
  --profile python-third-party-r-pls-scikit-learn \
  --out "$evidence/classifier-libraries"
python -m benchmarks.cross_binding.stage_spectral_sdk_preview \
  --preview "$PIPELINE_PREVIEW" --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --classification-libraries "$evidence/classifier-libraries" \
  --out "$evidence/classifiers-with-libraries"
```

Use `--replay` with the sealed `.n4a` path in the same pinned environment
to reproduce a result. The preview compares each library to the selected
reference and retains its numeric delta. A difference earns an external
warning only when the matching independent chain and C++ controls establish
the reason. An unresolved comparison stays failed.

### Matched spectral transforms across C++, Python and Core WASM

This cohort covers 25 option sets across ten transforms. Each set has a live
third-party function that supports the same options. The transforms are
Savitzky-Golay (`scipy.signal.savgol_filter`), Gaussian smoothing
(`scipy.ndimage.gaussian_filter1d`), first and second derivatives
(`numpy.gradient`), constant and linear detrending (`scipy.signal.detrend`),
standard scaling, calibration-mean centering, min-max normalization and row L2
normalization (scikit-learn estimators), and SNV (`sklearn.preprocessing.scale`
along rows). Each option set runs on the first three anchor designs.

Each case stores one dataset as binary32 values. Every comparator fits on its
calibration rows and transforms its held-out rows. The runner records the
binary64 input fingerprints that each route uses. In the Python SDK, it
records them at the actual estimator calls. The SDK fits on calibration rows,
then transforms the stacked calibration and held-out rows. These transforms
act on each row independently. The routes are listed below.

- `python-reference-direct`: the live function in binary64, outside the SDK.
- `cpp-<build>`: the standalone C ABI probe on each CPU build. A build is
  used only when the documented spectral CPU evidence lists it for the method
  with the same library bytes.
- `python-reference` and `python-binding-<build>`: Python SDK pipelines, with
  each Methods build loaded in a separate process. These processes run one at
  a time so that the recorded timings do not include contention between them.
- `javascript-binding`: a Core WASM `N4mRolePipeline` with the
  `matched-float32-storage-v1` input profile. Its terminal Ridge step is
  fitted but does not affect the compared spectra.

The Python SDK stores transformed spectra in binary32. Its outputs must
therefore equal the binary32 rounding of the live function and of the C++
build exactly. The SDK reference and binding may differ by one binary32
rounding step. Direct C++ and Core WASM must match the live function
within `rtol=1e-10, atol=1e-11`. Builds, and Core WASM against portable C++,
must match within `rtol=1e-10, atol=1e-12`. Core seals every SDK run. The
runner reopens each archive and replays it with its own runtime and build.
Each replay must reproduce the saved output exactly.

```sh
python -m benchmarks.cross_binding.run_matched_transform_routes \
  --out /tmp/qualification-matched-transforms --build-root build \
  --cpu-evidence "$N4M_SPECTRAL_CPU_EVIDENCE" --revision "$(git rev-parse HEAD)" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE"
```

`summary.json` records the host, libraries, probes, packages, counts, maximum
errors and replay receipts. It also lists the omissions. The R SDK, Octave
MEX and Rust Core routes run in separate collectors over its archives. CUDA
builds are not covered by the CPU evidence. No matching reference exists for
`ddof=1` or for detrending above linear order. The runner does not trace
accelerator dispatch in variant builds.

The [Rust Core probe](../benchmarks/cross_binding/rust_pls_qualification/README.md#matched-spectral-transforms)
runs every case in a Core `N4mRolePipeline` through the dynamic binding. It
reopens each portable Python SDK archive. Its spectra must equal the portable
C++ operand exactly, because the library bytes are the same. They must match
the live function within `rtol=1e-10, atol=1e-11`. Rounded to binary32, they
must equal the portable Python SDK spectra. Published Core crates cannot use
the linked Methods binding, so that Core route is unsupported.

`run_matched_transform_hosts` reopens each case's portable Python SDK and Core
WASM archives with Core. It passes the exact source dataset and the WASM role
recipe, the tested transform followed by the terminal Ridge, to two hosts:

- `r-sdk-role-pipeline`: the nirs4all R SDK fits the recipe with
  `nirs4all_fit_role_recipe()`. The SDK returns the input of the terminal
  learner through `nirs4all_preprocess()`.
- `octave-mex-role-pipeline`: `n4m.RolePipeline.transform` in Octave.
  Octave's `jsondecode` is not correctly rounded for long decimals, so the
  host reads the archived matrices from binary64 files.

The R SDK can also replay indexed spectral cases outside that matched cohort.
Run `python -m benchmarks.cross_binding.run_archived_r_transforms --help` for
the release matrix, preview, SDK source and binary options. Without
`--matrix`, the collector selects the staged preview's own cases, as the Rust
and Core WASM archived routes do: each `python-binding` archive must hold one
`spectra` output and be listed by `index.json` and by its method's comparison
index at the same path. Its SHA-256 must equal the container digest of the
receipt staged beside it, and `--revision` must be the full 40-hex Methods
revision. Indexed cases with another output (for example component scores) are
listed as refusals with their output names. The summary then records the
preview index digest, library digest and R SDK revision and source digest. The
collector verifies the input archive against the matrix digest, or against that
receipt digest, fits on the calibration
rows and captures the ordered held-out spectra. The C++ role pipeline forwards
targets to a nonterminal step only when that step requires them.
For archives without targets, zero-based calibration row indices fit the
terminal Ridge step, which does not contribute to the compared spectra.
The R process runs twice, and both runs must produce identical results before
Core seals the new binding archive. Comparisons with binary32 SDK spectra
round the R output to the archived storage precision.

`--named-axis` adds the strict archived named-axis profile
(`archived-python-sdk-named-axis-spectra-v1`, the same gate as the Core WASM
route below) to this collector. The R SDK fits the archive's calibration rows
with `nirs4all_fit_role_recipe(fit_inputs = list(axis = <archived axis>),
axis_unit = <declared unit>)`. `nirs4all_spectral_axis()` then checks the
held-out axis and unit against the fitted n4m states and states the
coordinates and unit of the `nirs4all_preprocess()` columns; the driver labels
nothing. The sealed archive records those steps in the R SDK's own terms
(`owner_axis` or `column_aligned`, `fit_axis_verified`), the axis fingerprint
beside the other inputs, and the digest of the trained envelope, not the
envelope itself. The imported envelope must state the same output axis and
reproduce the spectra. After Core seals the archives, a third, fresh R process
replays each sealed archive's own recipe and dataset and must return its
spectra, axis, unit and input fingerprints exactly. The stager attaches such an
archive only with an `axis_basis` comparison and the shared named-axis
verifier. Without the flag these methods stay `unsupported_fit_input_profile`.

Each host must load only the requested `libn4m`. Its input fingerprints must
equal those of the archived operands, and an in-memory fitted-state round trip
must reproduce its spectra. The spectra must equal portable C++, Core WASM and
the other host exactly, and match the live function within
`rtol=1e-10, atol=1e-11`. Rounded to binary32, they must equal the portable
Python SDK spectra. Both terminal predictions must have the same digest. Core
seals each host run in a results-only archive with no fitted state, and a
fresh host process must reproduce it exactly. Each run records
`input_archive_sha256` (the portable Python SDK archive), the Core WASM
`recipe_archive_sha256`, an `engine` (`nirs4all-r-sdk`, or `standalone` for
the Octave binding, which is not SDK execution) and a `semantic_role`. Each
comparison names the semantic role of both operands and the hash of any
archived operand. Archives keep the basenames of the mapped `libn4m` and MEX
with their SHA-256, and the local summary keeps the verified paths.
```sh
python -m benchmarks.cross_binding.run_matched_transform_hosts \
  --evidence /tmp/qualification-matched-transforms --out /tmp/matched-transform-hosts \
  --native-library build/dev-release/cpp/src/libn4m.so --revision "$(git rev-parse HEAD)" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --node node \
  --rscript Rscript --r-sdk-source "$NIRS4ALL_R_SOURCE" --r-sdk-revision "$NIRS4ALL_R_REVISION" \
  --octave octave --methods-octave bindings/matlab
```

### Archived spectra through the Octave DAG controller

Start with [`octave_dag_transform_cohort.example.json`](../benchmarks/cross_binding/octave_dag_transform_cohort.example.json).
Set the paths, the Methods build revision, and the SHA-256 values for the
staged index, native library, Octave MEX, DAG-ML wheel and owner adapter. The
Python environment must load the DAG-ML package extracted from the pinned
wheel. The example names cases from the shared synthetic spectral cohorts.

The runner fits a Methods role pipeline in Octave and requests its typed
spectral output through DAG-ML. A fresh worker replays the fitted state on
the held-out rows in reverse physical order. The comparison restores the
archived sample order and requires exact equality at the archive's binary32
storage precision. The Core archive contains the recipe, inputs and outputs.
The run report lists the measured cases, refusals and unsupported profiles.

```sh
python -m benchmarks.cross_binding.run_octave_dag_transform_cohort \
  --manifest "$N4M_OCTAVE_COHORT_MANIFEST" --out evidence/octave-spectra
```

#### Direct replay of a staged preview

`run_octave_preview_spectra` replays a staged preview without a release matrix
or a hand-written manifest. `plan` selects the preview's own cases as the R,
Rust and Core WASM archived routes do: the `python-binding` archive holds one
`spectra` output, `index.json` and the method's comparison index list it at
the same path, and its SHA-256 equals the `container_sha256` of the receipt
staged beside it. `--revision` must be the full 40-hex Methods revision.
Indexed cases with another output are withheld with their output names. The
plan pins the library, MEX, DAG-ML wheel and extension, and the owner adapter
and driver by content. It refuses a library of another revision, a DAG source
with uncommitted changes, and any `--expect PIN=SHA` that differs. It writes
one manifest per method in which every case expects `observed`: the owner
planner and the Octave controller decide, the run reports the reason, and only
a sealed exact comparison counts as measured.

`run` executes the per-method shards through the unchanged cohort runner, with
`--jobs` shards at a time under `nice -n`. A rerun keeps a shard only while its
plan, manifest, command, harness sources, interpreter, `PYTHONPATH`,
`N4M_LIB_PATH`, `OCTAVE_HOME`, thread settings and result files still have the
recorded digests; niceness, concurrency and the timeout are not part of that
identity. `--retry-failed` redoes intact shards whose runner failed. `report`
lists the measured, refused, unsupported and failed cases with their reasons,
and the `--spectral-host-replays` arguments for `stage_spectral_sdk_preview`
for each verified shard.

Pass `--named-axis` to the planner for methods that read a declared spectral
axis. The shard carries the archived axis and unit through the same typed
fit and replay as the standalone cohort runner.

```sh
export N4M_LIB_PATH="$METHODS_SO" OCTAVE_HOME="$OCTAVE_PREFIX"
export PYTHONPATH="$PWD:$PWD/bindings/python/src:$DAG_ML_PYTHON"  # DAG_ML_PYTHON: the extracted pinned wheel
python -m benchmarks.cross_binding.run_octave_preview_spectra plan --out "$out" \
  --preview "$preview" --revision "$METHODS_REVISION" --octave "$OCTAVE" \
  --octave-home "$OCTAVE_PREFIX" --methods-octave "$METHODS_OCTAVE" \
  --native-library "$METHODS_SO" --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --dag-python "$DAG_ML_PYTHON" --dag-wheel "$DAG_WHEEL" --dag-source "$DAG_SOURCE" \
  --expect native_library_sha256="$METHODS_SO_SHA256"
python -m benchmarks.cross_binding.run_octave_preview_spectra run --out "$out" --jobs 3
python -m benchmarks.cross_binding.run_octave_preview_spectra report --out "$out"
```

### Archived Python SDK transforms through Core WASM

`run_archived_wasm_transforms` takes every Python SDK case of a staged preview
whose `python-binding` archive holds one `spectra` output. Core reopens and
verifies each archive. A recipe with one generated `n4m.roles` step, resolved
to its catalog method at the archived revision, becomes a Core WASM
`N4mRolePipeline` recipe with the same method and parameters, followed by the
terminal Ridge of the matched route. The parameter names must be in the
frozen Methods manifest. The WASM SDK fits on the exact archived dataset
bytes with the `archived-python-sdk-spectra-v1` input profile. That profile
uses the targets of the archived run: the stored responses held in binary32,
or the row-ordinal bookkeeping target that the Python SDK uses without
responses. The recorded fingerprints of the calibration spectra, targets and
held-out spectra must equal those of the archive.

For paired DS and PDS calibration, the `archived-python-sdk-paired-spectra-v1`
profile joins target-domain spectra by source sample ID before passing them
to Core as `fitInputs.XTarget`. It verifies the shared calibration, evaluation
and target axis and fingerprints the reordered target matrix. Use a Core
WASM SDK with named fit-input forwarding. The receipt includes the Core role
module digest.

The AOM hard and soft gating witness uses identity and the zero-padded
centered first difference. Both operators keep the input column positions.
This replay checks the axes of both partitions and qualifies that specific
operator bank on the original wavelength coordinates.

Rounded to binary32, the held-out WASM spectra must equal the archived spectra
exactly, with the same ordered sample IDs, axis and unit. Core seals each
WASM run in a results-only archive with the source dataset bytes. Its
`input_archive_sha256` and the comparison's `left_archive_sha256` name the
source archive. The collector verifies each receipt with the host-receipt
verifier used for staging. A fresh Core WASM process then refits each sealed
recipe and must reproduce its spectra exactly.

`summary.json` lists each case that this route cannot run, with its reason:

- `generated_calibration_output`: the archived run outputs generated
  calibration rows of a training-time augmentation.
- `unsupported_fit_input_profile`: the archive requires named fit inputs
  outside the supported paired target-domain profile.
- `owner_not_column_aligned`: the Methods manifest does not declare
  `column_aligned`, so the output cannot be placed on the evaluation axis.
- `no_owner_role_recipe`: the archived recipe is not one Methods role step.

When a role recipe exists, the collector also runs it and records the
observed refusal.

```sh
python -m benchmarks.cross_binding.run_archived_wasm_transforms \
  --evidence "$PREVIEW/evidence" --revision "$ARCHIVED_METHODS_REVISION" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --node node --output /tmp/archived-wasm-transforms
```

`--named-axis` adds the strict archived named-axis profile
(`archived-python-sdk-named-axis-spectra-v1`) for methods whose only extra
required fit input is `axis` (resampler, axis unit conversion, splice
correction). It needs a Core with the typed `fitSpectra`/`transformSpectra`
role API, and runs the archive's own calibration and held-out spectra, declared
axis and unit through them, so the fitted Methods state states the output axis
and unit. An archive is eligible only when it has two partitions with one
declared unit and the same fit and evaluation axis, binary32 values, disjoint
sample IDs and a single `n4m:<method>` role step; otherwise it is the gap
`invalid_named_axis_input` and no recipe is made. The host output axis must
equal the archived `raw_fitted_axis` exactly, or the published `axis` when the
archive records no `raw_fitted_axis`; the published `axis` is that axis rounded
to 12 significant digits. Without the flag these methods stay
`unsupported_fit_input_profile`, and the other collectors keep that class.

The [Rust probe](../benchmarks/cross_binding/rust_pls_qualification/README.md#archived-named-axis-spectra)
takes the same `--named-axis` profile in `collect_rust_transforms --preview`,
once per Core runtime feature (`methods-dynamic`, `methods-linked`). The host
fits the archive through Core's typed `N4mRolePipeline::fit_spectra` with the
declared axis and unit. `transform_spectra` then states the output axis and unit
from the fitted Methods state and records Core's per-step `axis_steps`. Each
sealed archive holds the pipeline and its results only. Fresh Rust processes of
both linkages then refit its stored recipe on its stored dataset, and must
return its spectra, axis, unit and axis provenance exactly. The stager applies
the shared `verify_named_axis_run`, then the Rust runtime and linkage checks.

### Archived Python SDK regressions through Core WASM

`run_archived_wasm_predictions` replays the exact sealed `python-dev-release`
archive that the R and Rust hosts replay, for every regression case that a
staged matched preview indexes with a matched receipt. Core reopens each
archive and the live reference archive of the case. Only archives of the
requested Methods `--revision` run; others are counted as `other_revision`.
The archive must be the legacy Python SDK final fit of one `n4m.roles` class
that resolves to the catalog method at that revision, after fold selection, with
parameters in the Methods manifest.

The calibration spectra, binary32 targets held as binary64 and held-out spectra
that the WASM SDK fits and predicts must equal the `effective_input_sha256`
that the Python SDK recorded. The driver's raw binary64 fingerprints must equal
those inputs, and `methods_revision` of the WASM runtime must be the candidate
revision. The recipe uses the `matched-float32-storage-v1` profile of the
matched WASM route and the Core-verified dataset bytes.

Core seals each WASM run as `core-wasm-sdk` in a results-only archive with the
source dataset bytes. Its `input_archive_sha256` and the comparison's
`right_archive_sha256` name the source archive. The sealed comparison is the
same-build pipeline check (`rmse_rel <= 1e-12`) on the ordered held-out sample
IDs, verified with the host-receipt verifier that staging uses. A fresh Core
WASM process then refits each sealed recipe and must reproduce its predictions
exactly. The live reference (at the matched comparison's tolerance) and the
standalone C++ operand, where the matched receipt records one for PLS and PCR,
are recomputed from the archived outputs and listed in `summary.json`. The
receipt does not copy them. Stage the output with `--matched-hosts` and
`--refresh-hosts`.

`summary.json` lists each case that this route does not run, with its reason:

- `other_revision`: the archive was produced with another Methods revision.
- `core_role_limitation`: the Core role pipelines pass only X and y to Methods,
  so a required fit input, SDK row weights or missing values stop the route.

```sh
python -m benchmarks.cross_binding.run_archived_wasm_predictions \
  --preview "$MATCHED_PREVIEW" --revision "$N4M_REVISION" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --methods-sdk "$N4M_WASM_MODULE" \
  --node node --output /tmp/archived-wasm-predictions
```

Use `--method` or `--case METHOD/SCENARIO` to restrict the cohort.

#### Archived regressions with named fit inputs

`run_archived_wasm_named_predictions` takes only the `core_role_limitation`
cases of the route above and never runs one that the route carries. It fits
them through the public `N4mRolePipeline.fit` route with `dataset.fitInputs`.
The default route and its summary are unchanged, and the two share their
reading, sealing, host-receipt and comparison code. The named route runs on its
own pinned Core (`--core-revision`), which forwards `dataset.fitInputs`, so it is
a second command and not a mode of the default one. Seven families need it:
`mb_pls`, `mb_pls_standardized_simpls`, `rosa` (block sizes),
`group_sparse_pls` (column groups), `weighted_pls` (row weights), `di_pls`
(target-domain rows) and `missing_aware_nipals` (missing spectra).

`benchmarks/cross_binding/named_fit_input_policy.py` owns the operand policy.
Every operand comes from the archive and none is inferred:

- `blocks` and `feature_groups` move from the archived learner params to the
  fit inputs only where the executing Methods manifest consumes them as fit
  inputs and does not declare them as params.
- `sample_weight` is what the archived final estimator received. The clean
  pinned Python SDK and library rerun the case and must reproduce its archived
  effective inputs and predictions (`archived_refit_sample_weight`). The
  attestation is sealed as `weight_refit_replay` and checked by the host-receipt
  verifier. The weights are not recomputed from sample or physical IDs.
- `X_target` is the archived `target_domain` calibration sidecar: finite
  binary32 rows with identities disjoint from the fit and held-out rows.
- JSON null spectra become NaN only under the archived `na_policy: ignore`, and
  must occur exactly then.

Spectra must be archived binary32 values, targets are binary32 held as
binary64, and the archived `effective_input_sha256` and the ordered held-out
IDs must match. For an older paired SDK archive that recorded no effective fit
fingerprints, both WASM commands can replay the archived Python SDK refit
using `--source-run python-binding --unmatched --attest-python-refit
--native-library "$METHODS_SO_2"`. The recorded SDK and numerical dependencies
must reproduce the original results exactly before WASM runs. Attach these
receipts with `stage_spectral_sdk_preview --prediction-host-replays`.
Any other param, fit influence, missing-value policy, sidecar or
required fit input is reported as `named_input_capability_gap` with its reason,
and is not run. The route cannot fall back to the plain X and y fit.

Each sealed run is a results-only Core archive with one Methods step and the
`archived-python-sdk-named-fit-inputs-v1` recipe. `summary.json` records for
each case that the sealed recipe is the one the archive alone yields, that the
operand fingerprints and held-out IDs match, that the archive holds only its
dataset, recipe, run and result members, and that a fresh Core process rebuilds
the operands from the recipe and dataset alone and reproduces the predictions
exactly. Stage the output with `--matched-hosts` and `--refresh-hosts`, on a
preview whose WASM runtime is the Core that sealed it.

```sh
python -m benchmarks.cross_binding.run_archived_wasm_named_predictions \
  --preview "$MATCHED_PREVIEW" --revision "$N4M_REVISION" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --core-revision "$NIRS4ALL_REVISION" \
  --methods-sdk "$N4M_WASM_MODULE" --node node --output /tmp/named-fit-inputs
node --test benchmarks/cross_binding/tests/named_fit_inputs.test.mjs
```

The documentation page replays these archives in the browser through the same
`named_fit_inputs.mjs` (see the cross-binding README): it fingerprints the operands
with Web Crypto, replays only when they reproduce the fingerprints that the saved
run recorded, and holds the replay to the saved run and the recorded reference at
the case's tolerance. A local dataset must carry the archived names and, for sample
weights, the archived calibration rows.

`tests/test_named_fit_input_real_controls.py` changes one archived fact at a
time on real archives and requires a refusal. It reads the preview named by
`N4M_NAMED_INPUT_PREVIEW`, `N4M_NAMED_INPUT_REVISION`, `N4M_NAMED_INPUT_CORE`
and `N4M_NAMED_INPUT_METHODS`.

### Matched splitter fold membership across SDK hosts

This cohort reuses the deterministic fixtures of all nine Methods splitters.
Each case materializes one fit cohort with sample IDs, targets and, for the
grouped splitters, group labels. Kennard-Stone uses a `test_size` that keeps
the fixture's training count under the Methods `ceil(test_size * n)` rule,
because the portable pipelines accept only `test_size`. Two-target SPXY
fixtures also have a first-target variant. Every route receives the same
inputs, parameters and seeds:

- `python-sdk-methods`: the owner run. The Python SDK runs the `n4m.roles`
  splitter step.
- `python-sdk-reference`: the same SDK pipeline with the independent splitter
  of `run_splitter_qualification`. The archive records `reference_kind`.
  The KBins reference (scikit-learn `KBinsDiscretizer` and
  `StratifiedShuffleSplit`) and the Kennard-Stone reference
  (`prospectr::kenStone`) are third-party packages. K-means runs scikit-learn
  Lloyd iterations from shared starting centroids. SPlit runs `twinning::twin`
  from a shared starting row. The other five methods use repo-authored
  controls.
- `r-sdk-native-split`: the nirs4all R SDK runs the same splitter through
  `nirs4all_native_split` and the n4m R binding.
- `r-sdk-dag-cv`, for the three fold splitters: the R SDK call
  `nirs4all_dag_cv_refit_predict(splitter = ...)` computes the folds with
  Methods. DAG-ML then runs CV, out-of-fold prediction and refit on that
  fold set. The runner reads membership from the DAG fold contract and checks
  that the out-of-fold predictions cover the cohort. DAG-ML does not execute
  the splitter.
- `r-sdk-portable` and `python-core-portable`, for Kennard-Stone: the portable
  `KennardStoneSplitter -> SNV -> PLS` pipeline in the R SDK and in
  nirs4all-core Python. Both split with Methods.

The R SDK native SPXY splitters preserve the full target matrix in the
two-target fixtures. The DAG CV learner fixture uses a single target.
Each run must report one partition of the cohort per fold. Fold splitters must
validate each sample once, and grouped splitters must keep each group on one
side of every fold. Methods routes must match the owner membership and order.
References and the DAG fold contract, which stores sorted IDs, are compared on
membership. Core seals every SDK pipeline run. `--replay` reruns an
archived pipeline route in a new process and requires the recorded order.

```sh
python -m benchmarks.cross_binding.run_splitter_cohort --out /tmp/splitter-cohort \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --rscript Rscript --r-libs "$R_SDK_LIBS" \
  --r-sdk-revision "$R_SDK_REVISION" --native-library "$N4M_LIB_PATH" \
  --dag-cli "$DAG_ML_CLI"
```

`R_SDK_LIBS` must provide the nirs4all R SDK, the n4m R binding linked to the
same library, and `dagml`. The Python process also needs `prospectr` and
`twinning` for the references.

Use `--host js-wasm`, `--host octave`, `--host rust-linked` or
`--host rust-dynamic` to run a direct Methods binding on the same
fixtures. `--host all` runs all four. Supply the corresponding
Methods WASM distribution, Octave MEX package or Rust qualification
executable as shown by `run_splitter_cohort --help`. Pin their library
and WASM digests with `--expect-library-sha256` and
`--expect-wasm-sha256`. The comparison index records these runs as
`out-n4a` with membership, order and explicit refusals. Use
`--replay-index` with the same hosts and a fresh output directory to
repeat the direct calls on the sealed owner inputs.

To qualify the R native split on the multiresponse cases in an existing
preview, use `--preview "$MATCHED_PREVIEW"` with a new `--out` directory.
This mode uses the sealed calibration inputs and retains the original
Python SDK archives and reference. It requires the R SDK revision with
multiresponse SPXY support and the same Methods library as the Python SDK
archive. The native split mode does not require the DAG CLI.

#### Core JS/WASM SDK routes on the staged fold cases

`run_wasm_fold_routes` adds the Core JS/WASM SDK to the staged `splitters.*`
cases. Core runs the Methods WASM splitter inside its own pipeline on the
owner's sealed inputs, one fresh process per execution profile:

- `core-wasm-dag-cv`, when the owner has two folds or more: `runBrowserPipeline`
  signs the Methods folds in DAG-ML, runs CV, out-of-fold selection and refit,
  and replays the exported package without a fit.
- `core-wasm-dag-holdout`, for one fold: DAG-ML cannot cross-validate one fold,
  so `runBrowserHoldout` scores one fixed candidate on the held-out rows with
  the single resampled holdout bank, refits on the training rows only and
  replays the package on the held-out rows without a fit. Two-target splits use
  DAG-ML's per-target report profile.

Both routes use the same explicit DAG seed, `StandardScale` then `Ridge`, and
the owner's splitter parameters and seeds. The sealed outputs are the folds
the execution signed, not the owner's. `fold_comparison` compares them with
the owner in order, `leakage_audit` audits them, and `attach_fold_run` seals
them in a results-only archive and recomputes every staged comparison from the
archives. The run records the module identities it loaded and its held-out
statistics, and a case DAG-ML or Core refuses is reported with the owner's
words and attaches nothing. The adapter that computes the fold set alone is
not an SDK pipeline and is not sealed.

```sh
python -m benchmarks.cross_binding.run_wasm_fold_routes attach --out "$OUT" \
  --preview "$MATCHED_PREVIEW" --core-sdk "$NIRS4ALL_SDK_MODULE" --node "$NODE" \
  --wasm-core "$CORE/src/index.js" --methods-dist "$METHODS_JS_DIST" --io "$IO_JS" \
  --dag "$DAG_ML_WASM_JS" --estimator-adapter "$DAG_ESTIMATOR_CONTROLLER" \
  --pipeline-steps-adapter "$DAG_N4M_CONTROLLER" --core-revision "$CORE_REVISION" \
  --methods-revision "$METHODS_REVISION" --expect coreWasmSha256="$CORE_WASM_SHA256"
```

`replay` reruns every attached route in a fresh process from its sealed
archive alone. It requires the same folds in order, the same held-out
statistics and the same module bytes. `control` moves one fold-defining
parameter in the Core request only, and no route may reproduce the owner's
folds. Data Twinning rounds `1 / test_size` to an integer, so a small shift can
leave the split unchanged (0.4 and 0.5 both give 2); the control halves
`test_size` for that splitter so the integer moves. A request Methods refuses
after the move counts as not reproducing the owner's folds. The two-target holdout needs a DAG-ML build that declares the per-target
report profile. A runtime without it refuses before any fit. The pinned DAG-ML
0.5.0 peer of Core refuses those cases.

#### Core Rust and GNU Octave SDK routes on the staged fold cases

Two owner lanes ran the Methods splitter inside their own SDK pipelines on the
owner's sealed inputs and sealed one results-only archive per route and case
under their own wire. `run_sdk_fold_hosts attach` adds the three routes to the
staged `splitters.*` cases and takes each archive unchanged:

| Route ID | Host | Wire | Matrix route |
| --- | --- | --- | --- |
| `rust-core-linked-fold-sdk` | Core Rust `nirs4all::methods_split::run`, libn4m linked | `nirs4all-core.sdk-fold-qualification` | `rust_linked` |
| `rust-core-dynamic-fold-sdk` | the same entry point, libn4m loaded after start | `nirs4all-core.sdk-fold-qualification` | `rust_dynamic` |
| `octave-dag-fold-sdk` | GNU Octave `octave_methods_fold_set` through `dag-ml-cli` | `dag-ml.host-fold-qualification` | `octave` |

A holdout case runs the single holdout bank and refits on the training rows.
A case with several folds runs CV, out-of-fold selection and refit. DAG-ML
signs the Methods folds as a precomputed fold set in both. Core opens every
archive under the wire its receipt row declares, and `verify_fold_host`
requires, before the folds are compared:

- the lane's own digest for the archive and its recorded exact cold replay,
  and the owner archive and dataset that the lane ran on;
- the exact Methods library, revision, ABI and the portable build
  (`blas=0;openmp=0;cuda=0`), the exact clean Core or DAG-ML commit and the
  sha256 of each executable;
- for Rust, the linkage named by the recipe, the runtime and the attestation,
  and a libn4m mapping that matches it: mapped before the first call when
  linked, not mapped when dynamic;
- the same sample IDs and dataset as the owner, ordered outputs that rank every
  fit sample, the fold set and DAG scopes the run recorded, a leakage audit
  recomputed from the folds, and held-out scores and predictions that cover
  each fold's own validation rows (one report per target for a two-target
  holdout).

Rust and Octave are compared with the owner in order. Only the R SDK's
`r-sdk-dag-cv` stores sorted IDs and keeps the membership-only comparison. The
Octave DAG-ML route uses the same workflow name and is not covered by that
exception. Learner statistics and predictions are recorded and not compared:
equal folds do not show equal predictions. Group-leakage refusals are
unchanged.

`attach_fold_rows` copies the archive, appends the receipt rows and
comparisons, and re-projects the case with the official `verify_fold_case`
and `project_fold_case`. `strict_difference` then proves against the preview
the cases came from that only the three archives, three receipt runs and
comparisons, three variants and three archive links were added.
`negatives` mutates real attached archives (four cases, 50 faults each across the
three routes) and requires the official per-case gate to refuse each one for
the reason it names: a wrong linkage, another host's archive, another case's
archive, a changed order (once with the recorded comparison kept and once with
the honest comparison), group leakage with the audit unchanged and forged to
pass, a missing fold, an unranked sample, a missing held-out record, another
dataset, another library and a wrong source or wire. The receipt of a
mutated archive carries the archive's own runtime, so only the named fault is
left for the audit to find. Core reports a refused read on stderr only; the
run captures it.

```sh
python -m benchmarks.cross_binding.run_sdk_fold_hosts attach --out "$OUT" \
  --preview "$MATCHED_PREVIEW" --lane "$SDK_FOLD_LANE" --revision "$METHODS_REVISION" \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --node "$NODE"
python -m benchmarks.cross_binding.run_sdk_fold_hosts negatives --stage "$OUT/preview" \
  --out "$OUT/negatives.json" --core-sdk "$NIRS4ALL_SDK_MODULE" --node "$NODE"
```

The release matrix reads the linkage of a Core Rust fold archive from its
single pipeline step, only when the archive is sealed under the Core fold
wire.

### Matched training-only augmentation across SDK hosts

The R SDK accepts the 22 augmentations that `n4m_augmentation_run`
dispatches. This cohort reuses every seeded witness of
`run_augmentation_qualification` for them: the six NumPy PCG64 profiles on
three scenarios and the shared native oracles on tall and wide cohorts,
including mode and variation-scope variants. Every route receives the same
calibration and held-out cohorts, parameters and seed. The R routes receive
the same parameters as positional n4m values, with enums as choice indices.

- `python-sdk-methods`: the owner run. The Python SDK `sample_augmentation`
  controller runs the `n4m.roles` augmenter. Each generated row records its
  SDK row ID, calibration origin ID and inherited target. The held-out rows,
  identities and targets must be unchanged.
- `python-sdk-reference`: the same recipe with the independent NumPy/SciPy
  equation. It draws from NumPy PCG64 with the same seed and draw order, so it
  is a matched replay within the existing binary32 tolerance `5e-7`. Spline
  smoothing is deterministic and has no draws.
- `r-sdk-fit`: the nirs4all R SDK fits `nirs4all_pipeline(augmentations =
  list(nirs4all_native_augmentation(...)))` with a capture controller. The
  learner must receive the calibration cohort in order, with its row names,
  targets and feature names. Prediction must receive the held-out rows
  unchanged. After rounding to the Python SDK's binary32 storage, the R rows
  must equal the owner rows exactly. Both hosts call the same native kernel
  with the same seed on the same full calibration batch.
- `r-sdk-dag-cv`: `nirs4all_dag_cv_refit_predict` runs three-fold DAG-ML CV
  with two-component PLS and the same augmentation. The DAG model node must
  carry the recipe's kind, values and seed. The out-of-fold predictions must
  equal a fold-local R SDK refit on the DAG's training rows exactly. Each
  sample must be validated once. The runner also records the predictions
  without augmentation and with augmentation of the whole cohort before the
  split. If the route leaked augmentation into the held-out rows, its
  predictions would match the latter. These variants test training-fold
  scope. They are not a second numerical reference.

Core seals the matched runs and the fold-scope runs as two collections for
each method. `--replay` reruns an archived route in a new process and
requires the recorded outputs exactly. `host-availability.json` records the
capability responses for the installed R SDK route. The generated calibration
rows and fold-scope receipts cover the positional augmentation interface.
The host-specific augmentation and supervised mixture campaigns qualify the
other SDK routes with their own executable receipts.

```sh
python -m benchmarks.cross_binding.run_augmentation_cohort \
  --out /tmp/augmentation-cohort --core-sdk "$NIRS4ALL_SDK_MODULE" \
  --rscript Rscript --r-libs "$R_SDK_LIBS" --r-sdk-revision "$R_SDK_REVISION" \
  --native-library "$N4M_LIB_PATH" --dag-cli "$DAG_ML_CLI"
```

### Host SDK sample augmentation on the Python SDK scopes

A host SDK's sample augmentation appends one generated row per calibration row, as the
Python SDK's `sample_augmentation` controller does, and the host seals each run itself
under its owner's wire: the R SDK's `nirs4all_sample_augmentation` (owner `nirs4all-r`,
content types `nirs4all-r.sample-augmentation-qualification.*`) and the Core JS/WASM
`sample_augmentation` role step (owner `nirs4all`,
`nirs4all.wasm-sample-augmentation-qualification.*`), and the Core Rust SDK's
`N4mRolePipeline::fit_spectra` step (owner `nirs4all-core`,
`nirs4all-core.rust-sample-augmentation-qualification.*`) and the DAG-ML Octave controller
(owner `dag-ml`, `dag-ml.octave-sample-augmentation-qualification.*`). `collect_augmentation_hosts --host
<route>` pairs each sealed run with the Python SDK binding archive of the same method
and scenario in a staged preview, opens both through Core under their own wire, and
writes one host receipt per scope. `stage_spectral_sdk_preview --spectral-host-replays`
then verifies and attaches it as that host's binding row. Nothing is sealed again or
computed again, and a scope that already holds other hosts keeps their rows and receipts
as they were.

The receipt names the wire on its run (`"wire"`), and a reader refuses an archive sealed
under any other wire. `augmentation_host_evidence` holds one structural contract for
every host and a small profile per host for what the owners seal differently (wire,
runtime identity, recipe shape, the SDK's own observations, the displayed row). It
requires, for each run: the Python recipe's method, parameters, explicit integer seed and
control step (`count 1`, `selection all`, `variation_scope batch`, no derived
`random_state`), linked to that recipe by the digest of its archived member; the exact
dataset and Methods revision of the Python archive and an SDK source recorded as exact;
one generated row per calibration row in calibration order under SDK-local IDs that are
none of the dataset's IDs, each with its origin row, inherited target and the dataset
axis; and the SDK's own observations, bound to the sealed rows by digest. The collector
holds each run to the same contract before it writes a receipt, and also requires the
exact SDK commit, Methods library and Methods revision it was told to expect. A host
whose build is not named in full is refused: the Core WASM host needs the Core SDK
version, the Core native and Methods WebAssembly and JavaScript hashes, and the Methods
version, each given as `--expect KEY=VALUE`.

Core Rust is two hosts of one wire, `rust_linked` and `rust_dynamic` (run ids
`core-rust-linked` and `core-rust-dynamic`), each on its own Methods linkage mode. The
profile holds the clean Core commit and the host source hash, the linkage mode named
identically by runtime, recipe and attestation, the attested library equal to the Python
archive's, and the mapping the mode implies (the requested file mapped before the first
call when linked; nothing mapped until one private snapshot when dynamic). Both modes are
held to the same Python SDK archive and so to the same canonical reference rows. The
build proof comes last, so a refusal that names nothing else says everything else held: a
Core Rust run must also record the Core SDK version it was built as and the sha256 of the
executable that ran, and a run that does not is refused by the stager and the collector
whatever else it proves. The version is a recorded version number, not a claim about a
registry: an exact local build, never published anywhere, is identified by that version,
its exact clean commit and its executable digest, and is qualified locally on that proof.
Every reason is listed per scope, and `--expect` must name `sdk_version`,
`harness_source_sha256` and `harness_executable_sha256`.

The Octave host (`octave`, run id `octave-dag-binding`) is the DAG-ML Octave Methods
controller running an `N4mRolePipeline` whose `sample_augmentations` declaration carries
the Python case's method, parameters, explicit seed and control step; it records no `sdk`
key and no Methods git revision, only the sha256 of the exact libn4m file, which the
Python archive records beside that revision. A run holds two routes. Route A (REFIT, then
a held-out replay in a fresh target-free worker) runs on the calibration rows in dataset
order and is the numerical comparison: the same-input rows, matched to the Python SDK by
lineage and rounded to binary32 with no tolerance. Route B (`dagml.cvRefitPredict`, an
explicit three-fold `FoldSet`, the recipe's fold rule "dataset row index mod 3") proves
fold isolation: each fold's augmenter received that fold's training rows only, the learner
fitted on them then the generated rows, validation rows were never augmented, and the
out-of-fold predictions cover the calibration rows once. dag-ml-cli hands the CV REFIT the
rows in sorted ID order, so Route B's rows are never compared with Route A's: the profile
only records whether the order equals the dataset order, and a run claiming it does must
also record that its generated rows equal Route A's. The build proof comes last: the
DAG-ML version and the sha256 of the libn4m, the DAG-ML extension, the procedure and role
MEX files, dag-ml-cli, the Core CLI and the controller sources, with `--expect` naming each
of them and the Octave executable; the interpreter itself is identified by its recorded
version and path, as the lane records no digest of it. The generated rows live in the
Octave controller, which DAG-ML does not register as samples: this is not native DAG-ML
parity.

The comparison is `sdk_generated_rows_vs_portable`. The generated IDs differ by design
(`sample:<index>` against `<origin>::augmentation:<n>`), so rows are matched by origin
row, origin index, inherited target, axis and unit, never by ID. Values are the host's
float64 rows rounded to the Python SDK's binary32 storage, with no tolerance. The
collector also requires the same rows to equal the independent reference within the
scope's tolerance and the C++ pipeline reference exactly when the scope has one. A host
run that also seals other outputs (the Core WASM held-out predictions) is compared on its
generated rows only; its other outputs stay with the host's own checks. The binary64
rows of two hosts can differ by a unit in the last place (a different libm) while being
identical at binary32 storage: the collector records that difference per scope in its
report and never hides it, and it is not a failure.

These are host SDK routes, not native DAG-ML parity. The generated rows live inside the
SDK. The R SDK's DAG-ML cross-validation check (out-of-fold predictions equal a
fold-local R SDK refit) is recorded in its archive and is not compared with a native
DAG-ML augmentation, which does not append rows. The Core WASM run records that its
held-out prediction equals the owner fit on the SDK training view and differs from the
unaugmented one. The Python scopes cover `variation_scope batch` only. Mixup and
LocalMixup use the [joint spectra and targets profile](#joint-spectra-and-targets-in-mixup-recipes).
Each Core JS row records the native package version and the exact source commit
used for the run.

The site build's `add_reference_checks` reads Methods pipeline records only. It leaves
an archive that the case's host receipt declares under another wire unread, so a host
row keeps its route check and gains no `referenceCheck` there; the collector already
compared those rows with the reference by origin.

The documentation host (`docs/_static/pipeline-replay.mjs`) opens a variant archive only
under the wire its host receipt declares for it (the Methods wire when it names none),
through Core's identity and digest verification, and never by trying wires until one
opens. For a case whose receipt compares an archive by `sdk_generated_rows_vs_portable`
it lists the primary and reference archives and each such operand in one "Host archive
operands" table. It recomputes the difference from the sealed rows, matched by origin row
with the receipt's binary32 normalization, and requires it to equal the receipt's recorded
value and rule. The archive must also record the runtime its receipt run states (SDK
revision, Methods build, seed and provenance, compared as JSON structure whatever the key
order, so a resealed archive of the same method and dataset with other runtime provenance is
not the measured host operand), and, when the receipt comparison states `right_archive_sha256`,
the digest of the opened archive; the R sample-augmentation receipts state no such digest and
none is required. A mismatched owner, schema version, member path, scenario, runtime,
dataset, origin lineage or digest, a receipt that names an unknown wire or two wires for one
archive, and an archive the case does not list are refused as that operand's own row, with the
wire and file named (the differing runtime fields are named, not their values); the primary
pair and the other operands stay. The run overview reads the same
archive under the same declared wire. The R archive is a result, not a recipe to execute:
the page never runs R, and readability grants no replay. `check_host_archives_browser.mjs`
loads such a staged preview in Chromium, forces each refusal and, with `--forged`, serves
resealed forgeries of the archive.

The page reads the R and GNU Octave classification results sealed by DAG-ML the same way. The
`matched-receipt.json` of a matched classification case declares each such run with its wire
(`dag-ml.host-classification-qualification`, owner `dag-ml`), the comparison with the portable
Python SDK archive, and the cold replay the host lane recorded for that exact archive; its archive
paths are relative to the method folder. The archive is opened once, under the declared wire. It
must record the runtime its receipt run states (compared as JSON structure), the method, role and
mode of the receipt run, the scenario of its receipt record, and the exact input data of the primary
archive; the digest of the archive must be the one the recorded replay names, and the receipt must
compare it with the opened primary archive. The page then recomputes the comparison by field name
(labels exactly, each per-class field under the receipt's tolerance) and requires it to equal the
receipt's. The classification page lists each host as a "Host archive operands" row (verdict, max |Δ|,
the archived label and per-class fields of the selected held-out sample), and the run overview shows
its runtime, recipe and result summary. A mismatch (wire, runtime, digest, primary archive, measured
difference, another host's archive or another dataset's) is refused as that operand's own row and
overview diagnostic; the primary pair, the other host and every other run stay. These archives are
results only: no Archive V2 fitted-state replay is claimed, the lane's cold replay is not re-run, and
the browser runs neither R nor GNU Octave. `check_classifier_host_archives_browser.mjs` verifies one
representative case (every matched case with `--all`) in Chromium and forces each refusal.

```sh
python -m benchmarks.cross_binding.collect_augmentation_hosts --host r \
  --preview "$PYTHON_SCOPES_PREVIEW" --runs "$R_RUN_DIR" ... --out /tmp/r-hosts \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --sdk-commit "$R_SDK_COMMIT" \
  --library-sha256 "$N4M_LIB_SHA256" --revision "$METHODS_REVISION" --report /tmp/r-hosts.json
python -m benchmarks.cross_binding.collect_augmentation_hosts --host js_wasm \
  --preview "$PREVIEW_WITH_R" --runs "$WASM_RUN_DIR" --out /tmp/wasm-hosts \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --sdk-commit "$CORE_COMMIT" \
  --library-sha256 "$N4M_LIB_SHA256" --revision "$METHODS_REVISION" \
  --expect sdk_version=0.7.0 --expect core_native_wasm_sha256="$CORE_WASM_SHA256" \
  --expect methods_wasm_sha256="$METHODS_WASM_SHA256" --expect methods_js_sha256="$METHODS_JS_SHA256" \
  --expect methods_version="$METHODS_VERSION" --report /tmp/wasm-hosts.json
python -m benchmarks.cross_binding.stage_spectral_sdk_preview \
  --preview "$PREVIEW_WITH_R" --out /tmp/preview-with-r-and-wasm \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --spectral-host-replays /tmp/wasm-hosts
```

### Joint spectra and targets in Mixup recipes

Set `return_lineage` on a Mixup or LocalMixup role to record the parents from
the same native draw that generated the spectra and targets. The named native
result supplies `partner_indices` and `primary_weights`. Output row (i) uses
input row (i) with the recorded weight and its zero-based partner with the
complementary weight. The Python role exposes these entries through `run`.
The JavaScript role returns them as `augment(...).lineage`.
The R role returns `n4m_augment(...)$lineage` with 1-based indices.

The calibration-only SDK experiment maps the native indices to archived sample
IDs. It verifies both original partitions, then compares the generated
spectra, targets and parent weights with NumPy PCG64 and SciPy neighbor
references. Each result archive can be replayed independently.

A global Mixup draw is a full permutation of the calibration rows, so a row
that the permutation maps to itself is mixed with itself. Its record keeps that
row's own ID as both parents with the drawn weights, and its spectrum and
target equal that row's own. The archive contract
(`validate_mixed_calibration`, applied by `collect`, the staging step and the
browser replay) accepts such a row only for a method in
`FULL_PERMUTATION_MIXTURES`, which is global Mixup, and then requires every
calibration row to be a second parent exactly once. LocalMixup takes its
partner from the nearest neighbors other than the row itself, so a self-parent
there stays refused. Every self-parent row is checked like any other row: both
weights lie in (0, 1) and sum to 1, both parents are calibration rows, each
calibration row anchors one generated row, and the stored spectrum and target
equal the recorded convex combination within 5e-7. A caller that names no
method keeps the strict distinct-parent contract. The older joint-recipe
collector (`run_mixup_qualification.py`) is unchanged and still refuses a
self-parent on every route. Its identity-coded native route
(`joint-target-identity-basis-v1`) could not take part anyway: the lineage of a
fixed point is a single unit entry, so that route cannot observe the row's
weights. It would have to request `return_lineage` and read `partner_indices`
and `primary_weights`, which the procedure already declares.

### Supervised mixtures on the host SDKs

Mixup and LocalMixup mix two calibration rows and their targets, so their host runs are a second profile of the
host contract (`collect_augmentation_hosts --profile mixture`, `MIXTURE_HOSTS` in `augmentation_host_evidence`). Each
owner seals them under a wire of its own: `nirs4all-core.sample-mixture-qualification` (the Core JS/WASM host and the
two Core Rust linkage modes), `nirs4all-r.supervised-mixture-qualification` and
`dag-ml.octave-supervised-mixture-qualification`. All three are registered in both readers
(`pipeline_qualification.QUALIFICATION_WIRES`, `pipeline_archive_evidence.mjs`), and an archive opens only under the wire
and owner it declares. The scopes are the preview's `generated_calibration_mixture` scopes with their same-SDK C++
reference: `augmentation.mixup.mixup` (`joint-global-v1`, `joint-global-seed107-v1`) and
`augmentation.mixup.local_mixup` (`joint-neighbors-2-v1`, `-2-seed107-v1`, `-5-v1`, `-5-seed107-v1`).

The comparison is the same `sdk_generated_rows_vs_portable` edge with the lineage `MIXTURE_LINEAGE`: partition, both parent
IDs, both convex weights, the mixed target, axis and unit, never the generated IDs. A Core host states only the first
parent's weight (`primary_weights`); the second is `1 - w`, the pair the Python SDK records. The host's binary64 rows are
rounded to the Python SDK's binary32 storage with no tolerance, the report records their distance to the binary32 rows
(`float64_vs_binary32_sdk_max_abs`) and, between hosts, the bit identity of rows, targets and weights. The same rows must
equal the C++ reference exactly, and the C++ reference must have made the very call the host made: one `mixture` call with
the recipe's parameters plus `return_lineage`, received rows and targets of the same digests. Terminal regressors (the Core
ridge, the R and Octave PLS) only measure the fit integrity of the split on the held-out rows; they are sealed beside the
mixed rows, required to be finite, to cover exactly the held-out rows and to differ from the unaugmented fit, and are
never compared.

Beyond the structural contract of the single-parent profile a mixture run must show: the explicit integer seed of the
Python recipe, in the recipe and in the observations; exactly two sealed outputs (the mixed block and the held-out
predictions); both parents calibration rows, the first parents being the calibration rows in order; weights strictly
inside (0, 1) summing to one; mixed spectra and targets equal to the recorded convex combination (`validate_mixed_calibration`);
targets that actually differ from the inherited ones; and the augmenter's received input (shape, rows and targets) equal
to the calibration data by digest. A row may be its own second parent only for global Mixup, and the run must report
those rows (`same_parent_rows`, 1-based `self_parent_rows`): the staged note lists them. A fold or cross-validation request
is an owner refusal that does not draw or fit; the host records that it was refused and a sealed fold result is a third
output and is refused as such. Octave also records the refusal of a declaration without targets.

The build proof comes last, as for the single-parent hosts, and is not waived. The R host needs the SDK version, the
install-tree digest, the n4m R version and shared-object digest, the DAG-ML version and the digests of the DAG-ML and Core
CLIs; the Core WASM host the Core version, the Core native and the Methods WebAssembly, JavaScript and estimator-role
digests, the host source digest and the Methods version; each Core Rust mode the Core version, the host source digest and
the executable digest; Octave the DAG-ML version, the Octave executable and the digest of the extension, adapter, driver,
binding, lane files, MEX files and CLIs. Each is given to the collector as `--expect KEY=VALUE` and compared with what the
run recorded, so a run that states a build it did not run is refused. A run that does not record a required fact is
refused for exactly that fact: the first sealed Core Rust and Octave mixture runs record neither the Core SDK version and
executable digest nor the DAG-ML version, so those two routes stay unqualified until their owners seal the proof.

```sh
python -m benchmarks.cross_binding.collect_augmentation_hosts --profile mixture --host r \
  --preview "$MIXTURE_NATIVE_PREVIEW" --runs "$R_RUN_DIR" --out /tmp/r-mixtures \
  --core-sdk "$NIRS4ALL_SDK_MODULE" --sdk-commit "$R_SDK_COMMIT" \
  --library-sha256 "$N4M_LIB_SHA256" --revision "$METHODS_REVISION" \
  --expect sdk_version=0.8.0 --expect sdk_install_tree="$R_TREE_SHA256" ... --report /tmp/r-mixtures.json
python -m benchmarks.cross_binding.stage_spectral_sdk_preview --preview "$MIXTURE_NATIVE_PREVIEW" \
  --out /tmp/preview-with-mixture-hosts --core-sdk "$NIRS4ALL_SDK_MODULE" \
  --spectral-host-replays /tmp/r-mixtures --spectral-host-replays /tmp/wasm-mixtures
```

Stage every attached host in one run: the stager replaces a scope's variants from the receipts it is given. In the strict
release matrix a mixture run sealed under the Core or Octave mixture wire maps its Methods linkage and its DAG-ML engine
like the single-parent wires (`RUST_AUGMENTATION_RUN`, `OCTAVE_AUGMENTATION_RUN`). These are host SDK routes, not native
DAG-ML parity, and carry no binding timing.

The documentation host's replay page reads single-parent origin lineage only (`lineageOperand` in
`docs/_static/pipeline-replay.mjs` requires one `generated_calibration` output): it does not yet open the mixture host
archives, which the staged receipts declare under their mixture wires, and the page would list each as that operand's own
refusal while the Python and C++ rows stay. The matrix and the receipts do not depend on it.

### Staging the sealed diagnostic SDK cohort

The Python SDK collector (`run_diagnostic_qualification`), the R SDK cohort
(`run_r_diagnostic_cohort`) and the matched direct-binding cohort
(`run_matched_diagnostic_hosts`) each seal their own evidence. `run_diagnostic_stage`
joins what they measured into one staged preview that the aggregate and the
release matrix can read. It reads sealed runs and calls the existing stager and
C++ pipeline runner; it runs no SDK, builds no library and computes no number.
The harness owns the collector. Methods owns every number, and the SDKs, DAG-ML,
Core and host owners own their controllers and routes.

For archived diagnostics that bind a target, the DAG-ML procedure qualification
builds the same row-scoped REFIT chart for every host. It checks ordered sample
identities and target fingerprints in the original and reversed row orders.
`paired_procedure_results` verifies each results-only archive through Core and
compares its typed fields with the Python SDK binding and scientific reference.
For Moments, an archived row selection is resolved to the corresponding sample
IDs before verifying the chart. The regression score comparison reconstructs
R² from its significand and exponent. The diagnostic profile records an undefined
RPD or RPIQ when its denominator is zero.

For Normalize Loss, the domain controls exercise a negative loss, a zero
baseline and a finite pair whose quotient overflows binary64. The reference
checks the operands independently and evaluates the quotient with NumPy.
The host receipts store the native invalid-argument status after both the
original chart invocation and a fresh replay. These cases measure the input
domain, so the results carry an expected-refusal explanation instead of a
numerical delta or timing.

Collect the Python SDK and NumPy operands with `run_diagnostic_qualification`
using `--suite supplemental --entry model_selection.normalize_loss`. Pass
that directory to `benchmarks.cross_binding.run_diagnostic_refusal_hosts` as
`--primary`, with the live R and Octave chart hosts configured and both Rust
driver paths and WASM packages specified. Use `--out` to seal the cases
and `--replay` with that directory to re-execute them. Attach the sealed
directory to the preview with `--diagnostic-procedure-hosts`.

```sh
python -m benchmarks.cross_binding.run_diagnostic_stage plan \
  --runs "$RUNS" --core-sdk "$CORE_SDK" --revision "$METHODS_REVISION" \
  --sdk-revision "$SDK_REVISION" --library dev-release="$LIB_SHA" \
  --library analysis-all="$ANALYSIS_SHA" --library cuda-on="$CUDA_SHA" \
  --wasm-accounting "$WASM_DAG_ACCOUNTING" --out "$OUT/plan.json"
python -m benchmarks.cross_binding.run_diagnostic_stage stage \
  --plan "$OUT/plan.json" --core-sdk "$CORE_SDK" --out "$OUT/preview"
python -m benchmarks.cross_binding.run_diagnostic_stage compose \
  --preview "$OUT/preview" --site-composition "$SITE_COMPOSITION" \
  --repo "$PWD" --out "$OUT/composition"
python -m benchmarks.cross_binding.run_diagnostic_stage cpp \
  --preview "$OUT/preview" --composition "$OUT/composition/comparison-predict.with-direct.json" \
  --build-root "$CANDIDATE" --core-sdk "$CORE_SDK" --revision "$METHODS_REVISION" \
  --append-site-packages "$SDK_SITE_PACKAGES" --out "$OUT/preview-cpp"
python -m benchmarks.cross_binding.run_diagnostic_stage summary \
  --plan "$OUT/plan.json" --preview "$OUT/preview-cpp" \
  --composition-report "$OUT/composition/composition-report.json" --out "$OUT/summary.json"
```

`plan` reads both archives of every scope through Core and requires the
candidate revision, the library digest of the scope's build (`dev-release`,
`analysis-all` for fANOVA and mixed effects, `cuda-on` for the CUDA sweep),
one SDK revision, clean sources and one dataset for the binding and the
reference. A violation is a plan error and `stage` refuses to run; it has no
override, so a plan with bad lineage never becomes a staged preview. Run `cpp` in
the interpreter that sealed the SDK runs: the runner compares the Python, SDK and
libn4m identity of the sealed run with its own.

Every role in the preview was executed in a sealed pipeline. The Python SDK
binding is `native`, its live reference is `reference`, the R SDK controller
adds `r-sdk-binding` (and `r-sdk-reference` where the R cohort ran the independent
callable), and the portable C++ probe adds `cppNative` where the site selects the
executed reference as the canonical operand of its method. `compose` projects the
staged scenarios through the site's own `attach_canonical_reference`, with and
without the published CLI scenarios, and classifies each method:

- `cli_native_reference`: no external implementation names the operation in
  either mode, so C++ is the reference.
- `same_reference_executed_in_pipeline`: the CLI and n4a references are the same
  callable and version.
- `standalone_only_version_or_callable_split`: the CLI oracle and the executed
  n4a reference differ (for example NumPy 2.5.5 against 1.26.4). The CLI oracle
  is admissible standalone only. The n4a scopes do not become its canonical
  operand and the matrix does not require a C++ comparison with them.
- `canonical_set_by_pipeline_reference_only`: only the n4a pipeline executed an
  external reference; the CLI evidence has none, so the canonical reference moves
  to it. This is a ledger entry for the owner, not a patch.

The plan also records, per scope, the matched direct-binding scenario that used
the sealed operands. The match is exact: every sealed operand (`fit.x`, `fit.y`,
`auxiliary.target`, `auxiliary.target_domain`, `evaluate.*`, baselines) must be
a scenario input of the same binary64 bytes, every scenario input must be a
sealed operand, and the parameters must be equal. A sealed operand with no
scenario input (folds, groups, backgrounds) leaves the identity unproven. The
archive members are read as stored, because Core's reader turns `-0.0` into
`0`. A route is credited with the sealed binding output only when it is
bit-identical to the standalone C++ output of those operands and the sealed
fields concatenated in archive order are bit-identical to that output. Another
layout is reported as `layout_unmapped`: a per-method adapter would be needed,
and nothing is claimed. Direct routes are not staged as host rows. They have no
archive, so the matrix would have to read a host without a sealed run.

The stage measures the archived runs it is given. A route with no admitted
archived diagnostic run among the inputs is recorded per scope as
`not_measured` ("not measured or admitted in this stage"). That is a statement
about the inputs, not about the route: it does not say the owner lacks the
capability and it closes no matrix requirement. The routes in the sealed
e1168a37 inputs are:

| route | state in this stage |
| --- | --- |
| Core JS/WASM (role pipeline, DAG-ML v1 terminal procedure) | no admitted archived run among the inputs. The optional `--wasm-accounting` file is the DAG-ML v1 terminal-procedure accounting of the sealed cohort (`wasm-dag-diagnostic-qualification`); its category per scope is recorded as `dag_terminal_procedure_category`. That v1 accounting qualifies none of the 153 scopes because each runs on raw X. It is a fact of that accounting, not of other routes or later versions. |
| Octave (typed procedure) | no admitted archived run among the inputs. |
| Rust linked and dynamic (Core archive replay) | no admitted archived run among the inputs. |

The C++ pipeline probe (`n4m_diagnostics_live_native`) has fixtures for the
preflight, tree SHAP, nonlinear model-agnostic, fANOVA and mixed-effects
profiles. Its fANOVA and mixed-effects scopes need the analysis build. Build
that probe from the same source against the analysis library into the
output directory, then pass that directory as `--build-root` with
`--build analysis-all` and `N4M_LIB_PATH` set to the analysis library. Every
other diagnostic scope has no pipeline fixture, and `summary` lists it as a gap
with that cause.

### SDK release matrix

A passing SDK scenario per method does not qualify the release. Each
qualifying case in the SDK index is a declared test scope: its method,
operation, comparison protocol and the dataset identity of the primary
archive. Every catalog method needs at least one such scope. For each scope,
the audit requires an archive-backed SDK pipeline for every route below:

- the paired external reference, unless the catalog classifies the method as
  an original;
- the method's portable baseline build, identified by its `libn4m` SHA-256 in
  a published native receipt. The baseline is `dev-release`. It is
  `analysis-all` only for a method whose unaccelerated native measurements all
  used that build, such as the optional mixed-effects and fANOVA backends;
- every binding route: Python, R, JavaScript/WASM, Octave and linked and
  dynamic Rust. A primary SDK run hosted in that language and a matched
  check against the portable pipeline are separate axes. If the primary
  run uses a different build, coverage requires a direct comparison with
  the baseline before counting a binding. Native verification is reported
  alongside the two SDK axes;
- every accelerated CPU build identified by a native receipt digest. The
  CUDA build is identified by its own untimed native receipt,
  `compute-variants-cuda-evidence-v1.json`, but it is required only for a
  method and operation whose receipt cell holds an observed cuBLAS or
  cuSOLVER call from a provider fingerprint. Every other scope keeps its
  CUDA conformance as assessed and reports `applicability_unproven`, which
  neither requires nor excludes CUDA, and a witnessed profile with no CUDA
  cell stays a missing cell. A
  displayed variant row covers a build that dispatched its backend. A build
  without observed dispatch is covered by the case's `buildConformance` record
  (see `build_conformance.py`), which names the build archive and the scope's
  portable archive by SHA-256. In both CLI and n4a, compute variant verdicts use
  the comparison with the portable n4m result. When a pipeline's portable
  result exactly matches its C++ archive, the site labels that baseline C++.
  The audit recomputes the comparison from both
  archives' digest-verified predictions and requires the same inputs, recipe and
  owner revision. The record makes no dispatch claim. A fold, selection,
  retention or diagnostic scope records the typed comparison of its outputs
  (`kind` names the check) instead of a relative RMSE, and the same replay
  applies. A typed record may also name the baseline build when the scope's
  primary archive ran on an accelerated build (the portable operand of a CUDA
  primary, `sweep-backend-counters-v1`); it fills the portable cell as a matched
  build check, and a failed baseline check stays on that cell as
  `matched_build_check`. A failed or unreplayable record is not coverage, and a
  build with no archive stays missing;
- each third-party package among the native comparators, keyed by the R
  package of `pkg::fn`, the Python import root or a single package name.

A route counts only if the archive's Core manifest digests verify, `run.json`
records `in-n4a` and an SDK engine, its `dataset.json` digest equals the
primary archive's, and the declared comparison passed or carries a reviewed
limit. A scope hosted on another build can cover the baseline through a
matched baseline build archive on the same dataset. Standalone-owner
conformance, analytical witnesses, standalone engines and independent
scientific references are controls, not paired SDK references. Exploratory or
informational cases neither cover nor create obligations.

Scopes of one method are one analysis scope, and share one set of route
obligations, only when their sealed archives prove it. A suffix such as
`-matched-routes`, an identifier or a shared dataset never qualifies. The
primary and reference archives of each scope are reopened, and the scopes must
agree on the dataset bytes
and held-out identity, the operation, the owner recipe, parameters and
algorithm and the Methods library, the external reference callable, version
and language, the declared verdict, reviewed limit and tolerance, and on
outputs that agree under that tolerance. A field that both runs record and that
differs makes the pair distinct. A field that either run does not record, or an
archive that cannot be read, leaves the pair unproven. A field that only one run
records is listed and never credited. Only a set of scopes in which every pair
is proven folds. A chain whose ends differ is ambiguous and stays unfolded.
`benchmarks/cross_binding/scope_identity.py` decides, reusing the
build-conformance comparison. Folding changes counting and nothing else. Every
scope, archive and measured run stays in the matrix, native and n4a runs remain
separate modes, and a scope's own `canonical_reference` obligations are
unchanged. A route of a folded group is one gap if no member covers it. A
member's failed or rejected cell keeps the gap open whatever its siblings cover.
The gap is attributed to the member that carries the matched receipt, so that
`run_sdk_gap_campaign` still plans the runner that extends it. The method
record lists each folded group with its proofs, and each refused or ambiguous
pair with its reasons. The summary records gap counts both per measured scope and
per proven analysis scope.

Absent evidence is missing. A route is unsupported only with a versioned
owner refusal or a trustworthy capability proof, and the current evidence
contains neither. Native scenario identifiers that equal SDK scope identifiers
are reported as a diagnostic. Equal names do not prove an equivalent design,
and native witnesses need not be SDK designs. The report lists comparator
descriptions without a package identity, and `libn4m` digests that no
published receipt names, without crediting them.

```sh
python scripts/sdk_release_matrix.py --sdk "$N4M_PIPELINE_EVIDENCE_ROOT" \
  --composition docs/_build/html/_static/comparison-predict.json \
  --native-evidence "$evidence" --out /tmp/sdk-release-matrix.json --require-ready
```

The documentation build writes `sdk-release-matrix-v1.json` beside the SDK
preview. A development preview can publish an incomplete matrix, but a release
site build and `scripts/stage_qualified_site.py` refuse any gap or integrity
error.

#### Operations of one Method id

A catalog Method id can group separate, established C ABI operations under one public name.
`catalog/methods/selection.interval.yaml` holds two, which keep their symbols and their Method id.
They compute different things, so a stock package that supports one says nothing about the other:

| Operation | C ABI | Python recipe step | Comparison protocol | What it does | Independent comparator |
| --- | --- | --- | --- | --- | --- |
| `interval_generator` | `n4m_feature_selection_interval_generator_*` | `n4m.roles.IntervalGenerator` | `python-sdk-feature-output-v1` | Transform. Cuts the spectrum into half-open bands of `interval_size` columns every `step` columns, truncates the last band and concatenates the bands in order. It reads no response, scores no interval and selects none. | `numpy.concatenate` on the ordered slices |
| `interval_select` | `n4m_feature_selection_interval_select` | `n4m.feature_selection.Selector(interval_select)` | `python-sdk-supervised-selection-v1` | Supervised selector. Scans fixed-width windows, scores each by the pooled cross-validated PLS error against the response and returns the band of lowest error. | `mdatools::ipls`, `pls::simpls.fit` |

Each operation also names the generic Methods role that runs it, so that a host can fit the operation by its own role
id and never by the card id of the group: `interval_generator` is the transformer role `selection.interval`
(`interval_size`, `step`), and `interval_select` is the selector role `selection.interval_select`
(`n_components`, `interval_width`, `interval_step`, `cv`; inputs `y` required and `fold_ids` optional). The role
`selection.interval_select` is role-only: it declares no symbol (`abi_symbols: []`), so the symbols above, the partition
of the card `selection.interval` and the table are unchanged, and the role runs `n4m_feature_selection_interval_select`
through the generic selector adapter with the numerical result of the legacy `Selector(interval_select)` on the
contiguous `cv`-fold plan. A caller's `fold_ids` replace that plan and `cv` is then not read. The archived operation
`{n_components, interval_width, interval_step}` with its recorded fold vector as `fold_ids` is the role's own input, so
the stager (`role_method`) offers the archived selector step to R, Core WASM, Core Rust and Octave hosts as
`selection.interval_select`, and refuses a host recipe that names the generator's role instead.

`mdatools::ipls` (cross-validated forward iPLS on Venetian-blinds segments, which can return a union of windows) and
`pls::simpls.fit` (independent SIMPLS fits per window on identical contiguous folds, the first minimum of pooled
held-out error selecting one band) both need the response and a cross-validated error. Each supports `interval_select`
only. Neither slices intervals in order, and the transform has no stock supervised-selection comparator.

`numpy.concatenate` is compared on `interval_generator` because that operation only reorders spectral columns.
The supervised `interval_select` scenarios are covered by the R comparators.
`benchmarks/cross_binding/method_operations.py` declares the table above, and the matrix applies it to a scope only
when the scope's operation is proven by its primary archive alone: a live SDK pipeline run of the Methods binding
(`in-n4a`, an SDK engine recorded, role `binding`) whose digest-verified `recipe.json` holds exactly one pipeline step
equal to the operation's declared step (`id`, and for the selector `kind`, `method`, `registry_id`, `operator` and
`operand`), under the operation's own comparison protocol, and for the selector under its recipe `profile`. Every
comparison is an equality of a typed value. A scope name, an archive path, a substring of an operator, a label or the
absence of another archive proves nothing, and a recipe whose steps equal those of two operations, or repeat one, proves
neither.

A declared comparator that does not support the proven operation is `missing_not_applicable` on that scope. The raw
cell is kept (no archive, nothing credited), the cell carries its `applicability` (operation, comparator, supported
operations and the proof: archive, SHA-256, step and protocol) and no `third_party` gap is raised. An archive that exists
for such a cell keeps its raw status and is annotated, never hidden. A scope whose operation is not proven, a
comparator the table does not name and an operation the comparator supports stay required, so `interval_select` scopes
keep every obligation they had. The matrix publishes the table as `operation_boundaries`, each scope's operation as
`method_operation` and the count per operation under `summary.method_operations`. The selector gate is unchanged: it still
refuses a transform archive as a selector reference or alternative, and no `mdatools` or `pls` run is made on a transform.

The Preflight qualification card also groups distinct operations. Its centered `numpy.linalg.svd` reference applies to the
`pca` and `pca_resolved` scopes. Repeatability, summary statistics, neighbourhood contrast, noise, grouped SNV, tolerance
pairs and factor association have their own comparisons. The matrix reads the operation from the verified diagnostic recipe,
including its `entry` and `python-sdk-diagnostics-v1` profile, before applying this boundary.

### Closing matrix gaps in batches

`run_sdk_gap_campaign` turns the gaps of a matrix into whole runner cohorts. It
takes the matrix JSON and the evidence root whose `index.json` the matrix
audited. For a built site, use the packaged `_static/pipeline-preview`. The
index SHA-256 must equal the matrix `sdk_index_sha256`. The command rejects
a matrix with audit errors, duplicate keys or non-finite
numbers, and any archive that differs from the digest the matrix records.

`plan` writes `plan.json` without running anything. It lists each
method x qualifying scenario x route job that an executable runner family can
answer, grouped into one shard per family and method. The remaining gaps are
grouped by route and reason, including missing runners, unsupported archive
profiles and existing measurements that need a scientific decision. Families
with missing runtime paths are reported as pending while the others proceed. The plan is
byte-identical for identical inputs.

| Family | Runner | Routes it measures | Takes |
| --- | --- | --- | --- |
| `wasm_transforms` | `run_archived_wasm_transforms` | `binding:js_wasm` | archived Python SDK spectra |
| `cpu_transforms` | `replay_transform_builds` | `compute:blas-on`, `omp-on`, `blas-omp` | archived Python spectral transforms and calibration augmentation |
| `r_predictions` | `run_r_matched_predictions` | `binding:r` | archived portable regressions |
| `octave_predictions` | `run_octave_matched_predictions` | `binding:octave` | archived portable regressions |
| `octave_spectra` | `run_octave_dag_transform_cohort` | `binding:octave` | archived Python SDK spectra |
| `rust_linked_predictions` | `rust_pls_qualification.replay_preview` | `binding:rust_linked` | matched portable predictions and classifications |
| `rust_dynamic_predictions` | `rust_pls_qualification.replay_preview` | `binding:rust_dynamic` | matched portable predictions and classifications |
| `rust_linked_spectra` | `rust_pls_qualification.collect_rust_transforms --preview` | `binding:rust_linked` | archived Python SDK spectra |
| `rust_dynamic_spectra` | `rust_pls_qualification.collect_rust_transforms --preview` | `binding:rust_dynamic` | archived Python SDK spectra |
| `rust_linked_matched_spectra` | `rust_pls_qualification.collect_rust_transforms --evidence` | `binding:rust_linked` | matched spectral transform cohort |
| `rust_dynamic_matched_spectra` | `rust_pls_qualification.collect_rust_transforms --evidence` | `binding:rust_dynamic` | matched spectral transform cohort |
| `r_libraries` | `run_r_matched_libraries measure` | `third_party:r:pls` | eligible matched recipes and reference peers |

```sh
python -m benchmarks.cross_binding.run_sdk_gap_campaign plan \
  --matrix "$MATRIX" --evidence "$PIPELINE_PREVIEW" --out "$CAMPAIGN"
python -m benchmarks.cross_binding.run_sdk_gap_campaign run --resume \
  --matrix "$MATRIX" --evidence "$PIPELINE_PREVIEW" --out "$CAMPAIGN" \
  --core-sdk "$CORE_ENTRY" --methods-sdk "$N4M_WASM_MODULE" --node "$NODE"
python -m benchmarks.cross_binding.run_sdk_gap_campaign stage --resume \
  --matrix "$MATRIX" --evidence "$PIPELINE_PREVIEW" --out "$CAMPAIGN" \
  --core-sdk "$CORE_ENTRY" --methods-sdk "$N4M_WASM_MODULE" --node "$NODE" \
  --composition "$NATIVE_EVIDENCE/comparison-predict.json" \
  --native-evidence "$NATIVE_EVIDENCE"
```

Each family takes the options of its runner (`--build-root`, `--native-library`,
`--r-sdk-source`, `--octave`, `--dag-source` and so on). `--family` and
`--shard` select part of the plan. Both Rust routes have a prediction family,
a spectra family and a matched spectra family. A case goes to the family of
its profile: `spectra` cases with a matched receipt to the matched spectra
family, other `spectra` cases to the spectra family, every other kind to the
prediction family. Each family still applies its own rule. A case that the family of its profile does
not take is listed as unanswered with that family's reason. `run` leaves the evidence untouched. Each
shard runs the unchanged runner over a view that holds only its planned
cases, as symlinks to the original archive folders, so the runner measures
exactly those scopes with its own recipes and timings. A runner measures all
its routes at once, so a scope that lacks one CPU build is replayed on all
three. Choose `--out` outside the evidence and the matrix, on a disk with room
for the sealed results.

A shard keeps `outcome.json` beside its `result/`. A job is `pass` only when a
completed runner produced a local results archive and a passing comparison
names the source archive by digest. Otherwise it is `fail`, `refused` (the runner's own reason),
`unaccounted` (nothing produced, with the last stderr line) or `pending`.
`report.json` groups these with the shard paths. `--resume` keeps a shard only
if the matrix, the evidence index, the plan, the command, the runner source,
the runtime files and every result file still have their recorded digests.
Changes trigger a fresh run of the affected shard. `--retry-failed`
also redoes intact shards whose runner exited non-zero.

`stage` runs the missing shards, withholds any shard with a failed,
unaccounted or digest-mismatched result, and passes the rest to
`stage_spectral_sdk_preview` in one call. It uses `--matched-hosts` for R,
Octave and Rust predictions, matched Rust spectra and R library comparisons, and
`--spectral-host-replays` for WASM, CPU, Rust and Octave spectra replays. The stager
reopens and recomputes the archives, and writes `<out>/stage/preview`, apart
from the input. Reusing the staged preview checks the entire archive tree.
Creating it needs free space for a copy of the preview and otherwise
reports itself pending. With `--composition` and `--native-evidence` it audits
the staged preview with `scripts/sdk_release_matrix.py` and records the
remaining gaps.

The CPU spectral family replays each saved recipe on the portable build
first. Its output must exactly reproduce the stored Python SDK output
before the other builds can qualify. For generated calibration spectra,
the other builds also preserve partition, sample IDs, parent identities,
weights and mixed responses. A recipe that asks for a capability missing
from the frozen build is recorded as a refusal or execution error.

The linked Rust families take `--rust-executable` and `--native-library`, and
the dynamic ones `--rust-dynamic-executable` and `--native-library`. The
executable must use Core's exclusive runtime of its linkage and the portable
Methods library from the Python SDK archive. The prediction collector checks
the loaded image's path and digest, the effective fit and held-out arrays,
the output identities and the fitted-state replay. It records prediction
deltas and compares classifier labels, probabilities and decision scores by
field.

The Rust spectra families replay the same archived Python SDK spectra cases
as `wasm_transforms`, with the same filter: the archive's only output must be
`spectra`. They run `collect_rust_transforms --preview` on the view, once per
linkage, and need no Methods SDK entry point. The
[collector](../benchmarks/cross_binding/rust_pls_qualification/README.md#archived-python-sdk-spectra)
plans each case with the manifest of the loaded library. Cases outside the
route become `refused` jobs with the host's own reason. A case that already
carries spectral host receipts of other bindings, such as WASM or a CPU build,
is accepted. The stager adds the Rust receipt to the existing ones. A case
with variant archives but no spectral host receipt is not taken. A case of the
matched spectral cohort carries a matched receipt and goes to the matched
spectra families below.

The matched spectra families take the cases of the
[matched spectral transform cohort](#matched-spectral-transforms-across-c-python-and-core-wasm):
a `spectra` case with a matched receipt whose source archive is
`python-binding-dev-release.n4a`. Typed cohorts, such as matched augmentation,
have another source archive and stay unanswered. The plan accepts a case only
when the receipt's `python-binding-dev-release` archive has the digest that
the matrix records. A same-named case of an older campaign, or a receipt of
another recording, is unanswered with that reason.

The collector's `--evidence` mode reads a cohort root, not the filtered
preview. Each shard therefore gets a minimal root with `summary.json` and
`evidence/<method>/comparison-index.json`. The index holds, for every
planned case, the `case` entry of its own matched receipt with all runs and
comparators. It never holds the same-named case of the method's own
`comparison-index.json`, which another recording produced. A link under the
entry's ID points to the folder that holds the planned archive, so a case
that the stager renamed (`<case>-matched-routes`) reaches its own archive.
`summary.json` records the matrix's release SHA as `revision`, the SHA-256
of `--native-library` as the portable build's library digest and the planned
cases. The collector still checks the library bytes, the revision and the
effective inputs recorded in every archive. A failed check raises, so the
shard of that method has no result and its jobs are `unaccounted`. `stage`
passes the results to `--matched-hosts`. The stager attaches each sealed Rust
archive to the case whose archive digests its comparisons name, and does not
attach an archive of another recording.

## Reproduce the verifications

The p-value adjustment, scaled PLS1 and SPXY experiments use the
[geometric scale fixtures](fixtures/qualification_geometric_scales_v1.json).
The vectors were generated with NumPy 1.26.4 and are stored as decimal
representations that round-trip to binary64. This keeps the scale vectors
identical when a verifier uses a different CPU math implementation. The
scenario definitions still supply their shapes, distributions and seeds.

Install the Python binding and the locked Python reference environment, and
build the native endpoint from the repository root.

```sh
python -m pip install -e bindings/python pytest
python -m pip install -r parity/environments/env-py-registry-v1/requirements.lock
cmake --preset dev-release -DN4M_BUILD_BENCH=ON -DN4M_BUILD_GIT_REVISION="$(git rev-parse HEAD)"
cmake --build --preset dev-release --parallel
export PLS4ALL_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so"
export N4M_LIB_PATH="$PLS4ALL_LIB_PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.cross_binding.qualify_predict --profile release \
  --native build/dev-release/bench/cpp/n4m_qualify_predict --out /tmp/qualification-evidence
python -m benchmarks.cross_binding.family_evidence --out /tmp/qualification-evidence \
  --live-spectral-python .venv-spectral/bin/python
```

The Python command above runs the Python route. The nightly workflow installs
and drives the R package, staged npm/WASM module, Octave MEX package, and both
Rust linkage modes with the same data. To use a non-system R installation set
`N4M_R_ENV` to its prefix. A separately managed `octave-cli` can be selected
with `OCTAVE_EXECUTABLE` for vendored libPLS reference comparisons. The
registry accepts independent external implementations. SDK and Methods package
identities are ineligible as external references. The release qualification for
the shared MATLAB/Octave binding uses GNU Octave and records its version.

The separate [spectral reference environment](environments/README.md) runs its
independent libraries on generated matrices in the same campaign. Keep that
interpreter separate from the locked registry environment. A stored external
output can detect a regression but cannot establish a live reference result.
Declared Python tests can publish per-dataset metrics through the JUnit
`n4m_case` property. Record the reference name, language and version, the
dataset shape and seed, and the difference and tolerance for each output.

Run the full registry against live references and export a site-independent
receipt. Diagnostic outcomes remain visible even when the release evidence
gate returns a failure.

```sh
python benchmarks/cross_binding/orchestrator.py --algorithms all --registry-cells \
  --threads 1 --libn4m-build dev-release --canonical-pls4all-only \
  --reference-backends registry --live-reference-only --n-runs 1 --workers 1 \
  --out-csv /tmp/qualification-registry.csv
python catalog/scripts/render_profile_crosswalk.py --output /tmp/qualification-crosswalk.json
python -m benchmarks.cross_binding.registry_evidence --csv /tmp/qualification-registry.csv \
  --crosswalk /tmp/qualification-crosswalk.json --out /tmp/qualification-evidence
```

A registry run writes scratch predictions. Refreshing a stored oracle requires
the explicit flag `--write-reference-oracles`. Use the live-only option for a
fresh required check. The canonical reference slot retains its identity when
a runtime is unavailable. The catalog displays one reference implementation
and version per method in both CLI and n4a. Each mode shows the observed
difference between that reference and n4m C++, with locally paired timing when
available. With no independent implementation, n4m C++ is the reference and the
card omits its self-comparison. Results from other library versions and
scientific controls remain inspectable as run records. The n4a paired plots
require an archive of the canonical implementation and version on the same input.

The release checker also requires a successful full
held-out profile, actual binding operands and their comparison edges, native
compute-profile receipts, and catalog coverage for the same clean Git revision.

### Live spectral preprocessing

Use the [separate spectral reference environment](environments/README.md#live-spectral-references)
and the native Linux build. Configure its CMake preset with
`-DN4M_BUILD_BENCH=ON` to build the standalone C ABI probe with the library.
Run the measurement from the repository root.

```sh
cmake --preset dev-release -DN4M_BUILD_BENCH=ON
cmake --build --preset dev-release --target n4m_spectral_estimator_probe
export PYTHONPATH="$PWD/bindings/python/src"
export N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-spectral/bin/python -m benchmarks.cross_binding.spectral_live_evidence \
  --out /tmp/qualification-evidence
```

The runner writes `live-spectral-v1.json` with runtime versions, the loaded
library's revision and digest, and the inputs and outputs in `arrays/`.
SNV is measured against the NumPy row formula with the chosen `ddof` for every
option set, and MSC fitted to the calibration mean against the SciPy `gelsd`
least-squares composition: these are the selected references, the same ones the
SDK pipeline cases use. R `prospectr::standardNormalVariate` (centre and scale,
`ddof=1`, rows with spread only) and `prospectr::msc` (R 4.3.3, prospectr 0.2.8)
are measured beside them as third-party comparators; any other SNV option set and
any exactly constant row is refused before the call and again when it runs.
The probe measures fit and transform inside the native process. The receipt
compares that output with the external reference and separately compares the
Python binding with the direct C ABI output. Axis conversion records both
comparisons for the returned axis as well, and so does the resampler. The
resampler and splice-correction recipes declare the calibration unit of their
fit axis as `axis_unit`. The Python binding and the C ABI probe use that value
and must publish it back unchanged; a recipe without it stays unspecified. The EPO profile passes its train and
evaluation parameters to the dedicated public EPO C ABI. R and Octave timings include process launch
and data transfer unless the reference records time inside its own process.

To include freshly executed spectral comparisons in the family receipt, run
the family command with its existing environment and the explicit spectral
interpreter. The command can return 1 and still write the completed evidence.
Inspect failed comparisons in the receipt before interpreting a profile verdict.

```sh
python -m benchmarks.cross_binding.family_evidence \
  --live-spectral-python .venv-spectral/bin/python --out /tmp/qualification-evidence
```

For the release catalog, also measure the direct calibration-transfer
references on the matched inputs. Use the Python environment that runs the
paired SDK scenarios and point it at the same native build. Add that receipt
to the family report so the catalog includes its measured standalone deltas.

```sh
"$SDK_PYTHON" -m benchmarks.cross_binding.spectral_live_evidence \
  --calibration-transfer-only --out /tmp/qualification-transfer
python -m benchmarks.cross_binding.family_evidence \
  --live-spectral-python .venv-spectral/bin/python \
  --live-spectral-supplement /tmp/qualification-transfer \
  --out /tmp/qualification-evidence
```

For an existing base receipt, omit `--live-spectral-python` to reuse its
measurements. The supplement must name the same source revision, producer and native
library. The evidence verifier reopens its inputs and outputs with the rest
of the family receipt.

Inspect the [measured scopes and known BEADS divergence](REFERENCES.md#live-spectral-preprocessing).
For a numerical replay of the exact BEADS comparison, use the stored arrays.

```sh
python -m benchmarks.cross_binding.replay_evidence \
  /tmp/qualification-evidence/live-spectral-v1.json \
  live-spectral/preprocessing.baselines.beads/uniform/beads
```

### Dedicated diagnostic binding comparisons

Run the standalone C++ probe and the default Python, R, GNU Octave, npm/WASM
and Rust bindings on the same recorded inputs. The driver also evaluates the
available independent references in the configured reference environment.
It records each binding's numeric output, both comparison bases and any host
refusals. Binding execution time is outside this protocol.

```sh
python -m benchmarks.cross_binding.run_matched_diagnostic_hosts \
  --out "$evidence/matched-diagnostic-hosts" --methods-source "$METHODS" \
  --library "$METHODS_SO" --revision "$METHODS_REVISION" \
  --library-sha256 "$METHODS_SO_SHA256" \
  --probe "$NATIVE_BUILD/bench/cpp/n4m_spectral_estimator_probe" \
  --runner "$NATIVE_BUILD/bench/cpp/n4m_standalone_role_runner" \
  --archive "$evidence" --r-library "$R_BINDING_LIBRARY" \
  --reference-r "$REFERENCE_ENV" --node "$NODE"
python -m benchmarks.cross_binding.run_matched_diagnostic_hosts \
  --verify "$evidence/matched-diagnostic-hosts"
```

Use the candidate checkout and its installed R and built npm bindings. The
reference environment must provide `Rscript` and `octave-cli`. The catalog
reads the verified receipt next to the standard native report. A binding can
agree with either the independent reference or the same-input standalone C++
result. The method retains a separate verdict against the independent reference.

The dedicated native witnesses compare every route exactly with the C++ row.
For fANOVA, the C ABI pair array is symmetric with a NaN diagonal, and the
Python and npm results list each unordered pair once. The comparison reduces
the C ABI row to those unique pairs. It first checks that mirrored cells are
bit-identical and that mirroring restores the row exactly. The receipt keeps
both rows. Documented limits never count as agreement. `api_limit` marks a
binding interface limit. `runtime_limit` marks a measured runtime difference,
for example the npm/WASM fANOVA forest. Emscripten libc++ maps the same
`std::mt19937_64` stream to different standard-distribution draws (see
[fANOVA](../docs/FANOVA.md)). Its fitted state, n, p and tree counts must still
match exactly.

To measure a binding-only change against frozen candidate assets, replay those
witnesses with the working-tree Python and npm bindings. The R, Octave and Rust
routes reuse the artifacts of a verified matched-hosts run.

```sh
python -m benchmarks.cross_binding.replay_witness_bindings \
  --out "$evidence/witness-binding-replay" --methods-source "$METHODS" \
  --revision "$METHODS_REVISION" --library "$METHODS_SO" \
  --analysis-library "$METHODS_ANALYSIS_SO" \
  --baseline-run "$evidence/matched-diagnostic-hosts" \
  --r-library "$R_BINDING_LIBRARY" --reference-r "$REFERENCE_ENV" \
  --node "$NODE" --tsc "$METHODS/bindings/js/node_modules/typescript/bin/tsc"
python -m benchmarks.cross_binding.replay_witness_bindings \
  --verify "$evidence/witness-binding-replay"
```

### Direct spectral binding comparisons

Run the generic fit and transform role of the R, npm/WASM, GNU Octave and Rust
(linked and dynamic) bindings on the exact arrays of the direct spectral
scenarios of a frozen live-spectral archive. The driver reuses the archive's
own arrays and parameters and reruns the standalone C ABI probe on them. For
each scenario it compares every binding output with the fresh C++ output bit
for bit (NaN equals NaN, signed zero and one ulp differ) and with the
independent reference by the comparator the archive recorded for the C++ output.
The two verdicts stay separate. Reference identity, bound and the C++ verdict
are carried unchanged, so a recorded divergence stays a divergence. Scenarios
outside the generic role (augmenters, masks, diagnostics, other operations,
published output axes) are listed in the receipt with a reason and never
counted. Binding execution time is outside this protocol.

```sh
python -m benchmarks.cross_binding.run_matched_direct_spectral_hosts \
  --out "$evidence/matched-direct-spectral-hosts" --archive "$NATIVE_EVIDENCE" \
  --library "$METHODS_SO" --methods-source "$METHODS" \
  --revision "$METHODS_REVISION" --library-sha256 "$METHODS_SO_SHA256" \
  --node "$NODE" --wasm-package "$METHODS/bindings/js/dist" \
  --octave-home "$OCTAVE_ENV" --octave-package "$OCTAVE_PACKAGE" \
  --r-library "$R_BINDING_LIBRARY" \
  --rust-linked "$DIRECT_SPECTRAL_LINKED" --rust-dynamic "$DIRECT_SPECTRAL_DYNAMIC" \
  --all-admitted
python -m benchmarks.cross_binding.run_matched_direct_spectral_hosts \
  --verify "$evidence/matched-direct-spectral-hosts"
```

`--method`, `--family` and `--negative-control` narrow the run or prove that the
check fails when a request is altered. The verification recomputes every
comparison from the stored arrays and refuses a run whose reference digest, input,
parameter or layout differs from the archived scenario.

The site reads the verified receipt from
`<native root>/matched-direct-spectral-hosts/` in the predict composition only.
A row appears on a scenario only when the frozen family evidence of the same
digest lists that scenario. Each row shows the binding's own difference from the
reference and its bit identity with C++ at the exact tolerance of zero, so a
binding that is not bit-identical (the npm/WASM `exp`, `log` and `pow` kernels)
reads as outside the native tolerance and as agreeing with the reference at the
same time. A recorded external limit (BEADS on uniform spectra) is attached to a
binding only when its output is bit-identical to the C++ run that the limit
documents.

### Generic binding conformance

The role campaign fits or runs each generic method in a fresh portable build,
then exercises the same inputs through the actual Python, R, JS/WASM, Rust
linked, Rust dynamic and Octave endpoints. The report retains the checked
operation for each route. Fitted-state transfer is exercised where the public
role exposes it. For each host, the receipt identifies the artifact, input
fixture and execution transcript. Dedicated APIs have their own test paths.

Run the same staged-package command as the nightly workflow. Pass the built
`estimator_roles` test executables for the two Rust linkage modes, the directory
containing the Octave `+n4m` package, and the same portable library used in the
held-out prediction campaign.

```sh
python -m benchmarks.cross_binding.qualify_binding_roles \
  --native "$N4M_LIB_PATH" --runtime-revision "$(git rev-parse HEAD)" \
  --rust-linked "$rust_linked_estimator_roles" \
  --rust-dynamic "$rust_dynamic_estimator_roles" \
  --octave-package "$octave_package_dir" --out /tmp/qualification-evidence
```

Retain `binding-role-evidence-v1.json` and its `payloads/` beside the other
qualification receipts. Verification reads the stored artifacts and compares
scientific transcripts. Published documentation projects the outcomes and
recorded differences into the method table.

Run the standalone C++ role runner on the binding fixture to qualify its
Native matrix cells. Both receipts must name the same portable library revision
and digest. A binding operation also needs an exact match of its fixture inputs
and a numerical comparison. This can establish binding conformance on its
own scope even when the method's independent reference is exercised on other
synthetic datasets.

```sh
python -m benchmarks.cross_binding.run_standalone_originals \
  --binding-fixtures-only --library "$N4M_LIB_PATH" \
  --revision "$(git rev-parse HEAD)" --runner "$standalone_role_runner" \
  --out /tmp/qualification-evidence/standalone-native
```

Use the artifact and companion `arrays/` directory to reproduce a result
without the libraries or original timing environment. For example, inspect
the comparison of the standalone native PLS model with sklearn:

```sh
python -m benchmarks.cross_binding.replay_evidence \
  /tmp/qualification-evidence/predict-evidence-v1.json pls-normal-tall-v1
```

The same command accepts frozen spectral scenario IDs from
`family-evidence-v1.json`; a frozen external operand has an output and no
timing. It also reproduces Jaccard overlap for selector masks. Different
registry backends have different measured time boundaries. Such cells carry
their individual boundaries and cannot support an end-to-end speed ratio.

### Named portable AOM workflows

The qualification pins DAG-ML
[3f3a5815](https://github.com/GBeurier/dag-ml/commit/3f3a5815a0d6bdcb1c4a2f4f6dbcf043bbdbf4ab)
(0.8.0) for the named screen/refit and staged chain recipes. The
recipe declares calibration fold identities, strict-linear chain descriptors,
Ridge and PLS candidate grids, screen quotas, the exact-CV phase and the
final fit. Methods owns the numerical scoring and refit operations.

CI builds the pinned DAG-ML source in a separate directory and resolves its
Rust binding against the Methods checkout under qualification. The artifact
includes the resulting workspace and Python wheel Cargo lockfiles. The reference verifier uses the pinned
DAG-ML checkout.

The campaign tests exact CV on 39 × 12 and 24 × 35 calibration matrices and
GCV proxy screening on 39 × 12 before exact rescoring. It checks ordered
candidate lists, global and per-head retention, exact losses, the selected
candidate and seven held-out predictions. A separate SDK run uses its
declared storage precision and retains both recipe and results for replay.
The portable recipe admits completed explicit stages. Checkpoints, resume,
template expansion and named scale grids remain Python API capabilities.

Build the two owners and run the [host collector](../benchmarks/cross_binding/README.md)
with the exact tested artifacts. Write its output to `portable-aom/` inside
the qualification evidence directory. Keep the raw host results, controls,
artifact digests and SDK archives alongside `named-portable-aom-v1.json`.
The release audit checks the report against the same native Methods build and
revalidates every named workflow scope and SDK archive.

## Complete release checks

The [nightly pipeline](../.github/workflows/nightly-parity.yml) records the
environment and commands for each stage. Run the same stages on the local
measurement host to prepare evidence for the public site. Use GNU Octave for
the shared MATLAB/Octave package and select R 4.3.3 with the versions in
[the R reference lock](environments/registry-r-v1.R).

The synthetic registry challenge crosses tall, square and wide arrays with
normal, heavy-tailed Student-t and latent reflectance distributions. Additional
controls vary the analytical input scale and offset. Separate held-out
scenarios cover predictor parameters. The dedicated binding and family
receipts record method-specific randomness, analytical checks and refusals.

For builds outside the checkout's `build` directory, set `N4M_BENCH_BUILD_ROOT`
to the directory containing the CMake preset build directories.

```sh
evidence=/tmp/qualification-evidence
revision=$(git rev-parse HEAD)
crosswalk=/tmp/qualification-crosswalk.json
python -m benchmarks.cross_binding.synthetic_registry_campaign \
  --out "$evidence" --crosswalk "$crosswalk" --runs 3 --workers 2
bash scripts/qualify_analysis_bindings.sh "$evidence/dedicated"
```

Run the [MB-PLS held-out comparison](REFERENCES.md#mb-pls-profiles) after
staging the four CPU builds and the binding routes. Use the same evidence
directory and complete that comparison before restaging WASM for analysis.

After collecting all stages, verify the receipts and build the validation report.
Point `DAG_RELEASE_CHECKOUT` at the clean DAG release checkout used to build
the portable AOM and stack runtimes. Use the revision in the nightly workflow's
`N4M_STACK_DAG_REVISION` setting.

```sh
export N4M_STACK_DAG_CHECKOUT="$DAG_RELEASE_CHECKOUT"
export N4M_STACK_DAG_REVISION="$(git -C "$DAG_RELEASE_CHECKOUT" rev-parse HEAD)"
python -m benchmarks.cross_binding.verify_release_evidence "$evidence" \
  --crosswalk "$crosswalk" --revision "$revision"
python catalog/scripts/report_profile_execution.py \
  --crosswalk "$crosswalk" --evidence-dir "$evidence" --revision "$revision" \
  --output "$evidence/catalog-execution-v1.json" --strict
```

The report names unresolved comparisons by method and scenario. It includes
the observed status of each binding route and the routes still awaiting
conformance evidence. A documented
refusal for inputs outside a scientific domain is an executed check. A
related third-party comparison records its divergence and scope separately
from the declared reproducible reference. When ready, follow the
[release procedure](../docs/dev/release_process.md) to review and stage the
site from the local receipts.

## Local CPU timing

Run the optional CPU scaling measurement on an idle Linux host after parity
and build jobs finish. Build the `n4m_qualify_predict` target with the
`blas-omp` preset and the exact `N4M_BUILD_GIT_REVISION`. Then use the same
executable and linked libraries for both CPU counts.

```sh
python -m benchmarks.cross_binding.qualify_thread_scaling \
  --native build/blas-omp/bench/cpp/n4m_qualify_predict \
  --revision "$(git rev-parse HEAD)" --out thread-scaling
```

The protocol uses one or four pinned CPUs from distinct Linux-reported cores
on one package and NUMA node. The four-CPU set includes the CPU used in the
single-CPU setting. Virtual machines report virtual placement. OpenMP uses
the corresponding CPU count and OpenBLAS is restricted to one thread. The
receipt records the loaded build and library hashes, OpenBLAS configuration,
and the worker affinities reported in an untimed probe when available.

Each fixed PLS, PCR and AOM case verifies output agreement before timing.

Run the all-operation CPU-build matrix after the live registry run and
receipt export. Build `dev-release`, `blas-on`, `omp-on` and `blas-omp`
with the same release revision. Give the matrix its own data directory
and use the seed of the live registry receipt.

```sh
N4M_BENCH_DATA_DIR="$variant_data" python -m benchmarks.cross_binding.orchestrator \
  --algorithms all --registry-cells --threads 1 2 --libn4m-build all-cpu \
  --canonical-pls4all-only --reference-backends none --n-runs 1 \
  --out-csv "$variant_csv" --force
python -m benchmarks.cross_binding.registry_variant_evidence \
  --csv "$variant_csv" --registry "$evidence/registry-evidence-v1.json" \
  --data-dir "$variant_data" --out "$evidence" --threads 1 2
```

`native-variant-registry-diagnostics-v1.json` records same-input native-build
parity against the portable library at allocation 1. It repeats accepted
canonical foreign comparisons where the live registry supplies one. These
are registry fit outputs, with requested thread allocations and loaded build
identity. The held-out compute profile above records acceleration witnesses.
The run alternates single, four, four, then single CPU blocks. Each block
warms up once and retains seven fit-and-predict elapsed samples by default.
The speed ratio is the single-CPU median divided by the four-CPU median for
the same case. It applies to the reported host, build and workload. Timing
from CI cannot be substituted for this run.

### Public-role CPU builds

After building `dev-release`, `blas-on`, `omp-on` and `blas-omp` on the same
revision, run the common public role fixtures through all four libraries.
This verifies actual loaded capabilities and compares the recorded fit and
procedure outputs for each method. Each fixture and library is bound to the
report by SHA-256. An operation that agrees on two builds can still take the
same execution path on both. Call a path accelerated only when its dispatch
is witnessed or follows from the tested operation's contract.

```sh
python -m benchmarks.cross_binding.qualify_role_cpu_builds \
  --revision "$(git rev-parse HEAD)" --out /tmp/qualification-role-cpu-builds
```

### Spectral transform CPU build parity

Use the archived preprocessing recipes to check the same Python SDK call on
the portable, BLAS, OpenMP and combined CPU builds. The replay verifies the
portable output and records the differences for the other builds on the same
dataset and spectral coordinates. The results-only archives name the exact
portable archive they reproduced. This replay measures numerical agreement.

```sh
python -m benchmarks.cross_binding.replay_transform_builds \
  --preview "$PIPELINE_PREVIEW" --build-root build \
  --core-sdk "$CORE_ENTRY" --node "$NODE" \
  --revision "$METHODS_REVISION" --out "$evidence/spectral-build-replays"
```

To attach those runs to their original cases, pass
`--spectral-host-replays "$evidence/spectral-build-replays"` to
`stage_spectral_sdk_preview`. Staging reopens and recomputes the archived
comparisons before showing the variant rows.

Use a live spectral receipt and its adjacent arrays as the scenario source.
The runner checks the input digests and repeats fit and transform through
the standalone C++ probe against all four builds of the current revision.
Both the portable baseline and the three CPU variants execute anew.
A receipt from an earlier revision supplies scenarios only.

```bash
# Set CONDA_PREFIX to the environment supplying OpenBLAS for these presets.
revision=$(git rev-parse HEAD)
for preset in dev-release blas-on omp-on blas-omp; do
  cmake --preset "$preset" -DN4M_BUILD_BENCH=ON -DN4M_BUILD_GIT_REVISION="$revision"
  cmake --build --preset "$preset" --target n4m_spectral_estimator_probe
done
python -m benchmarks.cross_binding.qualify_spectral_variants \
  --scenarios /tmp/qualification-evidence/live-spectral-v1.json \
  --out /tmp/qualification-evidence/spectral-cpu
```

The runner verifies the probe's loaded library path, source revision,
capability flags and context thread count. It records the probe, Methods
library and linked provider digests. The OpenMP builds use two context
threads. The portable and BLAS-only builds use one. BLAS is restricted to
one thread throughout. The capability flags identify the build and each
measurement covers the observed operation. Kernel use needs its own witness.

`spectral-cpu-variants-evidence-v1.json` contains one comparison per candidate
build and output product. Transform values use absolute tolerance `1e-12`
and relative tolerance `1e-10`. Returned physical axes must agree exactly.
PCA and SVD scores use the same sign convention as the live spectral suite.
EPO with an evaluation target uses the dedicated C fit and transform calls.
Those calls have no context-level thread control. Their receipt records the
process thread settings and the C entry point. Use `--method` to select a catalog ID and
`replay_evidence` to recompute a recorded comparison from the saved arrays.

### Refreshing the broad spectral SDK cohorts on a new candidate

A new numerical candidate reruns the named Python SDK cohorts instead of reusing
their results. Run each `--profile` of `run_transform_qualification` from a clean
checkout of the candidate revision, so that every archive records that revision,
the library digest and the same SDK commit and reference package versions as
the previous candidate. Profiles that another campaign owns, such as the
declared-axis resampler and splice cases, stay out of the batch.

```sh
python -m benchmarks.cross_binding.run_transform_qualification --profile "$PROFILE" \
  --core-sdk "$CORE_ENTRY" --out "$cohorts/$PROFILE"          # one run per profile
python -m benchmarks.cross_binding.spectral_bulk_refresh sources \
  --cohorts "$cohorts" --out "$stage_sources" --previous-cohorts "$PREVIOUS_COHORTS" \
  --exclude-method "$OWNED_ELSEWHERE"
python -m benchmarks.cross_binding.stage_spectral_sdk_preview --preview "$EMPTY_PREVIEW" \
  --out "$primary" --core-sdk "$CORE_ENTRY" --recorded "$stage_sources/000" --recorded "$stage_sources/001"
```

`spectral_bulk_refresh sources` links each method's comparison index into
numbered roots, because the stager takes one index per method and root, and
fails when a method's synthetic design (its case identifiers per profile)
differs from the previous candidate's cohorts. Replay `$primary` on the CPU
builds (`replay_transform_builds`), through the R SDK
(`run_archived_r_transforms`), Core Rust, Core WASM and Octave
(`run_octave_preview_spectra`). Run the standalone C++ probe inside the same SDK
pipelines with `run_cpp_pipeline_reference --kind spectra`, then stage every
host root together with one `--spectral-host-replays` per root.
`spectral_bulk_refresh audit` then opens the run record of every sealed archive
and fails unless each one names the candidate revision, a declared build digest
and the recorded SDK commit. Timings measured while several host runs share the
machine are not performance evidence.
