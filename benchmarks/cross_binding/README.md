# Cross-binding qualification

The Native profile compares the portable n4m C ABI from a standalone C++
executable with a live independent reference. Host bindings and accelerated
CPU builds compare their outputs with the portable C++ output on matching
inputs. Other libraries compare with the independent reference, or with
portable C++ when no comparable external reference is available.

Follow the [scientific qualification guide](../../parity/SCIENTIFIC_QUALIFICATION.md)
for the checked profiles, environment locks and release evidence commands.
The [methodology](../../docs/benchmarks/methodology.md) describes the published
measurements and their timing boundaries.

## Registry and direct profiles

[`registry.py`](../parity_timing/registry.py) declares reference adapters,
parameters and tolerances for the registry campaign. The registry runner
records the actual execution route and each external implementation. Its
Python results provide host evidence. The standalone C++ prediction and
spectral probes run through the owner C ABI and record their own outputs.

Use the live reference path for qualification. Examples and regression tests
may replay a frozen result for its documented test scope. The release report
identifies the executed scenario, source, versions, output and comparator.

## Registry estimator held-out profiles

Run the standalone prediction campaign in a Linux checkout with the
[scikit-learn reference lock](../../parity/environments/env-py-sklearn-1.4/requirements.lock)
and an R environment containing `pls` 2.8-5, `MASS` 7.3-60.0.1,
`kernlab` 0.9-33 and `ropls` 1.34.0.

```bash
revision=$(git rev-parse HEAD)
cmake --preset dev-release -DN4M_BUILD_BENCH=ON -DN4M_BUILD_GIT_REVISION="$revision"
cmake --build --preset dev-release --target n4m_spectral_estimator_probe
N4M_R_ENV="$REFERENCE_R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.cross_binding.qualify_registry_predictions \
  --library build/dev-release/cpp/src/libn4m.so --revision "$revision" \
  --out /tmp/qualified-registry-predictions
```

The executable fits and evaluates through the generic C ABI. Each cell records
the reference and its version, the separate calibration inputs and queries,
the outputs, the comparison tolerance, and the wrong-width C ABI refusal.
The JSON receipt identifies the loaded library and probe by SHA-256. The
runner exits with status 1 when a cell fails its comparison or refusal check.

Pass `--extended-models` to include paired direct standardization and
piecewise direct standardization, domain-invariant PLS, and the declared
specialized prediction profiles. This option also requires diPLSlib 2.5.0,
Octave 10.3.0 with the repository's libPLS 1.95 reference code, and R 4.3.3
with `spls` 2.3-2, `plsRglm` 1.7.0, `survival` 3.8-3 and `quadprog` 1.5-8.
The DS and PDS cases record the paired calibration spectra, independent
queries and unequal-calibration-row refusals.

## Registry feature-selection profiles

Use the same Linux build and an R environment with `pls` 2.8-5. The campaign
compares exact feature masks from selected column indices on two calibration
designs. The reference fits with the same three contiguous folds for CV
selectors and the same specified random draws for stochastic selectors.
The supervised interval scan calls `n4m_feature_selection_interval_select`.

```bash
N4M_R_ENV="$REFERENCE_R" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.cross_binding.qualify_registry_selectors \
  --library build/dev-release/cpp/src/libn4m.so --out /tmp/qualified-registry-selectors
```

The receipt identifies each reference implementation and selection variant.
Supply the receipt and its content-addressed arrays to
`verify_release_evidence` to replay the masks. The verifier accepts
`--native-library` to tie a scoped run to its local probe and library while
the full release receipts are still pending.

## Axis-aware SDK qualification

Run the linear resampling profile from the Methods checkout. Supply an
environment with Python nirs4all, the candidate Methods binding and library,
and SciPy. The Python SDK checkout at
`3af160054dbd337ba397271e214d58ecd51e9c83` exercises the explicit axis-aware
legacy controller. Supply a local Core JavaScript SDK exposing
`writeN4aContainer` and `openN4aContainer`, and Node.js 22.
Build the `n4m_spectral_estimator_probe` target in the same Linux portable
CMake preset as `METHODS_LIBRARY`, with `N4M_BUILD_BENCH=ON`.

```bash
PYTHONPATH="bindings/python/src:$SDK_CHECKOUT" \
N4M_LIB_PATH="$METHODS_LIBRARY" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
"$PYTHON" -m benchmarks.cross_binding.run_transform_qualification \
  --profile resampler --core-sdk "$CORE_SDK_ENTRY" --node "$NODE_22" \
  --out /tmp/qualified-resampler
```

The two named scenarios contract or expand an irregular ascending source grid
in cm⁻¹. Each scenario compares the standalone C++ probe with an independent
SciPy degree-one spline, then checks the Methods Python binding against C++.
The SDK pair replaces
only the transform in the same graph. It runs the SDK's built-in Resampler
and a Methods role adapter through `nirs4all.run(engine="legacy")`. A terminal
observer captures the held-out spectra, sample IDs and actual output axis.
The SDK emits its expected no-predictions diagnostic for this model-free graph.

The comparisons require exact axes, units, ordered sample IDs and shapes.
The SciPy and C++ float64 values allow an absolute error of `1e-12`. The
Python binding must reproduce the C++ values exactly. Comparisons with
the SDK's float32 output allow `5e-7`. The output is a comparison index with
direct results and one archive and Core write receipt for each SDK alternative.
Core reopens the four result archives and verifies the bytes of their inputs,
recipe, run metadata and results. These qualification records have empty
container entrypoints and describe results without serializing fitted state.

The Python SDK's strict DAG-ML full-training route requires a concrete model.
The R SDK's `nirs4all_fit_role_recipe(recipe, X, y)` targets a terminal learner
and does not forward the physical axis. The WASM SDK's
`N4mRolePipeline.fit` forwards feature names and a training target without
forwarding an axis. Those SDK routes do not execute this axis-aware
transform-only profile. The Methods R and WASM binding-level tests are a
separate qualification.

## Core WASM SDK replay

`python -m benchmarks.cross_binding.run_core_wasm_sdk` takes the installed Core
and Methods JavaScript entry modules plus a fresh output directory. It fits the
archived `n4m:<method id>` recipes through `N4mRolePipeline.fit` and runs eight
held-out regression profiles and ten held-out spectral profiles. The same
calibration and query inputs go to independent NumPy, SciPy or scikit-learn
controls. Core verifies the archived dataset, recipe, run and result. The
collector then regenerates the control and checks that Node WASM reproduces
every stored native value exactly.

The spectral profiles observe the documented `RolePipeline.transform` output
before the recorded terminal Ridge step, with the original named axis. This
covers a column-aligned preprocessing prefix. Transform-only recipes and
transforms that require a physical-axis input are outside this route.

Pass the output's `predictions` directory to staging with `--predictions` and
the `transforms` directory with `--recorded`. Pass the measured Methods entry
module again as `--methods-sdk` to bundle it for browser replay. The packer
checks the deployed Methods module and WASM binary against the hashes in every
JavaScript run. The same check applies to the staged Core module.
WASM and Python SDK scenario IDs can coexist for the same method. Run
`check_core_wasm_browser.mjs` with that staged preview and the same Core and
Methods modules, Playwright, Chromium and the shared UI bundle. It exercises
the documentation replay controls and checks the archived and independent
outputs. No fitted state is stored in these recipe/result archives.

## WASM replays measured on different runtimes

A preview packages one default replay runtime at `runtime/`, and every WASM
archive that names no other runtime must have been measured on it. A preview
that merges replays measured on different Core or Methods builds (for example
Core 0.5.0 role pipelines and Core 0.7.0 typed or named-input runs) packages the
other builds beside it with `stage_spectral_sdk_preview --wasm-runtime ID=DIR`,
where `DIR` holds `core/` and `methods/`. Each copy is stored at
`runtimes/ID/` and listed, in sorted order, in `runtimes/index.json` with the
five asset digests every Core WASM run records in its own `run.json`
(`coreSdkModuleSha256`, `coreWasmModuleSha256`, `coreWasmSha256`,
`methodsModuleSha256`, `methodsWasmSha256`).

Staging reads each WASM archive through Core and gives a case `wasmRuntime: ID`
only when the archive's five recorded digests equal that packaged runtime's. The
id is a stable directory name and is never inferred from the host, the case id or
the time. A case measured on the default runtime gets no field, so a single-runtime
index and its report are unchanged. Two builds with identical assets are one
runtime and share one id, so a typed run and a named-input run that were measured
on the same Core build route together. The stager refuses an unsafe or repeated
id, a symbolic link or missing asset, a registry that is unsorted, has a repeated
key or differs from the files, two runtimes with the same assets, a case that names
a runtime other than the one that measured its archives, archives of one case
measured on different runtimes, and a packaged runtime no case replays on. The
site publisher (`scripts/stage_qualified_site.py`) applies the same validation
without Core, reading each archive's `run.json`, and adds `extra_runtime_sha256`
to its receipt only when extra runtimes are packaged.

The documentation host loads Core and Methods for a case from `runtimes/ID/` when
the case names one, and from `runtime/` otherwise. It also checks that the
registry's digests equal those recorded by the saved WASM run. A named fit-input
archive (`archived-python-sdk-named-fit-inputs-v1`) is replayed through
`named_fit_inputs.mjs`, the module that `replay_named_fit_inputs.mjs` runs in Node,
staged next to `sdk_pipeline_prediction.mjs` and `pipeline_archive_evidence.mjs`.
It derives the operands (blocks, feature groups, sample weights, target domain)
from the sealed recipe and dataset and fingerprints them with Web Crypto. The page
offers the replay only when the module is packaged, the recipe passes the Node
checks and the archived operands reproduce the fingerprints that the saved run
recorded; otherwise the archived predictions are verified and the page names the
reason and points to `replay_named_fit_inputs.mjs`. The replay is held to the same
saved-run and reference comparisons as any other prediction. A local dataset is
admitted only if it materializes under the same recipe, so it carries the same
names (a target-domain sidecar for `X_target`, block sizes and feature groups that
fit its columns) with distinct sample identities; sample weights belong to the
archived calibration rows, so a recipe with weights admits only those fit IDs in
their archived order. As everywhere on the page, a run is offered only when it is
paired with a measured run of the scientific reference. A typed named-axis
spectral archive is replayed through `sdkNamedAxisSpectra` and held to its saved
run.

`check_wasm_replay_runtimes_browser.mjs` opens every WASM case of a staged
preview in a fresh Chromium context (or only those named by repeated `--only`),
replays it through the real host and asserts which runtime files were requested.
It reports a run that the host does not offer for want of a paired scientific
reference run, and asserts that only a named fit-input archive fetches
`named_fit_inputs.mjs`. For each named method it uploads the input template with
one archived fact changed and requires the host's refusal, then a template with
changed held-out spectra and requires the local replay. It also checks that the
host refuses a registry that does not describe the saved run, an unsafe runtime
id, a runtime that is not packaged, a preview without `named_fit_inputs.mjs` and
operands that do not reproduce the saved run's fingerprints.

## Host archives sealed by another SDK in the browser

A host receipt (`spectral-hosts.json`) names the wire of each run sealed by an owner
other than Methods, for example the R SDK's sample-augmentation results (owner
`nirs4all-r`). The documentation host opens such an archive under that declared wire
through Core and compares it by origin row with the primary archive; see
[R SDK sample augmentation on the Python SDK scopes](../../parity/SCIENTIFIC_QUALIFICATION.md#r-sdk-sample-augmentation-on-the-python-sdk-scopes).
`check_host_archives_browser.mjs` opens every case of a staged preview in a fresh
Chromium context: a case with such an archive must show it as a verified operand and in
the run overview, and a case without one must show no operand table. It then forces
each refusal (wrong or unknown wire, changed bytes, a false recorded difference or primary
digest, a runtime or archive digest the receipt states differently from the archive, an
unlisted archive, one archive under two wires) and, with `--forged DIR`, serves the
resealed forgeries named by `DIR/forged.json`, asserting that each is refused as that
operand's own row while the primary and reference rows and the valid peers stay verified.

The supervised Mixup and LocalMixup host archives (mixture wires, parent lineage, a held-out block beside the mixed rows) are
collected with `collect_augmentation_hosts --profile mixture` and are not yet opened by the page; see
[supervised mixtures on the host SDKs](../../parity/SCIENTIFIC_QUALIFICATION.md#supervised-mixtures-on-the-host-sdks).
A receipt that states the same runtime in another key order, or the archive's own
`right_archive_sha256`, must still verify.

```sh
node check_host_archives_browser.mjs --preview DIR --ui ui.iife.js \
  --playwright playwright/index.mjs --chrome /path/to/chrome [--forged DIR] [--receipt out.json]
```

Run `check_wasm_replay_runtimes_browser.mjs` on the same preview to confirm that the
supported WASM recipes still replay exactly.

The R and GNU Octave classification results sealed by DAG-ML (wire
`dag-ml.host-classification-qualification`) are declared by the `matched-receipt.json` of a matched
classification case instead. `check_classifier_host_archives_browser.mjs` opens one such case in
Chromium (`--method`/`--scenario` choose it; `--all` opens every matched case): both archives must
show as verified operands with the archived typed result of the selected held-out sample and in
the run overview, which names no fitted-state replay. It then forces each refusal through the
page's own requests (a receipt naming the Methods wire, an unknown wire or two wires, the other
host's runtime, another SDK commit or Methods build, another recorded digest, primary archive or
difference, changed bytes, another host's archive or another dataset's archive at the declared
path) and requires that only that operand's row and run overview fail while the primary pair,
the archive links and the other host stay verified.

```sh
node check_classifier_host_archives_browser.mjs --preview DIR --ui ui.iife.js \
  --playwright playwright/index.mjs --chrome /path/to/chrome [--method ID --scenario ID] [--all] [--receipt out.json]
```

## Archived R and Core WASM SDK timings

`python -m benchmarks.cross_binding.collect_sdk_replay_timings` reads a
staged preview through Core. It runs the existing R SDK recipe or the
exact archived Core WASM recipe, plus the paired reference, and records
the individual wall-clock observations after one warm-up run. The timer
excludes runtime and archive loading. A changed output or a different
runtime identity fails collection. The R timing uses the original SDK
source and Methods shared library; the WASM timing uses the exact staged
Methods binary. NumPy, SciPy and scikit-learn controls run independently
of the Python SDK.

Attach the resulting sidecar with `stage_spectral_sdk_preview --timing-receipt`.
Staging verifies each original container digest, dataset digest, result identity
and runtime. Timings are local medians with their original operation scopes.
A WASM prefix-transform fit includes the terminal learner and the independent
transform scope may differ. The preview displays these measurements as raw
milliseconds, with no speed ratio. The input, recipe, result and all archive
bytes are preserved.

## Same-width spectral SDK qualification

The `spectral` profile exercises Gaussian, Savitzky–Golay, first and
second NumPy-gradient derivatives, and Norris–Williams segment-gap
transforms. Its paired Python SDK graphs replace the Methods estimator with
an independently computed SciPy or NumPy transform. The five Gaussian
boundary modes and five Savitzky–Golay boundary modes include derivative
and smoothing configurations. The Norris–Williams comparator uses SciPy's
nearest-boundary segment smoothing followed by a centered gap stencil, the
same profile used in the direct spectral campaign.

Use the same Python SDK and Core inputs as the resampler profile, and
select the spectral run with `--profile spectral`. Calibration and
evaluation IDs are disjoint. Both pipelines compute in float64 on identical
float32 SDK inputs and compare all ordered held-out values, coordinates and
units. The derivative grid spacing follows each configuration's `delta`.
Pass `--replay` for each archived result to reopen it through Core, execute
its recipe again through the Python SDK and compare the entire saved
result exactly.

The timing records measure one full Python SDK call, including fitting,
transformation and result capture. Dataset construction, archive I/O and
replay are outside the measured interval.

## Splitter fold assignments in the Python SDK

To compare the same cohorts across the Python SDK, the R SDK (native split,
DAG-ML CV and portable pipeline) and the Core Python portable pipeline, use
`run_splitter_cohort`. See [matched splitter fold membership](../../parity/SCIENTIFIC_QUALIFICATION.md#matched-splitter-fold-membership-across-sdk-hosts).

Run `benchmarks.cross_binding.run_splitter_qualification` with the same Python
SDK and Core arguments as the archive pilots. Select one of
`kennard_stone`, `kmeans`, `kbins_stratified`, `spxy`, `spxy_fold`, or
`systematic_circular`, `split_splitter`, `binned_strat_group_kfold` or
`spxy_g_fold` with `--method`. Supply `N4M_R_ENV` or `Rscript` on
`PATH` with `prospectr` for Kennard–Stone and `twinning` for SPlit.
SPlit uses a shared initial row from the recorded PCG64 seed. Use
scikit-learn with explicit `quantile_method` support for the matched
KBins comparison.

Both graphs execute the Python SDK's explicit legacy splitter controller.
They share identical float32 SDK input matrices and targets and replace one
splitter at a time. A distinct retained row keeps the SDK's single holdout
output in the existing cross-validation form. The controller splits only
the candidate training rows. The observer maps the SDK's stored fold
indices to archived sample IDs and records each sample's role and order.
Signed ranks are positive for training and negative for validation.
The two grouped profiles send archived dataset metadata through the SDK's
`group_by` route. Each group stays intact in every fold, and each
calibration sample appears in validation exactly once.

Compare fold count, membership and within-partition order. Use `--replay`
with either archive to verify its Core V1 members and rerun the documented
Python SDK recipe. The archive stores inputs and observations with an empty
entrypoint inventory. The timing covers one call to `nirs4all.run`, including
fold capture.

Methods uses linear percentile edges for quantile stratification. The
matched reference explicitly passes `quantile_method="linear"`. Run
`--method kbins_stratified --default-quantile` in a separate output directory
to archive the exploratory comparison with scikit-learn's installed
default. Scikit-learn 1.9.1 defaults to averaged inverted CDF and differs by
four sample memberships in each of the two 20-row quantile cases. The
exploratory command archives differences before returning a nonzero status.

To browse either comparison, pass its receipt root to
`stage_spectral_sdk_preview --fold-recorded`. The root contains one child
directory per run, each with a `comparison-index.json`.

## Supervised selected wavelengths in the Python SDK

Run `benchmarks.cross_binding.run_selector_qualification` with the same
Python SDK and Core arguments and `--method selection.<id>`. Set
`N4M_R_ENV` or put R and `pls` on `PATH` for the live independent R
references. The command exposes selection profiles with a native selector and a
matching R reference in the registry. The fixed-window
`selection.interval` profile calls
`n4m.feature_selection.Selector("interval_select", ...)` and compares its
selected window with exhaustive R SIMPLS scoring under the same three
contiguous calibration folds.

The two recipes differ only in the selector. A shared qualification
adapter uses the SDK's supervised transform controller for both. It
asserts a single fit on the exact archived calibration matrix and targets.
The independent reference supplies a fitted column mask. The Methods
variant uses the owner binding for both the fitted mask and the transform.
Both variants see the same recorded calibration inputs and apply their
selection to held-out rows. Matched CV profiles use the contiguous
calibration folds defined by the standalone selector campaign.

The terminal observer captures the actual SDK output matrix by stable
held-out sample ID. Verify all values against their source columns. Map
the mask to the physical coordinates of those columns in the archived
input grid. This records the selector's projected coordinates independently
of the SDK's ordinary transformer-header handling. The SDK's
no-predictions diagnostic is expected for this model-free recipe.

The archives store each mask as ordered zero-based column indices and
include the corresponding physical coordinates with units and every
projected held-out value. Use `--replay` to verify one or both archives and
rerun their paired recipes. The result-only Core V1 archive contains no
executable entrypoint. To browse the pair, pass the receipt root to
`stage_spectral_sdk_preview --selection-recorded`. The table shows both
operands' selected columns and projected values for each held-out sample.

The same command accepts `--method filters.correlation` and
`--method filters.variance` for spectral-column filters. The former
compares SciPy Pearson correlation and the latter compares scikit-learn
VarianceThreshold. These profiles exercise constant and low-variance bands
under two thresholds and verify the full held-out projection.

For the deterministic selectors, `run_selection_pipeline_qualification`
compares a matched pipeline cohort across hosts. The independent R selection
policy runs in the R SDK. The same n4m role recipe runs in the R SDK, in
DAG-ML through the Octave MEX, and in the Core JavaScript SDK on WASM. See
[SDK pipeline qualification](../../parity/SCIENTIFIC_QUALIFICATION.md#sdk-pipeline-qualification)
for the command, scope and comparisons.

To add the portable C++ operand to a matched selection preview, run
`python -m benchmarks.cross_binding.run_cpp_pipeline_reference --kind selection`.
Supply the raw preview, the catalog's `comparison-predict.json` as
`--composition`, and the build and SDK versions used by the source
archives. The Python SDK runs the C++ selector probe on its calibration
partition and projects the held-out rows using the returned support.
The R SDK cases also require the pinned R SDK checkout as `--r-sdk-source`,
the `n4m_standalone_role_runner` executable as `--cpp-role-runner`, and the
original R dependencies. The R controller executes the C++ role pipeline
and must reproduce the binding's selected features, order and held-out
predictions exactly. Both hosts rerun their sealed C++ archives and
compare to the existing scientific reference.

Use the same runner with `--kind folds --cpp-role-runner PATH` for the
matched X-only splitter cases. The Python SDK captures the ordered fold
indices returned by the standalone C ABI. The binding must reproduce the
candidate membership and order exactly. The scientific reference is compared
by membership and any difference in within-fold order is reported separately.

Use `--kind retention` for the composite exclusion cases. The native probe
fits and applies the two-filter composite inside the Python SDK's exclusion
step. Qualification compares the keep mask by sample ID and verifies that the
test partition retains the same rows and values.

Use `--kind prediction` for the portable C++ learner. Archived Python
recipes without refit input digests first have their binding and reference
replayed exactly in the recorded SDK and scientific package versions.
Replay C++ Python archives with the prediction qualification runner's
`--replay` option and `N4M_LIB_PATH` set to the recorded portable build.
For standardized MB-PLS in R, first archive the paired R SDK runs through
`run_r_prediction_qualification`. The C++ campaign uses the same R SDK
checkout and the standalone C ABI runner passed with `--r-sdk-source`
and `--cpp-role-runner`. Every route checks the actual calibration and
held-out inputs received by its SDK controller.

Use `--kind spectra` for spectral transforms and generated calibration
rows. The C++ splice and axis-conversion routes receive the fitted coordinates
from the SDK. Axis conversion compares both displayed headers and the raw
coordinates. The paired-transfer controller supplies target spectra by
calibration sample ID. The augmentation controller checks the generated
rows and their origins while preserving the original calibration and test
data. Joint Mixup also checks both parents, their weights and the mixed
target. Supply `--cpp-role-runner` to observe the native weights by mixing a
calibration identity basis alongside the target. Only the actual target
enters the SDK's dataset. The ON-PLS observer records the first block's
reconstruction with the archived block widths. The SO-PLS calibration
observer needs `--cpp-role-runner`: the runner fits the generic estimator
with the archived block widths and reads the `predictions` entry of
`n4m_estimator_fit_result`, the matrix the SDK binding receives from
`so_pls_fit`. Predicting the calibration rows instead differs in the last
bits. SO-PLS held-out rows and the Moment Stack observations stay outside
the C++ profile. The held-out reference is an analytical NumPy control, and
Moment Stack runs several owner fits and a host meta solve.

The `selection.interval` generator scopes (the spectra cases of that method,
not its variable-selector cases) run through the same generic spectra route
and need no runner. Their sealed reference is the harness's NumPy slicing and
concatenation of the generated columns. It is an analytical control, not an
independent stock implementation, so these rows make no external-implementation
claim.

Use `--kind diagnostics --cpp-role-runner PATH` for HDBSCAN and the PLS-Cox
head. The probe has no fixture for them, and without the runner the campaign
skips them. Run it under the interpreter that sealed the diagnostic archives.

`python -m benchmarks.cross_binding.run_archived_selection_hosts --preview RAW
--host r|wasm|rust-dynamic|rust-linked|octave ...` runs every archived
selector scope of the raw preview that the generic selector role can express
(the archived method, parameters and calibration rows, then a fixed ridge as
the terminal learner) through the R SDK, the Core WASM SDK, the Core Rust SDK
(linked and dynamic) and DAG-ML through the Octave MEX. The archived fold
vector is passed as the `fold_ids` fit input where the selector declares it.
Each scope is sealed as a results-only `.n4a` with the exact ordered selected
columns, the labelled axis and the binary32 projection of the held-out rows,
and every archive is replayed in a fresh process before it counts. The Octave
qualification adapter returns its predictions and fitted selector state. The
collector reads the selected columns from that state through the Methods C ABI
with the Python binding and records this read path in the receipt. With
`--octave-fold-ids`, Octave receives the archived fold vector through
the DAG adapter's sample-ID keyed `fold_ids` row input at REFIT only, and the
fit audit must show that vector for the fit rows. A scope the host cannot
receive (Octave without `--octave-fold-ids`) is reported as unmatched, never run
with another plan. The `interval_select` operation of `selection.interval` is
fitted under its own generic role `selection.interval_select` (see
`method_operations.OPERATIONS`: `role_method`), with the archived
`n_components`, `interval_width` and `interval_step` and the archived fold
vector as `fold_ids`; its window generator is a spectra transform, never a
selector scope. The Core Rust harness carries the same operator-to-role table
(`OPERATION_ROLES` in `rust_pls_qualification/src/main.rs`, pinned by
`test_method_operations`). `--methods-sdk` is only the role manifest and module
of the WASM host: for the other hosts the manifest is read from
`--native-library` itself, and the Octave route refuses a Python binding that
mapped another `libn4m`. Attach the sealed roots
with `stage_spectral_sdk_preview --selection-host-replays ROOT`. Later host
runs can be added to an existing case. The stager rechecks every receipt and
refuses duplicate host routes.

`python -m benchmarks.cross_binding.replay_cpp_pipeline_archives --kind
spectra|diagnostics --preview STAGED --build-root BUILD --revision REV
--core-sdk CORE [--method ID] [--cpp-role-runner PATH]` repeats the exact
replay in a fresh process from the sealed `native-cpp` archives of a staged
preview. The SDK reruns each recorded recipe on its recorded dataset through
the same native route. The command fails unless the outputs, and for spectra
the recipe and the recorded estimator calls, match the sealed run, and unless
the sealed run names its own matched archive and dataset.

## Calibration sample exclusion in the Python SDK

Run `benchmarks.cross_binding.run_filter_qualification` with the same
Python SDK and Core arguments and `--method filters.<id>`. The supported
profiles are target outliers, feature outliers, high leverage, spectral
quality, and composite filters. Both graphs execute the Python SDK's
`exclude` controller on the calibration partition. The native sample
filter roles use the SDK's built-in role adapter. The composite profile
uses the public Methods composite fit/apply API through a small SDK
`SampleFilter` protocol adapter.

The observer reads calibration and retained-partition IDs after exclusion,
checks the exact computed keep mask and retained rows, and verifies that the
declared test partition is unchanged. The two variants compare exact mask
membership and retained order. Spectral quality cases encode missing
spectral values as JSON null and decode them to NaN on both routes.

Use `--replay` to verify and rerun either result-only archive through the
Python SDK. Pass the receipt root to
`stage_spectral_sdk_preview --retention-recorded` to inspect both masks,
keyed by stable calibration sample IDs.

Run the staged filter cases directly with the same NumPy and SciPy versions
as their archived references. `BUILD` contains the `dev-release` build with
`n4m_spectral_estimator_probe` enabled. The runner checks the archived
calibration rows, model parameters and library identity before running both
implementations. The comparison page repeats the exact mask comparison from
the recorded outputs and the sealed reference.

```bash
python -m benchmarks.cross_binding.retention.run_direct_retention \
  --preview STAGED --build-root BUILD --revision REV --out WITH_DIRECT
```

### The same retention through the other SDK pipelines

`benchmarks.cross_binding.retention.run_retention_hosts` replays the archived
`python-binding` retention cases (listed in a cases JSON: method, case and
archive) through an actual pipeline fit of each host SDK, whose result is the
typed `calibration-keep-mask` of that fit (Methods ABI 2.27 role-pipeline fit
keep mask, mapped to the fit sample IDs by row):

| Route | Pipeline and result |
| --- | --- |
| `wasm` | Core WASM `N4mRolePipeline.fitSpectra` + `calibrationRetention` |
| `rust-dynamic`, `rust-linked` | Core Rust `N4mRolePipeline::fit_spectra` + `calibration_retention` (`rust_pls_qualification --retention`) |
| `r` | R SDK `nirs4all_fit_role_recipe` + `nirs4all_calibration_retention` |
| `octave` | DAG-ML packaged REFIT of the retention recipe in the Octave Methods controller, typed data port `calibration_keep_mask` |

Every route fits the same recipe: the archived filter alone (a retention recipe:
no state, no prediction, no estimator). Composite parameters
`{mode, leverage{...}, quality{...}}` become the `filters.composite` role
parameters `mode`, `with_<kernel>` and `<kernel>_<key>`; a `null` parameter is
left unset. Filters take no axis fit input, so the column index is the axis
(unit `index`). In the Octave controller a model node made of sample filters
only runs as a retention recipe: REFIT in a package only, no prediction, a
stateless package record that cannot be replayed, and the audited ordered
retained IDs. Missing values reach Methods unchanged, so a NaN row keeps the
flag the filter gives it.

Every run is a fresh process, compared with the archive by sample ID. When the
source revision and native library digest match the replay candidate, its
comparison is recorded as `matched-sdk-comparison`. A different source build
is recorded as `old-candidate-measured-comparison`. The
`reversed` variant permutes the fit rows: it must match by ID and a positional
comparison must be refused. The `heldout` variant adds the evaluate rows to the
fit: the comparator must refuse it. The `with-model` variant is a control only
(never sealed): on cases whose kept rows are finite, the filter in front of a
Ridge in the Octave controller must give the fit-only mask.

Each measured run is sealed as a results-only Core archive (`collect` and the
Methods qualification wire) with the exact library, SDK, DAG and host
identities, then reopened with Core. `--seal-core` names the Core SDK build that
writes and reads the containers; it needs the native container module.
`results.json` and its digest are written next to `evidence/`. `--cold OUT`
reopens every sealed archive in a fresh process, refits its case from the sealed
dataset and recipe through the same route, requires the sealed result exactly
and identical linked and dynamic Rust results, and writes `cold.json` and its
digest.

Pass the primary evidence root to `stage_spectral_sdk_preview --retention-recorded`
and the host results directory to `--retention-hosts` to publish the cohort in
the local SDK matrix. The stager requires a cold refit for each host archive,
matches its dataset, recipe parameters and Methods build to the Python case,
and recomputes the number of different retained sample assignments. This step
adds binding rows. External-reference and direct C++ comparisons have their
own receipts.

### EPO external D and spectral-encoding scores through the SDK pipelines

`benchmarks.cross_binding.row_inputs.run_row_input_hosts --archives ROOT`
refits the five matched `python-binding` archives of the transform-variants
preview (`preprocessing.orthogonalization.epo/external-d-centered-{false,true}`
and `preprocessing.feature_selection.spectral_encoding/{lvse-heldout-scores,
gcu-heldout,gcu-changed-other-rows}`) through each host SDK. The recipe is
the archived step and a terminal Ridge. Role pipelines end with an
estimator, and the archives have no target, so the Ridge target is each fit
sample's archived index. It never reaches the transform, and no prediction
is compared. EPO receives the measured D of each row as the row input
`external_parameter` (Methods ABI 2.28), keyed by sample ID: the fit rows'
D at fit, from `calibration_d`, and the evaluate rows' D at transform, from
`all_d`. LVSE and GCU become the `spectral_encoding` role with `kind`
`lvse` or `gcu`.

| Route | Pipeline and result |
| --- | --- |
| `wasm` | Core WASM `N4mRolePipeline.fitSpectra` with `rowInputs`, then `transformSpectra` or `componentScores` |
| `rust-dynamic`, `rust-linked` | Core Rust `fit_spectra_with_rows`, then `transform_spectra_with_rows` or `component_scores` (`rust_pls_qualification --row-inputs`) |
| `r` | R SDK `nirs4all_fit_role_recipe(row_inputs=)`, then `nirs4all_preprocess(row_inputs=)` or `nirs4all_component_scores` |
| `octave` | DAG-ML packaged REFIT on the fit rows, then a cold replay on the evaluate rows in a fresh, target-free Octave worker. The typed data port is `RolePipeline.transformWithInputs` |

A spectra result is on the output axis stated by Methods. EPO is column
aligned, so its output axis is the input axis. The R host checks the
manifest `column_aligned` flags, because `nirs4all_spectral_axis()` certifies
only a fit axis that a step publishes. Component scores are numbered from 1
in the Methods output order (unit `component index`). Every value is
compared with the archive exactly at the archived binary32 precision, in
the archived evaluate order.

`reversed` permutes the fit rows, the evaluate rows and their D. It must
match by sample ID, and a positional comparison must be refused.
`missing-d` drops the D of one evaluate row, and every route must refuse it.
`invalid-rank` sets `rank: 0`, below the manifest minimum of 1, and every
route must refuse it. Each archived-variant run is sealed as a results-only
Core archive and reopened. `--cold OUT` refits every sealed archive in a
fresh process, requires the sealed result exactly and requires identical
linked and dynamic Rust results.

## Held-out classification in the Python SDK

Run `benchmarks.cross_binding.run_classification_qualification` with the
usual Core SDK arguments and one of `models.classification.pls_lda`,
`models.classification.pls_qda`, `models.classification.pls_logistic` or
`models.sparse.sparse_pls_da`. Each scenario uses disjoint stratified
calibration and evaluation partitions of the labeled fixture. Both
graphs run stratified CV and the full-calibration refit. The observer
joins the SDK's final test records by sample ID and verifies the declared
class order.

PLS-LDA, PLS logistic and sparse PLS-DA use the strict DAG-ML host-callback
lane. PLS-QDA uses the explicitly selected legacy route for the SDK's
persisted posterior probability matrix. The strict DAG-ML test record
contains its labels and an empty probability field. PLS-LDA and PLS
logistic retain raw decision scores observed at the SDK-hosted classifier
inference call. Sparse PLS-DA retains the SDK's predicted class labels.
The reference recipe applies its declared argmax rule to return labels to
the SDK and retains the original named numerical output beside them.

R `pls` and MASS supply the LDA/QDA references. The other references use
the existing SciPy softmax gradient root and NumPy Chun–Keles sparse
SIMPLS implementations. Compare class labels exactly and raw per-class
values using the recorded absolute and relative tolerances. Use
`--replay` to verify Core V1 and rerun either result-only archive. Supply
a receipt root as `stage_spectral_sdk_preview --classification-recorded`
to inspect each classifier output by held-out sample.

`run_matched_classification_routes` runs one archived case again on each
frozen CPU build, re-runs its live reference and fits it through the Core WASM
role pipeline. The Rust probe consumes the sealed build operands. See
[matched classifiers](../../parity/SCIENTIFIC_QUALIFICATION.md#matched-classifiers-across-python-sdk-builds-core-wasm-and-rust).

## Matched latent models in the Python SDK

Run `benchmarks.cross_binding.run_prediction_qualification --extended-models`
with the same Python SDK and Core arguments as the other archive pilots.
This profile uses one and two components on tall normal and wide Student-t
calibration designs. RidgePLS compares centered, unscaled PLS1 on a
ridge-augmented design. LWPLS compares query-local weighted PLS1.
GPRPLS compares fixed-kernel Gaussian-process regression on normalized PLS1
scores. Recursive PLS compares scaled PLS1 fitted on the final calibration
window in its recorded order.

Each comparison uses the full-calibration refit and every held-out
prediction in evaluation order. The recorded timing covers one
`nirs4all.run` call, including the SDK's CV and refit. Use `--replay` to
verify and rerun each archived recipe.

Run the same command with `--kernel-continuum` to add Kernel PLS and continuum
regression. Kernel PLS uses the independent R `kernlab::kernelMatrix` and
`pls::plsr` functions, so the reference route needs R and both packages.
Continuum regression compares a NumPy implementation of the Stone–Brooks
direction. Both methods run on tall and wide matrices at ranks one and two.

## Scatter correction and signal conversions in the Python SDK

Select `--profile scatter-signal` to qualify same-width SNV, robust SNV,
SimpleScale, and six signal conversions in paired Python SDK graphs. SNV and
robust SNV include constant rows and isolated spectral outliers. SimpleScale
uses nonconstant calibration columns and compares with a fitted
scikit-learn MinMaxScaler on the interval [0, 1].

Each conversion archives the physical domain, whether the input or output
ratio is expressed as a fraction or percentage, and any clipping parameter.
The references use NumPy ratios, base-ten logarithms and the Kubelka–Munk
equations. The absorbance comparisons use strictly positive transmittance.
The inverse conversions use nonnegative absorbance or Kubelka–Munk input.
The archived axis always denotes spectral position in cm⁻¹, independently
of the units of the signal values.

## Baseline correction in the Python SDK

Select `--profile baselines` with pybaselines installed to compare AsLS,
arPLS, airPLS, IAsLS, ModPoly and IModPoly in paired Python SDK graphs. Each
oracle subtracts the estimated baseline returned by the corresponding public
`pybaselines.Baseline` method. Recipes record the matched iteration limits,
stopping tolerances and method-specific settings. Comparisons cover every
held-out value and its original spectral coordinates and sample identity.

This profile records a numerical disagreement as a failed comparison at
the same absolute tolerance of 5e-7 and archives both resulting spectra.
Use `--replay` to verify each archive independently. Exact archive replay
checks reproducibility even if the two implementations disagree.

Select `--profile baseline-windows` for constant and linear detrending,
rolling-ball subtraction with and without smoothing, and two SNIP window
widths. The paired references use SciPy detrend, SciPy grayscale opening
and box filtering, and the public pybaselines SNIP method. The observer
records the full corrected spectrum including its edges.

## Scatter windows and fitted MSC in the Python SDK

Select `--profile scatter-windows` to compare local SNV (reflect, edge and
constant padding), piecewise SNV (two block widths and sample-variance
conventions), area normalization (signed sum, absolute sum and unit-spacing
trapezoids) and calibration-mean MSC. The first three use live NumPy and
SciPy array operations. MSC fits the calibration mean and solves each
evaluation row's intercept and slope with `scipy.linalg.lstsq` (GELSD).

The profile compares complete held-out arrays in the SDK's captured
float32 representation after float64 computation. Archives retain coordinates,
sample IDs, and both results even when a pair exceeds the 5e-7 absolute
tolerance. Use `--replay` to verify each stored route independently.

## Same-width wavelet denoising in the Python SDK

Select `--profile wavelet-denoise` with PyWavelets installed. The three
profiles compare Haar/periodization, db4/symmetric and sym4/zero at
requested decomposition level 2. At short widths both routes cap the
level using the filter length. The reference estimates noise from the
median absolute finest-level detail, applies soft thresholding to
each detail band, and reconstructs to the original width. Paired
comparisons retain all held-out values, spectral coordinates and
sample IDs. Disagreements are archived at the existing tolerance of
5e-7. Replay verifies each route independently.

Haar and the generic DWT return ordered coefficient bands. A
matching output width for an even input does not preserve the
wavelength semantics of the original columns. Wavelet feature,
PCA and SVD operators emit feature statistics or scores. These five
operators need an archive protocol with explicit coefficient or
feature coordinates before qualification in the SDK.

## Timing protocol

Every scheduled cell starts with run #1 as a timed warmstart. If this
warmstart exceeds 5 min, the benchmark reports that single time and stops.
Otherwise run #2 is the first scored run, and the warmstart is excluded
from all reported statistics.

The run #2 duration chooses the total execution count:

| Run #2 duration | Total executions | Reported statistic |
|---|---:|---|
| `> 30 s` | 2 | run #2 only |
| `> 5 s` | 3 | mean of runs #2-#3 |
| `> 1 s` | 10 | median after warmstart |
| `> 0.1 s` | 20 | median after warmstart |
| `<= 0.1 s` | 40 | median after warmstart |

`reported_ms` is the dashboard score. `n_runs` counts scored samples
after dropping the warmstart; `total_runs` includes it. `median_ms` is a
compatibility alias for `reported_ms` in `adaptive-v1` CSVs.

## Result semantics

- `ok=False` with a `reason` means no timing/prediction was produced for
  that scheduled cell.
- `binding_parity_ok=False` means a pls4all core/binding row produced
  predictions and timing, but differs from the native C++ baseline beyond
  tolerance.
- `reference_parity_ok=False` means a successful row differs from the
  registry-declared method oracle beyond tolerance.
- External libraries are not pls4all bindings. Treat their binding parity
  fields as not applicable even if older CSVs contain legacy values.
- Dashboard and static tables show one relevant marker per cell: reference
  parity for C++/external rows, binding parity for internal pls4all bindings.
- `NOT_IMPLEMENTED` is expected only for legacy fixed/all reference modes
  when a third-party library does not implement the algorithm.
- In `--only-pls4all` runs, reference parity is evaluated from the stored
  oracle snapshot. Missing snapshots are blocking setup failures, not a
  reason to skip Gate 2.

## Current coverage

The previous 2026-05-18 coverage claim was produced by the registry sweep,
but the follow-up audit found dashboard/gate interpretation bugs. Treat the
numbers as historical smoke evidence until the dual-gate fixes land:

- 568/568 scheduled internal pls4all cells OK;
- 143/143 registry-declared external reference cells OK.

PCR, OPLS and AOM preprocessing are wired through R/MATLAB tier1/tier2.
Complex methods such as DI-PLS, N-PLS, SO-PLS, ON-PLS, ROSA, GPR-PLS,
MB-PLS, selectors and diagnostics route through registry parameters instead
of ad hoc wrapper signatures.

## Original AOM and POP methods

The catalog declares the analytic and held-out validation profiles for original
AOM and POP procedures. Binding comparisons use the portable Methods build as
baseline. See the [scientific qualification protocol](../../parity/SCIENTIFIC_QUALIFICATION.md).

## AOM/Moment CUDA Facade Smoke

`aom_moment_cuda_facade_smoke.py` runs in a child Python process with
`N4M_LIB_PATH` set to the CUDA-enabled `libn4m`, because the binding loads one
shared library per process. It verifies the logical `n4m.aom` and `n4m.moment`
facades, moment/AOM PLS device routing, staged train-only selection, the
SavGol-focused staged preset, and the reusable AOM-PLS / POP-PLS selector
wrappers:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/aom_moment_cuda_facade_smoke.py \
  --cuda-lib build/cuda-on/cpp/src/libn4m.so \
  --output benchmarks/cross_binding/aom_moment_cuda_facade_smoke.json \
  --cuda-visible-devices 0 --n-samples 80 --n-features 1024 --cv 4
```

The JSON should keep nonzero CUDA-device PLS CV counters for `moment`, custom
`aom` chains, `aom_profile_sweep`, `staged_estimator` and
`savgol_focus_estimator` / `strict_family_lite_estimator`, with host PLS CV
counters at zero. It also records `prediction_replay_max_abs_error` for
`aom_pls` and `pop_pls`; those replay errors should stay at numerical noise
level (`<= 1e-10`).

## AOM Diversity CUDA Wrapper Smokes

The Ridge blender and operator PLS stack timing scripts can now benchmark the
ABI-close function, the native sklearn replay wrapper, or both with
`--mode native|wrapper|both`. The CUDA smoke CSVs are generated with one
visible GPU and `--mode both`, so they prove both the native function row and
the sklearn wrapper replay row on the CUDA-enabled shared library:

For release artifacts, the base `*_timing.csv` files are the CPU/dev-release
pairs and the `*_timing_cuda_smoke.csv` files are the one-GPU CUDA pairs. Use
the same command shape with `N4M_LIB_PATH=build/dev-release/cpp/src/libn4m.so`
and without `CUDA_VISIBLE_DEVICES` / CUDA-only flags to refresh a CPU pair.

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_ridge_blender_timing.py \
  --output benchmarks/cross_binding/aom_ridge_blender_timing_cuda_smoke.csv \
  --repeats 1 --profile compact --cv 5 --mode both

CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_operator_pls_stack_timing.py \
  --output benchmarks/cross_binding/aom_operator_pls_stack_timing_cuda_smoke.csv \
  --repeats 1 --profile compact --cv 4 --mode both
```

The wrapper rows are `native_aom_ridge_blender_sklearn` and
`native_aom_operator_pls_stack_sklearn`. Their
`prediction_replay_max_abs_error` column should stay at numerical noise level
(`<= 1e-10`) because `predict(X)` must replay the native folded model state.
The same artifacts also guard deterministic cost telemetry. Ridge blender rows
must satisfy `n_ridge_blender_cv_fits = n_candidates * cv`,
`n_ridge_blender_final_fits = n_candidates`, and
`n_ridge_blender_fit_calls = n_candidates * (cv + 1)`. Operator PLS stack rows
must satisfy `n_operator_pls_stack_fit_calls = (n_specs + 1) * cv + 1`, with
PLS projector fits equal to that count times `n_operators` and Ridge head fits
equal to that count.

`bench_aom_ridge_superblock_timing.py` covers the catalogued strict-linear
donor-style AOM Ridge superblock reference. It benchmarks the Python function
and sklearn wrapper over the same strict operator bank, while each fold/final
Ridge fit goes through the native `n4m.ridge` binding:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_ridge_superblock_timing.py \
  --output benchmarks/cross_binding/aom_ridge_superblock_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both
```

The expected rows are `native_aom_ridge_superblock` and
`native_aom_ridge_superblock_sklearn`; both should report
`ridge_backend=native` and replay error at numerical noise level.

`bench_aom_ridge_active_superblock_timing.py` covers the catalogued
strict-linear donor-style AOM Ridge active-superblock reference. It screens an
active operator subset fold-locally during alpha CV, then benchmarks the Python
function and sklearn wrapper over the same replayable final model:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_ridge_active_superblock_timing.py \
  --output benchmarks/cross_binding/aom_ridge_active_superblock_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both
```

The expected rows are `native_aom_ridge_active_superblock` and
`native_aom_ridge_active_superblock_sklearn`; both should report
`ridge_backend=native` and replay error at numerical noise level.

`bench_aom_ridge_mkl_superblock_timing.py` covers the catalogued strict-linear
AOM Ridge MKL-light weighted-superblock reference. It learns fold-local KTA
operator weights during alpha CV, relearns weights on the full calibration
rows, and records replay from folded input-space coefficients:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_ridge_mkl_superblock_timing.py \
  --output benchmarks/cross_binding/aom_ridge_mkl_superblock_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both
```

The expected rows are `native_aom_ridge_mkl_superblock` and
`native_aom_ridge_mkl_superblock_sklearn`; both should report
`mkl_mode=alignment`, `ridge_backend=native` and replay error at numerical
noise level.

`bench_aom_pls_superblock_timing.py` covers the catalogued strict-linear
donor-style AOM-PLS superblock reference. It concatenates strict operator
views, selects the PLS component count by train CV, and records the native PLS
route counters from the final fit:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_pls_superblock_timing.py \
  --output benchmarks/cross_binding/aom_pls_superblock_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both --cuda-pls-min-device-features 1
```

The expected rows are `native_aom_pls_superblock` and
`native_aom_pls_superblock_sklearn`; both should report `pls_backend=native`
and replay error at numerical noise level.

`bench_aom_ridge_pls_superblock_timing.py` covers the catalogued strict-linear
donor-style AOM Ridge-PLS superblock reference. It concatenates strict operator
views, selects the PLS component count and Ridge-PLS penalty by train CV, and
records replay from folded input-space coefficients:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_ridge_pls_superblock_timing.py \
  --output benchmarks/cross_binding/aom_ridge_pls_superblock_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both
```

The expected rows are `native_aom_ridge_pls_superblock` and
`native_aom_ridge_pls_superblock_sklearn`; both should report
`ridge_pls_backend=native` and replay error at numerical noise level.

`bench_aom_chain_ridge_pls_timing.py` covers the catalogued strict-linear
donor-style single-chain AOM Ridge-PLS selector. It applies each candidate
strict AOM chain sequentially, selects the chain, PLS component count and
Ridge-PLS penalty by train CV, fits through native `ridge_pls`, and records
replay from the folded raw input-space coefficients:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_chain_ridge_pls_timing.py \
  --output benchmarks/cross_binding/aom_chain_ridge_pls_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both
```

The expected rows are `native_aom_chain_ridge_pls` and
`native_aom_chain_ridge_pls_sklearn`; both should report
`selection_mode=chain_ridge_pls`, `ridge_pls_backend=native` and replay error
at numerical noise level.

`bench_aom_ridge_global_timing.py` covers the donor-style AOM Ridge global
selector: one strict operator and one Ridge alpha selected by native CV, then
replayed from folded input coefficients:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_ridge_global_timing.py \
  --output benchmarks/cross_binding/aom_ridge_global_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --mode both
```

The expected rows are `native_aom_ridge_global` and
`native_aom_ridge_global_sklearn`; both should report
`ridge_backend=native_aom_chain_sweep` and replay error at numerical noise
level.

## AOM Robust-HPO Timing Smoke

`bench_aom_robust_hpo_timing.py` times the `n4m.aom_robust_hpo` native ABI
path and the `NativeAOMRobustHPORegressor` sklearn wrapper in the same run.
The CUDA smoke artifact covers both backends (`native_abi` and
`native_sklearn`) on the CUDA-enabled shared library across three synthetic
shapes (6 rows total):

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_robust_hpo_timing.py \
  --output benchmarks/cross_binding/aom_robust_hpo_timing_cuda_smoke.csv \
  --repeats 1
```

The CSV must contain 6 rows: 3 shapes x 2 backends (`native_abi` +
`native_sklearn`), all with `profile=compact` and `library_path` pointing to
`build/cuda-on`. The `native_sklearn` rows carry
`prediction_replay_max_abs_error` (should stay at numerical noise level,
`<= 1e-10`), proving the wrapper replays the selected winner through
`X @ input_coefficients + intercept` on the CUDA-enabled build path.

## Moment Stack CUDA Smoke

`bench_moment_stack_timing.py` records `NativeMomentStackRegressor` timing and
aggregate route counters for its OOF and final base fits. A one-GPU PLS-only
smoke proves the stack can route its PLS base through the CUDA moment path:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_moment_stack_timing.py \
  --output benchmarks/cross_binding/moment_stack_timing_cuda_smoke.csv \
  --repeats 1 --shapes 80x1024 --base-models pls --cv 4 --inner-cv 4 \
  --n-components 1 --cuda-pls-min-device-features 1 \
  --cuda-pls-parallel-folds
```

The CSV should show nonzero `n_base_oof_pls_moment_cuda_device_cv_fits` and
`n_base_final_pls_moment_cuda_device_cv_fits`, with the corresponding host PLS
CV counters equal to zero.

## PLS Cross-Validate Reference ABI Smoke

`bench_pls_cross_validate_timing.py` records the reserved
`n4m.pls_cross_validate` / `n4m_pls_cross_validate` reference surface that the
future fused PLS grinder is expected to accelerate. The current implementation
delegates to `sweep_run(heads=("pls",))`, so each row records max absolute
candidate-score and prediction deltas against that sweep reference.

```bash
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/dev-release/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_pls_cross_validate_timing.py \
  --output benchmarks/cross_binding/pls_cross_validate_timing.csv \
  --repeats 1
```

The one-GPU smoke lowers the PLS device threshold and enables bounded
parallel-fold scheduling:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_pls_cross_validate_timing.py \
  --output benchmarks/cross_binding/pls_cross_validate_timing_cuda_smoke.csv \
  --repeats 1 --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds
```

Both CSVs contain six rows: three shapes × full/score-only calls. The
equivalence deltas should stay at numerical zero. CPU rows prove host exact-CV
routing, while CUDA rows prove the same reference ABI can route PLS CV/final
fits through the CUDA device path. This is still a reference hook and timing
baseline, not the final fused many-chain IKPLS executor.

## Direct Moment Heads CUDA Smoke

`bench_direct_moment_heads_timing.py` times the reusable moment/linear heads
as both ABI-close functions and sklearn-style replay wrappers. The one-GPU
CUDA smoke artifact covers all 9 direct heads across three synthetic shapes
(54 rows total):

Each head appears as both a `native_function` row and a `sklearn_fit_predict`
row; both rows carry `surface_status=function_and_sklearn_replay`. The direct
head set is Ridge, PLS, PCR, CPPLS, weighted PLS, robust PLS, ridge-augmented
PLS, continuum regression and ECR.

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_direct_moment_heads_timing.py \
  --output benchmarks/cross_binding/direct_moment_heads_timing_cuda_smoke.csv \
  --repeats 1 --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds
```

The CSV should contain 54 rows: 9 methods × 3 shapes × 2 backends. The
`replay_max_abs_error` column should stay at numerical noise level
(`<= 1e-10`), proving the wrappers replay the native fitted state through the
CUDA build path. PLS rows should also report nonzero
`n_pls_moment_cuda_device_cv_fits`, zero `n_pls_moment_host_cv_fits`, and
device CV fits equal to total PLS moment CV fits. The direct-head CPU artifact
uses the same schema and is regenerated with:

```bash
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/dev-release/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_direct_moment_heads_timing.py \
  --output benchmarks/cross_binding/direct_moment_heads_timing.csv \
  --repeats 1
```

Both CSVs must carry the current PLS route fields, including
`n_pls_moment_cuda_many_batched_batches` and
`n_pls_moment_cuda_many_batched_jobs`, so the artifact schema proves whether the
experimental many-batched route was requested or stayed at zero.

## Sweep And Selector CUDA Smokes

The committed sweep and selector CUDA smoke CSVs should be regenerated against
the current `build/cuda-on` shared library, not an older ABI symlink. These
smokes pin the reusable moment sweep, global AOM sweep, and AOM/POP selector
surfaces:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_moment_sweep_timing.py \
  --output benchmarks/cross_binding/moment_sweep_timing_cuda_smoke.csv \
  --repeats 1 --native-only \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds

CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_moment_sweep_timing.py \
  --output benchmarks/cross_binding/moment_sweep_timing_cuda_many_batched_smoke.csv \
  --repeats 1 --native-only --cv 5 \
  --cuda-pls-min-device-features 1 --cuda-pls-many-batched

CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_sweep_timing.py \
  --output benchmarks/cross_binding/aom_sweep_timing_cuda_smoke.csv \
  --repeats 1 --cv 4 --profile compact \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds

CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_selector_timing.py \
  --output benchmarks/cross_binding/aom_selector_timing_cuda_smoke.csv \
  --repeats 1
```

For the sweep CSVs, every exact PLS moment CV row should have host CV fits at
zero and CUDA-device CV fits equal to total PLS moment CV fits. The moment
sweep `many_batched` smoke keeps `cuda_pls_parallel_folds=False` and proves
the alternate CUDA route directly: PLS rows should report
`n_pls_moment_cuda_many_batched_batches=1`,
`n_pls_moment_cuda_many_batched_jobs=n_pls_moment_cv_fits`, and zero
parallel-fold batches/jobs. The moment
sweep smoke also includes a tall Ridge cell (`96x48`) so at least one Ridge
row reports nonzero `n_ridge_moment_cv_fits`; this keeps the multi-lambda
Ridge moment scorer covered separately from the wide dual/materialized Ridge
route. The artifact guard also compares the tall Ridge full-sweep row against
the tall Ridge `score_only` row, so the general sweep and score-only scorer
must agree on the selected lambda and CV RMSE. The tall Ridge rows should also
report `n_ridge_moment_eigen_path_preparations=5`,
`n_ridge_moment_eigen_path_cv_fits=25` and
`n_ridge_moment_direct_cv_fits=0`, proving that the multi-lambda moment route
is using the fold-local eigen-path rather than the per-lambda direct QR solve.
For selector rows, `replay_max_abs` should stay at numerical noise level
(`<= 1e-10`) for both function and sklearn surfaces.

AOM Ridge-containing timing smokes also expose the same Ridge moment route
telemetry (`n_ridge_moment_eigen_path_preparations`,
`n_ridge_moment_eigen_path_cv_fits`, `n_ridge_moment_direct_cv_fits`) so
campaign CSVs can distinguish logical Ridge moment CV work from the physical
eigen-path/direct-solve route.

## AOM Preprocess Timing Smoke

`bench_aom_preprocess_timing.py` covers the currently supported reusable
`n4m.aom_preprocess` primitive contract: direct single-operator `identity`,
`detrend_poly_1`, `savgol_smooth_5_2`, `savgol_derivative_5_2_1`,
`norris_williams_5_5_1`, `finite_difference_1`, `gaussian_1`,
`whittaker_100` and `fck_1` rows in both `soft` and `hard` gating modes.
Strict chains and model-scoring diversity remain covered by the AOM sweep and
staged campaign helpers.

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_preprocess_timing.py \
  --output benchmarks/cross_binding/aom_preprocess_timing_cuda_smoke.csv \
  --repeats 1
```

The CSV should contain three shapes times two gating modes times nine direct
operators, with expected operator kinds `0`, `7`, `8`, `9`, `10`, `15`, `16`,
`17`, `18`, `weight_shape=1x1`, `weight_sum=1`, and
`replay_max_abs_error <= 1e-12` for every row.

## AOM Staged Oracle Comparison

Use `run_aom_staged_real_cohort.py` to generate held-out target rows for the
staged AOM/moment workflow on the local train/test NIRS splits:

```bash
PYTHONPATH=bindings/python/src N4M_LIB_PATH=build/dev-release/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/aom_staged_real_cohort_results.csv \
  --limit 10 --plan compact --max-chains 12 --top-k 12 --refit-top-k 6
```

For a one-GPU calibration run, use the CUDA build and force the exact PLS moment
route onto device. The output CSV records screen/refit PLS moment route counters
so the run can be audited without reading logs:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/n4m_aom_staged_real_cohort_10_cuda.csv \
  --limit 10 --plan compact --cv 4 --max-chains 12 \
  --chain-chunk-size 6 --top-k 12 --refit-top-k 6 \
  --refit-per-head-top-k 2 --heads ridge,pls --components 1,2 \
  --ridge-lambdas 0.1,1.0,10.0 --moment-policy auto \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds \
  --backend-min-cuda-product 1
```

For mixed `--heads ridge,pls` campaigns, the real-cohort runner defaults to
`--split-head-scoring auto`. This is score-preserving: each mixed chunk is
scored as separate Ridge-only and PLS-only native calls, then rows are merged
back with the same `(chain, head, param)` scores. The point is launch shape, not
selection policy; it lets the existing Ridge and PLS head-homogeneous fast paths
run during broad preprocessing screens. Use `--split-head-scoring off` only when
you need the legacy single native call per mixed chunk for timing comparison.
Use `--pls-score-mode cv` (the default) for exact-CV PLS screens, or
`--pls-score-mode gcv_proxy` for explicit proxy-vs-exact recall campaigns; the
retained-candidate refit remains exact-CV either way and the CSV/diagnostics
record the requested mode.

The checked 10-row CUDA audit artifact
`aom_staged_real_cohort_compact10_split_head_auto_20260606.csv` validates that
this default is score-preserving on the compact mixed profile: against the
compact mixed diagnostic baseline it has 8 paired ties, median ratio `1`, no
test-set selection, and clean one-GPU PLS routing (`screen=960/0`,
`refit=220/0` device/host CV fits). Because the artifact uses
`--scale-x-grid false,true`, split-head counters are summed across both model
configs: the 8 OK rows report 32 split chunks and 64 score calls. The matching
diagnostics directory is `aom_staged_compact10_split_head_auto_20260606/`.

To compare global model preprocessing choices without using the test split for
selection, use `--scale-x-grid`. The staged campaign runs each listed value,
selects the model config by train exact-CV refit, and records
`scale_x`, `scale_x_values`, `selected_model_config_id` and
`split_head_scoring` in the output CSV:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/n4m_aom_staged_real_cohort_10_cuda_scalex_grid.csv \
  --limit 10 --plan compact --cv 5 --max-chains 12 \
  --chain-chunk-size 6 --top-k 12 --refit-top-k 6 \
  --refit-per-head-top-k 2 --heads ridge,pls --components 1,2 \
  --ridge-lambdas 0.1,1.0,10.0 --moment-policy auto \
  --scale-x-grid false,true \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds \
  --backend-min-cuda-product 1
```

For a very small held-out real-split CUDA route smoke, use one PLS-only DIESEL
row with exact-CV scoring and the opt-in many-batched PLS route:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/n4m_aom_staged_real_cohort_diesel_pls_many_batched_cuda_smoke.csv \
  --datasets DIESEL/DIESEL_bp50_246_b-a --limit 1 --cv 3 \
  --heads pls --components 1,2 --max-chains 4 --chain-chunk-size 2 \
  --top-k 4 --refit-top-k 2 --refit-per-head-top-k 1 \
  --moment-policy force_moments --pls-score-mode cv \
  --cuda-pls-min-device-features 1 --cuda-pls-many-batched \
  --backend-min-cuda-product 1 --scale-x
```

The committed artifact
`aom_staged_real_cohort_diesel_pls_many_batched_cuda_smoke.csv` is ABI
`1.22.0` and records `selection_uses_test_set=False`. It is intended as route
and benchmark-pipeline evidence: screen/refit exact-CV PLS rows run on CUDA
many-batched with host and parallel-fold counters at zero. The matching
`*_oracle_compare.csv`/`.md` files are offline joins against the real AOM and
TabPFN oracle artifacts; the four-chain smoke is not a competitive score claim.

On the local diverse-10 cohort, this compact scale-grid run selected
`scale_x=True` for 8/10 rows and kept PLS exact-CV routing on one GPU
(`screen_cuda=1200`, host `0`; `refit_cuda=280`, host `0`). The oracle summary
was: AOM-PLS paired median ratio `1.03079` with 1 target win, AOM-Ridge paired
median ratio `1.05918` with 0 target wins, and TabPFN paired median ratio
`1.05956` with 4 target wins. The large remaining AOM-Ridge gap is concentrated
where the oracle uses SNV/MSC/EMSC/ASLS-family variants outside the strict
moment/linear scope.

A bounded `compact_wide` follow-up with `--max-features 1200`, `--max-chains
24`, `--top-k 16`, `--refit-top-k 8` produced 8 OK rows and 2 property-skipped
rows. Against the compact scale-grid baseline on the 8 paired rows it had 2
wins, 1 loss and 5 ties, median paired ratio `1.0`, mean paired ratio
`0.994179`, while increasing screen work to `2880` CUDA PLS CV fits. Treat that
as evidence to target specific preprocessing families/options before expanding
the full cartesian again.

Use the focused plans when the question is family recall rather than raw
cartesian width. Start with `savgol_focus`: it screens compact plus SavGol
smooth, SavGol-derivative and SavGol-combination stages early. Use
`strict_family_focus` as a heavier audit profile: it adds separate
finite-difference, Norris-Williams, Gaussian, FCK and Whittaker stages so a
small `--max-chains` budget reaches those families instead of stopping in the
early `lab` ordering, but those structured stages can dominate wall time on
some datasets.
For a reusable low-cost sklearn audit, use
`n4m.NativeAOMStrictFamilyLiteRegressor`: it keeps the strict-family stage
coverage but defaults to a tiny retained refit budget and no `scale_x` grid.

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/n4m_aom_staged_real_cohort_10_cuda_family_focus.csv \
  --limit 10 --plan strict_family_focus --cv 4 --max-chains 8 \
  --chain-chunk-size 4 --top-k 12 --refit-top-k 8 \
  --refit-per-head-top-k 2 --heads ridge,pls --components 1,2 \
  --ridge-lambdas 0.1,1.0,10.0 --moment-policy auto \
  --scale-x-grid false,true \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds \
  --backend-min-cuda-product 1 --max-features 1200
```

On the local diverse-10 cohort with `--max-features 1200`,
`savgol_focus --max-chains 6 --scale-x-grid false,true` produced 8 OK rows and
2 property-skipped rows. Against the compact scale-grid baseline on the 8
paired rows it had 5 wins, 2 losses and 1 tie, median paired ratio `0.995259`,
with median fit time `16.06s`; all PLS screen/refit CV fits stayed on CUDA
(host `0`). A broader `strict_family_focus --max-chains 4` partial run showed
family-stage wins but stalled during a MANURE refit after all checkpoints were
written, so treat it as a targeted audit profile rather than the fast default.

For incremental campaigns, prefer property filters over hand-picking dataset
names. The runner can skip rows by measured training size, feature count or
`n_train * n_features` while still writing auditable `skipped` rows:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/n4m_aom_staged_real_cohort_10_cuda_compact_wide_p1200.csv \
  --limit 10 --plan compact_wide --cv 4 --max-chains 24 \
  --chain-chunk-size 8 --top-k 16 --refit-top-k 8 \
  --refit-per-head-top-k 3 --heads ridge,pls --components 1,2 \
  --ridge-lambdas 0.1,1.0,10.0 --moment-policy auto \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds \
  --backend-min-cuda-product 1 --max-features 1200
```

For preprocessing-family experiments, pass explicit staged screens as JSON.
The JSON must be a non-empty list of profile strings or stage objects accepted
by `n4m.aom_staged_chain_campaign`; the runner records the compact JSON in each
output row as `stages_json`:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/run_aom_staged_real_cohort.py \
  --output /tmp/n4m_aom_staged_real_cohort_3_cuda_custom_stages.csv \
  --limit 3 --plan compact \
  --stages-json '[{"name":"compact","profile":"compact","max_chains":8,"top_k":8},{"name":"sg_lab","profile":"lab","families":{"identity":[["identity",[]]],"savgol_smooth":[["savgol_smooth",[5,2]],["savgol_smooth",[9,2]],["savgol_smooth",[15,3]]],"savgol_derivative":[["savgol_derivative",[7,2,1]],["savgol_derivative",[15,3,1]]],"finite_difference":[["finite_difference",[1]]]},"templates":[["identity"],["savgol_smooth"],["savgol_derivative"],["savgol_smooth","finite_difference"]],"max_chains":8,"top_k":8}]' \
  --cv 4 --max-chains 8 --chain-chunk-size 4 --top-k 8 \
  --refit-top-k 6 --refit-per-head-top-k 2 \
  --heads ridge,pls --components 1,2 --ridge-lambdas 0.1,1.0,10.0 \
  --moment-policy auto --cuda-pls-min-device-features 1 \
  --cuda-pls-parallel-folds --backend-min-cuda-product 1 \
  --max-features 1200
```

Add `--diagnostics-dir /path/to/diag` when the campaign is meant to explain
which preprocessing families/options paid off. For every `ok` dataset row, the
runner writes `<safe_dataset_key>.diagnostics.json` with the selected train-CV
candidate, `impact`, `rank_diagnostics`, selected model config and route/counter
fields. It also appends one row per impact group to `impact_groups.csv`, with
`group_kind` values such as `by_operator`, `by_stage_family`,
`by_stage_option` and `by_head_stage_option`. This is offline audit output only:
production selection remains the campaign's train-CV refit winner and the
diagnostics writer does not use held-out/test scores for model choice.

Use `summarize_aom_impact_groups.py` to turn that raw impact table into a
cross-dataset preprocessing summary:

```bash
python benchmarks/cross_binding/summarize_aom_impact_groups.py \
  --diagnostics-dir /path/to/diag \
  --output /tmp/aom_impact_summary.csv \
  --summary-output /tmp/aom_impact_summary.md
```

The summary ranks impact groups by `dataset_wins`, rank-1 occurrences and
average train-CV rank. Dataset keys remain audit labels only; no production
model selection or routing is performed by the summarizer.

The synthetic staged timing smoke can also be run against the CUDA build on one
GPU. The release-readiness smoke output is
`aom_staged_chain_campaign_timing_cuda_smoke.csv`; it should show
`selection_uses_test_set=False`, nonzero `n_pls_moment_cuda_device_cv_fits`,
and zero `n_pls_moment_host_cv_fits`.

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=bindings/python/src \
N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so \
  /home/delete/.venv/bin/python benchmarks/cross_binding/bench_aom_staged_chain_campaign_timing.py \
  --output benchmarks/cross_binding/aom_staged_chain_campaign_timing_cuda_smoke.csv \
  --repeats 1 --plans compact --n-samples 96 --n-features 128 --cv 3 \
  --heads pls --components 1 --ridge-lambdas 0.1 --max-chains 4 \
  --chain-chunk-size 2 --top-k 4 --refit-top-k 3 \
  --refit-per-head-top-k 1 --moment-policy auto \
  --pls-score-mode cv \
  --cuda-pls-min-device-features 1 --cuda-pls-parallel-folds
```

Use `compare_aom_staged_to_oracles.py` after a staged AOM/moment campaign has
produced per-dataset scores. It is an offline CSV join: it does not fit models,
and it chooses the best score per dataset inside each oracle source.

```bash
python benchmarks/cross_binding/compare_aom_staged_to_oracles.py \
  --target /path/to/staged_results.csv \
  --target-score-column rmsep \
  --output /tmp/aom_staged_oracle_comparison.csv \
  --summary-output /tmp/aom_staged_oracle_comparison.md
```

By default it compares against the local AOM-PLS oracle, AOM-Ridge oracle and
TabPFN master results found under `/home/delete/nirs4all/nirs4all-aom` and
`/home/delete/nirs4all/nirs4all-lab`. Plain PLS/Ridge baselines are filtered
out of the AOM-family oracles, and the TabPFN oracle uses the best available
Raw/Opt reference per dataset.

Use `compare_aom_staged_variants.py` to compare multiple staged campaign CSVs
against each other before going back to the external oracles. It groups rows by
campaign configuration columns (`plan`, `stages_json`, heads, budget, scoring
knobs like `pls_score_mode`, property filters and CUDA knobs), not by dataset
identity. Exact-CV (`cv`) and proxy (`gcv_proxy`) screens therefore stay in
separate variants and are labeled accordingly. Dataset keys are used only for
offline paired score comparisons:

```bash
python benchmarks/cross_binding/compare_aom_staged_variants.py \
  --input compact=/tmp/n4m_aom_staged_real_cohort_10_cuda.csv \
  --input wide=/tmp/n4m_aom_staged_real_cohort_10_cuda_compact_wide_p1200.csv \
  --baseline-label compact \
  --output /tmp/n4m_aom_staged_variant_summary.csv \
  --summary-output /tmp/n4m_aom_staged_variant_summary.md
```

The summary includes OK/skipped/error counts, median scores/timings,
screen/refit PLS moment route totals, and paired win/loss/tie ratios against the
chosen baseline.

Fixture generation does not need the historical `AOM_v0` bench oracle: the
six oracle-produced AOM and POP fixtures are frozen, and
`generate-fixtures --check` returns them unchanged on a clean clone. Only the
live `aom_global` timing suite in `benchmarks/runners` requires an oracle
checkout. Original AOM and POP evidence is the analytic catalog profiles. See
the [parity methodology](../../docs/parity/methodology.md#original-aom-and-pop-methods).

## Seeded augmentation qualification

The live spectral campaign uses the standalone C++ probe for the public
augmentation procedure and compares every output channel with independently
generated NumPy or SciPy values. The data and seeded draws are reproducible.
The spline smoothing profile uses its catalog reference, SciPy 1.11.4 with
NumPy 1.26.4. Set `N4M_SCIPY_FITPACK_PYTHON` to an interpreter containing
those versions. Other cases use the spectral environment lock.

```bash
PYTHONPATH="bindings/python/src:$PWD" N4M_LIB_PATH="$METHODS_LIBRARY" \
N4M_SCIPY_FITPACK_PYTHON="$FITPACK_PYTHON" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
"$SPECTRAL_PYTHON" -m benchmarks.cross_binding.spectral_live_evidence \
  --augmentation-only --out /tmp/qualified-augmentation
```

## Relative gain and SO-PLS reference routes

The full spectral run uses statsmodels 0.14.6 with NumPy 1.26.4 for the
DerSimonian–Laird relative-gain comparison. Set `N4M_STATSMODELS_PYTHON`
when that environment differs from `N4M_SCIPY_FITPACK_PYTHON`.

The SO-PLS calibration cases use `multiblock::sopls` 0.8.10 fitted values
under R 4.3.3. The held-out cases use an independent NumPy implementation
of sequential rank-one block projections and reuse calibration scores
and projections for the held-out rows. The SDK observer also records stock
`predict.sopls` outputs for the same held-out rows and the fit's calibration
rows. See the [SO-PLS observations](../../docs/parity/methodology.md#so-pls-fitted-values-and-held-out-predictions)
for the measured differences.

The Missing-aware NIPALS profile uses one component and compares native
fit outputs and held-out predictions with an independent mean-imputation
and rank-one PLS least-squares calculation. It covers tall and wide
partially observed calibration data, an unobserved feature, all-absent
calibration features or targets, and all-absent query rows. The benchmark
checks the native statuses for prediction before fit, missing or mismatched
calibration targets, and incompatible prediction width.

## Archived stack qualification

The stack runner takes the existing SDK preview and runs every archived
Linear Ridge Stack and MomentStack scope through DAG-ML on the selected
host. Install the Methods role binding for that host and use the exact
Methods and DAG-ML builds recorded in the archive and qualification
environment. For GNU Octave, set `OCTAVE_PATH` to the built Methods package.
For Rust, pass the matching linked or dynamic role worker with `--worker`.

```bash
python -m benchmarks.cross_binding.run_archived_stack_dag \
  --preview "$PREVIEW" --core-sdk "$CORE_SDK" --dag "$DAG_SOURCE" \
  --dag-cli "$DAG_CLI" --native "$METHODS_LIBRARY" --host r --out "$R_RUNS"

python -m benchmarks.cross_binding.run_archived_stack_wasm \
  --preview "$PREVIEW" --core-sdk "$CORE_SDK" --dag-wasm "$DAG_WASM" \
  --methods-wasm "$METHODS_WASM" --plans "$R_RUNS" --out "$WASM_RUNS"
```

The runners seal the schedule and predictions, reopen the archive through
Core, and repeat execution. Use `--stack-hosts` on
`stage_spectral_sdk_preview` to attach each completed host directory. The
stager checks the dataset, sample and response identities, runtime and
numeric deltas before adding the rows.

## Calibration, discretization and alignment in the Python SDK

The `calibration-transforms` profile covers block RMS, fitted log transforms,
extended MSC, localized and piecewise MSC, variable sorting normalization,
weighted SNV, and reflectance from white and dark references. Calibration
and evaluation are disjoint. The block RMS and logarithm profiles deliberately
change the evaluation distribution. The white and dark vectors and the
nonuniform SNV weights are recorded in the recipes.

The `binning-alignment` profile compares ordinal uniform and quantile bins with
scikit-learn, fixed-edge binning with NumPy, and whole-spectrum and interval
cross-correlation with SciPy. The fixed-edge cases contain each exact edge
and its adjacent binary32 values. The binning cases capture held-out
`ordinal_bin_indices` in feature order and require exact array equality. Their
input wavelengths remain in the dataset. Host replays use the positional
transform profile and the Methods-reported output width. The Icoshift interval
lengths divide the input widths.

The separate `icoshift-short-tail` profile retains a failing comparison. A
50-channel spectrum ends in a two-channel interval. Four nonzero lags tie at
zero and the unshifted score is negative. Methods enumerates shifts from
negative to positive and its first maximizing shift repeats the right-edge
value. The SciPy recipe takes the first maximum in ascending window-index
order, which corresponds to the opposite shift and repeats the left-edge
value. In evaluation row 11, the last two values are
`[-0.9081272482872009, 0.952563464641571]`. The output repeats
`0.952563464641571` in Methods and `-0.9081272482872009` in the reference.
The maximum difference is `1.860690712928772` across 30 cells in 15 held-out
spectra. Both archived recipes replay exactly.

Use the same SDK and Core arguments as the other transform profiles. Replay
each archive with `--replay` to refit from its stored calibration partition
and compare the complete saved evaluation spectra, sample IDs and axes.

Use `--profile supervised-osc` to compare one and two orthogonal signal
correction components using the archived calibration targets. Both recipes
use the SDK's supervised transform controller. An independent scikit-learn
PLS1 fit and least-squares projections supply the reference.

Run the paired prediction driver with `--r-latent` for scalar CPPLS at default
gamma, sparse SIMPLS at two penalties, and OPLS with one predictive and one
orthogonal component. Both recipes use the Python SDK's full calibration
refit. The reference recipe calls the named R package (`pls`, `spls` or
`ropls`), so the runtime must include those packages.

## Sample augmentation in the Python SDK

To compare the same training-only augmentations in the Python SDK, the R SDK
fit route and R SDK DAG-ML CV, use `run_augmentation_cohort`. See
[matched training-only augmentation](../../parity/SCIENTIFIC_QUALIFICATION.md#matched-training-only-augmentation-across-sdk-hosts).

Run `python -m benchmarks.cross_binding.run_augmentation_qualification` with
the same Core and Python SDK arguments. Both recipes run the SDK
`sample_augmentation` controller with one generated row per calibration
sample. The binding route uses native Methods augmenter roles. The reference
recipe uses NumPy PCG64 and the matched independent augmentation equation.

Each archive records the SDK's generated row IDs, calibration origin IDs and
inherited targets. The observer verifies that the held-out spectra, identities
and targets are unchanged. Replay these archives with this augmentation
driver's `--replay` option.

Add `--shared-oracles` to reuse the independent native qualification
equations through the SDK on tall and wide calibration cohorts. This covers
wavelength drift and alignment of the augmentation grid, scattering,
dropout, spike noise, band perturbations, and spline transforms. The SDK
receives the original physical axis for wavelength-dependent equations.
Where the equation uses channel units and the SDK supplies a physical axis,
a uniform one-nanometre grid makes the units coincide.

The dedicated `--shared-oracles --method augmentation.splines.spline_smoothing`
profile uses the pinned SciPy 1.11.4 FITPACK reference. Point
`N4M_SCIPY_FITPACK_PYTHON` to that reference interpreter for both collection
and replay.

The shared profiles also cover detector rolloff, composite edge effects,
edge curvature, stray light, truncated peaks, moisture, temperature and
particle-size scattering. They use independent physical equations and a
recorded ascending wavelength grid. The current sample augmentation
controller refuses Mixup and LocalMixup because joint X/y mixing requires
multiple-parent sample identities. The generated calibration archive profile
records one origin per generated row and inherits that origin's target.

## Additional spectral and feature output profiles

- `--profile live-spectral-witnesses` compares DTW against exhaustive
  monotone paths, COW against exhaustive interval allocations, and BEADS
  against the authors' fixed-iteration toolbox running in GNU Octave.
  Set `N4M_BEADS_TOOLBOX` to the verified original archive and configure
  the Octave runtime. The high-amplitude uniform BEADS fixture exceeds the
  absolute tolerance. The Gaussian and Laplace fixtures pass.
- `--profile component-scores` fits FlexiblePCA and FlexibleSVD against
  scikit-learn. The largest absolute calibration score orients the sign
  of each component before either recipe projects evaluation samples.
- `--profile wavelet-coefficients` compares Haar and db4 DWT coefficients,
  wavelet statistics, and fitted wavelet projections. The independent
  PyWavelets recipes cap the decomposition at the input's effective level.
- `--profile splice-slope` compares physical-axis splice correction
  against specdal and supervised slope/bias calibration against
  scikit-learn. Set `N4M_SPECDAL_PYTHON` to the reference interpreter when
  specdal is unavailable in the SDK environment.
- `--profile positional-features` compares finite differences, crop,
  normalized-position resampling and the fixed fractional filter bank.
  The input axis is explicitly positional and the archive records output
  ordinals. The profile does not resolve physical output coordinates.

The SDK captures component, coefficient and other feature outputs without
attaching physical wavelengths. The replay view labels their respective
output orders and exposes the stored values by index.

## Paired calibration and external-parameter transforms

Run `python -m benchmarks.cross_binding.run_domain_transform_qualification`
with the same SDK and Core arguments. The qualification controller executes
inside `nirs4all.run`. It validates the target instrument's axis and joins
its shuffled calibration rows to the SDK's source calibration sample IDs
before calling the Methods paired-fit role or the independent reference.

The EPO comparison supplies a separately measured external parameter for
calibration and application. It calls the public Methods
`transform_with_d` operation and compares it with a fitted regression of the
spectral disturbance. Both recipes verify that the measurement for each
calibration row agrees between fit and apply.

The archived recipe explicitly identifies the qualification controller,
and the result contains all held-out values in their observed SDK order.
Use this driver's `--replay` option to rerun both archived alternatives.

Use `--axis-only` with that driver to qualify nanometre and wavenumber
conversion, with and without density scaling, against Astropy. Set
`N4M_ASTROPY_PYTHON` to an interpreter containing Astropy if needed. The
qualification controller forwards the owner's fitted axis to SDK headers.
Archives preserve the raw owner and reference coordinates as well as the
common 12-significant-digit coordinates observed in the SDK dataset.

Use `--profile banks-intervals` for the scoped AOM identity/first-difference
operator bank and ordered positional interval slices. The AOM comparison
covers hard selection and the soft equal-weight combination. The interval
comparison covers contiguous and overlapping intervals, including a final
short interval.

Use `--encoding-only` for result-only LVSE and GCU through the explicit SDK
qualification controller. LVSE uses independently fitted local SVDs and
orients each component using its largest absolute calibration score. GCU
uses an independent rank-one scikit-learn NMF and checks that changing other
held-out rows leaves the fixed row's code unchanged. The controller releases
the native handle before returning to the SDK. The archive stores component
indices and scores, while the standard fitted-transform persistence route
still cannot serialize these handles.

## Original AOM and POP operations in the Python SDK

Run `python -m benchmarks.cross_binding.run_aom_sdk_qualification` with
`--out`, `--core-sdk`, and the SDK interpreter and Methods library settings
used by the other Python profiles. Repeat `--method` to select specific AOM
or POP operations by their catalog leaf. With no selector, the campaign
covers the 20 AOM/POP prediction and affine-export operations. The
`banks-intervals` transform profile separately covers AOM preprocessing.

The binding recipes call public `nirs4all.run` with the explicit legacy
engine, three SDK folds, full calibration refit and disabled artifact saving.
They check every held-out prediction on tall and wide synthetic designs.
A second SDK run changes only the held-out targets and checks that every
prediction is preserved.

The standalone control refits the same Methods operator directly to test
the SDK path. The analytic profiles independently calculate predictions
from the declared equation, including Ridge normal equations, one-component
PLS, fold-wise selection over identity and first difference, OOF Ridge
stacking and affine composition. Both control types are evidence about the
original Methods operations. They serve different scopes and the comparison
receipts and preview name the executed control explicitly.

Add the output to the local preview with
`stage_spectral_sdk_preview --predictions <output>`. Replay either archive
with `--replay`. Core verifies the archived dataset, recipe, execution
receipt and held-out results before the driver reruns the saved route. Each
SDK replay also repeats the held-out target perturbation. Affine export is
evaluated in memory, and the archive contains its declared input maps and
held-out predictions.

## Joint spectra and target augmentation in the Python SDK

Run `python -m benchmarks.cross_binding.run_mixup_qualification` with
`--out`, `--core-sdk`, and the SDK interpreter and Methods library settings
used by the other Python profiles. It covers Mixup with a seeded
permutation and LocalMixup with two and five eligible neighbors.

Both recipes execute an explicit qualification controller in
`nirs4all.run`. The two-parent operation receives the actual scalar target
and an audit-only identity basis in separate columns. The returned basis
weights identify the two calibration parents without affecting spectral
distances. The controller adds a distinct SDK row with the actual mixed
target and both parent IDs and weights. A second SDK step reads back the
new rows and verifies that the original calibration and held-out records
are preserved.

The reference uses NumPy PCG64 and SciPy squared Euclidean distances.
Core archives preserve generated spectra, scalar targets and the two
weighted parents. Use `--replay` to verify and recompute each archive.
Use `stage_spectral_sdk_preview --recorded <output>` to stage the paired
recipes locally. This qualification route is separate from the SDK's
single-origin `sample_augmentation` controller.

## OnPLS, SO-PLS and fixed Moment Stack SDK observations

Run `python -m benchmarks.cross_binding.run_multiblock_observation_sdk`
with the usual SDK and Core arguments and R 4.3.3 with multiblock 0.8.10.
Both recipes run a qualification controller inside public `nirs4all.run`.
Each archived output identifies its calibration or evaluation partition.

- OnPLS compares the dedicated Methods joint-component reconstruction of
  centered block zero with the vendored OnPLS implementation. The generic
  OnPLS transform exposes joint scores as a separate operation.
- SO-PLS compares calibration fitted responses with the full component
  slice of `multiblock::sopls` on two and three blocks. A separate
  held-out profile compares Methods predictions with independent NumPy
  rank-one sequential projections. R's `predict.sopls` uses PKPLS. The
  same live functions produce the standalone SO-PLS references, so
  `stage_spectral_sdk_preview` labels the sealed rows with their
  identities: the canonical R calibration call, and an analytical held-out
  control.
- Pass `--moment-fixture parity/fixtures/moment_stack_fixed_roles_v1.json`
  to run the public Moment Stack wrapper on the named fixed-role data
  and folds. The SDK's binary32 inputs are shared by both recipes. NumPy
  independently fits each fixed Ridge and unscaled rank-one PLS base in
  each calibration fold, then fits the Ridge meta-head on the resulting
  out-of-fold columns. The archive stores base OOF observations and
  held-out responses in separate replayable cases.

Use `--replay` to verify stored outputs through Core and rerun the recipe.
Stage the result with `stage_spectral_sdk_preview --recorded`.

## Python SDK prediction build variants

`run_sdk_prediction_variants` takes an existing paired SDK preview and
one or more `--case METHOD:SCENARIO` selectors. Supply `--library
BUILD=PATH` for dev-release and each requested accelerated build,
`--revision` for the common owner revision, and the Core SDK, output and
witness paths. The original Core-verified archives provide the complete
dataset and alternative recipes. The driver refits the independent
recipe and the portable Methods recipe, then refits Methods with each
selected build in separate processes on the same host. It checks all
held-out rows in their recorded identity order.

Compile `sdk_backend_audit.c` as a Linux forwarding witness with a
separate shared object named for each accelerated build. Enable
`N4M_TRACE_BLAS` for `blas-on.so`, `N4M_TRACE_OMP` for `omp-on.so`,
both for `blas-omp.so`, and `N4M_TRACE_CUDA` for `cuda-on.so`. Use the
linked provider's CBLAS/LAPACKE or cuBLAS headers. Pass the directory
containing these files via `--auditor`. This witness is used separately
from the numerical comparison. It forwards calls from libn4m, records
successful LAPACKE and cuBLAS returns, and reports an OpenMP team only
when a thread sees more than one worker inside the owner region.

A case enters the preview with every scope it measured. A build appears as a
variant row only when a relevant backend call was observed, or when its
comparison failed. Every other build keeps its sealed archive and a
`buildConformance` record on the case. The record names the build archive and
the portable archive by SHA-256 and carries the relative RMSE against the
portable run. It proves numerical agreement on the same inputs, recipe and
owner revision and makes no claim about dispatch. The release matrix credits a
build from a displayed row or from such a record. It recomputes the record from
both archives' predictions and rejects a mismatch, an absent or altered
archive, or another scope. A failed record is a gap and an absent archive stays
missing. The command records the library, witness and provider hashes.
Use `--replay` with the recorded native library to re-execute an
archive and compare the complete output. Use `stage_spectral_sdk_preview
--predictions` to stage the resulting archive pairs and dispatch
witnesses locally. The stager verifies the records beside the variant rows
and copies every archive of the case.

### Native CUDA build receipt

The CPU compute variants receipt cannot name a CUDA library. `qualify_compute_variants
--cuda` runs the same three scenarios through the CUDA build's own
`n4m_qualify_predict` and writes `compute-variants-cuda-evidence-v1.json`, the
receipt that identifies `cuda-on` for the release matrix. Build the forwarding
witness with `-DN4M_TRACE_CUDA` from `sdk_backend_audit.c`:

```bash
gcc -shared -fPIC -O2 -DN4M_TRACE_CUDA -I"$CUDA_HOME/include" \
  -o cuda-on-witness.so benchmarks/cross_binding/sdk_backend_audit.c -ldl
python -m benchmarks.cross_binding.qualify_compute_variants \
  --portable build/dev-release/bench/cpp/n4m_qualify_predict \
  --cuda build/cuda-on/bench/cpp/n4m_qualify_predict --build-revision "$BUILD_SHA" \
  --cuda-witness cuda-on-witness.so --cuda-device "$GPU_UUID" --out cuda-evidence
```

`--build-revision` names the commit the libraries were built from when the
harness runs from a different checkout. Each endpoint must report it and each
library file must embed it. The receipt keeps `release_sha` for that build,
adds `harness_revision` for the checkout that ran the tool and takes
`source_dirty` from that checkout's own git status.

Each cell compares the CUDA build with the portable build and with scikit-learn.
The CUDA operand records the library digest the endpoint loaded, the capability
stamp the library reports (`cuda=1`), the GPU, and a successful cuBLAS call from
libn4m seen in a separate run. The tool refuses a build whose call was not
observed from a provider it links. The receipt carries no timing: a CUDA run
establishes identity, agreement and where CUDA applies, never speed.

The matrix requires `cuda-on` only for a method and operation whose receipt cell
carries that observed call. Elsewhere the CUDA cell is still assessed from its
conformance record and reports `applicability_unproven`: not required, not
claimed absent.

`--reproject SOURCE --out OUT --core-sdk ENTRY` projects a finished run again
without refitting any build. Core reads every sealed archive, each recorded
comparison must replay from its predictions, and the visible rows of the stored
`index.json` must come out unchanged. `OUT` receives the archives byte for byte
beside the new index and a `reprojection.json` count report. `SOURCE` is not written.

For an archived PLSRegression case, `--pls-svd` measures a separately
named SVD-solver profile on exactly the archived inputs with the original
independent reference. The derived native recipe explicitly changes the
solver parameter and uses that solver for every build. The scenario ID
contains `svd-solver`.

### Build conformance of archived spectral and retention recipes

A spectral or calibration-exclusion scope already has a sealed Python SDK primary
(`python-binding.n4a`) that records no prediction pins, so it cannot be refitted
as a pair. The
`archive-replay-v1` profile of `build_conformance` replays that archive instead.
A build archive names the primary by `input_archive_sha256`, keeps the owner and
SDK identity (owner revision, SDK commit, interpreter and NumPy), and its
tolerance is the profile constant (`1e-10`), not a value either archive
declares. Every typed output field (sample order, axis, raw fitted axis, unit,
dtype and shape) must equal the primary's exactly before values are compared.

Two case kinds are replayed, each against its own output contract. A `spectra`
case (typed spectra, paired-domain corrections and encoder scores; the paired
target spectra are named inputs of the archived dataset, not outputs) is
compared on its typed spectra. A `retention` case (a filter's calibration
exclusion) is compared on its keep mask: sample order, every keep decision and the
ordered retained identities must equal the primary's, so one flipped decision is a
failed record. The route receipt is read from the primary's `route` or
`engine_receipt` key, whichever the archive records.

```bash
python -m benchmarks.cross_binding.spectral_build_conformance replay \
  --preview PREVIEW --build-root BUILDS --auditor DIR --core-sdk ENTRY \
  --revision SHA --out REPLAY [--method ID ...]
python -m benchmarks.cross_binding.spectral_build_conformance attach \
  --preview PREVIEW --replay REPLAY [--replay REPLAY2 ...] --core-sdk ENTRY --out OUT
```

`replay` runs one SDK process per scope and build with the interpreter that
produced the archive (run it once per interpreter, selecting scopes with
`--method`). The portable replay must reproduce the archived output exactly. Each
accelerated build is run again under the backend auditor; the traced and the
unmodified run must return identical spectra. Every run is sealed in a `.n4a`
archive. `attach` has Core read every sealed archive, recomputes each record
from the archived primary, copies `PREVIEW` byte for byte and adds the build
archives, one `buildConformance` record per accelerated build, and a variant row
only for a build whose dispatch was observed or whose comparison failed. `PREVIEW`
is never written, and nothing is produced if any scope is missing or unfaithful.

### Build conformance replayed on an archived prediction primary

A prediction scope's primary (`python-binding.n4a`, or the matched `python-dev-release.n4a`)
can be replayed on the CPU builds whatever its paired reference is: a third-party callable, a
C++ control or an analytical witness. `prediction_build_conformance` refits only the primary's
recipe, so it creates no case ID and joins the scope by its sealed archive and `METHOD:SCENARIO`.
The paired `run_sdk_prediction_variants` run needs two Python SDK recipes and a case ID of its own.

```bash
python -m benchmarks.cross_binding.prediction_build_conformance replay \
  --preview PREVIEW --build-root BUILDS --auditor DIR --core-sdk ENTRY \
  --revision SHA --cases CASES.txt --out REPLAY [--sdk-root COMMIT=CHECKOUT ...] [--jobs 3]
python -m benchmarks.cross_binding.prediction_build_conformance attach \
  --preview PREVIEW --replay REPLAY [--replay REPLAY2 ...] --cases CASES.txt --core-sdk ENTRY --out OUT
```

`CASES.txt` lists one `METHOD:SCENARIO` per line. The portable refit must return exactly the
archived held-out predictions and metrics, and the effective estimator inputs when the primary
recorded them. Each accelerated build is repeated under the backend auditor. Every run is sealed
with the `archive-replay-v1` profile: the Methods revision, ABI, SDK version and commit, engine,
interpreter and NumPy must equal the primary's, read with `replay_identity` whichever SDK receipt
shape (`sdk: nirs4all.run` with `methods_*` revisions, or the pinned names) sealed it, and the
tolerance is the profile constant. The SDK commit is part of that identity: primaries sealed by
different commits need `--sdk-root` for each commit. A scope whose identity differs fails; it is
never relabeled. `attach` requires the same `--cases`, so a scope without a replay is refused. It
adds the records and observed variant rows to a copy of `PREVIEW`, never rewrites a scope that
already records build conformance, and `stage_spectral_sdk_preview` verifies them beside the
primary (a matched case compares its receipt without them).

## Named portable AOM campaigns

The collector runs six named profiles through the DAG C ABI (a C++
client), DAG Python, R (DAG CLI worker), GNU Octave (DAG and Methods MEX),
Node/WASM, and both linked and dynamic Rust. It also executes all six
through `nirs4all.run` on the SDK's binary32 input boundary, then reopens
and reruns the 12 Core recipe/result archives. The witnesses preserve the
calibration, explicit folds, independent query inputs, staged scores,
retained groups, winner and predictions. The author-owned Python
implementation supplies the original-method control.

Use a Linux glibc host for the dynamic loader observations. Prepare clean
Methods, DAG-ML and Python SDK checkouts. DAG-ML must include the named
recipe examples and the `--reference-fixtures` option in
`examples/qualify_staged_aom.py`. Use the project Python environment with
the SDK dependencies, a compatible Rust toolchain, Node.js, R and Octave
with its development tools. Build the runtime artifacts from the same
source revisions supplied to the collector.

From the Methods checkout, activate Emscripten and build the native and
WASM runtime with one explicit revision. The normal CMake presets assume
the standard local toolchains.

```bash
METHODS=$PWD
revision=$(git rev-parse HEAD)
cmake --preset dev-release -DN4M_BUILD_GIT_REVISION="$revision"
cmake --build --preset dev-release --target n4m_c
cmake --preset emscripten -DN4M_BUILD_GIT_REVISION="$revision"
cmake --build --preset emscripten --target n4m_wasm
(cd bindings/js && npm ci && npm run build && npm run stage:wasm)
native=$METHODS/build/dev-release/cpp/src
generated=$METHODS/build/dev-release/generated

# R_LIB is an empty local R library directory.
mkdir -p "$R_LIB"
N4M_INCLUDE_DIR="$METHODS/cpp/include" N4M_GENERATED_DIR="$generated" \
  N4M_LIB_DIR="$native" R CMD INSTALL --library "$R_LIB" bindings/r/n4m
N4M_INCLUDE_DIR="$METHODS/cpp/include" N4M_GENERATED_DIR="$generated" \
  N4M_LIB_DIR="$native" octave-cli --no-history --quiet --eval \
  "addpath('bindings/matlab'); build_mex({'n4m_procedure_mex','n4m_role_pipeline_mex'})"
```

From the DAG-ML checkout, build the CLI, C library, Node target and Python
wheel. Use the `wasm-bindgen` CLI version pinned by DAG-ML's Cargo lock.
Here `PYTHON` points to the SDK project environment and `ARTIFACTS` is a
new artifact directory with no spaces in its path.

```bash
DAG=$PWD
mkdir -p "$ARTIFACTS"
cargo build --locked -p dag-ml-cli -p dag-ml-capi
rustup target add wasm32-unknown-unknown
cargo build --locked -p dag-ml-wasm --target wasm32-unknown-unknown
wasm-bindgen --target nodejs --out-dir "$ARTIFACTS/dag-node" \
  target/wasm32-unknown-unknown/debug/dag_ml_wasm.wasm
maturin build --locked --manifest-path crates/dag-ml-py/Cargo.toml \
  --interpreter "$PYTHON" --out "$ARTIFACTS/wheels"
"$PYTHON" -m pip install --no-deps --target "$ARTIFACTS/dag-python" "$ARTIFACTS"/wheels/*.whl
```

Run the collector from Methods. `SDK` is the Python SDK checkout and
`CORE_ENTRY` is the JavaScript entry file from a compatible built Core
package. The output path must be new.

```bash
cd "$METHODS"
"$PYTHON" -m benchmarks.cross_binding.collect_portable_aom \
  --methods-source "$METHODS" --methods-library "$native/libn4m.so" \
  --methods-generated-include "$generated" \
  --methods-sdk "$METHODS/bindings/js/dist/index.js" \
  --dag-source "$DAG" --dag-python "$ARTIFACTS/dag-python" \
  --dag-cli "$DAG/target/debug/dag-ml-cli" \
  --dag-c-library "$DAG/target/debug/libdag_ml_capi.so" \
  --dag-wasm "$ARTIFACTS/dag-node/dag_ml_wasm.js" \
  --dag-wasm-binary "$ARTIFACTS/dag-node/dag_ml_wasm_bg.wasm" \
  --sdk-source "$SDK" --core-sdk "$CORE_ENTRY" --r-library "$R_LIB" \
  --octave-methods "$METHODS/bindings/matlab" \
  --out "$ARTIFACTS/named-portable-aom"
```

Use `--help` for executable overrides, including the compiler used by the
C++ client. The collector builds the DAG Octave MEX and the two Rust
witness executables. The Rust witness uses the committed dependency lock.
Update that lock deliberately when either owner crate changes an
incompatible dependency. The output contains build and runner transcripts,
raw JSON observations, runtime and linkage hashes, Core archives and the
verified `named-portable-aom-v1.json`. A failed run leaves its transcripts
in the requested directory. Use a fresh directory for a new attempt.

## Standalone C++ outputs and shared binding fixtures

`run_standalone_originals.py` runs catalog IDs through
`n4m_standalone_role_runner` (`standalone_role_runner.cpp`). The runner is a
C++ executable over the public C ABI with no numerical code. It reads one JSON
request per line. It can create, fit and query manifest estimators, import N4ME
states, run manifest procedures with every typed result entry and fold, and
call `n4m_component_normalize_loss_v1`. The `fit_result` role prints every
named entry of a fitted estimator's `n4m_estimator_fit_result`. A non-OK ABI status is printed as a
refusal with its code and context message. The binding operand is Python. No
Python process loads the library for the native operand.

The inputs come from three deterministic sources:

- `owning_test_capture`. The owning pytest tests run with the
  `standalone_originals_capture` plugin loaded. The plugin wraps the generic
  manifest entry points and the dedicated normalize-loss call. It records the
  exact resolved parameters, fit and evaluation inputs, status and binding
  outputs. The tests' independent assertions run on those binding outputs.
- `role_fixture`. `scripts/generate_estimator_fixtures.py` produces a fresh
  cross-language role fixture. The runner refits each target and imports the
  binding's N4ME state.
- `independent_invariant`. NumPy type-7 quantiles check
  `utilities.finite_column_quantiles` on the fixture and on the exact
  non-finite matrix of its C test.

Floating outputs must satisfy `|native - comparator| <= 1e-12 + 1e-12 * |comparator|`.
Indices, folds, strings and refusal codes must match exactly. The receipt also
reports bitwise identity. If a catalog ID is missing from the C ABI manifest,
the runner's `n4m_method_find` refusal is recorded with the owner API that the
catalog declares.

```sh
REVISION=$(git rev-parse HEAD)
B="$PWD/build/dev-release"
cmake --preset dev-release -DN4M_BUILD_BENCH=ON -DN4M_BUILD_GIT_REVISION="$REVISION"
cmake --build --preset dev-release --target n4m_standalone_role_runner
LIBRARY=$(realpath "$B/cpp/src/libn4m.so")
LIBRARY_SHA256=$(sha256sum "$LIBRARY" | cut -d ' ' -f 1)
python -m benchmarks.cross_binding.run_standalone_originals \
  --handoff standalone-originals.json --library "$LIBRARY" \
  --runner "$B/bench/cpp/n4m_standalone_role_runner" --revision "$REVISION" \
  --all-roles --out "$OUT"
python -m benchmarks.cross_binding.project_standalone_originals "$OUT" \
  --revision "$REVISION" --library-sha256 "$LIBRARY_SHA256"
```

The projector re-hashes every archived array. It
recomputes every comparison from the archive and checks the single candidate
identity. Then it writes `standalone-originals-projection-v1.json` with one
row per catalog ID.

Use the method map from `catalog-execution-v1.json` as the handoff, restricted
to the tracked original methods you need to exercise through their owning
tests. Use `--all-roles` to also execute the same fixture as the generic
binding campaign. Put the verified receipt and its arrays under
`standalone-native/` in the native evidence directory. The catalog pairs a
binding result with C++ when the fixture and case identities match and the
standalone result exactly reproduces the portable fixture for the required
operations. The native versus independent-reference comparison retains its
own outcome and tolerance.

The same runner fills the C++ operand of archived n4a diagnostic recipes.
Use `run_cpp_pipeline_reference --kind diagnostics --cpp-role-runner
"$B/bench/cpp/n4m_standalone_role_runner"` with the staged preview and its
canonical-reference composition. For the raw spectra procedures, the
pipeline restores the archived feature matrix and method parameters. The
runner executes the public `n4m_procedure_run` call and returns the named
fields with the archived shapes. The C++ archive is reopened and rerun before
the comparison enters the stage.

The same command uses `n4m_spectral_estimator_probe` for correlation tests,
linear SHAP, exact factor association, PCA reference QC, PERMANOVA, PLS
diagnostics and monitoring, and variance components. The probe receives the
archived target or target-domain matrix when the operation uses it. When
C++ is the selected reference, any alternative-library row is recomputed on
the corresponding typed fields of the C++ result.

## DAG results of REFIT-only paired-role diagnostics

Stage the original results-only archives with
`python -m benchmarks.cross_binding.paired_procedure_results --primary PRIMARY
--out OUTPUT --core-sdk CORE_JS --dag-sdk DAG_WASM_DIRECTORY
--host BINDING=RECEIPT_JSON`. Repeat `--host` for `r`, `js_wasm`,
`rust_dynamic` and `rust_linked`. The primary directory contains the Methods
comparison indexes and the original `python-binding.n4a` files. Each host
receipt is the producer's `evidence.json` beside its `archives/` directory.

Core verifies the container and calls the DAG record validator. The intake
matches the raw dataset and recipe identities, the REFIT method and sample
order, and the controller version to the measured host receipt. It copies the
archive bytes unchanged and writes `procedure-results.json` with the related
primary archive SHA-256, host archive SHA-256 and receipt provenance. Rust
linkage and cold reproduction are producer receipt facts. The index supplies
archive links for inspection. Scientific comparison and release coverage use
their own numerical receipts.
