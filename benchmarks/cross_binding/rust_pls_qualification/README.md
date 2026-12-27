# Rust Core pipeline qualification

The probe runs the Core Rust role pipeline against matched Python SDK
operands. The loaded Methods manifest identifies the predicting regressor or
classifier. The comparison covers the final calibration fit and ordered
held-out predictions for each target or class. The source recipe supplies
learner parameters, multiblock boundaries, feature groups and calibration
sidecars. A fresh replay of the archived Python recipe recaptures the final
estimator's weights when it used sample influence.

Build against Core's exclusive Methods runtime. Set `N4A_CORE_REVISION` to
the compiled Core revision and select one feature per executable.
Use the exact Methods library recorded in the Python SDK archive. For a
linked Linux executable, set `N4M_LIB_DIR` and `N4M_RUNTIME_RPATH` to the
directory of that library and select `--no-default-features --features
methods-linked`. For OpenMP variants, use the Python operand's recorded
thread count.

The candidate lock uses local patches for the matching Core, DAG-ML and Methods
owner checkouts. Pass the patches through Cargo's `--config` option. Resolve
the lock against registry packages once those owner versions are published.

```bash
harness=benchmarks/cross_binding/rust_pls_qualification
cargo build --locked --manifest-path "$harness/Cargo.toml"
examiner="$harness/target/debug/n4m-rust-pls-qualification"
"$examiner" "$source_archive" "$methods_library" "$methods_revision" > "$raw_rust_output"
python -m benchmarks.cross_binding.rust_pls_qualification.collect_rust \
    --source "$source_archive" --rust-output "$raw_rust_output" \
    --rust-executable "$examiner" --native-library "$methods_library" \
    --core-sdk "$core_js" --node "$node" --output "$new_output_directory"
```

The host verifies the input archive using Core, runs fit and predict and
verifies an in-memory round trip of fitted state. Methods that retain
calibration rows opt in to memory-only replay. The collector verifies
effective matrices and named fit inputs, seals a results-only Rust archive
and reopens it through Core.

Use the `rust_linked_predictions` family of
[`run_sdk_gap_campaign`](../../../parity/SCIENTIFIC_QUALIFICATION.md#closing-matrix-gaps-in-batches)
for linked portable cases. Its underlying `replay_preview` runner can also
repeat the unsuccessful cases listed in a prior summary with `--retry-from`.
Weighted cases use the Python SDK revision and Methods library recorded in
the archive.

## Matched classifiers

The same executable and collector accept a classification operand
(`python-<profile>.n4a`) from `run_matched_classification_routes`. Its recipe
has the `python-sdk-classification-v1` profile and one owner `n4m.roles`
classifier. The host admits the method when the native manifest declares a
label-predicting classifier with no required fit input besides the labels.
It fits the archived class codes with `RoleTarget::ClassIds` and requires the
fitted class ids `0..k-1`. It returns the labels by archived class name and
each per-class field that the manifest exposes, through
`pipeline().decision_function` and `pipeline().predict_proba`. Restoring the
fitted envelope must give identical outputs. The collector checks the Python
worker's binary64 input fingerprints and compares each field with the same
field of the operand at `1e-12`, with labels exact.

For already staged classifier cases, run
`python -m benchmarks.cross_binding.run_rust_classifier_archives` with the
preview, the exact libn4m, both qualification executables and the catalog method
IDs. Build both executables with the recorded Core revision. This batch checks
the effective input hashes against the sealed C++ SDK run on the same dataset
and replays the calibration fit and ordered held-out predictions in a fresh
process before it attaches each archive. The scientific reference is the one
selected by the case. Class labels and each available observation are compared
separately.

For fresh fixture qualification, `run_anchored_classification_bindings`
passes a separate JSON recipe to the executable's `--classification-recipe`
entry point. It runs each declared calibration fold and the final held-out
prediction through `N4mRolePipeline`. The receipt identifies the recipe,
the loaded Methods library, the Core revision and the linkage. Pass the
linked and dynamic executables separately to the Python runner.

The optional `qualify-folds` executable trains each splitter recipe with the
Core `run_pipeline` entry point and reports the folds of the run. Build it with `--features split-pipeline --bin qualify-folds`
and the selected Methods linkage, against a Core that exposes that entry
point. `run_anchored_rust_folds` supplies the exact current WASM fixture
plans and writes one JSON recipe and result per splitter fixture and linkage.

## Matched spectral transforms

The same executable runs the transforms of the
[matched spectral transform cohort](../../../parity/SCIENTIFIC_QUALIFICATION.md#matched-spectral-transforms-across-c-python-and-core-wasm).
Its source is that cohort's portable Python SDK archive
(`python-binding-dev-release.n4a`). A source recipe of one `n4m.roles` step
followed by `qualification_capture_spectra` selects the transform profile.
The manifest of the loaded library must declare the method a transformer
that accepts every archived parameter. The output must also keep the input
axis, by one of three bases. Either the manifest declares `column_aligned`,
or the step is the AOM bank of identity and centred first difference, or it
is a paired transfer. These are the rules of the Core WASM archived route.
The Rust recipe is the owner transform followed by the terminal Ridge learner
of the Core WASM route. Core requires a terminal learner.
`N4mRolePipeline::pipeline().transform` returns that learner's input, so the
learner never reaches the compared spectra. The host checks that the
transform is the only transformer and keeps the input width. It also checks
that calibration and held-out rows share one finite feature axis. The
archived output must be held-out spectra on that axis. The host returns typed
spectra with the held-out sample IDs, axis and axis unit.

```bash
python -m benchmarks.cross_binding.rust_pls_qualification.collect_rust_transforms \
    --evidence "$matched_transform_output" --rust-executable "$examiner" \
    --native-library "$methods_library" --revision "$methods_revision" \
    --core-sdk "$core_js" --node "$node" --output "$new_output_directory"
```

Set `PYTHONPATH` to the repository root and `bindings/python/src`, as for
the transform runner. Pass `--linkage linked` with the linked executable.
The collector runs every case and checks the source archive,
dataset, exact library bytes and revision, and the binary64 fit and
held-out inputs of each comparator. It writes the Rust archives with the source
`dataset.json` bytes and reopens each archive through Core. Each case has three
comparisons. The first, against the portable standalone C++ operand, must be
exact, because the same library bytes run the same owner kernel. The second,
against the live third-party function, uses `rtol=1e-10, atol=1e-11`. The third
compares the binary32 Python SDK spectra exactly with the Rust spectra rounded to
binary32. `summary.json` records counts, maximum errors and omissions.

## Archived Python SDK spectra

The same executable and collector replay the archived Python SDK spectra
cases (`python-binding.n4a`) of a staged qualification preview. These are the
cases that the Core WASM route replays with `run_archived_wasm_transforms`.

```bash
python -m benchmarks.cross_binding.rust_pls_qualification.collect_rust_transforms \
    --preview "$staged_preview_evidence_root" --rust-executable "$examiner" \
    --native-library "$methods_library" --revision "$methods_revision" \
    --core-sdk "$core_js" --node "$node" --linkage dynamic \
    --output "$new_output_directory" [--method "$catalog_id" ...]
```

The collector first runs `"$examiner" --manifest "$methods_library"
"$methods_revision"`. This prints the native manifest of the attested
library with the same loaded-library receipt. The collector plans each case
with that manifest and the `plan` function of the WASM route. The plan checks
the role class, method, parameters, required fit inputs and same-axis basis.
The host checks the same rules independently. Its recipe must equal the
planned owner method, parameters and terminal learner.

The host fits the archived binary32 spectra. The targets are the archived
responses rounded to binary32. Without stored responses, the host uses the
row-ordinal target `[[0], [1], …]` that the Python SDK keeps for
bookkeeping. A paired transfer
(`qualification_paired_calibration`) also fits `target_domain` spectra. They
are reordered to the calibration order through `source_sample_ids`. The
pairing must be one-to-one and on the archived axis and unit, with distinct
target IDs and binary32 values. The receipt records the effective binary64
input digests, including `x_target`. It also records `calibration_target`
(`archived_binary32` or `row_ordinal`) and `spectra_axis_basis`. These
archives have no build profile. The host accepts them as `dev-release` only
when the archive records the exact library bytes and revision it loaded. The
receipt notes this inference in `build_profile_source`.

The collector checks the source identities, linkage attestation, planned
recipe, effective inputs and exact fitted-state replay. It rounds the Rust
spectra to binary32. They must then equal the archived spectra exactly, on
the same sample IDs, axis and unit. The receipt also records the unrounded
difference. Each Rust run is sealed with the source `dataset.json` bytes and
verified with `verify_host_receipt`, as an attachable host receipt of the
source archive. Planned cases that the host refuses or that fail
verification are listed in `execution_errors`. Cases outside the route keep
their gap name from the WASM route in `not_run`. When a role recipe exists,
the host also runs them and `observed_refusal` holds its error. If the host
runs a case that the plan refused, the collector stops. Run it once per
linkage (`--linkage linked` with the linked executable). The command exits
with status 1 on any execution error or comparison failure.

Every Rust receipt records the `libn4m` files mapped in `/proc/self/maps`.
The linked mode requires the requested image before and after the pipeline.
The dynamic mode starts without a Methods mapping and loads the one
byte-attested snapshot prepared by Core.

## Archived named-axis spectra

`--named-axis` adds the strict archived named-axis profile
(`archived-python-sdk-named-axis-spectra-v1`) of `run_archived_wasm_transforms`
to the archived Python SDK spectra route. It applies to methods whose only
extra required fit input is `axis` (resampler, axis unit conversion, splice
correction). The collector passes the flag to the shared `plan` and to the
host. Without it, these methods keep their `unsupported_fit_input_profile`
gap and the host keeps its named fit-input refusal.

The host side of the profile is `src/named_axis.rs`. It fits the archive's
calibration spectra through Core's typed
`N4mRolePipeline::fit_spectra` with the declared axis and unit. It
transforms the held-out spectra with `transform_spectra`, so the output axis
and unit are the ones that the fitted Methods state publishes. The receipt
records `input_profile`, the `axis` fit input, the binary64 digests of the
inputs and the axis, and Core's per-step `axis_steps`. Each step must carry
`fit_axis_verified`. A restore of the fitted envelope must give the same
spectra, axis and unit. The collector compares the Rust axis exactly with
the archived `raw_fitted_axis`, or with the archived axis when the source
records none, and seals the run as an attachable host receipt.

The sealed archive holds the pipeline and its results only. The collector
then cold-verifies it in fresh processes: `"$examiner" --replay SEALED_N4A
LIBN4M REVISION` refits the stored recipe on the stored dataset. It uses the
same declared axis and unit, and the library and revision that the receipt
records. The spectra, axis, unit, axis provenance and fitted-envelope digest
must equal the sealed result exactly. Pass `--cold-executable OTHER_LINKAGE
OTHER_EXECUTABLE` so that the other linkage also refits every archive. This
check verifies a sealed receipt. A standalone rerun is not a receipt.

```bash
python -m benchmarks.cross_binding.rust_pls_qualification.collect_rust_transforms \
    --preview "$staged_preview_evidence_root" --rust-executable "$examiner" \
    --native-library "$methods_library" --revision "$methods_revision" \
    --core-sdk "$core_js" --node "$node" --linkage dynamic --named-axis \
    --cold-executable linked "$linked_examiner" --output "$new_output_directory"
```

Stage the receipts of both linkages with the Core WASM ones in one
`stage_spectral_sdk_preview --spectral-host-replays` run. The stager checks
a named Rust receipt with the shared `verify_named_axis_run`, then with the
Rust runtime and linkage checks.
