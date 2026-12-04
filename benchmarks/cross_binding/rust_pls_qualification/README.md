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

## Matched spectral transforms

The same executable runs the ten transforms of the
[matched spectral transform cohort](../../../parity/SCIENTIFIC_QUALIFICATION.md#matched-spectral-transforms-across-c-python-and-core-wasm).
Its source is that cohort's portable Python SDK archive
(`python-binding-dev-release.n4a`). The Rust recipe is the owner transform
followed by the terminal Ridge learner of the Core WASM route. Core requires
a terminal learner. `N4mRolePipeline::pipeline().transform` returns that
learner's input, so the learner never reaches the compared spectra. The host
checks that the transform is the only transformer and keeps the input width.
It also checks that calibration and held-out rows share one feature axis. It
returns typed spectra with the held-out sample IDs, axis and axis unit.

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

Every Rust receipt records the `libn4m` files mapped in `/proc/self/maps`.
The linked mode requires the requested image before and after the pipeline.
The dynamic mode starts without a Methods mapping and loads the one
byte-attested snapshot prepared by Core.
