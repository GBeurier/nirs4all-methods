# Rust Core regression route qualification

This probe runs Core v0.5.0's published Rust role pipeline against a Python SDK regression operand from the matched route qualification. It admits a method from the native manifest of the loaded library: the method must be a predicting regressor that requires no fit input besides X and y. The source recipe must contain only the KFold step and the owner `n4m.roles` learner, without row weights, a target domain or a missing-value policy. It checks full calibration fitting and ordered held-out prediction for every target column. The Rust role recipe contains the native learner, and Python's KFold scheduling is outside the comparison scope.

Build with a clean dependency lock and point both measurements at the same frozen Methods library. The source archive must be the portable binding operand (`python-dev-release.n4a`) or a build-variant operand (`python-<profile>.n4a`) produced by the matched Python runner, and the library must be the one that produced that operand. The collector requires its final-estimator input hashes and engine receipt. For OpenMP variants, set the same `OMP_NUM_THREADS` that the Python operand requested (`openmp_requested_threads` in its runtime). The Rust receipt does not record it.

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

The Rust host verifies the input archive using Core, loads Methods via the dynamic Rust binding, runs fit and predict, and verifies in-memory fitted-state export/import. LW-PLS, kernel PLS and GPR-PLS declare `retains_training_rows` and keep their calibration rows in the fitted state. Their in-memory replay therefore permits training rows, and the receipt records `fitted_state_training_rows_exported_in_memory`. The collector checks both archive and effective matrix fingerprints, exact Methods build bytes, ordered sample IDs and predictions. It seals a results-only Rust archive and reopens it using Core. The Python archive remains an external comparator identified by its hash.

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
the transform runner. The collector runs every case and checks the source archive,
dataset, exact library bytes and revision, and the binary64 fit and
held-out inputs of each comparator. It writes the Rust archives with the source
`dataset.json` bytes and reopens each archive through Core. Each case has three
comparisons. The first, against the portable standalone C++ operand, must be
exact, because the same library bytes run the same owner kernel. The second,
against the live third-party function, uses `rtol=1e-10, atol=1e-11`. The third
compares the binary32 Python SDK spectra exactly with the Rust spectra rounded to
binary32. `summary.json` records counts, maximum errors and omissions.

Every Rust receipt records the `libn4m` files mapped in `/proc/self/maps`. It
requires none before `n4m::configure_library` and only the requested file
after the run. This shows dynamic loading. The published Core crates 0.5.0,
0.6.1 and 0.7.0 depend on `n4m` with `features = ["dynamic"]`. The linked
code of `n4m` compiles only without that feature, so a Core role pipeline
cannot use the linked binding. Standalone linked binding tests are controls,
not Core SDK routes.
