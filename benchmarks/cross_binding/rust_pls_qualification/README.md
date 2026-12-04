# Rust Core PLS route qualification

This probe runs Core v0.5.0's published Rust role pipeline against the portable Python SDK PLS operand from the matched route qualification. It checks full calibration fitting and ordered held-out prediction. The Rust role recipe contains the native learner, and Python's KFold scheduling is outside the comparison scope.

Build with a clean dependency lock and point both measurements at the same frozen Methods library. The source archive must be the portable binding operand produced by the matched Python runner. The collector requires its final-estimator input hashes and engine receipt.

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

The Rust host verifies the input archive using Core, loads Methods via the dynamic Rust binding, runs fit and predict, and verifies in-memory fitted-state export/import. The collector checks both archive and effective matrix fingerprints, exact Methods build bytes, ordered sample IDs and predictions. It seals a results-only Rust archive and reopens it using Core. The Python archive remains an external comparator identified by its hash.
