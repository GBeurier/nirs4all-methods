# Reproduce the portable stack profiles

Use clean Methods and DAG-ML checkouts that contain the stack hosts and their
qualification scripts. The producer runs the compiled Methods CPU baseline
through a standalone C++ role worker and through Python, R, Octave, linked
Rust and dynamic Rust. The producer runs the Methods WASM
baseline through Node. It compares all ten default Linear Ridge views, the
explicit tall and wide identity/detrend profiles, and all six default
MomentStack bases for single and joint responses. The raw receipts retain
fold IDs, candidate decisions, base predictions, OOF calibration and held-out
predictions. Independent NumPy/SciPy/scikit-learn controls accompany the
Linear Ridge profiles. MomentStack compares with the live public native
Methods estimator, with a refusal check for reordered joint responses.
These profiles cover positive fitted penalties. Unrestricted grids, CUDA,
and singular or zero-penalty meta fits require separate qualification.

Use a Python 3.11+ virtual environment with NumPy, SciPy, scikit-learn,
PyYAML and maturin, plus Node, Emscripten, wasm-bindgen matching the DAG lock,
Rust, R with jsonlite, and Octave with mkoctfile. The following commands use
Linux ELF artifacts. `WORK` is a new absolute scratch directory.

```sh
# In Methods. Activate the Emscripten SDK before the WASM preset.
cmake --preset dev-release -DN4M_BUILD_GIT_REVISION="$(git rev-parse HEAD)"
cmake --build --preset dev-release --parallel 6 --target n4m_cli n4m_qualify_stack_role_fit
cmake --preset emscripten -DN4M_BUILD_GIT_REVISION="$(git rev-parse HEAD)"
cmake --build --preset emscripten --parallel 6 --target n4m_wasm
npm --prefix bindings/js ci
npm --prefix bindings/js run build
npm --prefix bindings/js run stage:wasm
export N4M_INCLUDE_DIR="$PWD/cpp/include"
export N4M_GENERATED_DIR="$PWD/build/dev-release/generated"
export N4M_LIB_DIR="$PWD/build/dev-release/cpp/src"
export N4M_RUNTIME_RPATH="$N4M_LIB_DIR"
export LD_LIBRARY_PATH="$N4M_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/bindings/python/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK/r-library" "$WORK/r-source"
cp -a bindings/r/n4m/. "$WORK/r-source/"
N4M_R_LINK_PREBUILT=1 R CMD INSTALL -l "$WORK/r-library" "$WORK/r-source"
octave-cli --quiet --norc --eval "addpath('$PWD/bindings/matlab'); build_mex({'n4m_role_pipeline_mex','n4m_procedure_mex'});"
cargo build --locked -p n4m --example qualify_stack_role_fit --target-dir "$WORK/rust-linked"
cargo build --locked -p n4m --example qualify_stack_role_fit --no-default-features --features dynamic --target-dir "$WORK/rust-dynamic"
```

```sh
# In DAG-ML. Install the wheel into the active qualification environment.
export CARGO_TARGET_DIR="$WORK/dag-target"
cargo build --locked -p dag-ml-cli --bin dag-ml-cli
maturin build --locked --manifest-path crates/dag-ml-py/Cargo.toml --out "$WORK/wheels"
python -m pip install --no-deps "$WORK"/wheels/dag_ml-*.whl
cargo build --locked --release -p dag-ml-wasm --target wasm32-unknown-unknown
wasm-bindgen --target nodejs --out-dir "$WORK/dag-wasm" "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/dag_ml_wasm.wasm"
cp bindings/js/n4m_controller.mjs "$WORK/dag-wasm/"
printf '{"type":"commonjs"}\n' > "$WORK/dag-wasm/package.json"
```

```sh
# In Methods, with DAG pointing to the checkout built above.
python scripts/qualify_stack_hosts.py \
  --dag "$DAG" --cli "$WORK/dag-target/debug/dag-ml-cli" \
  --dag-wasm "$WORK/dag-wasm" --methods-wasm bindings/js/dist \
  --native "$N4M_LIB_DIR/libn4m.so" --r-library "$WORK/r-library" \
  --cpp-worker build/dev-release/cpp/cli/n4m_qualify_stack_role_fit \
  --octave-package bindings/matlab \
  --rust-linked "$WORK/rust-linked/debug/examples/qualify_stack_role_fit" \
  --rust-dynamic "$WORK/rust-dynamic/debug/examples/qualify_stack_role_fit" \
  --out "$WORK/receipts"
```

The producer copies the executables and binding runtimes into the receipt
folder, hashes the retained artifacts and records the paired source revisions,
commands and exit codes. A successful run writes `stack-receipts.json`. If a
host fails, its original output and exit remain in `logs/` and `commands.json`.

When qualification-only commits sit above a runtime source revision, pass
`--methods-build-source` and `--dag-build-source` with the full build commits.
The producer checks the Methods ELF stamp and keeps the separate qualification
source revisions. The DAG build source is supplied by the release build owner.

## Verify a captured receipt

Keep the raw files, command logs and runtime artifacts alongside
`stack-receipts.json`. The verifier accepts a relocated receipt directory
and rebuilds the numerical conclusions from raw observations using the DAG
oracle checkout used for collection. Supply the intended runtime revisions and
Methods ELF SHA-256 from the release build.

```sh
python -m benchmarks.cross_binding.qualify_portable_stacks \
  "$WORK/receipts/stack-receipts.json" --dag "$DAG" \
  --methods-revision "$METHODS_RUNTIME_REVISION" \
  --dag-revision "$DAG_RUNTIME_REVISION" --native-sha256 "$METHODS_ELF_SHA256"
```

The report contains all five profiles with seven routes apiece and records
the native comparison for each profile. The joint-response profile verifies
the recorded refusal for reversed response IDs. Conda-managed R and Octave
require an activated environment so their standard libraries resolve.

## Results-only Python SDK archives

Use the SDK environment and Core JavaScript module from the pipeline evidence
collector. `nirs4all.run` computes the SDK validation and held-out predictions,
with the standalone public Methods estimator as a matching control. The
optional `--joint-moment` profile preserves both response columns.

```sh
python -m benchmarks.cross_binding.run_stack_sdk_qualification \
  --core-sdk "$CORE_JS" --out "$WORK/sdk-results"
python -m benchmarks.cross_binding.run_stack_sdk_qualification \
  --core-sdk "$CORE_JS" --out "$WORK/sdk-joint-results" --joint-moment
python -m benchmarks.cross_binding.run_stack_sdk_qualification \
  --core-sdk "$CORE_JS" --replay path/to/python-binding.n4a
```

The collector seals the dataset, complete recipe, run metadata and results
with Core. Verification requires exactly those four artifact types and their
manifest. Replay refits the recipe from the archived inputs and compares the
saved result. These are SDK execution receipts for ordinary DAG-ML host fits.
The catalogue displays held-out RMSE and the maximum prediction differences
across both partitions and all responses. The browser plots the first held-out
response. Each archive retains the full out-of-fold and held-out arrays and
the ordered response IDs. Use the Python replay command above to refit these
particular SDK recipes.

Pass the collector's single-response and joint-response output directories to
`benchmarks.cross_binding.stage_spectral_sdk_preview` with `--stack-recorded`
for each directory. It verifies the datasets, the paired routes, response
axes, scores and numerical differences before publishing the comparison rows.
