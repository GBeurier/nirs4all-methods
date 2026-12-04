# Reproduce the portable stack profiles

Use clean Methods and DAG-ML checkouts that contain the stack hosts and their
qualification scripts. The producer runs the compiled Methods CPU baseline
through Python, R, Octave, linked Rust and dynamic Rust, and the Methods WASM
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
cmake --build --preset dev-release --parallel 6 --target n4m_cli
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
  --octave-package bindings/matlab \
  --rust-linked "$WORK/rust-linked/debug/examples/qualify_stack_role_fit" \
  --rust-dynamic "$WORK/rust-dynamic/debug/examples/qualify_stack_role_fit" \
  --out "$WORK/receipts"
```

The producer copies the executables and binding runtimes into the receipt
folder, hashes the retained artifacts and records the paired source revisions,
commands and exit codes. A successful run writes `stack-receipts.json`. If a
host fails, its original output and exit remain in `logs/` and `commands.json`.
