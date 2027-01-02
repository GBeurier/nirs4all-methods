# Development — Testing

Use these checks for changes to Methods, its bindings, the qualification
catalog or release packaging. See the [contribution guide](https://github.com/GBeurier/nirs4all-methods/blob/main/CONTRIBUTING.md).

## Core C++ tests

```bash
cmake --preset dev-release
cmake --build --preset dev-release --parallel
ctest --preset dev-release --output-on-failure
```

## Fixture determinism

```bash
cd parity/python_generator
python3.11 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-lock.txt -e . mpmath==1.3.0
export OPENBLAS_CORETYPE=HASWELL PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
generate-fixtures --check --out ../fixtures
```

This needs no `AOM_v0` checkout. See the
[fixture replay notes](../parity/methodology.md#fixture-replay) for what the
check compares and which fixtures it returns unchanged.

## Lockfile

```bash
python -m benchmarks.parity_timing.lockfile --check
```

This command checks the reference inventory structurally. Execute the live
campaign to verify that the recorded reference environments resolve and run.

## Python binding tests

The suite compares with published Python, R and JavaScript packages. Install all of them:
with `N4M_REQUIRE_REFERENCES=1` a skipped test is a failure, so a missing package cannot
hide a comparison. GitHub Actions runs the suite this way on each push, in the job
`python-references` of `.github/workflows/ci.yml`, which is also the complete recipe.

```bash
python3.12 -m venv .venv-tests && . .venv-tests/bin/activate
python -m pip install --require-hashes -r parity/environments/python-tests.lock
python -m pip install --target ./build/hdbscan-reference -r parity/environments/hdbscan-references.lock
Rscript --vanilla parity/environments/registry-r-v1.R pls prospectr twinning MBAnalysis ropls caret klaR
cmake --preset analysis-all && cmake --build --preset analysis-all --target n4m_c n4m_fit_witness --parallel
N4M_LIB_PATH="$PWD/build/analysis-all/cpp/src/libn4m.so" \
N4M_NATIVE_FIT_WITNESS_LIBRARY="$PWD/build/analysis-all/cpp/tests/libn4m_fit_witness.so" \
N4M_HDBSCAN_REFERENCE_DIR="$PWD/build/hdbscan-reference" \
PYTHONPATH=bindings/python/src python -m pytest bindings/python/tests -q -rs
```

Without the variable, a test whose reference is absent is skipped and listed by `-rs`.
Two comparisons read recorded outputs, because their packages need NumPy 1: the stock
fANOVA and the published AOM chain. `parity/record_optional_references.py` records them
again. The change of `parity/environments/python-tests.in` is followed by
`uv pip compile --python-version 3.12 --generate-hashes`.

## Checks outside GitHub Actions

These need hardware or time that the runners do not have. Run them before a release and
keep the result with the release evidence.

| Check | Command | Why it is local |
| --- | --- | --- |
| CUDA kernels | `N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so python -m pytest parity/cuda -q` | needs an NVIDIA card |
| Speed on large data | `benchmarks/campaign/large_data/measure.py` | times on a shared runner mean nothing |
| Complete campaign | `benchmarks/campaign` with the five packages | several hours |

For a focused check of the scikit-learn wrappers, use the smaller parity suite.

```bash
bindings/python/scripts/sklearn_parity_gate.sh
```

## Cross-binding samples

Small reference-parity sample:

```bash
python benchmarks/cross_binding/orchestrator.py \
  --algorithms pls pcr --registry-cells --threads 1 \
  --libn4m-build blas-omp --n-runs 2 \
  --canonical-pls4all-only --reference-backends registry --live-reference-only \
  --timeout 180 --out-csv /tmp/n4m-cross-binding.csv --force
```

Test the numerical comparison rules separately.

```bash
PYTHONPATH=. \
python -m pytest benchmarks/cross_binding/tests/test_orchestrator_parity.py -q
```

Live smoke for the slower selection methods:

```bash
python benchmarks/cross_binding/orchestrator.py \
  --algorithms pcr iriv_select vissa_select bve_select pso_select \
  --registry-cells --threads 1 --libn4m-build blas-omp --n-runs 2 \
  --canonical-pls4all-only --reference-backends registry --live-reference-only \
  --timeout 900 --out-csv /tmp/n4m-slow-methods.csv --force
```

Use the [scientific qualification instructions](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md)
to provision these references and build release evidence.

For a supported R reference such as [weighted LW-PLS](../methods/lw_pls.md),
`benchmarks.cross_binding.run_r_matched_libraries measure` runs the pinned
package directly and through the R SDK, then replays the SDK archive in a
fresh process. Use `python -m benchmarks.cross_binding.stock_prediction_reference --help`
to stage those results beside the verified standalone and SDK C++ runs.
The staging command checks the calibration and held-out input digests before
emitting the catalog evidence.

Run `python -m benchmarks.cross_binding.run_core_wasm_diagnostic_charts --help`
for the Core WASM Preflight and Tree SHAP runner. It reads the sealed Python
SDK datasets, runs a results-only DAG pipeline and replays its `.n4a` archive
in a fresh Node process. Pass the independently verified native diagnostic
record to compare the resulting fields with standalone C++ and the selected
reference. Pass the resulting `comparison-receipts` directory as
`--diagnostic-procedure-hosts` to the SDK preview stager. The stager checks
the original DAG archive against the recipe, inputs and detailed results
before it adds the binding row.

Run `python -m benchmarks.cross_binding.run_octave_diagnostic_charts --help`
for the same Preflight and Tree SHAP scopes in GNU Octave. Set
`DAG_ML_OCTAVE` to the Octave executable and `DAG_ML_OCTAVE_METHODS_PATH` to
the Methods binding with the procedure, version and diagnostic statistics
MEX modules built against the same `libn4m`. Supply the DAG-ML checkout that
provides the signed Octave chart adapter. Use the same record staging
command for both hosts.

For `python -m benchmarks.cross_binding.run_rust_diagnostic_charts --help`,
build `benchmarks/cross_binding/qualification_drivers/rust_diagnostic_charts`
with `--no-default-features --features methods-dynamic` or
`--no-default-features --features methods-linked`. Use the Core and DAG-ML
revisions of the qualification and the same Methods library as the native
record. The runner checks which linkage the driver actually used and reopens
the sealed charts in a new Rust process.

Use the same chart runners with `--method diagnostics.explain.linear_shap`
or `--method diagnostics.explain.model_agnostic` for the SHAP cohorts. Linear
SHAP includes per-feature and grouped, multi-output cases. Model-agnostic
SHAP includes exact, kernel and seeded permutation runs. Bindings running
the same seed compare the standard errors as measured fields. Comparisons
against exact attributions use the recorded Monte Carlo tolerances.
The WASM controller needs a build with `explainModelSync` and the Octave
controller needs `n4m_model_agnostic_shap_mex`. Both reuse the public
Methods prediction callback and no fitted model is saved in the result.
For the additive case, the native hosts fit n4m Ridge on the stored
calibration rows. The independent Python pipeline fits scikit-learn Ridge
on the same rows with the same penalty. This comparison checks the
attributions and predictions within the archived field tolerances.

Run missing named-role diagnostics as a batch with
`python -m benchmarks.cross_binding.run_named_diagnostic_hosts --help`.
Supply the release matrix and its matching preview, with one `--method`
and `--route` per selected method and binding. The runner preserves target,
feature-axis and reference-domain operands from the archived scenarios.
A failed host leaves the other hosts' verified comparisons available and
sets a nonzero exit status. Re-run with a new `--out` and
`--reuse-hosts <previous-output>` to verify and reuse completed host records.
The WebAssembly PCA reference-QC chart compares the archived floating-point
fields within the same relative tolerance as the standalone comparison.
Integer fields must agree exactly, and the WebAssembly chart must reproduce
its own complete record on cold replay.
Use `run_diagnostic_refusal_hosts` for the expected invalid-argument
scenarios of loss normalization. Repeated `--route` flags restrict that
run to the required bindings. Attach both sets of records with
`--diagnostic-procedure-hosts`.

For AOM Screen/Refit and Staged Chain Campaign, use
`python -m benchmarks.cross_binding.run_staged_aom_hosts --help` with a
verified `collect_portable_aom` host build and a preview containing the
portable C++ campaign archives. The runner uses each archived DAG recipe,
including its calibration rows, folds, ordered stages and configuration.
It compares the retained candidates, screening and exact losses, winner and
held-out predictions, then reruns from the sealed recipes in fresh host
processes. Attach these records with `--prediction-host-replays` when
staging the SDK preview.

For affine stack compression, run
`python -m benchmarks.cross_binding.run_affine_stack_charts --help`. Supply
the preview with the C++ prediction archives, the Core WASM SDK and the
built Methods JS binding from the qualification. The signed DAG-ML adapter
runs the preset compression and predicts the same held-out rows. The Core
archive retains the recipe, coefficients, intercepts and predictions for
inspection. A fresh process replays that archive before the runner emits
comparison records for `--prediction-host-replays`.
For `--host rust-linked` and `--host rust-dynamic`, use the corresponding
`rust_diagnostic_charts` build and pass the same native Methods library used
for the C++ reference. Each Rust chart verifies the actual library linkage
and hashes its ordered input rows.
For `--host octave`, build `n4m_affine_predict_mex` alongside the procedure
and version MEX modules. The signed Octave controller reads the same
coefficient matrix and predicts through the native affine model API.

Run the same cases in R with
`python -m benchmarks.cross_binding.run_affine_stack_r --help` and the
matching `n4m` and `nirs4all` R packages on `R_LIBS`. The runner checks the
loaded Methods library and the ordered binary64 inputs received by
`nirs4all_run` and `nirs4all_predict`. It reads each sealed recipe back and
repeats the fit and prediction in a new R process before publishing records.

## Release preflight

```bash
scripts/bump_version.sh --check

library=build/dev-release/cpp/src/libn4m.so
scripts/regen_abi_snapshots.sh --check --lib "$library"

readelf -d "$library" \
  | grep -E 'SONAME|NEEDED|RPATH|RUNPATH'
```

The exported symbols must match the snapshots. If a new `n4m_*`
symbol is public, update `cpp/abi/expected_symbols_linux.txt` and explain
the ABI change in `docs/abi/changes_log.md`.

## Review the documentation locally

For a release archive build, set `EVIDENCE` to the directory containing the
qualified measurements and `SDK_ARCHIVES` to the verified pipeline directory.
Point Sphinx at the prediction record and the checked-out revision. The
builder loads the companion records from the same directory.

```bash
N4M_PIPELINE_EVIDENCE_ROOT="$SDK_ARCHIVES" \
N4M_PREDICT_EVIDENCE="$EVIDENCE/predict-evidence-v1.json" \
N4M_EVIDENCE_SHA="$(git rev-parse HEAD)" \
N4M_REQUIRE_RELEASE_EVIDENCE=1 \
python -m sphinx -W -b html docs docs/_build/html --keep-going
```

Open the built comparison and method pages and review the displayed
scenarios and validation results before approving publication.
