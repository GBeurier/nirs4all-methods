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

The suite compares with published Python, R and JavaScript packages. With `N4M_REQUIRE_REFERENCES=1` a skipped test is a failure, so a missing package cannot
hide a comparison. GitHub Actions runs the suite this way on each push, in the job
`python-references` of `.github/workflows/ci.yml`, which is also the complete recipe.

```bash
python3.12 -m venv .venv-tests && . .venv-tests/bin/activate
python -m pip install --require-hashes -r parity/environments/python-tests.lock
python -m pip install --target ./build/hdbscan-reference -r parity/environments/hdbscan-references.lock
Rscript --vanilla parity/environments/registry-r-v1.R pls prospectr twinning MBAnalysis ropls caret klaR
cmake --preset analysis-all && cmake --build --preset analysis-all --target n4m_c n4m_fit_witness --parallel
export N4M_REQUIRE_REFERENCES=1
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

## Evidence tests on GitHub Actions

Run from the checkout root. The root pytest configuration imports the
binding suite's skip policy. With `N4M_REQUIRE_REFERENCES=1`, a skip
during collection, setup or execution fails the run.

| Job | Tests |
| --- | --- |
| `ci.yml` / `python-references` | Python binding tests, scripts, catalog and CPU parity tests |
| `ci.yml` / `evidence` | Campaign, large-data tests and every cross-binding reference case |
| `docs.yml` / `science` | Documentation generators and comparisons against the imported study |
| `docs.yml` / `build` | Browser checks on the assembled HTML site |

The [CI workflow](https://github.com/GBeurier/nirs4all-methods/blob/main/.github/workflows/ci.yml)
sets up Python 3.12 and the individual Python 3.11 profiles. Follow
[scientific qualification](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md)
for reference packages, authors' sources, R libraries and Octave.
Use one numerical thread per process. Set `PYTHONPATH` to include the root,
`bindings/python/src` and the downloaded author sources. Set
`N4M_R_LIBS` to the directory containing the R binding. Set
`N4M_QUALIFICATION_ENVS` to the reference directory. The environment
installers export the interpreter paths through `GITHUB_ENV`.

```bash
export N4M_REQUIRE_REFERENCES=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake --preset analysis-all
cmake --build --preset analysis-all --parallel 4 --target n4m_c n4m_fit_witness \
  n4m_donor_bench n4m_standalone_role_runner n4m_spectral_estimator_probe \
  n4m_diagnostics_live_native n4m_qualify_predict
export N4M_LIB_PATH="$PWD/build/analysis-all/cpp/src/libn4m.so"
export PLS4ALL_LIB_PATH="$N4M_LIB_PATH"
export N4M_STANDALONE_RUNNER="$PWD/build/analysis-all/bench/cpp/n4m_standalone_role_runner"
export N4M_DONOR_BENCH="$PWD/build/analysis-all/bench/cpp/n4m_donor_bench"
python -m pytest -q -rfE scripts/tests catalog/tests parity --ignore=parity/cuda
"$CAMPAIGN_PYTHON" -m pytest -q -rfE benchmarks/campaign
python -m benchmarks.cross_binding.run_tests
```

The cross-binding command collects the folder once. Each case runs with its
declared Python and R versions. Use the same environments to rerun an
individual case with `python -m pytest`. Only the SDK campaign needs the
installed SDK packages.

## Checks outside GitHub Actions

Run these checks before a release. Keep their results with the release evidence.

| Check | Command | Reason |
| --- | --- | --- |
| CUDA kernels | `N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so python -m pytest parity/cuda -q` | Needs an NVIDIA card |
| Large-input speed | `python benchmarks/campaign/large_data/measure.py --out "$out/large-data.json" --sizes 5000x200 200x2000 --limit 20 --jobs 2` | Needs a dedicated measurement host |
| Full CLI and SDK campaign | [Campaign commands](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/campaign/README.md) | Needs the complete fixture archive, five host packages and reference runtimes |

For a focused check of the scikit-learn wrappers, run
`bindings/python/scripts/sklearn_parity_gate.sh`.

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

Use the documentation dependencies and the native library above. The
browser suite reads `docs/_build/html` or `N4M_COMPARISON_SITE`.

```bash
python -m pip install -r docs/requirements.txt pytest pyyaml ruff playwright
python -m playwright install chromium
python docs/_extras/build_methods.py --strict --no-bench
git diff --exit-code -- docs/methods
python -m pytest -q -rfE docs/_extras
bash scripts/stage_comparison_ui.sh
python -m sphinx -W -b html docs docs/_build/html --keep-going
python -m pytest -q -rfE benchmarks/cross_binding/browser
```

After a complete campaign, `scripts/refresh_docs.sh "$destination"` imports
and checks its results. Review the method pages, comparisons and registered
differences before approving publication.
