# Parity reference environments

Pinned, reproducible environments for the **external** reference libraries the
parity comparator checks n4m against (sklearn, ikpls, R `pls`/`ropls`/`mixOmics`,
Octave, …). Each external snapshot records the `env_id` + lock hash it was
generated in, so a verdict is never silently compared against a moving
dependency.

## Recipe layout

For live registry comparisons, install the pinned registry requirements
then the source-only selector reference using the registry Python environment.

```sh
python -m pip install -r parity/environments/env-py-registry-v1/requirements.lock
python -m pip install --no-deps -r parity/environments/env-py-registry-v1/source-references.lock
```

The Python suite has its own environment, `parity/environments/python-tests.lock` (Python 3.12, NumPy 2), described in [testing](../../docs/dev/testing.md).

For live SHAP scientific witnesses, also install `parity/environments/shap-references.lock` alongside either Python base lock used by the cross-binding or nightly qualification workflow.
For live ranking comparisons, install `parity/environments/ranking-references.lock` alongside the same base lock.
For the live witnesses of the spectra synthesis methods, install `parity/environments/synthesis-references.lock` with `--no-deps` alongside the same base lock.
The Friedman test and average-rank reference use NumPy 1.26.4 and SciPy 1.11.4.
When the main spectral runner uses other versions, set
`N4M_SCIPY_FITPACK_PYTHON` to the Python executable from the locked registry
environment. The receipt records the actual reference versions and includes
interpreter startup in the timing scope for subprocess calls.

The live HDBSCAN witness runs in a separate subprocess because it needs a
different NumPy and scikit-learn series. Install its reference lock in a
separate target directory, then set `N4M_HDBSCAN_REFERENCE_DIR` to that directory
when invoking the family evidence runner.

```sh
python -m pip install --target ./build/hdbscan-reference -r parity/environments/hdbscan-references.lock
export N4M_HDBSCAN_REFERENCE_DIR="$PWD/build/hdbscan-reference"
```

For the full R inventory, run the installer with R 4.3.3. It resolves CRAN
dependencies against the 2026-05-16 snapshot and uses Bioconductor 3.18
for `mixOmics` and `ropls`. It verifies versions and loads all declared
references. The nightly Conda environment supplies the R 4.3 recommended
packages and builds of `fs` and `curl` matched to its system libraries.

```sh
Rscript --vanilla parity/environments/registry-r-v1.R
```

Golden `n4m_self` snapshots use the in-repository libn4m through
`parity/generators/run.py`.

```
parity/environments/<env_id>/
  meta.yaml          # machine-readable descriptor (schema below)
  requirements.lock  # fully-pinned dependency set (python: pip-compile output;
                     # R: renv.lock; octave: pkg list) — the source of truth
  Dockerfile         # builds the env from requirements.lock (reproducible)
```

`<env_id>` convention: `env-<lang>-<framework>-<major.minor>`, e.g.
`env-py-sklearn-1.4`, `env-r-pls-2.8`, `env-octave-6.4`.

## `meta.yaml` schema

| field | meaning |
|-------|---------|
| `env_id` | unique id, matches the directory name |
| `language` | `python` \| `r` \| `octave` |
| `framework` | reference library this env pins (`scikit-learn`, `pls`, …) |
| `version` | the framework's pinned version |
| `lock_file` | path to the pinned lock (relative to this dir) |
| `description` | one line on what this env is for |
| `consumed_by` | the generator or comparison that uses the environment |

The lock hash referenced by snapshots is computed from `requirements.lock`.

## Adding a recipe

1. Create `parity/environments/<env_id>/` with the three files above.
2. Pin `requirements.lock` exactly (no ranges). For Python, `pip-compile`.
3. Fill `meta.yaml`.
4. Link it from the comparison profile that needs the environment.

### Live spectral references

Use Python 3.14 and `spectral-live-python.lock` for the separate spectral
reference process. The measured environment also used R 4.3.3 with
`mdatools` 0.15.0 and GNU Octave 10.3.0. Put `Rscript` and `octave-cli`
on `PATH`. Conda installations may need `OCTAVE_HOME` and their library path.
The live registry also loads [Octave Statistics 1.7.7](https://github.com/gnu-octave/statistics/releases/tag/release-1.7.7)
for the stock libPLS IRIV rank-sum test.

```sh
uv venv --python 3.14 .venv-spectral
uv pip sync --python .venv-spectral/bin/python parity/environments/spectral-live-python.lock
PYTHONPATH=bindings/python/src N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" \
PLS4ALL_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" OPENBLAS_NUM_THREADS=1 \
.venv-spectral/bin/python -m benchmarks.cross_binding.spectral_live_evidence --out /path/to/receipts
```

The runner writes `live-spectral-v1.json` and shared `arrays/` with the
generated inputs, direct C ABI, Python binding and reference outputs, runtime
versions, timings, and measured differences. Build the C++17 probe with
the same Linux CMake preset as the Python binding's library. Enable
`N4M_BUILD_BENCH` and build the `n4m_spectral_estimator_probe` target. The process exits 1 if any comparison is outside
tolerance or any case fails to execute or is unsupported. The family evidence runner accepts
`--live-spectral-python .venv-spectral/bin/python` to execute and merge these
cases alongside its existing receipts.
