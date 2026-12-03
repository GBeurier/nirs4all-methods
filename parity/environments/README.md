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

For live SHAP scientific witnesses, also install `parity/environments/shap-references.lock` alongside either Python base lock used by the cross-binding or nightly qualification workflow.

For the full R inventory, run the installer with R 4.3.3. It uses Bioconductor
3.18 for `mixOmics` and `ropls` and verifies the declared packages' versions.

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
