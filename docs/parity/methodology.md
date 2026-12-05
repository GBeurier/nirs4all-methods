# Parity methodology

Methods keeps three kinds of agreement evidence apart. A pass on one does not
stand in for another, and none of them is a single green/red switch.

| Evidence | Question | Where it runs |
| --- | --- | --- |
| [Fixture replay](#fixture-replay) | Does the code still reproduce frozen reference outputs? | `generate-fixtures --check` and `ctest` in the `parity-gate` workflow |
| [Reference comparison](#reference-comparison) | Does the native method agree with its one scientific reference? | CLI (`out-n4a`) and n4a (`in-n4a`) runs on the qualification matrix |
| [Binding conformance](#binding-conformance) | Do the language bindings agree with that reference? | Python, R, WASM, Octave and Rust, in both modes |

The [qualification methodology](../benchmarks/methodology.md) is the single
description of the two modes, the reference rule and how to read the tables.
This page covers fixtures, the contributor commands and the evidence limits.

## Fixture replay

JSON fixtures under `parity/fixtures` hold frozen outputs from pinned
reference implementations. The generator in `parity/python_generator` owns the
`synthetic_*_v1.json` files; the schema is `parity/schema/fixture_schema_v1.md`.
The `generate-fixtures` command requires exactly one of two flags, and `--out`
defaults to `parity/fixtures`:

| Flag | Effect |
| --- | --- |
| `--check` | Regenerates every fixture in memory and compares the bytes with the files in `--out`. Exit status 1 and a `FAIL:` line per missing or differing file. |
| `--regenerate` | Overwrites the fixtures and `manifest.json` in `--out`. Run it only when a fixture is meant to change; the diff is the review. |

### Fresh-clone path

No sibling checkout and no private path is needed. The pinned stack builds
fixtures that match the committed bytes:

```bash
cd parity/python_generator
python3.11 -m venv .venv && . .venv/bin/activate   # Python 3.10 to 3.12
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .               # keep the lock's versions
generate-fixtures --check
# OK: all 97 fixtures match the on-disk copies bit-for-bit
```

Three details decide whether this passes:

- **`--no-deps` is required.** The lock pins NumPy 1.26.4, SciPy 1.11.4 and
  scikit-learn 1.4.2, while the package metadata asks for `numpy>=2.0`.
  `pip install -r requirements-lock.txt -e .` cannot resolve. Installing
  `-e .` after the lock without `--no-deps` upgrades the pins to NumPy 2.4.6,
  SciPy 1.17.1 and scikit-learn 1.9.1, and `--check` then fails on 17 fixtures.
- **The install must be editable.** The generator locates `parity/fixtures`
  relative to its own source.
- **Use Python 3.10 to 3.12.** NumPy 1.26.4 has no wheel for 3.13 or later.
  CI uses 3.11 and sets `OPENBLAS_CORETYPE=HASWELL`, single-thread BLAS
  variables and `PYTHONHASHSEED=0`. The check also passed without them on the
  host used to verify this page, but bytes can depend on the BLAS build. If a
  mismatch appears only on one machine, set the CI variables first.

### What the check covers

`--check` compares the 97 generated payloads with their files. It does not
compare `manifest.json`, the fixtures that other generators write, or run any
C++. Eight producers return the committed JSON instead of recomputing it, so
for those the comparison passes by construction:

- `synthetic_pls_logistic_multiclass_v1` and `synthetic_lw_pls_local_window_v1`,
  frozen on purpose because their last bits depend on the BLAS build;
- the six AOM and POP fixtures with oracle-computed expected values, described
  next.

### Original AOM and POP methods

AOM and POP are original Methods operations, so portable n4m C++ is their
scientific reference. Six fixtures were produced once by the historical
nirs4all `bench/AOM_v0` oracle, which is not vendored:

- `synthetic_aom_strict_operators_v1`
- `synthetic_aom_extended_strict_operators_v1`
- `synthetic_aom_global_simpls_cv_v1`
- `synthetic_aom_global_simpls_sg_cv_v1`
- `synthetic_aom_global_simpls_fck_whittaker_cv_v1`
- `synthetic_aom_pop_simpls_covariance_cv_v1`

They stay frozen as provenance, and [tolerances](tolerances.md) keeps their
`bench-AOM_v0-*` rows. A clean clone keeps them as committed and needs no
oracle.

To regenerate those six from the oracle, point `PLS4ALL_AOM_BENCH_DIR` at a
directory that contains `aompls/selection.py`, or place the checkout at
`<parent of the repository>/nirs4all/bench/AOM_v0`. Without either, the
generator uses the committed JSON. The live-oracle path was not exercised
for this page because no checkout was available.

Two limits apply to the frozen files:

- No `ctest` case reads them. The C++ AOM tests are hand-written, for example
  `cpp/tests/test_aom_selection.cpp`. The only replay of the frozen files is
  `bindings/python/smoke_aom_pop.py`, which no workflow runs.
- The POP fixture predates a scoring correction. The oracle broadcast the
  PLS1 residuals across samples, and the C++ matched it until 2026-12-03,
  when POP validation RMSE began pairing each held-out prediction with its
  own target. The smoke script passes the three global-AOM fixtures and fails
  on the POP fixture at `selected_n_components`. That is consistent with the
  correction, but it was not bisected, and the fixture is left as frozen.

The validated evidence for these methods is analytic and separate from the
fixtures. The catalog profiles `global_aom_two_operator_selection_v1`
(`aom_pop.aom_pls`) and `pop_paired_single_target_v1` (`aom_pop.pop_pls`)
compare the selected operator, component count, held-out RMSE and refit
predictions with independent scikit-learn fits, within 1e-12 absolute and
1e-10 relative:

```bash
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" PYTHONPATH=bindings/python/src \
  python -m pytest bindings/python/tests/test_catalog_aom_profiles.py -k "global_aom or pop_pls" -q
```

## Reference comparison

Each method has one scientific reference, the same in both modes. An
independent implementation is preferred, with its callable, language and
version recorded. An original method, or one implemented from theory without
an independent implementation, uses portable n4m C++ as its reference and
keeps equation checks and invariants as scientific controls. The
[reference rule](../benchmarks/methodology.md#one-reference-per-method)
has the complete wording.

- The canonical external library for a method is the one selected in
  `benchmarks/parity_timing/registry.py`. Other libraries, such as scikit-learn,
  R `pls` or libPLS, are third parties compared with that reference. A
  divergence stays visible in their row.
- Another release of the chosen library is marked **Other version** and does
  not contribute to the reference delta.
- A **CLI** run (`out-n4a`) executes direct entry points, bindings, builds and
  independent libraries on matched inputs. An **n4a** run (`in-n4a`) has a
  nirs4all SDK execute the recipe, and its `.n4a` archive replays it. A native
  pass qualifies the measured operation. An n4a pass qualifies the SDK route
  for that case. See [CLI and n4a](../benchmarks/methodology.md#cli-and-n4a).
- The C++ fallback applies to the reference only. Bindings and builds are then
  compared with portable C++ for the same operation and mode.

## Binding conformance

A binding is compared with the method's scientific reference, or with
portable C++ when C++ is the reference. The card shows the Python, R, WASM,
Octave and Rust families in that order, with linked and dynamic Rust listed
separately where measured. External libraries are not bindings, so this gate
does not apply to them.

Octave means GNU Octave running the shared MATLAB/Octave package in
`bindings/matlab`. CI uses the Ubuntu 24.04 `apt` Octave, which provides the
built-in `jsondecode` the package needs. MATLAB uses the same source, but
its runtime checks are deferred until a license is available. No matrix cell
reports a MATLAB result. See `bindings/matlab/COMPAT.md`.

## Scopes, statuses and case links

A comparison cell is a summary of runs, and the status depends on the scope you
open. The [reading guide](../benchmarks/methodology.md#how-to-read-the-tables)
describes the controls.

| Status | Meaning |
| --- | --- |
| Green | In the Native matrix, agreement within the recorded tolerance on matched inputs. |
| Partially validated | A measured profile passes, and a reproduced numerical limit on a specific scenario is documented. The original threshold and the out-of-tolerance value stay visible. |
| Limited comparison | The comparison uses an alternative protocol or lacks a compatible acceptance rule. |
| Comparison pending | The selected mode has no matched C++ run. In n4a mode, a grey binding mark means the matched pipeline comparison is missing, even if a direct binding check passed. |
| Failed | A reproducible mismatch outside tolerance, retained in the aggregate verdict even when another measurement group is displayed. |

- **Scope** selects all runs, one test protocol, or one dataset and run.
- A catalog card's grid opens the matching comparison table, and **Full
  details** lists runs, thresholds, notes and library-to-library pairs.
- In the n4a table, a case links to its archived `.n4a` run and replay
  controls. In the CLI table, the run details give the comparator, versions
  and measurement boundary.

## Release rule

A release-quality run needs:

- `generate-fixtures --check` and `ctest` green in CI;
- binding conformance green for every shipped binding row;
- the reference comparison green or explicitly relaxed, with the documented
  limit recorded, for every shipped method;
- missing external references classified as `paper_only` or `not_available`,
  not hidden as infrastructure errors;
- [tolerances](tolerances.md) strong enough that a wide selector mask
  threshold reads as qualitative evidence, not exact agreement.

Release candidates are assembled with the
[scientific qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md).
