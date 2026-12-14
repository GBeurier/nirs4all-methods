# Parity methodology

Methods is checked three ways: against frozen fixtures, against one scientific
reference per method, and across its language bindings. A pass on one does not
count for another. The [validation protocol](../benchmarks/protocol.md)
describes the CLI and n4a modes, the reference rule and how to read the tables.
This page covers the fixtures, the contributor commands and the status labels.

| Evidence | Question | Where it runs |
| --- | --- | --- |
| [Fixture replay](#fixture-replay) | Does the code still reproduce frozen reference outputs? | `generate-fixtures --check` and `ctest` in the `parity-gate` workflow |
| [Reference comparison](#reference-comparison-and-bindings) | Does the native method agree with its scientific reference? | CLI (`out-n4a`) and n4a (`in-n4a`) runs on the qualification matrix |
| [Binding conformance](#reference-comparison-and-bindings) | Do the bindings agree with that reference? | Python, R, WASM, Octave and Rust, in both modes |

## Fixture replay

JSON fixtures in `parity/fixtures` hold frozen outputs of pinned references.
The generator in `parity/python_generator` owns the `synthetic_*_v1.json`
files, and the schema is `parity/schema/fixture_schema_v1.md`.

```bash
cd parity/python_generator
python3.11 -m venv .venv && . .venv/bin/activate   # Python 3.10 or 3.11
python -m pip install -r requirements-lock.txt -e .
generate-fixtures --check
# OK: all 97 fixtures match the on-disk copies bit-for-bit
```

`--check` regenerates every fixture in memory and compares the bytes with the
files in `parity/fixtures`. It exits with status 1 and a `FAIL:` line per
missing or differing file. `--regenerate` overwrites the fixtures and
`manifest.json`; run it only when a fixture is meant to change, and review the
diff.

- The lock fixes the bytes. `pyproject.toml` admits newer NumPy, SciPy and
  scikit-learn too, but they change the last bits of some fixtures.
- The install must be editable, because the generator finds `parity/fixtures`
  relative to its own source.
- Use Python 3.10 or 3.11; both give 97/97. The lock also installs on 3.12,
  but there `--check` reports a different `synthetic_ga_pls_wrapper_v1`, and
  NumPy 1.26.4 has no wheel for 3.13 or later.
- CI uses 3.11 with `OPENBLAS_CORETYPE=HASWELL`, single-thread BLAS variables
  and `PYTHONHASHSEED=0`. Bytes can depend on the BLAS build, so if a mismatch
  appears on one machine only, set those variables first.

`--check` compares the 97 generated payloads. It does not compare
`manifest.json` or run any C++. Eight producers return the committed JSON
instead of recomputing it, so they pass by construction: the six AOM and POP
fixtures below, and `synthetic_pls_logistic_multiclass_v1` and
`synthetic_lw_pls_local_window_v1`, whose last bits depend on the BLAS build.

### Original AOM and POP methods

AOM and POP are original Methods operations, so portable n4m C++ is their
scientific reference. Their validated evidence is analytic. The catalog
profiles `global_aom_two_operator_selection_v1` (`aom_pop.aom_pls`) and
`pop_paired_single_target_v1` (`aom_pop.pop_pls`) compare the selected
operator, component count, held-out RMSE and refit predictions with independent
scikit-learn fits, within 1e-12 absolute and 1e-10 relative:

```bash
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" PYTHONPATH=bindings/python/src \
  python -m pytest bindings/python/tests/test_catalog_aom_profiles.py -k "global_aom or pop_pls" -q
```

Six fixtures, `synthetic_aom_strict_operators_v1`,
`synthetic_aom_extended_strict_operators_v1`,
`synthetic_aom_global_simpls_cv_v1`, `synthetic_aom_global_simpls_sg_cv_v1`,
`synthetic_aom_global_simpls_fck_whittaker_cv_v1` and
`synthetic_aom_pop_simpls_covariance_cv_v1`, were produced once by the
historical nirs4all `bench/AOM_v0` oracle, which is not vendored. They stay
frozen as provenance, {ref}`tolerances <parity-tolerances>` keeps their `bench-AOM_v0-*`
rows, and a clean clone needs no oracle. To regenerate them, point
`PLS4ALL_AOM_BENCH_DIR` at a directory that contains `aompls/selection.py`, or
place the checkout at `<parent of the repository>/nirs4all/bench/AOM_v0`.

No `ctest` case reads these fixtures. `bindings/python/smoke_aom_global.py`
replays the three global-AOM ones through the Python binding. Nothing replays
the POP fixture: it predates the 2026-12-03 correction that pairs each
held-out POP prediction with its own target, and the paired profile above
replaces it.

## Reference comparison and bindings

Each method has one scientific reference, the same in both modes. It is an
independent implementation when one exists, selected in
`benchmarks/parity_timing/registry.py`, and portable n4m C++ otherwise. Other
libraries, such as scikit-learn, R `pls` or libPLS, are compared with that
reference, and a divergence stays visible in their row. Bindings and builds can
qualify by matching the reference or by reproducing the portable C++ result on
the same inputs. When an independent reference exists, the C++ result has its
own comparison against that reference.
External libraries are not bindings. See the
[reference rule](../benchmarks/protocol.md#main-and-secondary-references) and
[direct and in-language comparisons](../benchmarks/protocol.md#direct-and-in-language-comparisons).

Octave means GNU Octave running the shared MATLAB/Octave package in
`bindings/matlab`. CI uses the Ubuntu 24.04 `apt` Octave, which provides the
built-in `jsondecode` the package needs. MATLAB runtime checks are deferred
until a license is available, so no matrix cell reports a MATLAB result. See
`bindings/matlab/COMPAT.md`.

For diagnostics with sample-aligned operands such as group labels, the n4a
run page links to the original DAG-ML REFIT archive and the comparison archive.
The original records the recipe, sample identities and typed outputs. The
comparison archive aligns those outputs with the recorded scientific fields.
The receipts retain each field's delta and tolerance. A missing output field
leaves the comparison pending until that output can be measured.

The variance-components SDK profile requests `within_sd_confidence=0.95`
and checks both bounds of the analytic within-group standard deviation
interval for each feature. The generic variance-components procedure accepts
confidence levels strictly between zero and one. Its default of zero returns
the REML estimates without computing the interval.

### Calibration transfer

The paired-domain designs fit on 32 calibration pairs and evaluate five
held-out spectra with 4 or 9 features. Target-domain rows are shuffled and
joined by sample ID before fitting. The cases include a coupled affine map,
featurewise scaling, and contamination of four calibration pairs. The
slope/bias profile fits one univariate scikit-learn regression per feature
and uses tall, wide and square calibration matrices.

Both modes use the scikit-learn fits defined by the SDK qualification
controllers. The direct command uses the same binary32 fixture values,
promoted to binary64 for fitting and evaluation. It records the reference
parameters, the maximum absolute difference, and the host for the one-thread
fit and transform times. The direct tolerance is 1e-12 absolute.

With the Python SDK installed in the qualification environment and the native
spectral probe built in the `dev-release` preset, run the group from the
repository root.

```bash
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" \
  python -m benchmarks.cross_binding.spectral_live_evidence \
  --calibration-transfer-only --out /tmp/n4m-calibration-transfer
```

The DS and PDS secondary reference comparisons use `base::qr` and `base::qr.coef`
on the augmented ridge system in R. DS preserves the calibration intercept.
PDS uses the recorded local window and fits through the origin. The R SDK
archives keep the binary64 observations and record the comparison at the
canonical archive’s binary32 precision. The direct R run and the R SDK run
must also agree byte for byte in binary64.

```bash
python -m benchmarks.cross_binding.run_r_calibration_transfer \
  --preview /path/to/verified-stage --out /tmp/n4m-r-calibration
```

Run the same command with `--replay` and an archive path in place of `--out`
to repeat a sealed R SDK run in its recorded environment.

### NumPy and SciPy spectral alternatives

The Python SDK replays matched calibration and held-out rows through the
NumPy and SciPy alternatives for baseline centering, min/max normalization,
flexible SVD, windowed MSC and trapezoidal area normalization. The stage keeps
the reference archive and its exact paired data. SVD component signs are set
from the calibration scores before evaluating held-out rows. The NumPy
min/max comparison uses the bounds recorded in the MinMaxScaler recipe.
The signed `[-1, 1]` setting uses the L2 norm of each calibration feature.
Its SDK profile compares three matrix shapes against the same NumPy
calibration norm as the direct profile.

Area normalization qualifies signed sums, absolute sums and trapezoidal
integration separately. The trapezoidal comparators from NumPy and SciPy
use the mean of neighboring channels across unit-width intervals. Signed
and absolute channel sums use NumPy reductions. A trapezoid result only
qualifies the trapezoidal setting.

```bash
python -m benchmarks.cross_binding.run_python_spectral_libraries \
  --preview /path/to/verified-stage --out /tmp/n4m-python-spectral
```

### OnPLS and SO-PLS observations

The OnPLS protocol compares the centered reconstruction of the first
calibration block for two three-block datasets. The SO-PLS protocol compares
calibration response values and held-out predictions for two- and three-block
datasets. The recipes record the contiguous block widths, component counts
and each sample ID. The held-out recipe fits only on the calibration partition.

The R SDK records a calibration observation from the fitted Methods estimator
or runs its role recipe to predict on the held-out rows. The Core WASM, GNU
Octave and Core Rust charts preserve each observation as a sample-aligned
matrix. Fresh-process replay checks each archive before the matrix displays
its numeric comparison. The archives record inputs, recipes and observations.

#### SO-PLS fitted values and held-out predictions

The two SO-PLS designs keep 38 calibration rows and 11 evaluation rows. The
feature blocks have widths `[4, 3]` and `[3, 5, 2]`, with one component per
block. Calibration uses `multiblock::sopls` fitted values with exactly those
components. Held-out parity uses the independent NumPy sequential projection
fit on the same calibration rows. Both comparisons use an absolute tolerance
of 1e-10.

The held-out results also include the stock R 4.3.3 and `multiblock` 0.8.10
`predict.sopls` call, dispatched from the Python SDK observer. On the two-
and three-block designs, its held-out predictions differ from n4m by up to
0.2951 and 0.5096 respectively. Even on the original calibration rows, the
same stock fit and component slice give differences of 0.2603 and 0.4723
between `predict(fit, newdata = calibration)` and `fit$fitted`. The held-out
response placeholder required by the formula can be changed from zero to
1000 without changing the predictions. The comparison shows a difference
between the two stock result paths on these designs.

The secondary reference run on each held-out scenario includes both sets of stock
calibration values and the ordered calibration sample IDs in
`result.json`. Its replay checks those values as well as the held-out
predictions. See the [versioned multiblock result functions](
https://www.rdocumentation.org/packages/multiblock/versions/0.8.10/topics/sopls_results).

### PLS-Cox held-out linear risk

The two SDK scenarios fit two PLS components on synthetic calibration matrices
of 63 × 12 and 44 × 28. Each fit uses a two-column target containing survival
time and event status. Each run then predicts a linear risk score for 17
separate samples in the recorded order. The reference uses R 4.3.3, `pls`
2.8-5 and `survival` 3.8-3 with Breslow ties. The protocol declares
`quadprog` 1.5-8 for checking separated risk sets.

The comparison uses relative RMS error with a tolerance of 1e-6, or absolute
RMS error with a tolerance of 1e-9 when the reference RMS is at most 1e-9.
The R SDK runs the generic role recipe. WASM, GNU Octave and both Core Rust
linkages run the fit and prediction through the terminal procedure chart.
Each saved run records its inputs, parameters, sample IDs and predictions for
a fresh-process replay.

### PLS-LDA and PLS-QDA covariance conventions

The reference uses `pls::simpls.fit` (R 4.3.3, pls 2.8-5) followed by
`MASS::lda(method = "moment")` or `MASS::qda(method = "moment")` (MASS
7.3-60.0.1). The test compares held-out class labels exactly. It also compares
the LDA decision scores or the QDA class probabilities in the recorded class
order.

A second pipeline feeds the same R SIMPLS scores to scikit-learn's SVD
discriminant estimator. For LDA, scikit-learn 1.4.2 and MASS divide the pooled
within-class scatter by `n - K`, where `K` is the number of classes. For QDA,
they divide each class scatter by `n_k - 1`. Scikit-learn 1.9.1 uses `n` and
`n_k`, respectively. Those different covariance estimates affect decision
scores and probabilities even with the same latent scores and empirical class
priors.

On these two synthetic holdouts, both versions returned the same labels as the
reference. The table gives the maximum absolute difference from the portable
C++ results through the same SDK graph.

| Method and scenario | Output | scikit-learn 1.4.2 (Python 3.11.14) | scikit-learn 1.9.1 (Python 3.14.3) |
| --- | --- | ---: | ---: |
| PLS-LDA, seed 1735, two components | Decision scores | 6.17e-13 | 0.263 |
| PLS-LDA, seed 1799, one component | Decision scores | 1.95e-12 | 0.180 |
| PLS-QDA, seed 1735, two components | Class probabilities | 1.24e-13 | 0.0173 |
| PLS-QDA, seed 1799, one component | Class probabilities | 2.12e-13 | 0.0106 |

The reference choice and comparison tolerances stay the same for both
versions. Agreement on labels alone does not establish parity for the
per-class output. A pipeline using the default scikit-learn `PLSRegression`
step also changes the latent-space algorithm to NIPALS.

## Statuses

A comparison cell summarizes runs, and its status depends on the scope you
open. The {ref}`reading guide <how-to-read-the-tables>`
describes the controls.

| Status | Meaning |
| --- | --- |
| Green | In the Native matrix, agreement within the recorded tolerance on matched inputs. |
| Partially validated | A measured profile passes, and a reproduced numerical limit on a specific scenario is documented. The original threshold and the out-of-tolerance value stay visible. |
| Limited comparison | The comparison uses an alternative protocol or lacks a compatible acceptance rule. |
| Comparison pending | The selected mode has no matched C++ run. In n4a mode, a grey binding mark means the matched pipeline comparison is missing, even if a direct binding check passed. |
| Failed | A reproducible mismatch outside tolerance, retained in the aggregate verdict even when another measurement group is displayed. |

## Release rule

Release qualification requires a passing fixture check, CTest run and direct
and SDK evidence for the supported routes of the candidate. A reproducible
reference comparison must pass its recorded numerical rule. A documented
partial validation names the affected scenarios, mechanism and measured
difference. An independent library that differs from the scientific reference
keeps its own result and warning.

Each method records whether it uses a reproducible external reference, has
an external reference with a documented replay limit, or uses native C++ as
the reference because the method is original or has no independent
implementation. An unexecuted comparison remains pending. Numerical rules
and qualitative evidence are described in the {ref}`tolerances <parity-tolerances>`.

Release candidates are assembled with the
[scientific qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md).
