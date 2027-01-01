# Parity methodology

A fixture test checks a stored example. A reference comparison checks
agreement with another calculation for specified inputs and parameters.
A binding comparison checks that a host obtains the native result. Each
answers a different question.

## Fixture replay

JSON fixtures in `parity/fixtures` hold frozen outputs of pinned references.
The generator in `parity/python_generator` owns the `synthetic_*_v1.json`
files, and the schema is `parity/schema/fixture_schema_v1.md`.

```bash
cd parity/python_generator
python3.11 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-lock.txt -e . mpmath==1.3.0
export OPENBLAS_CORETYPE=HASWELL PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
generate-fixtures --check
```

In the 1.11 checkout this command compares 95 JSON payloads byte for byte.
It excludes `manifest.json` and does not execute C++. It returns status 1
for missing or different files. The editable install locates the fixtures
relative to the generator source. Even with pinned package versions, a
different BLAS implementation can change the last bits.

Two producers read stored values for `synthetic_pls_logistic_multiclass_v1`
and `synthetic_lw_pls_local_window_v1`. Six others use stored results when
the historical AOM implementation is unavailable. Reusing these values
cannot independently verify their numerical accuracy.

### Original AOM and POP methods

The following profiles test individual calculations in two original
Methods operations. The catalog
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
available as historical examples. The [fixture table](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/tolerances.md)
lists them under `bench-AOM_v0-*`. For regeneration set
`PLS4ALL_AOM_BENCH_DIR` to the directory containing `aompls/selection.py`.
Use the paired POP profile above for held-out predictions. The historical
POP fixture predates the correction to the pairing of predictions and targets.

## Reference comparison and bindings

A method can have several primary references for different profiles.
Read the operation, output field, preprocessing, training rows and options
before comparing two numbers. For example, a comparison of calibration
scores does not establish agreement on predictions for unseen spectra.

- **Calibration transfer.** Fit on the paired transfer standards only.
  Compare held-out spectra with the same window and penalty conventions.
  Direct standardization and PDS leave the intercept unpenalized.
- **Multiblock models.** Compare calibration reconstruction and prediction
  separately. Record the block order and the OnPLS preset. For SO-PLS,
  record how each new block is projected using earlier fitted scores.
- **Classification.** Check class order, covariance conventions and the
  distinction between labels, decision scores and probabilities.
- **Survival.** Match the risk scale and centring before comparing a
  PLS-Cox linear predictor. An additive offset can preserve the risk order.

## Statuses

The [validation protocol](../benchmarks/protocol.md) explains which
comparisons determine the published status and how the site combines
results. The [tolerances](tolerances.md) distinguish those decisions from
individual tests. For commands and dependencies see the
[testing guide](../dev/testing.md).
