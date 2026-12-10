# Methods 1.6.1 reference campaign

Open the <a href="../validation.html">validation matrix</a> to inspect results by method and execution mode.

{download}`Download the scenario measurements <reference-campaign-measurements.csv>`
or {download}`read the coverage counts <reference-campaign-summary.json>`. The CSV
contains a row per numeric comparison field, including the dataset SHA-256,
the two operands, the measured delta, the declared threshold and both
elapsed times. Filter by method, scenario and lane to compare the same
experimental conditions.

The campaign uses Methods revision
`7f492895cea1d22ecf8340f562be9077df45247a` with ABI 2.28.0,
DAG-ML 0.8.3, IO 0.6.0 and local SDK candidates. The reference inventory
contains 1,081 primary scenarios across 205 methods. All 3,618 alternative
library, binding and build routes declared for those fixtures have measured
deltas and times. An additional 225 paired scenarios cover the remaining
54 methods, bringing the paired report to all 259 catalog methods. The
standalone synthetic registry sweep contributes a separate 888 CLI cells.

| Primary scenario | Measured in both modes | Result |
| --- | ---: | --- |
| Calibration and held-out prediction | 495 | 495 pass |
| Spectral transformations and augmentations | 330 | 327 pass, 2 numerical warnings, 1 distinct definition |
| Fit, score and diagnostic procedures | 88 | 88 pass |
| Split and fold membership | 83 | 83 pass |
| Feature selection | 48 | 48 pass |
| Calibration retention | 26 | 26 pass |
| Classification | 8 | 8 pass |
| Stacking with out-of-fold predictions | 3 | 3 pass |

The supplemental runs include 66 diagnostic and model-observation
cases, 18 selection cases and 141 spectral or augmentation cases.
Of those 225 runs, 223 pass and two measure the distinct raw mdatools
Kubelka–Munk definition. The R SO-PLS calibration comparison uses
`multiblock::sopls` fitted values. The held-out comparison uses the
sequential-projection control and records stock R prediction separately.

The 252 spectral fixtures shared by the R, Octave, WASM and linked and
dynamic Rust runtimes have direct and SDK timing records. Each of these
paths reproduces the portable SDK result at the declared output precision.
The BLAS, OpenMP, combined BLAS/OpenMP and CUDA builds also have
separate paired records for Python spectra and the R regression cohort.

The CSV labels confirmed BLAS, OpenMP and CUDA dispatch using the
observed provider symbol, such as `cublasDgemm_v2` on an RTX 4090.
Other build labels identify the loaded library. Dispatch was checked in
separate instrumented executions that reproduced the timed outputs.

## Execution

Both modes use the same materialized spectra, targets, sample and feature
order, coordinates, parameters and split membership. Each CLI operation runs
in a command process through the library's language binding or public
package API. Each SDK operation runs from a JSON pipeline file submitted to
the public nirs4all SDK of that language. The executed JSON and its SHA-256
are retained with the measurement. Classification references using
`MASS::lda` or `MASS::qda` and splitter references using `prospectr` or
`twinning` run in R. ECR uses the original libPLS implementation in GNU
Octave. The BEADS reference uses the verified authors' toolbox in Octave.
See the [qualification methodology](methodology.md).

Some profiles compare two paths through the same Methods implementation.
The CSV identifies those profiles. A stock package implementing a different
operation is reported with its measured delta and definition. For example,
unfloored Astropy Dex and transmittance with an explicit floor have separate
comparisons.

## Timings

A timer starts after host and fixture setup. For standalone Python
regression, it includes constructing and fitting the estimator and predicting
the held-out samples. Each declared calibration fold is also checked. The
Python SDK timer includes the full CV and refit pipeline and excludes archive
export. R and Octave regression timers cover the declared calibration folds,
calibration refit and held-out predictions. A transform clock covers fit
and evaluation. For augmentation it covers generating the calibration rows.
The typed operation clocks cover the operation named by the fixture. The
SDK timers also include the work of the public SDK entry point.

The runs use Linux under WSL2 on an Intel Core i9-12900K. Portable CPU
groups use one numerical thread. The observed OpenMP groups request two
OpenMP threads and one BLAS thread. Groups can use different CPU affinities.
The CSV identifies the timing scope for each comparison. For example, a
standalone prediction may time calibration and held-out prediction, while
its SDK run also includes cross-validation.

## Documented numerical limitations

The BEADS uniform fixture reproduces the authored solver's rounding
sensitivity. Its max absolute delta is approximately `9.64e-4`. Gaussian
and Laplace fixtures satisfy the declared tolerance. AirPLS reproduces a
different stopping iteration on the documented tall fixture. The max
absolute delta is approximately `9.34e-2`. Both warning rules check the
fixture, reference callable, parameters, runtime and measured bounds.

## Reproduction

The fixture pack stores the dataset and recipe members by content digest.
The inventory command reads those members and ignores archived results and
timestamps.

```bash
python -m benchmarks.cross_binding.qualification_fixture_inventory \
  --source FIXTURE_DECLARATIONS --out FIXTURES
python -m benchmarks.cross_binding.rerun_prediction_fixtures \
  --fixtures FIXTURES --out SDK_RESULTS --core-sdk CORE_JS --node NODE
python -m benchmarks.cross_binding.run_reference_regression_cli \
  --source SDK_RESULTS --out CLI_RESULTS --core-sdk CORE_JS --node NODE \
  --build BUILD_ROOT --revision METHODS_SHA --verify-folds
python -m benchmarks.cross_binding.report_reference_campaign \
  --campaign CAMPAIGN --fixtures FIXTURES --out REPORT \
  --supplemental-result diagnostics DIAGNOSTIC_RESULTS/summary.json
```

The [stack qualification guide](../dev/stack_qualification.md) describes the
builds and environments. The specialist drivers in `benchmarks/cross_binding`
use the same input inventory for typed operations, spectra and the R and
Octave references.
