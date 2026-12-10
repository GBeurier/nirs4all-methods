# Methods 1.6.1 reference campaign

The reference campaign executes each method and its reference on the same
materialized fixture. Each side uses the same precision, row and feature order,
calibration and holdout identities, method options and declared folds when the
test includes CV. Each SDK run starts from a JSON pipeline file and writes an
archive through the public nirs4all API. Each CLI run invokes its method or
reference directly from the command line in the corresponding language.
The [methodology](methodology.md) defines the evidence and timing rules.

Methods uses revision `7f492895cea1d22ecf8340f562be9077df45247a` with ABI
2.28.0. The portable SDK cohort uses DAG-ML 0.8.3, IO 0.6.0 and local Core
source. R runs under R 4.3.3 and Octave under GNU Octave 10.3.0.

## Fresh regression results

The Python DAG-ML SDK executed 186 method/reference pairs. Both alternatives
used `nirs4all.run` with the exact JSON recipe and exported an independent
`.n4a` with the SDK. All 186 pairs passed. The largest relative RMSE was
$1.79 \times 10^{-10}$. Those newly produced reference predictions are the
comparators for the other SDKs.

Each public native SDK produced a model archive from the calibration record
and predicted from that archive with the target-free holdout record. The
first 178 cases use the default policy. For the other eight, Core revision
`5e23e5c50a82714f68b743f8cd49bfee005fb1bf` accepts
`allow_training_rows_in_artifact` in the final step's `params.unsafe_flags`.
These LW-PLS and GPR-PLS model archives include the synthetic calibration rows.

| SDK | Public entry points | Default recipe | Explicit training-row permission | Maximum relative RMSE |
|---|---|---:|---:|---:|
| Rust | `parse_native_recipe_json`, `produce_n4a_native` and `predict_n4a_native` | 178 | 8 | $1.79 \times 10^{-10}$ |
| Python | `nirs4all.run` with the canonical native profile and `nirs4all.predict` | 178 | 8 | $1.79 \times 10^{-10}$ |
| R | `nirs4all_n4a_produce` and `nirs4all_n4a_predict` | 178 | 8 | $1.79 \times 10^{-10}$ |
| GNU Octave | `nirs4all.n4aProduce` and `nirs4all.n4aPredict` | 178 | 8 | $1.79 \times 10^{-10}$ |
| WASM | `produceN4aNative` and `predictN4aNative` | 178 | 8 | $1.79 \times 10^{-10}$ |

R also replayed the ten MB-PLS and ROSA archives produced by WASM. The
production and cross-SDK replay paths produced identical predictions after
alignment by sample ID.

Rust, Python, R and GNU Octave each completed 186 cases with each local BLAS,
OpenMP, combined BLAS/OpenMP and CUDA Methods build against the fresh
reference outputs. The four builds used identical recipes and records.
This comparison qualifies the compiled variants on this cohort. Accelerator
dispatch varies by operation and fixture.

## CLI regression comparisons

The fresh standalone C++ and Python method/reference calls passed all 186
comparisons from the same materialized SDK fixtures. The standalone
predictions are bit-identical to the corresponding SDK predictions. The
standalone checks also run the 372 declared calibration folds. Another 58
fresh direct comparisons with R and Octave libraries passed their CLI checks
in the corresponding language. The largest relative RMSE for those 58
comparisons was $3.85 \times 10^{-11}$.

The standalone Methods Python, R and GNU Octave bindings also ran the same 186
calibration and holdout records on the portable build and each of the four
compute builds. Both bindings matched the paired SDK's held-out predictions
on every case. The largest relative RMSE across these mode comparisons was
$1.41 \times 10^{-13}$.
The WebAssembly Methods binding called directly from Node also matched
the WebAssembly SDK on all 186 cases, with bit-identical predictions.

## Paired timings

The [timing CSV](local-reference-regression-timings.csv) contains 186 fresh
pairs across 13 methods. Both measurement modes ran serially on logical CPU 8
of an Intel Core i9-12900K on Linux/WSL2, with OpenMP, OpenBLAS, MKL and Rayon
limited to one thread. Each row gives the arithmetic means over the same
fixtures, their reference-to-Methods ratio and the maximum relative RMSE.
Each fixture contributes one observation per side.

The CLI clock measures construction of the standalone estimator, fit on the
full calibration partition and held-out prediction. Process startup and data
transport are outside that clock. The Python SDK clock measures one
`nirs4all.run` call including CV, calibration refit, held-out prediction and
its artifact staging. The subsequent archive export is outside that clock.
Compare Methods and the reference within each timing scope.

## Weighted PLS

Four additional Python SDK pairs use corrected synthetic specimen identities.
Positive and negative observations are distinct physical specimens. Spectra,
targets, fold membership and normalized fit weights are the same in both
alternatives. The runner records the actual SDK refit inputs and uses the
same weights in the standalone C++ and Python calls. All four passed in both
modes, with bit-identical held-out predictions for each side across modes.
The maximum relative RMSE between Methods and the reference was
$1.57 \times 10^{-15}$.

Two additional Di-PLS fixtures passed in Python SDK and CLI using the same
unpaired target-domain calibration rows. The trace retains their separate
identity from calibration and holdout rows. The maximum relative RMSE was
$1.52 \times 10^{-13}$, and the CLI and SDK held-out predictions agreed
bit for bit on each side.

## Remaining coverage

Coverage is limited to the measurements above. A third-party library needs an actual
pipeline execution in the nirs4all SDK of its language before it appears as an
SDK result. The 58 R and Octave reference comparisons still need that SDK
path. Classifiers, transforms, procedures and splitters also remain to be
qualified in this campaign. The five Moment Stack and Multibranch cases use
the same Methods implementation on both sides and belong to self-consistency
coverage. Timing is reported only for identical operation scopes on a shared
measurement host.

The scientific exception rules cover the documented BEADS rounding sensitivity
and AirPLS stopping iteration on their specific fixtures. A missing SDK route
is recorded as a coverage gap.

## Reproduction

Prepare a fixture directory with an `index.json` keyed by method. Each
method lists `cases` with an `id`, a shared `dataset` JSON path and its
`dataset_sha256`, the `native` and `reference` recipe JSON paths and the
`tolerance`. Fixture paths are relative to that directory. A fixture
contains only inputs and recipes.

Run `python -m benchmarks.cross_binding.rerun_prediction_fixtures --fixtures FIXTURES --out OUTPUT --core-sdk CORE_JS --node NODE`
with the attested Methods library and the four numeric thread limits set to
one. The `sdk-archives` directory contains the executed JSON pipelines and
the SDK archives, with comparison receipts stored by method. Run
`python -m benchmarks.cross_binding.run_reference_regression_cli --source OUTPUT --out CLI_OUTPUT --core-sdk CORE_JS --node NODE --build BUILD_ROOT --revision METHODS_SHA`
against those fresh pairs for the standalone comparison. Pass `--verify-folds`
to check each declared calibration fold as well. Run
`python -m benchmarks.cross_binding.rerun_weighted_pls_sdk --fixtures FIXTURES --out OUTPUT --build BUILD_ROOT --revision METHODS_SHA`
for the corrected Weighted PLS cohort. The
[stack qualification guide](../dev/stack_qualification.md) describes the
builds and environments.
