# Methods 1.6.1 qualification on local SDK builds

Methods revision `7f492895cea1d22ecf8340f562be9077df45247a`. DAG-ML 0.8.3.
Python SDK `38e25c7aaf0c71e846dc18aca4c01d15f4cdfb4b`. Core SDK `bb3e9f9014e5f935349d218144369927bf7b542d` and R SDK `09027b2afcdd760779340be94dadc8633c5f3f7c` were built locally.
Measurements ran on 12th Gen Intel(R) Core(TM) i9-12900K under WSL2. The primary paired campaigns ran one fixture at a time with the recorded numerical thread settings.
Ratios divide the reference mean by the implementation mean on the same fixtures and timed operation.

## Standalone fit and predict

67 passing cases with 1 expected refusal.
Each valid case has one timed observation after one warm-up. The reference is scikit-learn 1.4.2.

| Method | Route | Paired fixtures | Mean method (ms) | Mean reference (ms) | Reference / method | Mean relative RMSE | Max relative RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| models.pls.pcr | js_wasm | 34 | 0.77581 | 0.68054 | 0.8772 | 6.69e-15 | 7.34e-14 |
| models.pls.pcr | native_c_abi | 34 | 0.44829 | 0.68054 | 1.518 | 6.69e-15 | 7.34e-14 |
| models.pls.pcr | octave | 34 | 0.63137 | 0.68054 | 1.078 | 7.53e-15 | 9.43e-14 |
| models.pls.pcr | python | 34 | 0.43469 | 0.68054 | 1.566 | 6.69e-15 | 7.34e-14 |
| models.pls.pcr | r | 34 | 1.4547 | 0.68054 | 0.4678 | 6.69e-15 | 7.34e-14 |
| models.pls.pcr | rust_dynamic | 34 | 0.43683 | 0.68054 | 1.558 | 6.69e-15 | 7.34e-14 |
| models.pls.pcr | rust_linked | 34 | 0.42317 | 0.68054 | 1.608 | 6.69e-15 | 7.34e-14 |
| models.pls.pls_regression | js_wasm | 33 | 0.23809 | 0.42092 | 1.768 | 1.62e-15 | 3.53e-14 |
| models.pls.pls_regression | native_c_abi | 33 | 0.011296 | 0.42092 | 37.26 | 1.62e-15 | 3.53e-14 |
| models.pls.pls_regression | octave | 33 | 0.20818 | 0.42092 | 2.022 | 2.07e-15 | 2.87e-14 |
| models.pls.pls_regression | python | 33 | 0.024833 | 0.42092 | 16.95 | 1.62e-15 | 3.53e-14 |
| models.pls.pls_regression | r | 33 | 1.0221 | 0.42092 | 0.4118 | 1.62e-15 | 3.53e-14 |
| models.pls.pls_regression | rust_dynamic | 33 | 0.013798 | 0.42092 | 30.51 | 1.62e-15 | 3.53e-14 |
| models.pls.pls_regression | rust_linked | 33 | 0.012951 | 0.42092 | 32.5 | 1.62e-15 | 3.53e-14 |

The same 67 standalone fixtures and the expected refusal also passed with each of the BLAS, OpenMP, combined BLAS and OpenMP, and CUDA libraries. These runs used the C++ CLI and the Python, R, Octave, linked Rust and dynamic Rust bindings. The binding endpoints resolved independently verified copies of the requested native libraries. The maximum relative RMSE against the independent reference, across these four builds and six routes, was $9.43 \times 10^{-14}$. WASM used the portable browser build.

## Standalone CLI against R and Octave references

All 58 direct package calls reproduced the corresponding archived reference predictions. The C++ C ABI CLI passed each comparison against those results. The maximum relative RMSE was $3.85 \times 10^{-11}$. The timed operation includes process startup, data transport, fitting and ordered prediction on each endpoint.

| Method | Fixtures | Mean CLI (ms) | Mean reference (ms) | Reference / CLI | Mean relative RMSE |
|---|---:|---:|---:|---:|---:|
| models.ensembles.bagging_pls | 4 | 4.9051 | 119.07 | 24.28 | 1.4e-15 |
| models.ensembles.boosting_pls | 4 | 4.7989 | 111.52 | 23.24 | 1.49e-15 |
| models.ensembles.random_subspace_pls | 4 | 4.8033 | 117.24 | 24.41 | 1.18e-15 |
| models.heads.pls_glm | 4 | 3.978 | 1029.2 | 258.7 | 4.69e-13 |
| models.multiblock.mb_pls_standardized_simpls | 4 | 4.8412 | 966.17 | 199.6 | 1.65e-15 |
| models.multiblock.mir_pls | 4 | 4.5989 | 98.77 | 21.48 | 1.66e-15 |
| models.pls.cppls | 4 | 4.4849 | 122.66 | 27.35 | 1.54e-15 |
| models.pls.kernel | 8 | 4.5441 | 332.69 | 73.21 | 4.81e-12 |
| models.pls.opls | 2 | 4.2751 | 3109.4 | 727.3 | 2.32e-15 |
| models.regularized.robust_pls | 2 | 3.7399 | 177.79 | 47.54 | 3.14e-15 |
| models.sparse.fused_sparse_pls | 4 | 4.515 | 96.002 | 21.26 | 1.85e-15 |
| models.sparse.group_sparse_pls | 4 | 4.9055 | 118.19 | 24.09 | 1.87e-15 |
| models.sparse.sparse_simpls | 4 | 4.9528 | 105.71 | 21.34 | 1.92e-15 |
| models.specialized.ecr | 4 | 4.7448 | 248.8 | 52.44 | 5.14e-16 |
| models.specialized.missing_aware_nipals | 2 | 3.4439 | 103.01 | 29.91 | 1.67e-15 |

## Python SDK regression with DAG-ML

186 passing pairs, 4 refused and 63 assigned to the external-reference and procedure-specific profiles below.
The timed scope includes cross-validation, calibration refit and prediction through the SDK. It excludes archive I/O.
The four refused weighted PLS fixtures associate inconsistent target values with the same physical sample identity.

| Method | Paired fixtures | Mean method (ms) | Mean reference (ms) | Reference / method | Mean relative RMSE | Max absolute error |
|---|---:|---:|---:|---:|---:|---:|
| models.local.lw_pls | 4 | 135.86 | 316.76 | 2.331 | 4.9e-16 | 1.42e-14 |
| models.multiblock.mb_pls | 6 | 113.28 | 113.12 | 0.9986 | 5.46e-12 | 8.78e-11 |
| models.multiblock.o2pls | 4 | 119.66 | 119.56 | 0.9992 | 7.21e-15 | 1.05e-12 |
| models.multiblock.rosa | 4 | 121.11 | 116.04 | 0.9581 | 4.91e-16 | 1.42e-14 |
| models.pls.pcr | 35 | 108.15 | 116.03 | 1.073 | 8.55e-15 | 3.1e-13 |
| models.pls.pls_fit_simple | 33 | 101.35 | 104.41 | 1.03 | 1.94e-15 | 8.75e-14 |
| models.pls.pls_regression | 47 | 104.78 | 109.05 | 1.041 | 1.37e-15 | 8.13e-14 |
| models.regularized.continuum_regression | 4 | 111.4 | 111.99 | 1.005 | 1.23e-14 | 8.26e-13 |
| models.regularized.ridge | 33 | 101.71 | 106.35 | 1.046 | 1.01e-14 | 1.25e-12 |
| models.regularized.ridge_pls | 4 | 112.76 | 115.66 | 1.026 | 4.01e-16 | 1.07e-14 |
| models.specialized.gpr_pls | 4 | 110.84 | 121.32 | 1.095 | 8.79e-11 | 5.83e-09 |
| models.specialized.recursive | 4 | 110.43 | 114.89 | 1.04 | 3.48e-16 | 8.88e-15 |
| models.specialized.tensor_pls | 4 | 112.1 | 117.16 | 1.045 | 8.43e-16 | 2.22e-14 |

## Python SDK build profiles

The five local builds completed 930 executions on the same 186 fixtures with all 1,674 comparisons passing. The worker reused a process for each build and executed cases serially. The timed operation includes CV, full calibration refit and prediction through DAG-ML. The OpenMP builds requested two native threads. The other builds and the reference used one numerical thread. The CUDA build used an NVIDIA GeForce RTX 4090.

The table reports the paired reference mean divided by each build mean. The largest relative RMSE against the independent reference is shown for each method. The {download}`CSV <local-qualification-1-6-1-python-builds.csv>` also includes the count, mean elapsed times and mean differences for each profile.

| Method | Fixtures | Portable | BLAS | OpenMP | BLAS + OpenMP | CUDA | Max relative RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| models.local.lw_pls | 4 | 2.107 | 2.209 | 2.18 | 2.275 | 2.151 | 6.62e-16 |
| models.multiblock.mb_pls | 6 | 0.937 | 0.9865 | 0.9117 | 0.9432 | 0.9144 | 8.04e-12 |
| models.multiblock.o2pls | 4 | 0.989 | 0.9438 | 0.9411 | 0.9818 | 0.9347 | 2.52e-14 |
| models.multiblock.rosa | 4 | 1.01 | 0.9446 | 0.9375 | 1.023 | 0.9749 | 5.47e-16 |
| models.pls.pcr | 35 | 0.9738 | 0.9727 | 0.9793 | 1.006 | 0.9054 | 1.58e-13 |
| models.pls.pls_fit_simple | 33 | 0.9565 | 0.9246 | 0.9982 | 0.9641 | 0.9371 | 2.47e-14 |
| models.pls.pls_regression | 47 | 1.002 | 0.9655 | 0.9865 | 0.9874 | 0.9318 | 2.28e-14 |
| models.regularized.continuum_regression | 4 | 0.9758 | 0.9576 | 0.8934 | 0.9754 | 0.8809 | 3.54e-14 |
| models.regularized.ridge | 33 | 0.9865 | 0.9701 | 0.9872 | 1.004 | 0.9516 | 2.21e-13 |
| models.regularized.ridge_pls | 4 | 0.9934 | 0.9325 | 0.9936 | 0.9952 | 0.9483 | 8.77e-16 |
| models.specialized.gpr_pls | 4 | 1.039 | 1.027 | 1.048 | 1.043 | 0.946 | 1.79e-10 |
| models.specialized.recursive | 4 | 1.007 | 0.9709 | 0.9259 | 0.9949 | 0.9672 | 5.1e-16 |
| models.specialized.tensor_pls | 4 | 1.014 | 0.9735 | 1.025 | 1.018 | 0.9819 | 1.39e-15 |

Separate forwarding witnesses observed BLAS calls on 127 fixtures in each BLAS-enabled build, multicore teams on 10 fixtures in each OpenMP build and cuBLAS on 127 CUDA fixtures. Predictions from the instrumented runs agreed with the timed runs. The remaining cases establish agreement for the compiled build.

## Public n4a SDK checks

The earlier regression tables retain timings for the workloads named above.
Public SDK coverage uses a new run from a JSON pipeline file and the archive
exported by that SDK. A standalone package invocation remains a CLI result.

The Python DAG-ML SDK reran 186 native/reference pairs from JSON recipes.
Each native and reference pipeline used `nirs4all.run` with that recipe file
and exported a separate `.n4a` with the SDK. All 186 pairs passed. The largest
relative RMSE was $1.79 \times 10^{-10}$. The driver keeps the pipeline files,
SDK archive hashes and the detailed comparison records for each pair.

Ten MB-PLS and ROSA fixtures were rerun with one JSON recipe per fixture using
`nirs4all_n4a_produce` and `nirs4all_n4a_predict` in R and
`produceN4aNative` and `predictN4aNative` in WASM. The R SDK also replayed the
WASM-produced archives. All three paths gave bit-identical predictions after
alignment by sample ID. The WASM rerun used local Core source revision
`722f8fec537643bfecc5c9bf9f6f8a76510c2f1c`. Both runtimes used the same
Rust `fit_inputs_v1` declaration and archived binary32 operands.

The public native `.n4a` regression rerun used the same JSON recipes and IO
records in Python, R, GNU Octave and WASM. Each SDK produced the archive
from the calibration record and predicted from that archive with the
target-free held-out record. All four passed 178 cases with the default
recipe policy. All four also passed the eight LW-PLS and GPR-PLS cases using
Core source revision `5e23e5c50a82714f68b743f8cd49bfee005fb1bf` and the
explicit `allow_training_rows_in_artifact` declaration in the final step's
`params.unsafe_flags`. The resulting model archives contain synthetic
calibration rows. Missing permission remains a refusal.

| SDK | Public entry points | Default recipe | Explicit training-row permission | Maximum relative RMSE |
|---|---|---:|---:|---:|
| Python | `nirs4all.run` with the canonical native profile and `nirs4all.predict` | 178 | 8 | $1.79 \times 10^{-10}$ |
| R | `nirs4all_n4a_produce` and `nirs4all_n4a_predict` | 178 | 8 | $1.79 \times 10^{-10}$ |
| GNU Octave | `nirs4all.n4aProduce` and `nirs4all.n4aPredict` | 178 | 8 | $1.79 \times 10^{-10}$ |
| WASM | `produceN4aNative` and `predictN4aNative` | 178 | 8 | $1.79 \times 10^{-10}$ |

These are output comparisons on the portable build. They establish no new
paired timings or coverage for other compute builds, MATLAB, or reference
packages without a qualifying SDK execution in their own language.

The documented numerical exceptions concern the BEADS reference solver and
the AirPLS reference stopping iteration on the specific archived inputs.
Their original tolerances remain in force. A comparison with a different
scientific operation, such as a conversion without the specified
transmittance floor, requires a matching reference before it counts.

## Supporting execution checks

The direct SDK operations and low-level controller runs below are supporting
binding evidence. Coverage for an n4a SDK or third-party SDK path requires a
separate receipt from that language's public pipeline entry point.

- The Core WASM SDK passed 23 CV and 60 holdout fixtures with exact fold membership and order. The direct splitter time and pipeline time cover distinct operations.
- The Core Rust SDK passed 83 of 83 fold fixtures with linked Methods. Comparisons include ordered membership and a leakage audit.
- The Core Rust SDK passed 83 of 83 fold fixtures with dynamically loaded Methods. Comparisons include ordered membership and a leakage audit.
- The Core WASM regression route passed 168 cases, and recorded 18 capability refusals. The 18 cases require named fit inputs or would retain calibration rows in the browser model state. CV uses the declared fixture folds. Held-out outputs are joined by sample ID before comparison.
- The strict Python classifier build lane recorded 32 runs across 8 fixtures. Maximum absolute class-output delta was 3.07e-12. The separate probability capture for QDA is recorded in its runtime.
- The exact-candidate standalone CPU probe passed 3 of 3 cases.
- The exact-candidate standalone CUDA probe passed 3 of 3 cases.
- The Octave DAG adapter reproduced 186 held-out predictions bit for bit on each of the five builds. Eight fixtures use the in-memory training-row option for synthetic calibration data. The results-only archives contain no fitted state. Each run attests its binary64 estimator inputs.
- The low-level R Methods role process adapter executed calibration REFIT and fresh target-free PREDICT for the same cohort. It agreed bit for bit on 168 fixtures per build across five builds. The 18 refusals cover named block inputs and the training-row export policy.
- Python SDK DAG callbacks passed 58 scientific comparisons against R and Octave libraries. The Python SDK scheduled their folds and refits. Five procedure-specific fixtures use the separate Methods controls below.
- The Python SDK DAG route passed 70 AOM and POP scenarios against their analytical or standalone controls. The 3 multibranch fixtures reproduced their standalone Methods controls bit for bit. Both MomentStack profiles reproduced their Methods controls for OOF and held-out predictions.
- The R SDK native DAG smoke exercised CV, refit and prediction. A glmnet ridge trial used a penalty that differed after response scaling. The unpaired trial is outside the timing tables.

## Reproduction

The [qualification methodology](methodology.md) and [stack qualification guide](../dev/stack_qualification.md) describe the paired workloads and receipts. The Methods checkout contains the fixture rerun commands in `parity/SCIENTIFIC_QUALIFICATION.md`. Measurements here use the exact Methods candidate and the pinned local SDK revisions above. The fold and binding-conformance counts apply to the stated entry points. An SDK can support a final fit while lacking a matching CV recipe or a controller for a specific external reference.

For the Python prediction cohort with Python references, run
`python -m benchmarks.cross_binding.rerun_prediction_fixtures --preview FIXTURES --out OUTPUT --core-sdk CORE_JS --node NODE`
with the attested Methods library and the four numeric thread limits set to
one. The `sdk-archives` directory contains the executed JSON pipelines and
the public SDK exports. The comparisons and receipts are kept by method.
References from other languages require their own SDK run. The earlier R
and Octave library callbacks cannot fill those entries.
