# Scientific qualification receipts

Each receipt identifies a method, operation, scenario, operand, and comparison.
The evidence bundle contains the exact numerical inputs and outputs in
SHA-256-addressed NumPy arrays. A recorded scope identifies a fit output, an
independent held-out prediction, a replay of a frozen external output, or a
native invariant. The registry sweep reports fit outputs. Predictive RMSE and
its held-out sample/target counts appear in the separate prediction receipt.

## Reproduce the verifications

Install the Python binding and the locked Python reference environment, and
build the native endpoint from the repository root.

```sh
python -m pip install -e bindings/python pytest
python -m pip install -r parity/environments/env-py-registry-v1/requirements.lock
cmake --preset dev-release -DN4M_BUILD_BENCH=ON -DN4M_BUILD_GIT_REVISION="$(git rev-parse HEAD)"
cmake --build --preset dev-release --parallel
export PLS4ALL_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so"
export N4M_LIB_PATH="$PLS4ALL_LIB_PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.cross_binding.qualify_predict --profile release \
  --native build/dev-release/bench/cpp/n4m_qualify_predict --out /tmp/qualification-evidence
python -m benchmarks.cross_binding.family_evidence --out /tmp/qualification-evidence
```

The Python command above runs the Python route. The nightly workflow installs
and drives the R package, staged npm/WASM module, Octave MEX package, and both
Rust linkage modes with the same data. To use a non-system R installation set
`N4M_R_ENV` to its prefix. A separately managed `octave-cli` can be selected
with `OCTAVE_EXECUTABLE` for vendored libPLS reference comparisons. The
registry can read SDK reference source from `N4M_NIRS4ALL_SOURCE`, or a
sibling checkout. SDK aliases routed back into Methods are refused as external
oracles. The release qualification for the shared MATLAB/Octave binding uses
GNU Octave and records its version in the receipt.

Run the full registry against live references and export a site-independent
receipt. Diagnostic outcomes remain visible even when the release evidence
gate returns a failure.

```sh
python benchmarks/cross_binding/orchestrator.py --algorithms all --registry-cells \
  --threads 1 --libn4m-build dev-release --canonical-pls4all-only \
  --reference-backends registry --live-reference-only --n-runs 1 --workers 1 \
  --out-csv /tmp/qualification-registry.csv
python catalog/scripts/render_profile_crosswalk.py --output /tmp/qualification-crosswalk.json
python -m benchmarks.cross_binding.registry_evidence --csv /tmp/qualification-registry.csv \
  --crosswalk /tmp/qualification-crosswalk.json --out /tmp/qualification-evidence
```

A registry run writes scratch predictions. Refreshing a stored oracle requires
the explicit flag `--write-reference-oracles`. Use the live-only option for a
fresh required check. The canonical reference slot retains its identity when
a runtime is unavailable. The release checker also requires a successful full
held-out profile, actual binding operands and their comparison edges, native
compute-profile receipts, and catalog coverage for the same clean Git revision.

### Generic binding conformance

The role campaign fits or runs each generic method in a fresh portable build,
then exercises the same inputs through the actual Python, R, JS/WASM, Rust
linked, Rust dynamic and Octave endpoints. The report retains the checked
operation for each route. Fitted-state transfer is exercised where the public
role exposes it. For each host, the receipt identifies the artifact, input
fixture and execution transcript. Dedicated APIs have their own test paths.

Run the same staged-package command as the nightly workflow. Pass the built
`estimator_roles` test executables for the two Rust linkage modes, the directory
containing the Octave `+n4m` package, and the same portable library used in the
held-out prediction campaign.

```sh
python -m benchmarks.cross_binding.qualify_binding_roles \
  --native "$N4M_LIB_PATH" --runtime-revision "$(git rev-parse HEAD)" \
  --rust-linked "$rust_linked_estimator_roles" \
  --rust-dynamic "$rust_dynamic_estimator_roles" \
  --octave-package "$octave_package_dir" --out /tmp/qualification-evidence
```

Retain `binding-role-evidence-v1.json` and its `payloads/` beside the other
qualification receipts. Verification reads the stored artifacts and compares
scientific transcripts. Published documentation projects the outcomes and
recorded differences into the method table.

Use the artifact and companion `arrays/` directory to reproduce a result
without the libraries or original timing environment. For example, inspect
the comparison of the standalone native PLS model with sklearn:

```sh
python -m benchmarks.cross_binding.replay_evidence \
  /tmp/qualification-evidence/predict-evidence-v1.json pls-normal-tall-v1
```

The same command accepts frozen spectral scenario IDs from
`family-evidence-v1.json`; a frozen external operand has an output and no
timing. It also reproduces Jaccard overlap for selector masks. Different
registry backends have different measured time boundaries. Such cells carry
their individual boundaries and cannot support an end-to-end speed ratio.

## Reproduced registry differences

The original 1.5.2 PLS-LDA and PLS-logistic rows were reproduced with the
audit seed `1234567890`, 200 × 40 inputs, balanced sorted-target class labels,
and the actual three-class/two-component adapted parameters. With
scikit-learn 1.9.1 the respective relative RMSEs were about 0.007431 and
0.002991. scikit-learn 1.4.2 gives about 0.001242 for LDA. On the same native
latent array, the native LDA coefficients match an independent NumPy
pooled-covariance calculation using `n - classes`. The 1.9.1 sklearn
slopes differ on that array by the factor `200 / 197`. The latent arrays
also differ under the two solvers' stopping/certification policies.
Classification agreement on this specific cell is not score equivalence.

The old logistic registry wrapper fitted the sklearn head itself, so the
0.002991 figure described different latent arrays fed into a shared head.
The corrected route measures native baseline-class IRLS and compares it
informationally to sklearn's different penalty and score convention. The
QDA comparison used to compare native log decision scores to probabilities.
It now normalizes the native scores before comparing posterior probabilities;
a finite discrepancy of about 0.007514 remains on the 200 × 30 registry cell.

The seven required sklearn cells include five equivalent profiles and two
explicitly related ensembles. Bagging and random subspace use different
sample/feature RNGs throughout the registry's synthetic shape and distribution
design. Their measured deltas remain descriptive in each valid cell. The
fit-output control must beat the best constant for
the declared informative cell. The independent holdout controls recover a
known affine rank-one signal on disjoint rows for three seeds. Neither
control upgrades a related comparison into numerical parity.

Native selector paths now report actual Methods outputs. A batch R
diagnostic originally dropped its row-vector axes while loading a single
CSV column. The R adapter now makes that declared transformation in both
its batched and standalone routes. Other incompatible shapes fail.
Mask comparisons preserve feature identity and report Jaccard rather than
relative RMSE. The registry receipt lists residual selector divergences;
sampling, candidate searches, cutoffs, and fold choices need independent
family witnesses before they can qualify as equivalent. The source-only
AUSWAHL adapters for VISSA, Random Frog, Interval Random Frog and VIP-SPA
run against the pinned source in `parity/environments/env-py-registry-v1/source-references.lock`.
The drivers record the loaded source digest and scikit-learn version.
A common seed alone does not align distinct random streams, and an exact
mask on one cell does not establish equivalence across configurations.
The registry receipt includes a direct Methods comparison to each measured
reference and also records failed or unavailable reference roles as diagnostics.
O2PLS with OmicsPLS 2.1.0 produced
about 3.79e-10 relative RMSE against a 1e-10 declaration. That highlighted
discrepancy needs a targeted conditioning investigation before the
original threshold can be relabeled.

For a concrete method, select its reference from the registry receipt and
rerun the documented per-method command:

```sh
python parity/scripts/per_method_parity.py pls_qda \
  --reference ref_python_scikit_learn --sizes 200x30 --seed 1234567890
python parity/scripts/per_method_parity.py interval_select \
  --reference ref_r_pls --sizes 200x40 --seed 1234567890
python parity/scripts/per_method_parity.py o2pls \
  --reference ref_r_omicspls --sizes 200x30 --seed 1234567890
```

## Local CPU timing

Run the optional CPU scaling measurement on an idle Linux host after parity
and build jobs finish. Build the `n4m_qualify_predict` target with the
`blas-omp` preset and the exact `N4M_BUILD_GIT_REVISION`. Then use the same
executable and linked libraries for both CPU counts.

```sh
python -m benchmarks.cross_binding.qualify_thread_scaling \
  --native build/blas-omp/bench/cpp/n4m_qualify_predict \
  --revision "$(git rev-parse HEAD)" --out thread-scaling
```

The protocol uses one or four pinned CPUs from distinct Linux-reported cores
on one package and NUMA node. The four-CPU set includes the CPU used in the
single-CPU setting. Virtual machines report virtual placement. OpenMP uses
the corresponding CPU count and OpenBLAS is restricted to one thread. The
receipt records the loaded build and library hashes, OpenBLAS configuration,
and the worker affinities reported in an untimed probe when available.

Each fixed PLS, PCR and AOM case verifies output agreement before timing.

Run the all-operation CPU-build matrix after the live registry run and
receipt export. Build `dev-release`, `blas-on`, `omp-on` and `blas-omp`
with the same release revision. Give the matrix its own data directory
and use the seed of the live registry receipt.

```sh
N4M_BENCH_DATA_DIR="$variant_data" python -m benchmarks.cross_binding.orchestrator \
  --algorithms all --registry-cells --threads 1 2 --libn4m-build all-cpu \
  --canonical-pls4all-only --reference-backends none --n-runs 1 \
  --out-csv "$variant_csv" --force
python -m benchmarks.cross_binding.registry_variant_evidence \
  --csv "$variant_csv" --registry "$evidence/registry-evidence-v1.json" \
  --data-dir "$variant_data" --out "$evidence" --threads 1 2
```

`native-variant-registry-diagnostics-v1.json` records same-input native-build
parity against the portable library at allocation 1. It repeats accepted
canonical foreign comparisons where the live registry supplies one. These
are registry fit outputs, with requested thread allocations and loaded build
identity. The held-out compute profile above records acceleration witnesses.
The run alternates single, four, four, then single CPU blocks. Each block
warms up once and retains seven fit-and-predict elapsed samples by default.
The speed ratio is the single-CPU median divided by the four-CPU median for
the same case. It applies to the reported host, build and workload. Timing
from CI cannot be substituted for this run.
