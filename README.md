<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
    <img alt="nirs4all-methods" src="assets/brand/horizontal.svg" width="440">
  </picture>
</p>

# nirs4all-methods (n4m)

The C++17 library `libn4m` implements methods for chemometrics and
near-infrared spectroscopy. Python, R, MATLAB/Octave, JavaScript/WebAssembly
and Rust call the public C interface.

Part of the [open-source NIRS tools](https://nirs4all.org/open-source-nirs-tools.html)
ecosystem: file readers, datasets, methods, browser modelling, reproducible pipelines,
papers, benchmarks, and release dashboards for near-infrared spectroscopy.

The `pls4all` package exposes a subset of Methods.

## Method comparisons

Browse the [method comparison table](https://methods.nirs4all.org/) for
available reference and binding evidence by method and scenario. See the
[benchmark protocol](docs/benchmarks/methodology.md) for the
numerical comparison rules.

## Quick start

### Python

```bash
python -m pip install nirs4all-methods pls4all scikit-learn
```

```python
import numpy as np
from n4m.estimators.regression.latent import PLS
from pls4all.sklearn import PLSRegression

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 8))
y = 2 * X[:, 3] - X[:, 6]

full = PLS(n_components=3).fit(X[:80], y[:80])
slim = PLSRegression(n_components=3).fit(X[:80], y[:80])
print(full.predict(X[80:]).shape, slim.predict(X[80:]).shape)
```

See the [Python build and loader guide](bindings/python/README.md) to use a
checkout's native library.

### R

Install from R-universe. Binary availability depends on the platform and R version.

```r
install.packages("n4m",     repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
install.packages("pls4all", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
```

See the [R build instructions](docs/bindings/r.md) to install from source.

```r
library(n4m)

x1 <- seq_len(24)
x2 <- sin(x1)
df <- data.frame(x1, x2, y = 2 * x1 - x2)
fit <- n4m::pls(y ~ ., data = df[1:20, ], ncomp = 2)
predict(fit, newdata = df[21:24, ])
```

### MATLAB / Octave

Build the MEX module following the [MATLAB / Octave guide](bindings/matlab/README.md)
and add `bindings/matlab` to the MATLAB or Octave path.

```matlab
X = [1 2 3; 4 5 6];
Xt = n4m.snv_transform(X);
disp(Xt);
```

### JavaScript

```bash
npm install @nirs4all/methods
```

See the [JavaScript guide](docs/bindings/js.md) for a first example.

### Rust

```bash
cargo add n4m@0.8
```

See the [Rust guide](bindings/rust/n4m/README.md) to build or load the native library.

---

## Method availability

The [role coverage table](docs/parity/estimator_roles_coverage.md) lists
the native operations available for each method. In 1.11, 280 of 288
catalogue entries have a role. Check the [validation matrix](https://methods.nirs4all.org/validation.html)
for comparisons by language, operation and reference implementation.
A successful comparison applies to the inputs and options shown.

## Documentation

- [What is new in 1.11](docs/intro/whats_new.md)
- [Coding agent instructions](AGENT_OPERATIONS.md)

- 🌐 **[Documentation site](https://methods.nirs4all.org/)** — method catalog, validation matrix and API guides
- 📊 **[Cross-binding benchmarks](docs/benchmarks/index.md)** — local runs and release evidence
- 🧪 **[Cross-binding runbook](benchmarks/cross_binding/README.md)** — registry refs, clean sweeps, git-pinned refs, and fixed-reference modes
- 🔬 **[Methodology](docs/benchmarks/methodology.md)** — reference policy and tolerances
- 🏗️ **[Architecture](docs/architecture/overview.md)** — memory model · error model · threading · serialization
- 🔎 **[R2 native artifact preflight](docs/native-default-r2.md)** — N4MM inspectors, limitations, archive boundary, and scientific links
- 📜 **[ABI reference](docs/abi/reference.md)** — `n4m_*` C ABI surface, stability policy, changes log
- **[Shared diagnostics and frozen PCA](docs/methods/intrinsic_diagnostics.md)** — method IDs, masks, calibration-only projection and binding examples
- 🔌 **Bindings** — [Python](docs/bindings/python.md) · [R](docs/bindings/r.md) · [MATLAB / Octave](docs/bindings/matlab.md) · [JS / WASM](docs/bindings/js.md)
- 🗃️ **Archived bindings** — [Android / JNI status](docs/bindings/android.md) and frozen PoCs under `bindings/_archive/`
- ✅ **[Parity methodology](docs/parity/methodology.md)** — external comparisons and verification of original methods
- 🛠️ **[Dev workflow](docs/dev/workflow.md)** · [build](docs/dev/build.md) · [testing](docs/dev/testing.md)
- 📦 **[Published releases](https://github.com/GBeurier/nirs4all-methods/releases/latest)**
- 🚀 **[Release & registration process](docs/dev/release_process.md)** — per-binding publish, artifacts, and CRAN / R-universe registration

---

## What's in the box

- **Models** — PLS regression family (NIPALS, SIMPLS, kernel, wide-kernel, SVD, power, randomized SVD, PCR), OPLS / OPLS-DA, PLSCanonical, PLSSVD, sparse SIMPLS, CPPLS, ECR, MIR-PLS, ridge PLS, robust PLS (partial robust M-regression), continuum regression, MB-PLS, LW-PLS, N-PLS, O2-PLS, missing-aware NIPALS, bagging / boosting / random-subspace ensembles, GPR-on-PLS, PLS-GLM (Gaussian / Poisson), PLS-DA / LDA / QDA / logistic / Cox, PDS / DS calibration transfer, **AOM-PLS** & **POP-PLS**.
- **Variable selection** — VIP / coefficient / SR rankers, SPA, CARS, GA-PLS, PSO, VISSA, IRIV, IRF, shaving, BVE, REP, IPW, ST-PLS, T2, WVC, EMCUVE, randomization, biPLS, siPLS, interval, stability, UVE, random frog, SCARS, VIP-SPA.
- **Diagnostics** — Hotelling T² · Q residuals · DModX · process monitoring with alarms · approximate PRESS · one-SE rule.
- **Preprocessing pipeline** — identity · center · autoscale · Pareto · SNV · MSC · EMSC · detrend · SG · ASLS · Norris-Williams · Haar wavelet · OSC · EPO.
- **Validation** — k-fold · LOO · holdout · external-fold · repeated k-fold · Monte-Carlo · Kennard-Stone · SPXY.
- **Metrics** — regression (RMSE/MAE/bias/R²/Q²/slope/intercept/RPD/RPIQ) · binary classification (sensitivity/specificity/balanced accuracy/precision/F1/MCC/AUC) · multiclass (macro/micro AUC) · calibration.

The [method catalogue](https://methods.nirs4all.org/methods/index.html) gives the full list.
The [architecture](docs/ARCHITECTURE.md) describes the design.

---

## Build

```bash
git clone https://github.com/GBeurier/nirs4all-methods.git && cd nirs4all-methods

# Reference build (single-thread, no BLAS — useful for parity)
cmake --preset dev-release
cmake --build --preset dev-release -j
ctest --preset dev-release --output-on-failure

# Production build (BLAS + OpenMP)
cmake --preset blas-omp
cmake --build --preset blas-omp -j

./build/blas-omp/cpp/cli/n4m_cli --version
./build/blas-omp/cpp/cli/n4m_cli --abi-info
```

The reference CPU build requires no external numerical library.
Other presets enable BLAS, OpenMP or CUDA.

---

## Run the cross-binding benchmark

```bash
# Install registry references into the benchmark environment.
python -m pip install -r parity/environments/env-py-registry-v1/requirements.lock
python -m pip install --no-deps -r parity/environments/env-py-registry-v1/source-references.lock

# Run the registry comparisons. The script configures and builds the library.
benchmarks/cross_binding/run_overnight.sh

# Include all CPU build variants.
FULL_MATRIX=1 benchmarks/cross_binding/run_overnight.sh

# Render an existing CSV only
python benchmarks/cross_binding/combine_and_render.py \
  --csvs benchmarks/cross_binding/results/full_matrix.csv \
  --out benchmarks/cross_binding/results/cross_binding.md
```

The overnight sweep writes local CSVs, logs and Markdown reports under
`benchmarks/cross_binding/results/`. See the
[cross-binding runbook](benchmarks/cross_binding/README.md) for environment
variables, resumption and reporting.

---

## License & citation

The project offers `CeCILL-2.1 OR AGPL-3.0-or-later` and a commercial licence.
See [`LICENSING.md`](LICENSING.md), the texts under
[`LICENSES/`](LICENSES/), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

```bibtex
@software{nirs4all_methods,
  author  = {Beurier, Grégory and contributors},
  title   = {nirs4all-methods: A portable Partial Least Squares engine with a stable C ABI},
  year    = {2026},
  url     = {https://github.com/GBeurier/nirs4all-methods},
  version = {1.11.0}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is provided.

---

## Method requests

Users can request a missing method through
[GitHub Issues](https://github.com/GBeurier/nirs4all-methods/issues). Please include
the reference and its version or a specification with a worked example,
expected inputs and outputs, and a small reproducible test case.

---

`n4m` builds on lessons learned from the experimental
[`aompls`](https://github.com/GBeurier/aompls) library and on the rich
PLS ecosystem in scikit-learn, R `pls` / `ropls` / `mixOmics` /
`plsVarSel`, and `nirs4all`.
