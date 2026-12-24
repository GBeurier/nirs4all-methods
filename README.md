<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
    <img alt="nirs4all-methods" src="assets/brand/horizontal.svg" width="440">
  </picture>
</p>

# nirs4all-methods (n4m)

> A portable PLS / NIRS engine in **C++17** with a stable **C ABI**
> (`libn4m`) and thin first-class bindings for the **current target
> languages**: **Python, R, MATLAB / Octave, JS / WebAssembly, and Rust**.

The same numerical core powers every active binding: a model trained in
Python, R, MATLAB / Octave, or the browser is checked against the same
C++ parity contract and tolerance policy. Cross-checked against
scikit-learn, R `pls`, `ropls`, `mixOmics`, `ikpls`, and Octave
`plsregress`.

Part of the [open-source NIRS tools](https://nirs4all.org/open-source-nirs-tools.html)
ecosystem: file readers, datasets, methods, browser modelling, reproducible pipelines,
papers, benchmarks, and release dashboards for near-infrared spectroscopy.

> **Status**: V1 release line. See
> [developer documentation](docs/dev/documentation.md) for current contracts. `pls4all` is now
> a packaging subset name (slim PLS-only re-export of `n4m`); the
> underlying binary is always `libn4m`.

---

## Method comparisons

Browse the [method comparison table](https://methods.nirs4all.org/) for
available reference and binding evidence by method and scenario. See the
[benchmark protocol](docs/benchmarks/methodology.md) for timing scope and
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

**Install the released binaries from R-universe** (no C++/R toolchain to set up):

```r
install.packages("n4m",     repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
install.packages("pls4all", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))  # slim PLS-only subset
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

## Tier 1 + Tier 2 binding coverage

| Binding | Tier 1 surface | Tier 2 idiomatic form |
|---|---|---|
| **Python** (`n4m.<role>`, `pls4all.sklearn`) | Registry-driven tier-1 API + AOM/POP low-level ABI | sklearn-style estimators under role packages plus the mature slim PLS `pls4all.sklearn` subset |
| **R** (`n4m` package) | **COMPLETE** — 73 registry methods via `n4m_method()` and wrappers | NIRS-first idioms — base R formula+S3 (16 wrappers) · `pls`-compatible `plsr()` / `pcr()` · `mdatools`-compatible matrix `pls(x, y, ...)` |
| **MATLAB / Octave**  | Shared MEX/dispatcher surface over `libn4m`; CI-gated in Octave | **18 classdefs** + unified `n4m.fit(algo, X, y, ...)` factory; MATLAB release/runtime checked manually |
| **JS / WebAssembly** | Current target binding; packaged separately from the desktop-language surfaces | Browser / npm-facing wrappers over the same C ABI / WASM core |
| **Rust** ([`n4m`](bindings/rust/n4m/README.md)) | Linked or dynamic C ABI | Safe entry points for supported native roles and portable fitted state |

Cross-binding parity: every binding's SIMPLS predictions match the
shared fixture within `rmse_rel < 1e-12` for the committed smoke matrix. See
[`docs/parity/`](docs/parity/) and the
[benchmark guide](docs/benchmarks/index.md).

---

## Method availability map

This table condenses the cross-binding benchmark matrix into a "where do I
find this method?" view. `Python`, `R` and `MATLAB` list external reference
libraries observed in the benchmark; `nirs4all` is the sanctioned in-tree
Python reference provider for methods that do not have a packaged external
implementation.

| Method | Backend C++ | n4m R | n4m MATLAB | Python | R | MATLAB |
|---|---:|---|---|---|---|---|
| `pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | `scikit-learn`<br>`ikpls` | `pls`<br>`mixOmics` | `Octave plsregress` |
| `pcr` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | `scikit-learn` | `pls` | — |
| `opls` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `ropls` | — |
| `sparse_simpls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | `mixOmics`<br>`spls` | — |
| `di_pls` | ✓ | `di_pls()` | `n4m.di_pls` | `diPLSlib` | — | — |
| `recursive_pls` | ✓ | `dispatcher` | `MEX/dispatcher`<br>`classdef/factory` | `scikit-learn` | `pls` | — |
| `cppls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | `pls` | — |
| `weighted_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | `scikit-learn` | — | — |
| `robust_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | `chemometrics` | — |
| `ridge_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | `scikit-learn` | — | — |
| `continuum_regression` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | `JICO` | — |
| `n_pls` | ✓ | `dispatcher` | `MEX/dispatcher`<br>`classdef/factory` | `tensorly` | — | — |
| `kernel_pls_rbf` | ✓ | `n4m_method("kernel_pls", ...)` | `n4m.kernel_pls` | — | `kernlab+pls` | — |
| `o2pls` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `OmicsPLS` | — |
| `approximate_press` | ✓ | `approximate_press()` | `n4m.approximate_press` | — | `pls` | — |
| `pls_diagnostic_t2` | ✓ | — | — | — | `mdatools` | — |
| `pls_diagnostic_q` | ✓ | — | — | — | `mdatools` | — |
| `pls_monitoring` | ✓ | `pls_monitoring()` | `n4m.pls_monitoring` | — | `mdatools` | — |
| `one_se_rule` | ✓ | `one_se_rule()` | `n4m.one_se_rule` | — | `pls` | — |
| `so_pls` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `multiblock` | — |
| `on_pls` | ✓ | `on_pls_fit()` | `n4m.on_pls` | `OnPLS` | — | — |
| `rosa` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `multiblock` | — |
| `vissa_select` | ✓ | `dispatcher` | `MEX/dispatcher` | `auswahl` | — | — |
| `pso_select` | ✓ | `dispatcher` | `MEX/dispatcher` | `pyswarms` | — | — |
| `gpr_pls` | ✓ | `dispatcher` | `MEX/dispatcher` | `scikit-learn` | — | — |
| `bagging_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | `scikit-learn` | — | — |
| `boosting_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | `mboost` | — |
| `random_subspace_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher` | `scikit-learn` | — | — |
| `pls_glm` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsRglm` | — |
| `pls_qda` | ✓ | `dispatcher` | `MEX/dispatcher` | `scikit-learn` | — | — |
| `pls_cox` | ✓ | `pls_cox_fit()` | `n4m.pls_cox` | — | `plsRcox` | — |
| `pds` | ✓ | `pds_fit()` | `n4m.pds` | — | `base` | — |
| `ds` | ✓ | `ds_fit()` | `n4m.ds` | — | `base` | — |
| `mir_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | — | — |
| `missing_aware_nipals` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | `softImpute` | — |
| `sparse_pls_da` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `mixOmics`<br>`spls` | — |
| `group_sparse_pls` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `sgPLS` | — |
| `fused_sparse_pls` | ✓ | `dispatcher` | `MEX/dispatcher` | — | — | — |
| `pls_diagnostic_dmodx` | ✓ | — | — | — | `mdatools` | — |
| `mb_pls` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | `nirs4all` | — | — |
| `lw_pls` | ✓ | `dispatcher` | `MEX/dispatcher` | `nirs4all` | — | — |
| `pls_lda` | ✓ | `dispatcher` | `MEX/dispatcher` | `scikit-learn` | — | — |
| `pls_logistic` | ✓ | `dispatcher` | `MEX/dispatcher` | `scikit-learn` | — | — |
| `aom_preprocess` | ✓ | `dispatcher` | `MEX/dispatcher` | `nirs4all` | — | — |
| `aom_pls` / `aompls` | ✓ | `dispatcher` | `MEX/dispatcher` | `nirs4all` `AOMPLSRegressor` | — | — |
| `pop_pls` / `poppls` | ✓ | `dispatcher` | `MEX/dispatcher` | `nirs4all` `POPPLSRegressor` | — | — |
| `variable_select_vip` | ✓ | `vip_select()` | `n4m.vip_select` | — | `plsVarSel` | — |
| `variable_select_coef` | ✓ | — | — | — | `pls` | — |
| `variable_select_sr` | ✓ | — | — | — | `plsVarSel` | — |
| `interval_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `mdatools` | — |
| `bipls_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `mdatools` | — |
| `sipls_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | — | — |
| `stability_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `uve_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `spa_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `cars_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `enpls` | — |
| `random_frog_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | — | `libPLS` |
| `scars_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | — | — |
| `ga_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `shaving_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `bve_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `t2_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `wvc_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `wvc_threshold_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `emcuve_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `randomization_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `pls+stats` | — |
| `rep_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `ipw_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `st_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | `plsVarSel` | — |
| `ecr` | ✓ | `dispatcher`<br>`formula/S3` | `MEX/dispatcher`<br>`classdef/factory` | — | — | `libPLS` |
| `iriv_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | — | `libPLS` |
| `irf_select` | ✓ | `dispatcher` | `MEX/dispatcher` | — | — | `libPLS` |
| `vip_spa_select` | ✓ | `dispatcher` | `MEX/dispatcher` | `auswahl` | — | — |

---

## Documentation

- [What is new in 1.11](docs/intro/whats_new.md)
- [Coding agent instructions](AGENT_OPERATIONS.md)

- 🌐 **[Documentation site](https://methods.nirs4all.org/)** — method catalog, validation matrix and API guides
- 📊 **[Cross-binding benchmarks](docs/benchmarks/index.md)** — local runs and release evidence
- 🧪 **[Cross-binding runbook](benchmarks/cross_binding/README.md)** — registry refs, clean sweeps, git-pinned refs, and legacy fixed-reference modes
- 🔬 **[Methodology](docs/benchmarks/methodology.md)** — reference policy, tolerances, threading, hardware
- 🏗️ **[Architecture](docs/architecture/overview.md)** — memory model · error model · threading · serialization
- 🔎 **[R2 native artifact preflight](docs/native-default-r2.md)** — N4MM v2 inspectors, limitations, archive boundary, and scientific links
- 📜 **[ABI reference](docs/abi/reference.md)** — `n4m_*` C ABI surface, stability policy, changes log
- **[Shared diagnostics and frozen PCA](docs/methods/intrinsic_diagnostics.md)** — method IDs, masks, calibration-only projection and binding examples
- 🔌 **Bindings** — [Python](docs/bindings/python.md) · [R](docs/bindings/r.md) · [MATLAB / Octave](docs/bindings/matlab.md) · [JS / WASM](docs/bindings/js.md)
- 🗃️ **Archived bindings** — [Android / JNI status](docs/bindings/android.md) and frozen PoCs under `bindings/_archive/`
- ✅ **[Parity methodology](docs/parity/methodology.md)** — external comparisons and verification of original methods
- 🛠️ **[Dev workflow](docs/dev/workflow.md)** · [build](docs/dev/build.md) · [testing](docs/dev/testing.md)
- 📦 **[Published releases](https://github.com/GBeurier/nirs4all-methods/releases/latest)** — published assets only; the local R2 candidate is unavailable until its signed release manifest and artifacts are locked
- 🚀 **[Release & registration process](docs/dev/release_process.md)** — per-binding publish, the **exact files to upload**, and CRAN / R-universe registration

---

## What's in the box

- **Models** — PLS regression family (NIPALS, SIMPLS, kernel, wide-kernel, SVD, power, randomized SVD, PCR), OPLS / OPLS-DA, PLSCanonical, PLSSVD, sparse SIMPLS, CPPLS, ECR, MIR-PLS, ridge PLS, robust PLS (partial robust M-regression), continuum regression, MB-PLS, LW-PLS, N-PLS, O2-PLS, missing-aware NIPALS, bagging / boosting / random-subspace ensembles, GPR-on-PLS, PLS-GLM (Gaussian / Poisson), PLS-DA / LDA / QDA / logistic / Cox, PDS / DS calibration transfer, **AOM-PLS** & **POP-PLS** (the scientific differentiator).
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

Zero mandatory dependencies — no Eigen, no Boost, no BLAS, no pybind11,
no Rcpp on the install path. Accelerated backends (BLAS / OpenMP /
CUDA) plug in via CMake presets without changing the ABI.

---

## Run the cross-binding benchmark

```bash
# Install registry references into the benchmark environment.
python -m pip install -r parity/environments/env-py-registry-v1/requirements.lock
python -m pip install --no-deps -r parity/environments/env-py-registry-v1/source-references.lock

# Complete overnight canonical method/reference matrix.
# Default: registry cells + registry-declared external references only.
# Skips cells already present in results/full_matrix.csv.
# Env overrides: FORCE=1 RERUN_FAILED=1 THREADS="1 3 10" N_RUNS=40.
# N_RUNS is the adaptive total-run cap, including the warmstart.
benchmarks/cross_binding/run_overnight.sh

# Exhaustive stress matrix: all n4m bindings/tiers, all CPU libn4m
# backend variants, the default 11-size dataset sweep, threads 1/3/10,
# and the registry-declared external references.
FULL_MATRIX=1 benchmarks/cross_binding/run_overnight.sh

# Legacy fixed-reference cross-product too. This is useful for auditing
# external-library coverage, and may emit NOT_IMPLEMENTED for algorithms
# that sklearn / ikpls / ropls / mixOmics / plsregress do not support.
FULL_MATRIX=1 REFERENCE_BACKENDS=all benchmarks/cross_binding/run_overnight.sh

# Include the CUDA build too when CUDA is available.
FULL_MATRIX=1 LIBP4A_BUILD=all benchmarks/cross_binding/run_overnight.sh

# Render an existing CSV only
python benchmarks/cross_binding/combine_and_render.py \
  --csvs benchmarks/cross_binding/results/full_matrix.csv \
  --out benchmarks/cross_binding/results/cross_binding.md
```

The overnight sweep writes local CSVs, logs and Markdown reports under
`benchmarks/cross_binding/results/`. The release comparison site uses
qualified evidence for the exact source revision and requires local visual
approval before publication.

Full re-run commands in
[`docs/benchmarks/methodology.md`](docs/benchmarks/methodology.md).

---

## License & citation

`nirs4all-methods` is dual-licensed open-source — **`CeCILL-2.1 OR AGPL-3.0-or-later`** (your
choice; CeCILL-2.1 is recognised by French law and GPL-family-compatible) — with an optional
**commercial license** for closed-source / SaaS use. For any commercial use, contact
<nirs4all-admin@cirad.fr>. See [`LICENSING.md`](LICENSING.md), the texts under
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

## Roadmap

`n4m` keeps the detailed historical phase log in
[developer documentation](docs/dev/documentation.md). The active roadmap is now focused on the current
target bindings and their shared parity surface.

| Target surface | Goal |
|---|---|
| Python / R | keep the full-catalog raw + idiomatic surfaces parity-gated and releaseable |
| MATLAB / Octave | keep the shared `+n4m` package precise: Octave in CI, MATLAB manual runtime/release checks |
| JS / WebAssembly | npm + browser package over the full method catalog |

Historical binding prototypes remain under `bindings/_archive/`.

### Method requests

Users can request a missing method through
[GitHub Issues](https://github.com/GBeurier/nirs4all-methods/issues). Please include
the reference and its version or a specification with an analytic witness,
expected inputs and outputs, and a small reproducible test case.

---

`n4m` builds on lessons learned from the experimental
[`aompls`](https://github.com/GBeurier/aompls) library and on the rich
PLS ecosystem in scikit-learn, R `pls` / `ropls` / `mixOmics` /
`plsVarSel`, and `nirs4all`.
