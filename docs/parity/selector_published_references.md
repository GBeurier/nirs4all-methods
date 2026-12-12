# Stochastic PLS selectors against their published implementations

Twelve PLS variable selectors implement the algorithm of the paper that their method page cites. Each one is
checked against one **primary reference**, the authors' code or the most established package when the authors
published none. The primary reference alone gives the verdict. Other published implementations are
**secondary references**: their status (equivalent, equivalent-on-domain, known-divergence) is documented and never
changes the verdict.

## Recorded draws

A random selector can only be compared exactly when both sides use the same random numbers. The harness runs the
reference with its random calls recorded:

- R: `base::sample`, `stats::runif` and `stats::rnorm` are traced;
- GNU Octave: path-first shadows of `rand`, `randn`, `randperm`, `randi` and `randsample`;
- NumPy: the `numpy.random` functions are wrapped.

The records become the native `draws` fit input (ABI 2.29, `N4M_FIT_INPUT_DRAWS`). With `draws`, the role
consumes one record per random call in its documented order instead of its SplitMix64 stream, and refuses a record
of the wrong length or domain, a missing record and an unconsumed record. Without `draws`, the selector stays
deterministic per `seed`. The selected variables and the exposed criteria (test errors, frequencies, RMSECV
traces, stabilities) must then agree within **atol 1e-12 + rtol 1e-10**, elementwise.

## Reference per selector

| Method | Paper | Primary reference | Secondary references (status) |
|---|---|---|---|
| `selection.bve` | Mehmood et al. 2011 | R plsVarSel 0.10 `bve_pls` (pls 2.8-5) | none |
| `selection.rep` | Mehmood et al. 2011 | R plsVarSel 0.10 `rep_pls` | none |
| `selection.ipw` | Forina et al. 1999 | R plsVarSel 0.10 `ipw_pls` | none |
| `selection.st` | Sæbø et al. 2008 | R plsVarSel 0.10 `stpls` | none |
| `selection.cars` | Li et al. 2009 | libPLS 1.95 `carspls` (originalVersion 1), GNU Octave | auswahl CARS (known-divergence: different sampling and fold design; not run); R carsAlgo 0.5.0 (known-divergence: own feature budget and weighted draws); R enpls 6.1.1 (known-divergence: ensemble importance, no CARS elimination) |
| `selection.random_frog` | Li, Xu and Liang 2012 | libPLS 1.95 `randomfrog_pls`, GNU Octave | auswahl RandomFrog (known-divergence: own proposal chain) |
| `selection.ga` | Leardi 2000; Leardi and Lupiáñez González 1998 | Leardi's `gapls.m` (genpls.zip), GNU Octave | R plsVarSel `ga_pls` via genalg (known-divergence: different GA design) |
| `selection.vissa` | Deng et al. 2014, Analyst 139:4836 | Authors' MATLAB code of 3 April 2014 (SourceForge VISSA.rar, the version the paper links), GNU Octave | auswahl VISSA (known-divergence: fixed `n_features_to_select`, scikit-learn PLS without component optimisation, integer-truncated frequencies) |
| `selection.scars` | Zheng et al. 2012 | Paper-derived `selector_references/octave/scars_ref.m`, a sibling of libPLS `carspls` | none |
| `selection.pso` | Kennedy and Eberhart 1997 | Paper-derived shared-draw binary PSO (`run_pso_paper`) with the declared repair | pyswarms 1.3.0 `discrete.BinaryPSO` (equivalent-on-domain: exact where the repair never triggers) |
| `selection.uve` | Centner et al. 1996 | Paper-derived shared-draw UVE (`run_uve_paper`) | R plsVarSel `mcuve_pls` (known-divergence: Monte Carlo resampling and unit-amplitude noise) |
| `selection.emcuve` | Han et al. 2008 | Paper-derived ensemble of the UVE above, one noise record per member | none |

Notes on individual selectors:

- **VISSA.** The later File Exchange version of VISSA (BSD-2, August 2014) is a different procedure, not a
  correction of the code the paper links, and is not ported.
- **SCARS.** No implementation of the paper was published. H. D. Li's `scarspls.m` is a simplified CARS, a different
  method. The reference is written from the paper so that every step it shares with CARS is the libPLS code; the
  choices the paper leaves open are listed in `cpp/src/core/scars_selection.hpp`.
- **PSO.** A mask with fewer than `n_components` variables gets random unselected variables turned on until it has
  `n_components`. This **declared repair** is not part of the published binary PSO. Its draws come from the draw
  source like every other random call, and the number of repaired positions is reported as the scalar `n_repairs`.
  pyswarms has no repair and shares one vector of position uniforms across the particles (the native record is
  that vector repeated per particle), so it is compared only on cells where the repair does not trigger.
- **UVE and EMCUVE.** The artificial variables are `noise_scale · U(0, 1)` without standardization. The default
  `noise_scale` 1e-10 follows Centner et al.; `noise_features = 0` adds as many artificial variables as X has
  columns, and `cv = 0` uses leave-one-out. The opt-in `N4M_RNG_MT_R` path still reproduces plsVarSel `mcuve_pls`
  and is checked by the ctest `test_uve_r_exact`.

## Running the harness

```bash
.venv/bin/python -m benchmarks.cross_binding.qualify_selector_published \
    --library build/dev-release/cpp/src/libn4m.so --out <dir> [--only selection.cars,selection.ga]
```

The command writes `<dir>/selector-published-reference-v1.json` with one cell per method, reference, data shape and
parameter set: its status, the number of draw records, the reference versions, the comparison of the selected
variables and the largest absolute difference of every compared criterion. It exits non-zero when a cell fails or
errors. A cell whose reference sources are missing locally is skipped.

## Timings and the anchored campaign

With `--time-repeats N` the harness also clocks each side on its own random stream: the native fit through the C
ABI without `draws`, and the published call without recording (R before its traces are installed, GNU Octave in a
separate run without the recording shadows, Python references in process). Each clock is the median of `N` calls
after one discarded warm-up, inside the process that runs the method, so interpreter start-up and data exchange are
excluded. Timing needs no parity: the compared outputs still come from the draw-replay runs.

```bash
.venv/bin/python -m benchmarks.cross_binding.qualify_selector_published \
    --library build/dev-release/cpp/src/libn4m.so --out <dir> --time-repeats 5
.venv/bin/python -m benchmarks.cross_binding.selector_published_campaign \
    <dir>/selector-published-reference-v1.json --out <dir>/campaign
```

`selector_published_campaign.py` writes one anchored-campaign case per method, data set and native parameter set:
the native C++ run (output of the draw-replay fit, own-stream clock), the primary reference (`relation: primary`,
which alone gives the verdict) and the secondary references (`relation: secondary`, measured against the native
output and never changing the verdict). Pass `<dir>/campaign` to `report_anchored_campaign.py` as one more campaign
directory. `plsVarSel::mcuve_pls` runs as a secondary of UVE on its own R stream (known divergence); the other
declared secondaries (auswahl, carsAlgo, enpls, plsVarSel `ga_pls`) are not run.

Requirements:

- R with plsVarSel 0.10 and pls 2.8-5 (`N4M_RSCRIPT` selects `Rscript`);
- GNU Octave with the statistics package (`N4M_OCTAVE` selects `octave-cli`); the libPLS 1.95 sources are the
  vendored copy in `bindings/octave/libPLS_1.95`;
- Python with pyswarms 1.3.0 and scikit-learn;
- the authors' GA-PLS and VISSA sources. They carry no redistribution license, so the repository never contains
  them. Download them into `$N4M_SELECTOR_REFERENCES` (default `~/.cache/n4m-selector-references`):
  - `genpls/`: the files of `genpls.zip` inside the archive of <https://ucphchemometrics.com/pls-genetic/>;
  - `vissa_S/`: the files of `VISSA.rar` from <https://sourceforge.net/projects/multivariate-analysis/files/VISSA/>.

  The harness checks their SHA-256 against the values pinned in
  `benchmarks/cross_binding/qualify_selector_published.py` and refuses a modified file.

## Deterministic selectors

Run the same harness with `--deterministic --time-repeats 3`. It reuses all 31
distinct seeded band designs from the stochastic lane and runs two parameter
profiles on each. Reference and native calls consume the same binary64 arrays.
Selection compares sorted zero-based supports exactly. Numeric outputs use the
elementwise budget `1e-12 + 1e-10 * abs(reference)`. The receipt includes
maximum absolute and relative differences for each comparable field. A nonzero
difference against a reference zero has no finite relative error and is
reported separately.

R calls use mdatools 0.15.0, plsVarSel 0.10.0, and pls 2.8-5 on R 4.3.3, with
jsonlite for transport. The Python VIP-SPA call uses auswahl 0.9.0 from the
commit pinned in `parity/environments/env-py-registry-v1/source-references.lock`
and scikit-learn 1.4.2. The pinned release supplies the estimator API used by
auswahl.

| Method | Published call | Matched comparison |
|---|---|---|
| BiPLS | `mdatools::ipls(method = "backward")` | Explicit one-based contiguous band limits, including a short tail. Native fold assignments and local centring. `int.niter` caps the deletion count at the native minimum interval count. PRIMARY FAIL. The package can choose fewer components and its final choice excludes the full model. |
| Interval select | `mdatools::ipls(method = "forward")` | One forward iteration scans the native fixed-width windows, including overlap when appropriate. Both use the same explicit folds and local centring. PRIMARY FAIL. The package can choose fewer components per window. |
| siPLS | mdatools 0.15.0 | No published implementation found in mdatools. The R pls exhaustive harness remains primary. MATLAB iToolbox publishes siPLS separately. |
| Shaving | `plsVarSel::shaving` | Absolute coefficients, fixed maximum components per subset, unscaled SIMPLS and matched consecutive folds. PRIMARY FAIL. It rounds removals to nearest and sizes its path from `min.left`. Native takes the ceiling and runs `n_steps`. |
| SPA | `plsVarSel::spa_pls` | The package samples sub-windows and applies a paired Wilcoxon test. PRIMARY FAIL on exact support against the native Successive Projections chain. |
| T² | `plsVarSel::T2_pls` | Same alpha grid and five-variable minimum. The first native fold supplies test rows to the package. PRIMARY FAIL. Reference loading weights come from its calibration fit with an internally CV-selected component count, and the final supports are evaluated on a single test set. |
| Variable select | `plsVarSel::RC`, `SR`, `VIP` | RC and SR use `pls::plsr(method = "simpls")`, with centred X sent to SR. VIP uses the equivalent one-response kernel PLS loading weights. The package exports `RC` under that name. PASS on all 186 score and support comparisons. |
| WVC | `plsVarSel::WVC_pls` | Sample-standardized X, matched `ncomp` and normalization flag, threshold unset. Rank the final cumulative score column, canonicalizing the joint sign of W, P and Q. PASS on all 62 cases. |
| WVC threshold | `plsVarSel::WVC_pls(threshold = ...)` | Absolute cutoff and factor zero. PRIMARY FAIL from component two. The package thresholds weights during component extraction and deflation. Native thresholds the final ordinary WVC score. |
| VIP-SPA | `auswahl.VIP_SPA` | One and two unscaled PLS components, `top_k` and the package's fixed 0.3 VIP mask. PRIMARY FAIL in SPA after the VIP scores and mask match. The package compares chains from every eligible starting column using PLS cross-validation. |

The WVC comparison includes all scores the current C ABI returns. Its
`wvc_scores` view exposes the first `p` entries of the row-major
`p × n_components` matrix. `final_scores` separately exposes the last
component's cumulative scores for every variable. On the same designs the
former R pls primaries reproduced 186 variable-selection masks and 62 WVC
masks, respectively. Their measured status is equivalent on that domain.

The campaign exporter writes deterministic scopes when the measured method
passes and its reference ID matches the declared primary. A proposed primary
that fails stays in the detailed qualification receipt with its original
operands and differences. The anchored campaign gets the successful
contributions and the existing primaries retain the verdict on other methods.

Package documentation is available for [mdatools interval PLS](https://mda.tools/docs/ipls.html),
[plsVarSel manual](https://cran.r-project.org/web/packages/plsVarSel/refman/plsVarSel.html),
[auswahl wavelength selection](https://auswahl.readthedocs.io/en/latest/point_selection.html),
[MATLAB iToolbox](https://github.com/ucph-chemometrics/iToolbox).
