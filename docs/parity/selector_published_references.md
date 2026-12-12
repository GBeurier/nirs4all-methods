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
| `selection.irf` | Yun et al. 2013 | libPLS 1.95 `irf` (the authors' code), GNU Octave; 70 lane cases in the deterministic lane, recorded draws injected (`selector_references/libpls_irf.py`) | stock `irf` on its own Octave stream (known-divergence: another chain); auswahl IntervalRandomFrog (known-divergence: fixed interval count, own CV and draws); former R `pls::simpls.fit` composition (known-divergence: fixed components, three-fold plan, top-k union) |
| `selection.ga` | Leardi 2000; Leardi and Lupiáñez González 1998 | Leardi's `gapls.m` (genpls.zip), GNU Octave | R plsVarSel `ga_pls` via genalg (known-divergence: different GA design) |
| `selection.vissa` | Deng et al. 2014, Analyst 139:4836 | Authors' MATLAB code of 3 April 2014 (SourceForge VISSA.rar, the version the paper links), GNU Octave | auswahl VISSA (known-divergence: fixed `n_features_to_select`, scikit-learn PLS without component optimisation, integer-truncated frequencies) |
| `selection.scars` | Zheng et al. 2012 | Paper-derived `selector_references/octave/scars_ref.m`, a sibling of libPLS `carspls` | none |
| `selection.pso` | Kennedy and Eberhart 1997 | Paper-derived shared-draw binary PSO (`run_pso_paper`) with the declared repair | pyswarms 1.3.0 `discrete.BinaryPSO` (equivalent-on-domain: exact where the repair never triggers) |
| `selection.uve` | Centner et al. 1996 | Paper-derived shared-draw UVE (`run_uve_paper`) | R plsVarSel `mcuve_pls` (known-divergence: Monte Carlo resampling and unit-amplitude noise) |
| `selection.emcuve` | Han et al. 2008 | Paper-derived ensemble of the UVE above, one noise record per member | none |
| `selection.stability` | Cai, Li and Shao 2008 (MC-UVE) | libPLS 1.95 `mcuvepls`, GNU Octave, with the declared top-k of the absolute reliability index | R plsVarSel `mcuve_pls` (known-divergence: Centner's UVE with artificial noise variables); R pls `simpls.fit` fold restatement (known-divergence: the former native rule) |
| `selection.iriv` | Yun et al. 2014 | libPLS 1.95 `iriv`, GNU Octave (statistics 1.7.7 `ranksum`) | libPLS `iriv` on its own Octave stream (known-divergence: another realisation); R pls `simpls.fit` composition (known-divergence: the former native rule) |
| `selection.randomization` | Phipson and Smyth 2010 (permutation p-value) | Paper-derived response-permutation test on the native permutations, restated from R pls 2.8.5 `simpls.fit` (`_SharedPermutationPlsReference`); no published implementation exists | Base R `sample()` permutations (known-divergence: another realisation of the null) |

Notes on individual selectors:

- **IRF.** `irf.m` returns its first ten ranked windows and fails below ten windows; the lane profiles narrow the
  window so every design keeps ten, and skip the 30 × 6 design. The native has no such limit. The final RMSECV
  scan over the top-j unions always centres X, as `irf.m` does whatever the pretreatment.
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
- **MC-UVE (stability).** Cai et al. (2008) eliminate the variables of low reliability, but no published package
  implements that cutoff: libPLS `mcuvepls` returns the reliability index and a ranking by the signed index. The
  native method therefore keeps a declared `top_k` of the largest absolute index and returns the libPLS ranking as
  `sorted_variables`. The paper's text could not be retrieved; the algorithm is taken from `mcuvepls` and
  secondary descriptions of the paper.
- **IRIV.** `iriv.m` redraws its binary matrix until every row keeps at least two variables, without a bound: it
  cannot terminate with three or fewer retained variables and almost never with four (probability 2.2e-8 per draw).
  The native refuses a round with fewer than five retained variables, and a round that removes every variable
  (`iriv.m` errors there), with `N4M_ERR_INVALID_ARGUMENT`. The reference is driven by its own runner
  `selector_references/octave/run_iriv.m` over a traced copy of `iriv.m` that only adds trace statements and that
  refusal. Octave `jsonencode` writes magnitudes below about 1e-15 as 0, so a p-value of 1.9e-16 arrives as 0; the
  absolute tolerance covers it. One `iriv.m` call costs about 1.3 to 3.9 s on the 36 x 10 to 40 x 20 lane cells
  against 7 to 26 ms natively.
- **Randomization.** Westad and Martens (2000), formerly cited, describe jack-knife significance tests of PLS
  coefficients in cross-validation (R `pls::jack.test`), not a response-permutation test. No package implements the
  native per-variable permutation selector (plsVarSel, pls, mvdalab and auswahl were checked), so its reference
  stays the paper-derived shared-draw procedure.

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
  - `itoolbox/`: `ipls.m`, `bipls.m`, `sipls.m`, `sub_iplsreverse.m`, `sub_pls_val.m`, `sub_pls.m` and
    `sub_pls_pre.m` of <https://github.com/ucph-chemometrics/iToolbox> at commit
    `6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba`, used by the deterministic biPLS, siPLS and iPLS cells. Their SHA-256
    values are pinned in `benchmarks/cross_binding/selector_references/itoolbox.py`.
  - `gui_spa/`: `spa.m`, `projections_qr.m` and `validation.m` of the authors' `gui_spa.zip` ("previous version"
    at <https://www.ele.ita.br/~kawakami/spa/>), used by the deterministic SPA and VIP-SPA cells. Their SHA-256
    values are pinned in `benchmarks/cross_binding/selector_references/spa.py`.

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
jsonlite for transport. biPLS, siPLS and iPLS call Nørgaard's iToolbox
(`ipls.m`, `bipls.m`, `sipls.m` and their `sub_pls*` helpers at commit
`6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba`) in GNU Octave 10.3 through
`benchmarks/cross_binding/selector_references/itoolbox.py`. The repository has
no license file, so the files are read from
`$N4M_SELECTOR_REFERENCES/itoolbox/`, checked against pinned SHA-256 values
and never redistributed; a no-op `pause.m` shadows the display pause of
`sipls.m`. Each model mean-centres X and autoscales Y inside each segment, as
the toolbox does. The Python VIP-SPA call uses auswahl 0.9.0 from the
commit pinned in `parity/environments/env-py-registry-v1/source-references.lock`
and scikit-learn 1.4.2. The pinned release supplies the estimator API used by
auswahl.

| Method | Published call | Matched comparison |
|---|---|---|
| BiPLS | iToolbox `bipls.m` (Octave) | Equidistant intervals as `bipls.m` builds them, the same maximum component count and contiguous manual segments. Native `rmse_path`, `removed_intervals`, kept intervals and best step against `RevRMSE`, `RevIntInfo` and the minimum of the path. PASS on all 62 cases. Secondary `mdatools::ipls(method = "backward")`, measured only: it picks components by its own rule and its final choice excludes the full model. |
| Interval select | iToolbox `ipls.m` (Octave) | The native windows as manual interval limits, read at the fixed component count (`iplsplot` locked mode). RMSECV of every window, best RMSECV, window start and index. PASS on all 62 cases. Secondary `mdatools::ipls(method = "forward")`, measured only: it can choose fewer components per window. |
| siPLS | iToolbox `sipls.m` (Octave) | Width-based intervals with a short tail as manual limits, same maximum component count and segments. RMSECV and first-local-minimum component count of every combination, candidate intervals, best RMSECV and components. Designs keep at least ten combinations, which `sipls.m` requires. PASS on all 62 cases. mdatools 0.15.0 has no siPLS. |
| Shaving | `plsVarSel::shaving` | The package defaults: kernel PLS, removal `max(1, round(prop * left))` down to `min.left`, the components chosen by CV or fixed, the last minimum of the CV error. Filters SR, VIP, LW and RC rotate across the designs. One profile records the `sample()` of the random `cvsegments`; the other passes consecutive segments as `fold_ids`. Native `rmse_by_step`, `components_by_step`, `retained_counts`, best step and error. PASS on all 62 cases (`benchmarks/cross_binding/selector_references/plsvarsel_selectors.py`). |
| SPA | the authors' `spa.m` (gui_spa, Octave) | Araújo et al. 2001 with the Galvão et al. 2008 elimination, run unchanged except for an output list extended to its phase traces and no-op display functions. Leave-one-out with `m_max = min(8, N - 2, K)`, and a contiguous validation fold with autoscaling, `m_min = 2` and the default `m_max`. Native chains, PRESS, phase-2 support, PRESS scree, critical PRESS and selection. PASS on all 62 cases. Secondaries, measured only: `plsVarSel::spa_pls` is sub-window permutation analysis, a different method under the same acronym; `auswahl.SPA` scores fixed-length chains on raw X by PLS cross-validation. |
| T² | `plsVarSel::T2_pls` | The calibration rows are the first `floor(n * ratio)` of a recorded `sample(n)`, as in `bve_pls`; the other rows test. The random CV segments of the two `plsr` calls per alpha are recorded too. Native rounded T² scores, limits, train and test RMSE, components and counts per alpha, the minimum-set selection and both RMSE values. PASS on all 62 cases. |
| Variable select | `plsVarSel::RC`, `SR`, `VIP` | RC and SR use `pls::plsr(method = "simpls")`, with centred X sent to SR. VIP uses the equivalent one-response kernel PLS loading weights. The package exports `RC` under that name. PASS on all 186 score and support comparisons. |
| WVC | `plsVarSel::WVC_pls` | Sample-standardized X, matched `ncomp` and normalization flag, threshold unset. Rank the final cumulative score column, canonicalizing the joint sign of W, P and Q. PASS on all 62 cases. |
| WVC threshold | `plsVarSel::WVC_pls(threshold = ...)` | Loading weights whose WVC is below the threshold are zeroed and the component recomputed before deflation (PLS-WVC2 of Lin et al. as used by Mehmood et al. 2020). The selection is the support of the nonzero weights. W, P and Q with one joint sign per component, the WVC matrix and its last column. PASS on all 62 cases. |
| VIP-SPA | `plsVarSel::VIP` then the authors' `spa.m` | No paper defines VIP-SPA. The composition keeps the columns with a calibration-row VIP above 1, from one or two unscaled kernel PLS components, then runs `spa.m` on them with the SPA profiles above and `m_min = 1`. VIP scores and mask plus the SPA traces. PASS on all 62 cases. Secondary `auswahl.VIP_SPA`, measured only: no reference, a fixed 0.3 VIP cut and auswahl's fixed-length SPA. |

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
