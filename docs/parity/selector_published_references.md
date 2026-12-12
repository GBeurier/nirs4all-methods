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
