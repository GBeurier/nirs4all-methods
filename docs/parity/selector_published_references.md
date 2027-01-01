# Stochastic PLS selectors against their published implementations

The comparisons below use published implementations on specific parameter
settings. For current primary and secondary references, consult the
<a href="../validation.html">validation matrix</a> and the [protocol](../benchmarks/protocol.md).

## Recorded draws

A shared seed can produce different draws in different libraries. The driver
records the random calls made by the reference.

- R: `base::sample`, `stats::runif` and `stats::rnorm` are traced;
- GNU Octave: path-first shadows of `rand`, `randn`, `randperm`, `randi` and `randsample`;
- NumPy: the `numpy.random` functions are wrapped.

The records become the native `draws` fit input (ABI 2.29, `N4M_FIT_INPUT_DRAWS`). With `draws`, the role
consumes one record per random call in its documented order instead of its SplitMix64 stream, and refuses a record
of the wrong length or domain, a missing record and an unconsumed record. Without `draws`, the selector stays
deterministic per `seed`. When selection is compared, the driver checks the selected indices exactly.
Continuous criteria such as RMSECV use an elementwise allowance of
`1e-12 + 1e-10 × |reference|`.

## Choosing the comparison

| Operation | Reference used by the driver | What to check |
| --- | --- | --- |
| CARS | libPLS 1.95 `carspls` in Octave | Compare the elimination path with the same folds, component choice and pretreatment. The `libpls_1_95` preset ranks coefficients in the original predictor units. |
| GA-PLS | Leardi's `gapls.m` in Octave | Match the evaluation budget and replay the random choices. |
| BVE, REP and IPW | R plsVarSel | Match the removal or reweighting rule. IPW has a `plsvarsel` preset. |
| IRF and IRIV | libPLS 1.95 | Check autoscaling at each step. Native IRIV continues with backward elimination below five variables. The `libpls_1_95` preset refuses the small sampling round. |
| Stability | libPLS `mcuvepls` | Compare the reliability scores and signed ranks. An extra cutoff to form a subset is a separate choice. |
| UVE | R plsVarSel `mcuve_pls` | A Monte Carlo comparison covers that profile only. The default jackknife estimates stability from different fits. |

## Run the comparison

Set `N4M_LIB_PATH` to the shared library. With the dependencies below,
run the following example from the repository root.

```bash
out=$(mktemp -d)
.venv/bin/python -m benchmarks.cross_binding.qualify_selector_published \
  --library "$N4M_LIB_PATH" --out "$out" --only selection.cars,selection.ga
```

Read each cell in `selector-published-reference-v1.json`. A missing
reference can produce a skipped cell even when the command succeeds.
A failure or execution error gives a nonzero exit status.

## Optional timings

The timing runs use each implementation's own random stream. The numerical
comparison uses recorded draws. Do not infer the timing of the replay from
these measurements.

```bash
out=$(mktemp -d)
.venv/bin/python -m benchmarks.cross_binding.qualify_selector_published \
  --library "$N4M_LIB_PATH" --out "$out" --only selection.ga --time-repeats 2
.venv/bin/python -m benchmarks.cross_binding.selector_published_campaign \
  "$out/selector-published-reference-v1.json" --out "$out/campaign"
```

## Dependencies by reference

- R with plsVarSel 0.10 and pls 2.8-5 (`N4M_RSCRIPT` selects `Rscript`);
- GNU Octave with the statistics package (`N4M_OCTAVE` selects `octave-cli`); the libPLS 1.95 sources are the
  vendored copy in `bindings/octave/libPLS_1.95`;
- Python with the pinned auswahl environment for VIP and VIP-SPA;
- the authors' GA-PLS and VISSA sources. Download them into `$N4M_SELECTOR_REFERENCES` (default `~/.cache/n4m-selector-references`):
  - `genpls/`: the files of `genpls.zip` inside the archive of <https://ucphchemometrics.com/pls-genetic/>;
  - `vissa_S/`: the files of `VISSA.rar` from <https://sourceforge.net/projects/multivariate-analysis/files/VISSA/>.
  - `itoolbox/`: `sipls.m`, `sub_pls_val.m`, `sub_pls.m` and `sub_pls_pre.m` from
    [iToolbox](https://github.com/ucph-chemometrics/iToolbox) at commit
    `6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba`. The driver checks the SHA-256 pins
    in `benchmarks/cross_binding/selector_references/itoolbox.py`.
  - `gui_spa/`: `spa.m`, `projections_qr.m` and `validation.m` of the authors' `gui_spa.zip` ("previous version"
    at <https://www.ele.ita.br/~kawakami/spa/>), used by the deterministic SPA cells. Their SHA-256
    values are pinned in `benchmarks/cross_binding/selector_references/spa.py`.

  The driver checks their SHA-256 against the values pinned in
  `benchmarks/cross_binding/qualify_selector_published.py` and refuses a modified file.

## Deterministic selectors

Use `--deterministic` to select the separate set of cases. Some comparisons
supply fold assignments or record random resampling even when the selection
rule is deterministic given those folds. Check the compared fields for
each profile in `benchmarks/cross_binding/selector_references/`.
