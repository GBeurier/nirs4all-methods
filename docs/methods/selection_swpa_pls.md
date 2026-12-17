# `swpa_pls` — n4m.feature_selection.wrapper.swpa_pls

_Namespace_: **`n4m.feature_selection.wrapper`** · _Fully-qualified_: `n4m.feature_selection.wrapper.swpa_pls` · _Catalog id_: `selection.swpa_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**R** · [Usage example](https://methods.nirs4all.org/methods/selection_swpa_pls.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1999)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/selection_swpa_pls.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `plsvarsel` | plsVarSel 0.10.0 spa_pls | `significance_test=signed_rank`, `permutation_rule=cumulative_prefixes` | — |

## Explanations

### Bibliographic source

Li, H.-D., Zeng, M.-M., Tan, B.-B., Liang, Y.-Z., Xu, Q.-S. & Cao, D.-S. (2010). *Recipe for revealing informative metabolites based on model population analysis*. Metabolomics 6(3), 353–361. [DOI](https://doi.org/10.1007/s11306-010-0213-z).

### Mathematical principle

Sample calibration rows and a feature subwindow independently in each replicate. Tune PLS by calibration LOO PRESS, then predict the complementary rows. For each sampled feature, shuffle its validation values and record the changed error. The Li regression profile uses validation RMSE and a two-sided Mann–Whitney rank-sum test with tie and continuity corrections. A selected feature has a positive mean error increase and a p-value below alpha.

### Appropriate uses

Identify predictors whose perturbation repeatedly worsens predictions across sampled combinations of bands. Run selection inside training folds.

### Limits and validation

One numeric response. The paper demonstrates classification with PLS-LDA. The native regression default applies the same screening idea with PLS1 and RMSE. plsVarSel 0.10.0 spa_pls is the primary regression reference, with known divergences from the Li profile. The authors' libPLS 1.95 spa.m uses PLS-LDA classification and is a known-divergence secondary. Features absent from all draws have no evidence.

### Implementation

Python uses `n4m.roles.method_class('selection.swpa_pls')(...)` and R uses `n4m::n4m_constructor('selection.swpa_pls')(...)`. The generic fit and transform use `cpp/include/n4m/estimator.h`. n_components caps latent variables, n_runs sets the replicate count, ratio sets the calibration share, window_size sets the number of predictors (0 means min(10, p)), alpha sets the strict cutoff and seed controls the native stream. preset='plsvarsel' uses paired signed ranks. permutation_rule=cumulative_prefixes additionally replays the package's tail, loss aggregation, unvisited p-value and fallback decisions. Each draw group contains row and feature permutations followed by one validation-row permutation per sampled column.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/swpa_selection.cpp

## Catalog note

Sample rows and feature subwindows repeatedly. Fit a PLS1 calibration on each
subwindow and compare held-out prediction errors before and after independently
permuting each sampled feature. The default uses the two-sample rank-sum
test and requires a positive mean loss increase. This is the regression
adaptation of the paper's PLS-LDA procedure. The plsvarsel preset uses
paired signed ranks and sets permutation_rule=cumulative_prefixes to match
plsVarSel's cumulative permuted loss, reverse one-sided alternative, unvisited
p-values of zero and decreasing-p fallback. Use this preset for stock replay.


_See also_: [methods index](index.md).