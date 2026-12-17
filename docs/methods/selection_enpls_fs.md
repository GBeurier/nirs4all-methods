# `enpls_fs` — n4m.feature_selection.wrapper.enpls_fs

_Namespace_: **`n4m.feature_selection.wrapper`** · _Fully-qualified_: `n4m.feature_selection.wrapper.enpls_fs` · _Catalog id_: `selection.enpls_fs`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**R** · [Usage example](https://methods.nirs4all.org/methods/selection_enpls_fs.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1897)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/selection_enpls_fs.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Cao, D.-S., Liang, Y.-Z., Xu, Q.-S., Yun, Y.-F. & Li, H.-D. (2011). *Toward better QSAR/QSPR modeling: simultaneous outlier detection and variable selection using distribution of model features*. Journal of Computer-Aided Molecular Design 25(1), 67–80. [DOI](https://doi.org/10.1007/s10822-010-9401-1).

Xiao, N., Cao, D.-S., Li, M.-Z. & Xu, Q.-S. (2025). *enpls: Ensemble Partial Least Squares Regression*, 6.1.1. [Package DOI](https://doi.org/10.32614/CRAN.package.enpls).

### Mathematical principle

Fit a sequence of PLS1 models on resampled rows. Autoscale each replicate's predictors with its sample standard deviations. Choose the component count by adjusted CV RMSEP over positive component counts. The adjusted MSEP adds the full-fit training MSE to PRESS/n and subtracts the fold-size-weighted all-row MSE of the fold fits. Score feature j as |mean(b_j)|/sd(b_j), with sample SD over the resampled coefficients. The coefficient matrix is on the replicate-standardized predictor scale.

### Appropriate uses

Rank bands or descriptors by the magnitude and persistence of their PLS coefficients under row resampling. Choose top_k on training data before evaluating a new calibration.

### Limits and validation

One numeric response. Constant columns in a replicate prevent scaling. Correlated bands can exchange importance. The serial enpls 6.1.1 enpls.fs implementation is primary. Bootstrap and Monte Carlo comparisons cover ordered selection, tuned components, coefficients and importance. The package returns scores in input order and ranks them for display.

### Implementation

Python uses `n4m.roles.method_class('selection.enpls_fs')(top_k=...)` and R uses `n4m::n4m_constructor('selection.enpls_fs')(top_k=...)`. Both use the generic selector fit and transform declared in [estimator.h](../abi/estimator_roles.md) (`cpp/include/n4m/estimator.h`). Set max_components=0 for the CV rank limit, cv_folds=5 and n_runs=500 by default. resampling='mc' uses ratio=0.8 by default and rounds ties to even, while resampling='boot' samples n rows with replacement. seed drives the native stream. Optional draws contain all row samples, then all CV permutations, with zero-based positions.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/enpls_selection.cpp

## Catalog note

Estimate feature importance from the distribution of PLS1 coefficients across
resampled calibration sets. Each replicate standardizes X with sample SD,
centers y and chooses the first positive component count minimizing adjusted
CV RMSEP. Importance is abs(mean coefficient) divided by sample SD across
replicates. The selector returns the first top_k features in descending score
order, breaking ties by input index. The primary enpls.fs returns the score
vector and the coefficient matrix. Its print method supplies the score order.
The serial CRAN implementation is the published specification for the
concrete defaults; the Cao et al. paper supplies the population-model basis.


_See also_: [methods index](index.md).