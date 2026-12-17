# `aom_chain_scores` — n4m.model_selection.aom_search.aom_chain_scores

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_chain_scores` · _Catalog id_: `aom_pop.aom_chain_scores`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import AomChainScores`

**Signature:** [`AomChainScores(*, chain_offsets = None, op_kinds = None, param_offsets = None, chain_params = (), cv = 5, ridge_lambdas = (0.01, 0.1, 1, 10), pls_components = (), heads = 'ridge', center_x = True, scale_x = True, center_y = True, scale_y = True, moment_policy = 'auto', pls_score_mode = 'cv')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L149)

**R** · [Usage example](https://methods.nirs4all.org/methods/aom_pop_aom_chain_scores.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L559)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aom_pop_aom_chain_scores.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `chain_offsets` | `—` | `None` |
| `op_kinds` | `—` | `None` |
| `param_offsets` | `—` | `None` |
| `chain_params` | `—` | `()` |
| `cv` | `—` | `5` |
| `ridge_lambdas` | `—` | `(0.01, 0.1, 1, 10)` |
| `pls_components` | `—` | `()` |
| `heads` | `—` | `'ridge'` |
| `center_x` | `—` | `True` |
| `scale_x` | `—` | `True` |
| `center_y` | `—` | `True` |
| `scale_y` | `—` | `True` |
| `moment_policy` | `—` | `'auto'` |
| `pls_score_mode` | `—` | `'cv'` |

## Explanations

### Bibliographic source

This original batch role exposes the Methods AOM score-only calculation. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

Given explicit chain descriptors, Ridge or PLS candidate grids, and fold IDs for the calibration population, return candidate observations ordered by chain and grid. The candidate score table contains candidate ID, chain ID, head ID, head parameter, and loss. Exact CV scores and PLS GCV proxy scores have separate declared policies.

### Appropriate uses

Score finite preprocessing banks while leaving candidate retention, exact rescoring, and final refit to the campaign scheduler.

### Limits and validation

Proxy screening can change retention. The role leaves fitted coefficients and both prediction fields empty. A named original control checks two chains and two Ridge strengths against independently fitted training folds.

### Implementation

Generic role `aom_pop.aom_chain_scores` through C `n4m_procedure_run`, Python `n4m.roles.AomChainScores`, JS/WASM `AomChainScores`, R through its generated procedure constructor, and MATLAB/Octave `n4m.procedure`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/aom_adapters.cpp

## Qualification

The primary reference uses sklearn Ridge + NumPy finite differences (composed stock primitives).
Fold-local centered ridge RMSE for the identity and central difference.

## Catalog note

Score-only transport for exact or proxy-ranked explicit AOM chain batches. Fold IDs address the calibration population. This procedure never fits or returns a selected model.

_Timing benchmark_: `benchmarks/cross_binding/run_diagnostic_qualification.py`


_See also_: [methods index](index.md).