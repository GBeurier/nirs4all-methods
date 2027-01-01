# Migrating to ABI 2.0 — the `n4m.<role>` namespace

ABI 2.0 introduced method names grouped by role. This guide describes
the transition from ABI 1.x. Later 2.x releases added interfaces.

Authoritative sources:

- The installed header tree under `cpp/include/n4m/` and the
  [per-method catalog](https://github.com/GBeurier/nirs4all-methods/tree/main/catalog/methods) describe the current surface.
- `cpp/abi/abi1_to_abi2_symbols.tsv` — the deterministic
  `old_symbol → new_symbol` table for the 566 renamed method symbols.
- [ABI reference](abi/reference.md) · [ABI changes log](abi/changes_log.md).

## What changed

- **SONAME**: `libn4m.so.1` → `libn4m.so.2`. `N4M_ABI_VERSION_*` was initially `2.0.0`;
  the Linux version-script node went `N4M_1 → N4M_2`.

## C symbols

Names generally follow `n4m_<role>_<leaf><tail>`. Use the mapping for
the exact operation suffix. For instance, PLS dropped `_simple`.

| Old symbol | New symbol |
|---|---|
| `n4m_ridge_fit` | `n4m_estimators_ridge_fit` |
| `n4m_pls_fit_simple` | `n4m_estimators_pls_fit` |
| `n4m_pls_lda_fit` | `n4m_estimators_pls_lda_fit` |
| `n4m_sparse_pls_da_fit` | `n4m_estimators_sparse_pls_da_fit` |
| `n4m_pp_snv_create` / `_transform` | `n4m_transform_snv_create` / `_transform` |
| `n4m_pp_msc_transform` | `n4m_transform_msc_transform` |
| `n4m_pp_epo_fit` | `n4m_domain_adaptation_epo_fit` |
| `n4m_pp_flex_pca_transform` | `n4m_decomposition_flexible_pca_transform` |
| `n4m_aug_gaussian_noise_apply` | `n4m_augmentation_gaussian_noise_apply` |
| `n4m_cars_select` | `n4m_feature_selection_cars_select` |
| `n4m_wvc_threshold_select` | `n4m_feature_selection_wvc_threshold_select` |
| `n4m_filter_correlation_fit` | `n4m_feature_selection_correlation_fit` |
| `n4m_split_kennard_stone_split` | `n4m_model_selection_kennard_stone_split` |
| `n4m_sweep_run` | `n4m_model_selection_sweep_run` |
| `n4m_aom_global_result_get_best_score` | `n4m_model_selection_aom_pls_result_get_best_score` |
| `n4m_aom_ridge_blender_fit` | `n4m_ensemble_aom_ridge_blender_fit` |
| `n4m_transfer_metrics_compute` | `n4m_domain_adaptation_transfer_metrics_compute` |
| `n4m_util_hotelling_t2` | `n4m_outlier_detection_hotelling_t2` |
| `n4m_metric_rmse` | `n4m_metrics_regression_metrics_rmse` |
| `n4m_moments_subset_compute` | `n4m_lowlevel_moments_subset_compute` |

For the complete table, read `cpp/abi/abi1_to_abi2_symbols.tsv`. To migrate
a binding mechanically, look each old symbol up in the `old_symbol` column and
substitute the `new_symbol` value.

## Headers

The flat header set was replaced by an umbrella + 12 role headers + second-level
subheaders. **Stop including** the deleted headers (no shim exists):
`pls.h`, `preprocessing.h`, `models.h`, `selection.h`, `splitters.h`,
`filters.h`, `diagnostics.h`, `transfer.h`, `utilities.h`, `aom_pop.h`,
`context.h`.

```c
/* before (ABI 1.x) */
/* #include <n4m/pls.h> */
/* #include <n4m/preprocessing.h> */

/* after (ABI 2.0): umbrella pulls in every role header */
#include <n4m/n4m.h>
/* …or include just the role(s) you need */
#include <n4m/estimators.h>
#include <n4m/transform/scatter.h>
```

Role headers: `transform.h`, `augmentation.h`, `estimators.h`,
`feature_selection.h`, `model_selection.h`, `domain_adaptation.h`,
`outlier_detection.h`, `ensemble.h`, `compose.h`, `metrics.h`,
`decomposition.h`, `lowlevel.h`. Subheaders live under
`transform/*.h`, `estimators/*.h`, `augmentation/*.h`.

## Python imports

Import classes from their role subpackages.

```python
# before (ABI 1.x)
# from n4m.sklearn import SNV, Ridge, CARS, KennardStoneSplitter

# after (ABI 2.0)
from n4m.estimators.regression.regularized import Ridge, RidgePLS
from n4m.estimators.regression.latent import PLS, PCR
from n4m.transform.scatter import SNV, MSC
from n4m.transform.smoothing import SavitzkyGolay
from n4m.feature_selection.wrapper import CARS
from n4m.model_selection.splitters import KennardStone
from n4m.domain_adaptation.orthogonalization import EPO
from n4m.augmentation.noise import GaussianAdditiveNoise
from n4m.ensemble import AOMRidgeBlender
from n4m.compose.aom_superblock import AOMRidgePLSSuperblock
from n4m.decomposition import FlexiblePCA
```

The `pls4all` package continues to expose a subset of Methods.

## R / MATLAB / JS

- **R** uses a shorter singular role prefix for the public wrappers:
  `n4m_regression_ridge()`, `n4m_transform_snv()`, `n4m_feature_select_cars()`,
  `n4m_model_selection_kennard_stone()`. The internal `.Call` names use the
  ABI-2 C symbols.
- **MATLAB/Octave** MEX entry points keep their filenames; the C calls inside
  use the ABI-2 names (e.g. `n4m_pls_fit_simple → n4m_estimators_pls_fit`).
- **JS/WASM** `EXPORTED_FUNCTIONS` is snapshot-driven; direct `ccall`/`cwrap`
  call sites use the ABI-2 names. Regenerate `dist`.

## Detecting the version at runtime

```c
#include <n4m/n4m.h>

int main(void) {
    return n4m_check_abi_compatibility(N4M_ABI_VERSION_MAJOR,
                                       N4M_ABI_VERSION_MINOR) == N4M_OK ? 0 : 1;
}
```
