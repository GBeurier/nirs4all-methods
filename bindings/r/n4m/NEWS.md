# n4m 1.11.0

The changelog of the repository lists every change:
<https://github.com/GBeurier/nirs4all-methods/blob/main/CHANGELOG.md>.

These defaults now come from the paper of the method or from its reference
package. A model saved with 1.10 keeps its predictions. To fit with the former
values, write them:

- `n4m_y_outlier()`: `threshold = 1.5`.
- `n4m_random_subspace_pls()`: `features_per_subspace = 10`.
- `n4m_lw_pls()`: `lambda_in_similarity = 0`.
- `n4m_sparse_pls_da()`: `classifier = "indicator"`.
- `n4m_robust_pls()`: `preset = "chemometrics_1_4_4"`, `huber_k = 1.345`,
  `max_irls_iter = 5`.
- `n4m_aom_pls()` and `n4m_pop_pls()`: `max_components = 3`, `cv = 3`, and
  `op_kinds`, `param_offsets` and `op_params` as in the defaults of
  `n4m_aom_pls_superblock()`.
- `n4m_aom_chain_ridge_pls()`, `n4m_aom_pls_superblock()` and
  `n4m_aom_ridge_pls_superblock()`: `pls_components = 2`.
- `n4m_bipls()` and `n4m_swpa_pls()`: `n_components = 2`.
- `n4m_rep()`: `vip_threshold = 1`.
- `n4m_affine_fit()`: `scale_x = FALSE` for `ridge_pls` and `sparse_simpls`, and
  `ridge_lambda = 1` for `ridge_pls`.
- `n4m_x_outlier()` with `method = "robust_mahalanobis"`: `preset = "rousseeuw_1999"`.
- `n4m_ridge_blender()`: divide `regularizer` by the variance of the target
  (divisor n).

`n4m_mb_pls()` and `n4m_mb_pls_standardized_simpls()` have the new argument `scale_y`
before `preset`: give `preset` by name.

`sparse_pls_da_fit()` needs class numbers from 0. The role `n4m_sparse_pls_da()` accepts
any numbers.

# n4m 1.0.21.9006

- Added native dispatch for nine sample splitters and 22 seeded, train-only
  X-to-X augmentations. The augmentation contract preserves sample order and
  feature width; it does not transform targets or serialize fitted state.
- This development package carries libn4m ABI 2.11. The `pls4all` R subset is
  also versioned 1.0.21.9006 so R-universe does not reuse an ABI-2.10 package
  version for a newly built binary.

# n4m 1.0.21.9005

- Affine `MethodResult` regressors can be promoted by the C++ core to a
  predict-only, N4MM-serializable model. Sixteen verified methods use this
  common path in the Python and R estimator interfaces; the JavaScript/WASM
  binding can replay the native model.
- R formula estimators use native prediction for qualified affine results and
  retain N4MM bytes for `saveRDS()`/`readRDS()` across processes.
- R and Python expose the same generic native preprocessing pipeline for the
  fifteen supported operator kinds. Fitted linear-chain state can be exchanged
  as versioned N4MP bytes, with native plan inspection and strict decoding.
  Branching, variable selection and product-level trained pipeline archives
  are not implied by this low-level format.

# n4m 1.0.21.9004

- `group_sparse_pls` now applies groupwise proximal shrinkage to the
  coefficients used for prediction. Earlier builds accepted `group_lambda`
  but left predictions unchanged.
- `fused_sparse_pls` consequently applies `l1_lambda` to predictive
  coefficients before its existing fusion smoothing. Predictions with a
  positive penalty can differ from 1.0.21.9003.
- These are documented post-SIMPLS approximations, not the `sgPLS::gPLS`
  estimator or a full fused-lasso optimization.
