/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for the orthogonal signal correction (OSC) preprocessing
 * operator, implemented as the O-PLS orthogonal filter of Trygg and Wold
 * (2002), J. Chemometrics 16, 119-128, https://doi.org/10.1002/cem.695. The
 * public C ABI lives in n4m.h and is implemented in
 * c_api/c_api_orthogonalization.cpp, which wraps this engine. The earlier
 * OSC of Wold et al. (1998, https://doi.org/10.1016/S0169-7439(98)00109-9)
 * is the historical method; its iterative component search is not what this
 * engine computes.
 *
 * Centring and scaling: scale != 0 centres and scales X and y by their column
 * mean and ddof=1 standard deviation (a zero deviation is replaced by 1), runs
 * the filter on the scaled data and returns the corrected spectra on the input
 * scale. scale == 0 applies neither centring nor scaling, so the filter then
 * acts on the raw, uncentred matrix (pyopls with scale=False still centres).
 *
 * Algorithm (univariate target):
 *
 *   fit(X, y):
 *       # Center + scale (ddof=1) by default
 *       X_mean   = mean(X, axis=0)
 *       X_std    = std(X, axis=0, ddof=1, zeros-replaced-with-1)
 *       y_mean   = mean(y)
 *       y_std    = std(y, ddof=1, zero-replaced-with-1)
 *       Xc       = (X - X_mean) / X_std
 *       yc       = (y - y_mean) / y_std
 *
 *       # Y-predictive direction (for univariate y the leading right-singular
 *       # vector of the rank-1 matrix yc x^T is the normalised X^T y).
 *       w_pls    = Xc.T @ yc / ||Xc.T @ yc||
 *       X_res    = Xc.copy()
 *
 *       for i in 0..n_components_-1:
 *           w        = X_res.T @ yc / ||X_res.T @ yc||      # PLS weight (univariate)
 *           t        = X_res @ w
 *           p        = X_res.T @ t / (t.T @ t)              # PLS loading
 *           # O-PLS: remove the w_pls component of the loading p
 *           proj     = (p.T @ w_pls) * w_pls
 *           w_ortho  = (p - proj) / ||p - proj||
 *           t_ortho  = X_res @ w_ortho
 *           p_ortho  = X_res.T @ t_ortho / (t_ortho.T @ t_ortho)
 *           X_res   -= outer(t_ortho, p_ortho)
 *           W_ortho[:, i] = w_ortho
 *           P_ortho[:, i] = p_ortho
 *
 *   transform(X):
 *       Xc = (X - X_mean) / X_std            # if scale
 *       for i in 0..n_components_-1:
 *           t_ortho = Xc @ W_ortho[:, i]
 *           Xc     -= outer(t_ortho, P_ortho[:, i])
 *       out = Xc * X_std + X_mean            # if scale
 *
 * OSC is NOT invertible — the orthogonal-component subtraction is many-to-one
 * (it lives in the row span of X_res after deflation). The public ABI returns
 * N4M_ERR_UNSUPPORTED from inverse_transform.
 *
 * Rank limit: at most min(cols - 1, rows - 2) components are fitted; a
 * centred X of rank one has no orthogonal variation and is returned unchanged.
 */
#ifndef N4M_CORE_PP_ORTHOG_OSC_H
#define N4M_CORE_PP_ORTHOG_OSC_H

#include <stdint.h>

#include "n4m/n4m.h"
#include "core/estimator/state_io.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_osc_state_t n4m_pp_osc_state_t;

/* Allocate a fresh OSC state. The state starts in the unfitted state.
 * `n_components` must be >= 1 (caller already validated this in the wrapper).
 * `scale != 0` enables center+scale of both X and y by their sample mean
 * and ddof=1 standard deviation; `scale == 0` skips both centering and
 * scaling. */
n4m_pp_osc_state_t* n4m_pp_osc_state_new(int32_t n_components, int scale);

/* Release a state allocated by n4m_pp_osc_state_new. NULL-safe. */
void n4m_pp_osc_state_free(n4m_pp_osc_state_t* state);

/* Returns 1 if `_fit` has been called successfully on this state, 0
 * otherwise. NULL-safe (returns 0 on NULL). */
int n4m_pp_osc_state_is_fitted(const n4m_pp_osc_state_t* state);

/* Fit on (X, y) — X is rows x cols row-major double, y is length-`rows`.
 *
 *   - Requires rows >= 2, cols >= 1, n_components <= min(cols - 1, rows - 2).
 *     Bounds-saturate: if the requested n_components exceeds the feasible
 *     maximum, we clip down to min(cols - 1, rows - 2) (matching nirs4all).
 *   - Returns N4M_ERR_NULL_POINTER for NULL state / X / y.
 *   - Returns N4M_ERR_INVALID_ARGUMENT for invalid shape.
 *   - Returns N4M_ERR_NUMERICAL_FAILURE when X has no Y-correlation
 *     (||X^T y|| < 1e-10), matching the reference.
 *   - Returns N4M_ERR_OUT_OF_MEMORY on allocation failure.
 *   - Returns N4M_ERR_CONVERGENCE_FAILED when extracting orthogonal
 *     components produces a degenerate norm: we clip n_components_ to the
 *     last successful iteration (matching nirs4all's early-break behaviour).
 *     No status code is raised — early break is the documented contract. */
n4m_status_t n4m_pp_osc_state_fit(n4m_pp_osc_state_t* state,
                                   const double* X,
                                   const double* y,
                                   int64_t rows, int64_t cols);

/* Apply the fitted operator on `X` (rows x cols), writing the result to
 * `out` (same shape, may overlap with X). Returns N4M_ERR_NOT_FITTED if the
 * state has not yet been fitted, N4M_ERR_SHAPE_MISMATCH if `cols` differs
 * from the column count seen at fit time. */
n4m_status_t n4m_pp_osc_state_apply(const n4m_pp_osc_state_t* state,
                                     const double* X,
                                     int64_t rows, int64_t cols,
                                     double* out);

/* Fitted-state serialization (core/estimator/state_io.h): the column mean
 * and scale, and the extracted orthogonal weights and loadings (y_mean and
 * y_std are not used by transform). */
n4m_status_t n4m_pp_osc_state_save(const n4m_pp_osc_state_t* state,
                                   n4m_state_writer_t* w);
n4m_status_t n4m_pp_osc_state_load(n4m_pp_osc_state_t* state,
                                   n4m_state_reader_t* r, int64_t n_features);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_PP_ORTHOG_OSC_H */
