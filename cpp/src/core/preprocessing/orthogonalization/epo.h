/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for the External Parameter Orthogonalization (EPO)
 * preprocessing operator. The public C ABI lives in
 * n4m/domain_adaptation.h and is implemented in
 * c_api/c_api_orthogonalization.cpp.
 *
 * Reference: Roger, Chauchard & Bellon-Maurel (2003), EPO-PLS external
 * parameter orthogonalisation of PLS, Chemom. Intell. Lab. Syst. 66,
 * 191-204.
 *
 * EPO removes from every spectrum the k leading principal directions P
 * (p x k, orthonormal) of a matrix D of difference spectra that carry the
 * external-parameter effect only:
 *
 *     transform(x) = (x - m) (I - P P') + m
 *
 * with m the calibration column mean when `scale` (mean preserving) and
 * m = 0 otherwise (Roger's x (I - P P')). The transform needs no external
 * parameter for new rows. P are the first k right singular vectors of D.
 *
 * D comes from one of three fits:
 *   - fit_differences(X, D, k): D is given (Roger's difference spectra);
 *   - fit_groups(X, groups, k): rows that share a group code are the same
 *     sample measured under different external conditions, and D is each
 *     row minus the mean of its group (singleton groups contribute zero
 *     rows);
 *   - fit(X, d): univariate measured parameter d without a paired design;
 *     D is the single row B of the least-squares regression of the centred
 *     X on the centred d, B[j] = dc . Xc[:, j] / dc . dc, so k = 1 and
 *     P = B / ||B|| (the nirs4all SDK EPO since 1.4.1).
 */
#ifndef N4M_CORE_PP_ORTHOG_EPO_H
#define N4M_CORE_PP_ORTHOG_EPO_H

#include <stdint.h>

#include "n4m/n4m.h"
#include "core/estimator/state_io.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_epo_state_t n4m_pp_epo_state_t;

/* Allocate a fresh EPO state. The state starts in the unfitted state.
 * `scale != 0` centres X (and d) by their calibration means. */
n4m_pp_epo_state_t* n4m_pp_epo_state_new(int scale);

/* Release a state allocated by n4m_pp_epo_state_new. NULL-safe. */
void n4m_pp_epo_state_free(n4m_pp_epo_state_t* state);

/* Returns 1 if a fit has succeeded on this state, 0 otherwise. NULL-safe. */
int n4m_pp_epo_state_is_fitted(const n4m_pp_epo_state_t* state);

/* Fit on (X, d), d univariate (regression difference, k = 1).
 *   - Requires rows >= 2, cols >= 1, and Var(d) > 0.
 *   - N4M_ERR_NULL_POINTER for NULL state / X / d.
 *   - N4M_ERR_INVALID_ARGUMENT for an invalid shape.
 *   - N4M_ERR_NUMERICAL_FAILURE when d has zero variance.
 *   - N4M_ERR_OUT_OF_MEMORY on allocation failure.
 * When B is exactly zero no direction is removed (k = 0). */
n4m_status_t n4m_pp_epo_state_fit(n4m_pp_epo_state_t* state,
                                   const double* X,
                                   const double* d,
                                   int64_t rows, int64_t cols);

/* Fit on given difference spectra D (d_rows x cols) with k components; X
 * (rows x cols) supplies the calibration mean when scaling (rows >= 1).
 *   - N4M_ERR_INVALID_ARGUMENT unless 1 <= k <= min(d_rows, cols).
 *   - N4M_ERR_NUMERICAL_FAILURE when D has fewer than k resolved
 *     directions (singular value k at most 16 max(d_rows, cols) eps times
 *     the largest) or a non-finite entry. */
n4m_status_t n4m_pp_epo_state_fit_differences(n4m_pp_epo_state_t* state,
                                               const double* X, int64_t rows,
                                               const double* D, int64_t d_rows,
                                               int64_t cols, int64_t k);

/* Fit on X with sample groups (one code per row; rows of one sample
 * measured under different external conditions): D = X - group means. */
n4m_status_t n4m_pp_epo_state_fit_groups(n4m_pp_epo_state_t* state,
                                          const double* X,
                                          const int64_t* groups,
                                          int64_t rows, int64_t cols,
                                          int64_t k);

/* Number of removed directions (k) of a fitted state, else -1. */
int64_t n4m_pp_epo_state_n_components(const n4m_pp_epo_state_t* state);

/* Apply the fitted projection on `X` (rows x cols), writing to `out`
 * (may alias X). N4M_ERR_NOT_FITTED before fit, N4M_ERR_SHAPE_MISMATCH if
 * `cols` disagrees with the fit-time column count. */
n4m_status_t n4m_pp_epo_state_apply(const n4m_pp_epo_state_t* state,
                                     const double* X,
                                     int64_t rows, int64_t cols,
                                     double* out);

/* Apply the same projection to a state fitted on (X, d). The d pointer
 * is retained for compatibility. Groups and difference states return
 * N4M_ERR_UNSUPPORTED. */
n4m_status_t n4m_pp_epo_state_apply_with_d(const n4m_pp_epo_state_t* state,
                                            const double* X,
                                            const double* d,
                                            int64_t rows, int64_t cols,
                                            double* out);

/* Fitted-state serialization (core/estimator/state_io.h): the column mean,
 * the external-parameter mean and the regression row B. A regression state
 * stops there (the Methods 1.6 layout; its direction is B / ||B||); a state
 * fitted from groups or differences appends its source (1) and the
 * directions P (k x cols, row-major). */
n4m_status_t n4m_pp_epo_state_save(const n4m_pp_epo_state_t* state,
                                   n4m_state_writer_t* w);
n4m_status_t n4m_pp_epo_state_load(n4m_pp_epo_state_t* state,
                                   n4m_state_reader_t* r, int64_t n_features);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_PP_ORTHOG_EPO_H */
