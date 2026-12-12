/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for the Extended Multiplicative Scatter Correction
 * (EMSC) preprocessing operator. The public C ABI lives in n4m.h and is
 * implemented in c_api/c_api_preprocessing.cpp which wraps this engine.
 *
 * Reference: Martens and Stark (1991); primary implementation R EMSC::EMSC
 * (Liland), whose model always contains the constant term.
 *
 * Algorithm:
 *   fit(X):
 *       reference[j] = mean(X[:, j])              # per-column mean, length p
 *       t[j]         = -1 + 2 j / (p - 1)         # scaled abscissa
 *
 *   transform(X):
 *       for each row x_i:
 *           B = [reference, 1, t, t^2, ..., t^degree]
 *           c = argmin ||B c - x_i||               # Householder QR of B
 *           x'_i = (x_i - B[:, 1:] c[1:]) / c[0]
 */
#ifndef N4M_CORE_PP_SCATTER_EMSC_H
#define N4M_CORE_PP_SCATTER_EMSC_H

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_emsc_state_t n4m_pp_emsc_state_t;

/* Allocate a fresh EMSC state with the given polynomial degree (>= 1). */
n4m_pp_emsc_state_t* n4m_pp_emsc_state_new(int32_t degree);

/* Release a state allocated by n4m_pp_emsc_state_new. NULL-safe. */
void n4m_pp_emsc_state_free(n4m_pp_emsc_state_t* state);

/* Returns 1 if `_fit` has been called successfully on this state, 0
 * otherwise. NULL-safe (returns 0 on NULL). */
int n4m_pp_emsc_state_is_fitted(const n4m_pp_emsc_state_t* state);

/* Copy or restore the fitted mean reference; polynomial degree belongs to the
 * state created by n4m_pp_emsc_state_new. */
int64_t n4m_pp_emsc_state_n_features(const n4m_pp_emsc_state_t* state);
n4m_status_t n4m_pp_emsc_state_get_reference(const n4m_pp_emsc_state_t* state,
                                              double* out, int64_t cols);
n4m_status_t n4m_pp_emsc_state_set_reference(n4m_pp_emsc_state_t* state,
                                              const double* reference, int64_t cols);

/* Fit on X (rows x cols). Requires rows >= 1 and cols >= degree + 2.
 * Replaces any prior fitted state. */
n4m_status_t n4m_pp_emsc_state_fit(n4m_pp_emsc_state_t* state,
                                    const double* X,
                                    int64_t rows, int64_t cols);

/* Apply the fitted operator on X (rows x cols), writing to `out` of the
 * same shape. */
n4m_status_t n4m_pp_emsc_state_apply(const n4m_pp_emsc_state_t* state,
                                      const double* X,
                                      int64_t rows, int64_t cols,
                                      double* out);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_PP_SCATTER_EMSC_H */
