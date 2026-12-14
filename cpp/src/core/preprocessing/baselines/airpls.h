/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * airPLS — adaptive iteratively reweighted penalized least squares
 *   (Zhang, Chen and Liang 2010), as the authors' airPLS.m: iteratively solve
 *   (diag(w) + lam D2^T D2) z = w y; stop when |sum of negative residuals| <
 *   tol |y|_1; otherwise w = 0 where d >= 0, edge_weight on the first
 *   ceil(n edge_fraction) and last channels from floor(n - n edge_fraction),
 *   exp(j |d| / dssn) where d < 0. Singular systems are refused.
 */
#ifndef N4M_CORE_PREPROCESSING_BASELINES_AIRPLS_H
#define N4M_CORE_PREPROCESSING_BASELINES_AIRPLS_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_airpls_state_t n4m_pp_airpls_state_t;

n4m_pp_airpls_state_t* n4m_pp_airpls_state_new(double lam,
                                                int32_t max_iter, double tol,
                                                double edge_fraction,
                                                double edge_weight);
n4m_pp_airpls_state_t* n4m_pp_airpls_state_new_ex(
    double lam, int32_t max_iter, double tol, double edge_fraction, double edge_weight,
    int32_t adaptive_endpoints, int32_t difference_order,
    int32_t subtract_residual, int32_t cholesky_pivots);
void                    n4m_pp_airpls_state_free(n4m_pp_airpls_state_t* state);

n4m_status_t n4m_pp_airpls_state_apply(const n4m_pp_airpls_state_t* state,
                                        const double* X,
                                        int64_t rows, int64_t cols,
                                        double* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_PREPROCESSING_BASELINES_AIRPLS_H */
