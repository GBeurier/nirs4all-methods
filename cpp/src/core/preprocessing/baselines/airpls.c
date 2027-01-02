/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * airPLS (Zhang, Chen and Liang 2010), as the authors' airPLS.m
 * (github.com/zmzhang/airPLS, 2011-03-30) with a second-order penalty.
 *
 *   w := ones(n); edge := [1 .. ceil(n*wep)] u [floor(n - n*wep) .. n] (1-based)
 *   for j = 1 .. max_iter + 1:                 // the authors' itermax counts solves
 *       z    := solve((diag(w) + lam D2' D2), w .* y)
 *       d    := y - z
 *       dssn := |sum(d[d < 0])|
 *       if dssn < tol * sum|y|: break          // tol is 0.001 in the authors' code
 *       w[d >= 0] := 0
 *       w[edge]   := p                          // the authors' edge weights
 *       w[d < 0]  := exp(j * |d| / dssn)
 *   out := y - z
 *
 * edge_fraction = edge_weight = 0 leave only the last channel in `edge` with
 * weight 0: Eq. 9 of the paper (as corrected by the authors). The exponent is
 * at most j, so the overflow guard (clip at log(DBL_MAX)) only acts past
 * j = 709. A system with fewer than two positive weights is singular (the
 * authors' chol fails) and is refused with N4M_ERR_NUMERICAL_FAILURE, as is a
 * non-positive pivot.
 */

#include "airpls.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/banded_solver.h"
#include "core/common/pairwise_sum.h"

struct n4m_pp_airpls_state_t {
    double  lam;
    int32_t max_iter;
    double  tol;
    double  edge_fraction;
    double  edge_weight;
    int32_t adaptive_endpoints;
    int32_t difference_order;
    int32_t subtract_residual;
    int32_t cholesky_pivots;
};

n4m_pp_airpls_state_t* n4m_pp_airpls_state_new(double lam, int32_t max_iter,
                                                 double tol, double edge_fraction,
                                                 double edge_weight) {
    return n4m_pp_airpls_state_new_ex(lam, max_iter, tol, edge_fraction,
                                          edge_weight, 0, 2, 0, 0);
}

n4m_pp_airpls_state_t* n4m_pp_airpls_state_new_ex(
    double lam, int32_t max_iter, double tol, double edge_fraction, double edge_weight,
    int32_t adaptive_endpoints, int32_t difference_order,
    int32_t subtract_residual, int32_t cholesky_pivots) {
    if (!(lam > 0.0) || max_iter < 0 || !(tol >= 0.0) ||
        !(edge_fraction >= 0.0 && edge_fraction <= 0.5) || !(edge_weight >= 0.0) ||
        !isfinite(edge_weight) || (difference_order != 1 && difference_order != 2)) {
        return NULL;
    }
    n4m_pp_airpls_state_t* s = (n4m_pp_airpls_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->lam           = lam;
    s->max_iter      = max_iter;
    s->tol           = tol;
    s->edge_fraction = edge_fraction;
    s->edge_weight   = edge_weight;
    s->adaptive_endpoints     = adaptive_endpoints;
    s->difference_order = difference_order;
    s->subtract_residual = subtract_residual;
    s->cholesky_pivots = cholesky_pivots;
    return s;
}

void n4m_pp_airpls_state_free(n4m_pp_airpls_state_t* state) {
    free(state);
}

/* LL' on a symmetric band of width two. This optional policy lets the
 * computed pivots alone decide whether an update is solvable. In finite
 * precision this can admit a structurally singular system. */
static n4m_status_t solve_by_pivots(int64_t n, const double* main_d,
                                     const double* sup1, const double* sup2,
                                     const double* rhs, double* diag,
                                     double* lower, double* z) {
    double* sub1 = lower;
    double* sub2 = lower + n;
    for (int64_t i = 0; i < n; ++i) {
        double pivot = main_d[i];
        double v = rhs[i];
        if (i >= 2) {
            sub2[i] = sup2[i-2] / diag[i-2];
            pivot -= sub2[i] * sub2[i];
            v -= sub2[i] * z[i-2];
        }
        if (i >= 1) {
            const double correction = i >= 2 ? sub2[i] * sub1[i-1] : 0.0;
            sub1[i] = (sup1[i-1] - correction) / diag[i-1];
            pivot -= sub1[i] * sub1[i];
            v -= sub1[i] * z[i-1];
        }
        if (!(pivot > 0.0)) return N4M_ERR_NUMERICAL_FAILURE;
        diag[i] = sqrt(pivot);
        z[i] = v / diag[i];
    }
    for (int64_t i = n; i-- > 0;) {
        if (i+1 < n) z[i] -= sub1[i+1] * z[i+1];
        if (i+2 < n) z[i] -= sub2[i+2] * z[i+2];
        z[i] /= diag[i];
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_airpls_state_apply(const n4m_pp_airpls_state_t* state,
                                        const double* X,
                                        int64_t rows, int64_t cols,
                                        double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }
    if (cols <= state->difference_order) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    const double lam       = state->lam;
    const int32_t max_iter = state->max_iter;
    const double tol       = state->tol;
    const int64_t n        = cols;

    double* pen_main = (double*)malloc((size_t)n * sizeof(double));
    double* pen_sup1 = (double*)malloc((size_t)n * sizeof(double));
    double* pen_sup2 = (double*)malloc((size_t)n * sizeof(double));
    double* main_d   = (double*)malloc((size_t)n * sizeof(double));
    double* w        = (double*)malloc((size_t)n * sizeof(double));
    double* z        = (double*)malloc((size_t)n * sizeof(double));
    double* Az       = (double*)malloc((size_t)n * sizeof(double));
    double* residual = (double*)malloc((size_t)n * sizeof(double));
    double* rhs      = (double*)malloc((size_t)n * sizeof(double));
    double* L_buf    = (double*)malloc((size_t)n * (size_t)2 * sizeof(double));
    double* D_buf    = (double*)malloc((size_t)n * sizeof(double));
    double* y        = (double*)malloc((size_t)n * (size_t)3 * sizeof(double));
    if (!pen_main || !pen_sup1 || !pen_sup2 || !main_d ||
        !w || !z || !Az || !residual || !rhs || !L_buf || !D_buf || !y) {
        free(pen_main); free(pen_sup1); free(pen_sup2);
        free(main_d); free(w); free(z); free(Az); free(residual); free(rhs);
        free(L_buf); free(D_buf); free(y);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    if (state->difference_order == 1) {
        for (int64_t i = 0; i < n; ++i) {
            pen_main[i] = (i == 0 || i == n - 1) ? lam : 2.0 * lam;
            pen_sup1[i] = i == n - 1 ? 0.0 : -lam;
            pen_sup2[i] = 0.0;
        }
    } else {
        n4m_second_diff_penalty_pent5(n, lam, pen_main, pen_sup1, pen_sup2);
    }
    const double clip_hi = log(DBL_MAX);
    /* airPLS.m: wi = [1:ceil(n*wep) floor(n-n*wep):n], here 0-based. */
    const double n_d       = (double)n;
    const int64_t head_end = (int64_t)ceil(n_d * state->edge_fraction);   /* [0, head_end) */
    const int64_t tail_beg = (int64_t)floor(n_d - n_d * state->edge_fraction) - 1;
    const double edge_w    = state->edge_weight;
    const int refined      = !state->subtract_residual && !state->cholesky_pivots;
    n4m_status_t status    = N4M_OK;

    for (int64_t r = 0; r < rows && status == N4M_OK; ++r) {
        const double* row = X + (size_t)r * (size_t)cols;
        double y_l1 = 0.0;
        for (int64_t i = 0; i < n; ++i) y_l1 += fabs(row[i]);
        /* The options that reproduce the arithmetic of a published program
         * keep the spectrum as given. */
        if (refined) n4m_center_row(row, n, y);
        else memcpy(y, row, (size_t)n * sizeof(double));
        for (int64_t i = 0; i < n; ++i) w[i] = 1.0;

        for (int32_t j = 1; j <= max_iter + 1; ++j) {
            int64_t positive = 0;
            for (int64_t i = 0; i < n; ++i) {
                main_d[i] = pen_main[i] + w[i];
                rhs[i]    = w[i] * y[i];
                positive += w[i] > 0.0;
            }
            if (state->cholesky_pivots) {
                status = solve_by_pivots(n, main_d, pen_sup1, pen_sup2, rhs, D_buf, L_buf, z);
            } else if (positive < state->difference_order) {
                status = N4M_ERR_NUMERICAL_FAILURE;
            } else {
                status = n4m_banded5_factor_into(L_buf, D_buf, main_d, pen_sup1, pen_sup2, n);
                for (int64_t i = 0; status == N4M_OK && i < n; ++i) {
                    if (!(D_buf[i] > 0.0)) status = N4M_ERR_NUMERICAL_FAILURE;
                }
                if (status == N4M_OK) status = n4m_banded5_solve_into(L_buf, D_buf, n, rhs, z);
            }
            if (status != N4M_OK) break;
            if (refined) n4m_penalized_refine(L_buf, D_buf, n, lam, 0.0, state->difference_order, w, y, z, y + n);
            /* W(y-z) = lam D'D z. Avoid subtracting nearly equal values
             * at heavily weighted channels when updating the weights. */
            if (!state->subtract_residual)
                n4m_banded5_symmetric_matvec(n, pen_main, pen_sup1, pen_sup2, z, Az);
            for (int64_t i = 0; i < n; ++i) {
                residual[i] = !state->subtract_residual && w[i] > 0.0 ? Az[i] / w[i] : y[i] - z[i];
            }
            /* With as many weighted channels as the order, the baseline passes
             * through them: their residual is zero, whatever its rounded sign. */
            if (refined && positive == state->difference_order) {
                for (int64_t i = 0; i < n; ++i) {
                    if (w[i] > 0.0) residual[i] = 0.0;
                }
            }
            /* Reuse the product buffer for the negative residuals. Pairwise
             * summation limits rounding amplified by the exponential update. */
            size_t negatives = 0;
            double largest_negative = -HUGE_VAL;
            for (int64_t i = 0; i < n; ++i) {
                const double d = residual[i];
                if (d < 0.0) {
                    Az[negatives++] = d;
                    if (d > largest_negative) largest_negative = d;
                }
            }
            const double dssn = fabs(n4m_pairwise_sum(Az, negatives));
            if (dssn < tol * y_l1) break;
            for (int64_t i = 0; i < n; ++i) {
                const double d = residual[i];
                if (d < 0.0) {
                    double inner = ((double)j * fabs(d)) / dssn;
                    if (inner > clip_hi) inner = clip_hi;
                    w[i] = exp(inner);
                } else if (!state->adaptive_endpoints && (i < head_end || i >= tail_beg)) {
                    w[i] = edge_w;
                } else {
                    w[i] = 0.0;
                }
            }
            if (state->adaptive_endpoints) {
                const double endpoint = exp(((double)j * largest_negative) / dssn);
                w[0] = endpoint;
                w[n - 1] = endpoint;
            }
        }
        double* orow = out + (size_t)r * (size_t)cols;
        for (int64_t i = 0; i < n; ++i) {
            orow[i] = y[i] - z[i];
        }
    }

    free(pen_main); free(pen_sup1); free(pen_sup2);
    free(main_d); free(w); free(z); free(Az); free(residual); free(rhs);
    free(L_buf); free(D_buf); free(y);
    return status;
}
