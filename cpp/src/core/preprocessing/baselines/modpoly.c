/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * ModPoly — modified polynomial baseline.
 *
 * For each row y0 of length n, z := least-squares polynomial of degree
 * `polyorder` fitted to the current working spectrum; the working spectrum
 * is clipped to the fit and fitted again, for at most `max_iter` clippings.
 *
 * Clipping rule (`use_original`):
 *   original — s_k = min(p_k, y0): fit points above the input spectrum are
 *              "reassigned to the original intensity" (Lieber and
 *              Mahadevan-Jansen 2003, p. 1364);
 *   previous — y_k = min(y_{k-1}, b_k) (Gan, Ruan and Mo 2006, Step 3).
 *
 * Stop rule (`stop_rule`):
 *   PAPER           — original: stop when no fit point lies above y0, or
 *                     when the number of such points equals that of the
 *                     previous iteration (the paper's "standard root test"
 *                     on the integer sequence of count changes d_k: d_k^(1/k)
 *                     < 1 holds only for d_k = 0); `tol` is not used.
 *                     previous: rho_k = ||b_k - b_{k-1}|| / ||b_{k-1}|| < tol
 *                     with b_0 = y0 (Gan et al. Eq. 6).
 *   SPECTRUM_CHANGE — sum_i |s_{k+1,i} - s_{k,i}| / |s_{k,i}| < tol (0/0
 *                     terms skipped) and the fit of s_k is returned
 *                     (R baseline::modpolyfit).
 *   BASELINE_CHANGE — ||b_k - b_{k-1}|| / ||b_{k-1}|| < tol, with b_1 the
 *                     first fit (pybaselines modpoly).
 *
 * Output: y0 - z. The positions are mapped to [-1, 1] before the Vandermonde
 * QR (the fit itself does not depend on the mapping; it keeps the basis well
 * conditioned).
 */

#include "modpoly.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/linalg.h"

struct n4m_pp_modpoly_state_t {
    int32_t polyorder;
    int32_t max_iter;
    double  tol;
    int32_t use_original;
    int32_t stop_rule;
};

n4m_pp_modpoly_state_t* n4m_pp_modpoly_state_new_v2(int32_t polyorder,
                                                     int32_t max_iter,
                                                     double tol,
                                                     int32_t use_original,
                                                     int32_t stop_rule) {
    if (polyorder < 0 || max_iter < 0 || !(tol >= 0.0) ||
        stop_rule < N4M_PP_MODPOLY_STOP_PAPER ||
        stop_rule > N4M_PP_MODPOLY_STOP_BASELINE_CHANGE) {
        return NULL;
    }
    n4m_pp_modpoly_state_t* s =
        (n4m_pp_modpoly_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->polyorder    = polyorder;
    s->max_iter     = max_iter;
    s->tol          = tol;
    s->use_original = use_original != 0;
    s->stop_rule    = stop_rule;
    return s;
}

n4m_pp_modpoly_state_t* n4m_pp_modpoly_state_new(int32_t polyorder,
                                                   int32_t max_iter,
                                                   double tol) {
    return n4m_pp_modpoly_state_new_v2(polyorder, max_iter, tol, 0,
                                       N4M_PP_MODPOLY_STOP_BASELINE_CHANGE);
}

void n4m_pp_modpoly_state_free(n4m_pp_modpoly_state_t* state) {
    free(state);
}

/* z = V coefs for the least-squares fit of y (V factored in V_qr). */
static n4m_status_t fit_baseline(const double* V, const double* V_qr,
                                 const double* tau, int64_t cols, int64_t p,
                                 const double* y, double* work, double* coefs,
                                 double* z) {
    memcpy(work, y, (size_t)cols * sizeof(double));
    n4m_status_t st = n4m_apply_qt(V_qr, cols, p, tau, work);
    if (st != N4M_OK) return st;
    st = n4m_back_solve_R(V_qr, cols, p, work, coefs);
    if (st != N4M_OK) return st;
    for (int64_t i = 0; i < cols; ++i) {
        double s = 0.0;
        for (int64_t j = 0; j < p; ++j) s += V[(size_t)i * (size_t)p + (size_t)j] * coefs[j];
        z[i] = s;
    }
    return N4M_OK;
}

/* ||a - b|| / ||b|| (Euclidean norms). */
static double relative_change(const double* a, const double* b, int64_t n) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return sqrt(num) / fmax(sqrt(den), DBL_MIN);
}

/* Number of fit points above the input spectrum (points to reassign). */
static int64_t count_above(const double* z, const double* y0, int64_t n) {
    int64_t c = 0;
    for (int64_t i = 0; i < n; ++i) c += z[i] > y0[i];
    return c;
}

n4m_status_t n4m_pp_modpoly_state_apply(const n4m_pp_modpoly_state_t* state,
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
    const int64_t p = (int64_t)state->polyorder + 1;
    if (cols < p) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const size_t vn = (size_t)cols * (size_t)p;
    double* V     = (double*)malloc(vn * sizeof(double));
    double* V_qr  = (double*)malloc(vn * sizeof(double));
    double* tau   = (double*)malloc((size_t)p * sizeof(double));
    double* work  = (double*)malloc((size_t)cols * sizeof(double));
    double* coefs = (double*)malloc((size_t)p * sizeof(double));
    double* y     = (double*)malloc((size_t)cols * sizeof(double));
    double* y_new = (double*)malloc((size_t)cols * sizeof(double));
    double* z     = (double*)malloc((size_t)cols * sizeof(double));
    double* z_new = (double*)malloc((size_t)cols * sizeof(double));
    n4m_status_t st = N4M_OK;
    if (!V || !V_qr || !tau || !work || !coefs || !y || !y_new || !z || !z_new) {
        st = N4M_ERR_OUT_OF_MEMORY;
        goto done;
    }
    for (int64_t i = 0; i < cols; ++i) {
        const double xi = cols > 1 ? -1.0 + 2.0 * (double)i / (double)(cols - 1) : 0.0;
        double power = 1.0;
        for (int64_t j = 0; j < p; ++j) {
            V[(size_t)i * (size_t)p + (size_t)j] = power;
            power *= xi;
        }
    }
    memcpy(V_qr, V, vn * sizeof(double));
    st = n4m_householder_qr(V_qr, cols, p, tau);
    if (st != N4M_OK) goto done;

    for (int64_t r = 0; r < rows; ++r) {
        const double* y0 = X + (size_t)r * (size_t)cols;
        const int lieber = state->use_original && state->stop_rule == N4M_PP_MODPOLY_STOP_PAPER;
        memcpy(y, y0, (size_t)cols * sizeof(double));
        st = fit_baseline(V, V_qr, tau, cols, p, y, work, coefs, z);
        if (st != N4M_OK) goto done;
        int64_t count_prev = 0;
        int converged = 0;
        if (lieber) {
            count_prev = count_above(z, y0, cols);
            converged = count_prev == 0;
        } else if (state->stop_rule == N4M_PP_MODPOLY_STOP_PAPER) {
            /* Gan et al.: b_0 = y0, so the first fit is tested against y0. */
            converged = relative_change(z, y0, cols) < state->tol;
        }
        for (int32_t it = 0; it < state->max_iter && !converged; ++it) {
            const double* ref = state->use_original ? y0 : y;
            for (int64_t i = 0; i < cols; ++i) y_new[i] = z[i] < ref[i] ? z[i] : ref[i];
            if (state->stop_rule == N4M_PP_MODPOLY_STOP_SPECTRUM_CHANGE) {
                /* baseline::modpolyfit: test the clipped spectrum, return the
                 * fit of the previous one. */
                double crit = 0.0;
                for (int64_t i = 0; i < cols; ++i) {
                    const double term = fabs((y_new[i] - y[i]) / y[i]);
                    if (!isnan(term)) crit += term;
                }
                if (crit < state->tol) break;
            }
            double* t = y; y = y_new; y_new = t;
            st = fit_baseline(V, V_qr, tau, cols, p, y, work, coefs, z_new);
            if (st != N4M_OK) goto done;
            if (lieber) {
                const int64_t count = count_above(z_new, y0, cols);
                converged = count == 0 || count == count_prev;
                count_prev = count;
            } else if (state->stop_rule != N4M_PP_MODPOLY_STOP_SPECTRUM_CHANGE) {
                converged = relative_change(z_new, z, cols) < state->tol;
            }
            t = z; z = z_new; z_new = t;
        }
        double* orow = out + (size_t)r * (size_t)cols;
        for (int64_t i = 0; i < cols; ++i) orow[i] = y0[i] - z[i];
    }
done:
    free(V); free(V_qr); free(tau); free(work); free(coefs);
    free(y); free(y_new); free(z); free(z_new);
    return st;
}
