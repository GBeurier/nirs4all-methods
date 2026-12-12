/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * ModPoly — modified polynomial baseline.
 *
 * For each row y0 of length n, z := least-squares polynomial of degree
 * `polyorder` fitted to the current modified spectrum, then the spectrum is
 * clipped to the fit and fitted again. Two published clipping rules:
 *
 *   original (Lieber & Mahadevan-Jansen 2003; R baseline::modpolyfit):
 *       y_{k+1} = min(y0, fit(y_k)); stop when
 *       sum_i |y_{k+1,i} - y_{k,i}| / |y_{k,i}| < tol (0/0 terms skipped, as
 *       na.rm = TRUE) and return fit(y_k), or after max_iter clippings.
 *   previous (Gan, Ruan & Mo 2006; pybaselines modpoly default):
 *       y_{k+1} = min(y_k, fit(y_k)); stop when the relative L2 change of the
 *       fitted baseline is below tol and return the newest fit, or after
 *       max_iter clippings.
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
};

n4m_pp_modpoly_state_t* n4m_pp_modpoly_state_new_v2(int32_t polyorder,
                                                     int32_t max_iter,
                                                     double tol,
                                                     int32_t use_original) {
    if (polyorder < 0 || max_iter < 0 || !(tol >= 0.0)) {
        return NULL;
    }
    n4m_pp_modpoly_state_t* s =
        (n4m_pp_modpoly_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->polyorder    = polyorder;
    s->max_iter     = max_iter;
    s->tol          = tol;
    s->use_original = use_original != 0;
    return s;
}

n4m_pp_modpoly_state_t* n4m_pp_modpoly_state_new(int32_t polyorder,
                                                   int32_t max_iter,
                                                   double tol) {
    return n4m_pp_modpoly_state_new_v2(polyorder, max_iter, tol, 0);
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
        memcpy(y, y0, (size_t)cols * sizeof(double));
        st = fit_baseline(V, V_qr, tau, cols, p, y, work, coefs, z);
        if (st != N4M_OK) goto done;
        for (int32_t it = 0; it < state->max_iter; ++it) {
            if (state->use_original) {
                /* baseline::modpolyfit: clip the original row, test the
                 * modified spectrum, return the fit of the previous one. */
                double crit = 0.0;
                for (int64_t i = 0; i < cols; ++i) {
                    y_new[i] = z[i] < y0[i] ? z[i] : y0[i];
                    const double term = fabs((y_new[i] - y[i]) / y[i]);
                    if (!isnan(term)) crit += term;
                }
                if (crit < state->tol) break;
                double* t = y; y = y_new; y_new = t;
                st = fit_baseline(V, V_qr, tau, cols, p, y, work, coefs, z);
                if (st != N4M_OK) goto done;
            } else {
                for (int64_t i = 0; i < cols; ++i) {
                    if (z[i] < y[i]) y[i] = z[i];
                }
                st = fit_baseline(V, V_qr, tau, cols, p, y, work, coefs, z_new);
                if (st != N4M_OK) goto done;
                double num = 0.0, den = 0.0;
                for (int64_t i = 0; i < cols; ++i) {
                    const double d = z_new[i] - z[i];
                    num += d * d;
                    den += z[i] * z[i];
                }
                double* t = z; z = z_new; z_new = t;
                if (sqrt(num) / fmax(sqrt(den), DBL_MIN) < state->tol) break;
            }
        }
        double* orow = out + (size_t)r * (size_t)cols;
        for (int64_t i = 0; i < cols; ++i) orow[i] = y0[i] - z[i];
    }
done:
    free(V); free(V_qr); free(tau); free(work); free(coefs);
    free(y); free(y_new); free(z); free(z_new);
    return st;
}
