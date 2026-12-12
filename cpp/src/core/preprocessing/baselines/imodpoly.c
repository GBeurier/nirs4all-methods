/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * IModPoly — improved modified polynomial baseline (Zhao, Lui, McLean and
 * Zeng 2007, Appl. Spectrosc. 61(11), 1225-1232, Fig. 2 and Eqs. 1-3).
 *
 * For each row O_0 of length n:
 *
 *   P_1 := polyfit(O_0); DEV_1 := std(O_0 - P_1, ddof=0)
 *   if mask_initial_peaks: points with O_0 > P_1 + DEV_1 are removed from
 *       every following fit ("peak removal is limited to the first
 *       iteration only")
 *   for i = 2 .. max_iter + 1:
 *       O_{i-1} := min(O_{i-2}, P_{i-1} + DEV_{i-1})
 *       P_i := polyfit(O_{i-1}) on the retained points
 *       DEV_i := std(O_{i-1} - P_i, ddof=0) over the retained points
 *                (deviation_points = retained, the paper) or over all points
 *                (deviation_points = all, pybaselines imodpoly)
 *       stop when |DEV_i - DEV_{i-1}| / DEV_i < tol (the paper uses 0.05)
 *   out := O_0 - P_final, the polynomial evaluated on every position.
 *
 * Without the peak removal both deviation domains coincide. The positions
 * are mapped to [-1, 1] before the Vandermonde QR.
 */

#include "imodpoly.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/linalg.h"

struct n4m_pp_imodpoly_state_t {
    int32_t polyorder;
    int32_t max_iter;
    double  tol;
    int32_t mask_initial_peaks;
    int32_t deviation_all;
};

n4m_pp_imodpoly_state_t* n4m_pp_imodpoly_state_new_v2(int32_t polyorder,
                                                       int32_t max_iter,
                                                       double tol,
                                                       int32_t mask_initial_peaks,
                                                       int32_t deviation_all) {
    if (polyorder < 0 || max_iter < 0 || !(tol >= 0.0)) {
        return NULL;
    }
    n4m_pp_imodpoly_state_t* s =
        (n4m_pp_imodpoly_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->polyorder          = polyorder;
    s->max_iter           = max_iter;
    s->tol                = tol;
    s->mask_initial_peaks = mask_initial_peaks != 0;
    s->deviation_all      = deviation_all != 0;
    return s;
}

n4m_pp_imodpoly_state_t* n4m_pp_imodpoly_state_new(int32_t polyorder,
                                                     int32_t max_iter,
                                                     double tol) {
    return n4m_pp_imodpoly_state_new_v2(polyorder, max_iter, tol, 0, 1);
}

void n4m_pp_imodpoly_state_free(n4m_pp_imodpoly_state_t* state) {
    free(state);
}

/* std(y - z, ddof=0) over the points with keep[i] != 0 (all when keep is NULL). */
static double residual_std_pop(const double* y, const double* z,
                               const unsigned char* keep, int64_t n) {
    double mean = 0.0;
    int64_t m = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (keep && !keep[i]) continue;
        mean += y[i] - z[i];
        ++m;
    }
    mean /= (double)m;
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (keep && !keep[i]) continue;
        const double d = (y[i] - z[i]) - mean;
        ss += d * d;
    }
    return sqrt(ss / (double)m);
}

/* Least-squares fit of y on the m rows of Vm (factored in Vm_qr; `rows`
 * lists them, NULL for all), evaluated on every position into z. */
static n4m_status_t fit_baseline(const double* V, const double* Vm_qr,
                                 const double* tau, const int64_t* rows,
                                 int64_t m, int64_t n, int64_t p,
                                 const double* y, double* work, double* coefs,
                                 double* z) {
    for (int64_t i = 0; i < m; ++i) work[i] = y[rows ? rows[i] : i];
    n4m_status_t st = n4m_apply_qt(Vm_qr, m, p, tau, work);
    if (st != N4M_OK) return st;
    st = n4m_back_solve_R(Vm_qr, m, p, work, coefs);
    if (st != N4M_OK) return st;
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (int64_t j = 0; j < p; ++j) s += V[(size_t)i * (size_t)p + (size_t)j] * coefs[j];
        z[i] = s;
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_imodpoly_state_apply(const n4m_pp_imodpoly_state_t* state,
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
    double* V      = (double*)malloc(vn * sizeof(double));
    double* V_qr   = (double*)malloc(vn * sizeof(double));
    double* Vm_qr  = (double*)malloc(vn * sizeof(double));
    double* tau    = (double*)malloc((size_t)p * sizeof(double));
    double* tau_m  = (double*)malloc((size_t)p * sizeof(double));
    double* work   = (double*)malloc((size_t)cols * sizeof(double));
    double* coefs  = (double*)malloc((size_t)p * sizeof(double));
    double* y      = (double*)malloc((size_t)cols * sizeof(double));
    double* z      = (double*)malloc((size_t)cols * sizeof(double));
    int64_t* kept  = (int64_t*)malloc((size_t)cols * sizeof(int64_t));
    unsigned char* keep = (unsigned char*)malloc((size_t)cols);
    n4m_status_t st = N4M_OK;
    if (!V || !V_qr || !Vm_qr || !tau || !tau_m || !work || !coefs || !y || !z ||
        !kept || !keep) {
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
        st = fit_baseline(V, V_qr, tau, NULL, cols, cols, p, y, work, coefs, z);
        if (st != N4M_OK) goto done;
        double dev = residual_std_pop(y, z, NULL, cols);

        /* Peak removal (first iteration only). */
        const double* fit_qr = V_qr;
        const double* fit_tau = tau;
        const int64_t* fit_rows = NULL;
        int64_t m = cols;
        if (state->mask_initial_peaks) {
            m = 0;
            for (int64_t i = 0; i < cols; ++i) {
                keep[i] = !(y0[i] > z[i] + dev);
                if (keep[i]) kept[m++] = i;
            }
            if (m < cols) {
                if (m < p) {
                    st = N4M_ERR_NUMERICAL_FAILURE;
                    goto done;
                }
                for (int64_t i = 0; i < m; ++i) {
                    memcpy(Vm_qr + (size_t)i * (size_t)p, V + (size_t)kept[i] * (size_t)p,
                           (size_t)p * sizeof(double));
                }
                st = n4m_householder_qr(Vm_qr, m, p, tau_m);
                if (st != N4M_OK) goto done;
                fit_qr = Vm_qr;
                fit_tau = tau_m;
                fit_rows = kept;
            }
        }
        const unsigned char* dev_points =
            (fit_rows != NULL && !state->deviation_all) ? keep : NULL;

        for (int32_t it = 0; it < state->max_iter; ++it) {
            for (int64_t i = 0; i < cols; ++i) {
                const double thresh = z[i] + dev;
                if (y[i] > thresh) y[i] = thresh;
            }
            st = fit_baseline(V, fit_qr, fit_tau, fit_rows, m, cols, p, y, work, coefs, z);
            if (st != N4M_OK) goto done;
            const double dev_new = residual_std_pop(y, z, dev_points, cols);
            const double conv = fabs(dev_new - dev) / fmax(dev_new, DBL_MIN);
            dev = dev_new;
            if (conv < state->tol) break;
        }

        double* orow = out + (size_t)r * (size_t)cols;
        for (int64_t i = 0; i < cols; ++i) orow[i] = y0[i] - z[i];
    }
done:
    free(V); free(V_qr); free(Vm_qr); free(tau); free(tau_m); free(work);
    free(coefs); free(y); free(z); free(kept); free(keep);
    return st;
}
