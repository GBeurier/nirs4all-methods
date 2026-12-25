/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Extended Multiplicative Scatter Correction (Martens and Stark 1991).
 *
 * `_fit` learns:
 *   reference[j] = mean(X[:, j])          # per-column mean, length p (= cols)
 *   t[j]         = -1 + 2 j / (p - 1)     # abscissa scaled to [-1, 1]
 *
 * `_transform` solves a (p x m) least-squares problem per row with the basis
 *   B = [reference, 1, t, t^2, ..., t^degree]
 * to get coefficients c (length m = degree + 2). The output row is
 *   x'_i = (x_i - c[1] - sum_{d=1..degree} c[d+1] * t^d) / c[0]
 *
 * The constant column is the additive baseline of the EMSC model; it is
 * always present, as in R EMSC::EMSC_model (Liland). The scaled abscissa
 * spans the same space as any affine image of the channel index, so the
 * corrected spectra equal those of the package's basis; it only keeps the
 * powers bounded.
 *
 * Numerical strategy: we factor B = Q R using Householder reflections once
 * at fit time. Q is implicitly represented by the unit vectors v_k stored
 * column-wise in the lower triangle of the in-place factor, and tau_k
 * scalars are stored alongside. R (m x m upper triangular) is also stored
 * in-place. At transform time, each row's coefficient solve is
 *   y = Q^T x_i        # length p, only the first m entries matter
 *   c = R^{-1} y[0:m]  # back-substitution
 */

#include "emsc.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/linalg.h"
#include "core/common/svd.h"

struct n4m_pp_emsc_state_t {
    int32_t  degree;
    int      fitted;
    int64_t  cols;
    int32_t  m;             /* basis dimensionality = degree + 2 */
    double*  basis_qr;      /* p * m, row-major: in-place Householder factor */
    double*  tau;           /* m, Householder scaling factors */
    double*  reference;     /* p, fitted training-column mean */
    double*  poly_basis;    /* p * (degree + 1), row-major: cached [1, t, ...,
                             * t^degree] columns for the subtraction step. */
};

n4m_pp_emsc_state_t* n4m_pp_emsc_state_new(int32_t degree) {
    if (degree < 0) {
        return NULL;
    }
    n4m_pp_emsc_state_t* s = (n4m_pp_emsc_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->degree     = degree;
    s->fitted     = 0;
    s->cols       = 0;
    s->m          = degree + 2;
    s->basis_qr   = NULL;
    s->tau        = NULL;
    s->reference  = NULL;
    s->poly_basis = NULL;
    return s;
}

void n4m_pp_emsc_state_free(n4m_pp_emsc_state_t* state) {
    if (state == NULL) return;
    free(state->basis_qr);
    free(state->tau);
    free(state->reference);
    free(state->poly_basis);
    free(state);
}

int n4m_pp_emsc_state_is_fitted(const n4m_pp_emsc_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

int64_t n4m_pp_emsc_state_n_features(const n4m_pp_emsc_state_t* state) {
    return n4m_pp_emsc_state_is_fitted(state) ? state->cols : 0;
}

n4m_status_t n4m_pp_emsc_state_get_reference(const n4m_pp_emsc_state_t* state,
                                              double* out, int64_t cols) {
    if (state == NULL || out == NULL) return N4M_ERR_NULL_POINTER;
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    if (cols != state->cols) return N4M_ERR_SHAPE_MISMATCH;
    memcpy(out, state->reference, (size_t)cols * sizeof(double));
    return N4M_OK;
}

n4m_status_t n4m_pp_emsc_state_set_reference(n4m_pp_emsc_state_t* state,
                                              const double* reference, int64_t cols) {
    if (state == NULL || reference == NULL) return N4M_ERR_NULL_POINTER;
    if (cols < (int64_t)(state->degree + 2)) return N4M_ERR_INVALID_ARGUMENT;
    for (int64_t j = 0; j < cols; ++j) {
        if (!isfinite(reference[j])) return N4M_ERR_INVALID_ARGUMENT;
    }
    return n4m_pp_emsc_state_fit(state, reference, 1, cols);
}

/* R has the same singular values as the original p-by-m design. Test its
 * small triangular block once, without disturbing the reflectors or forming
 * normal equations. A dependent reference makes the divisor unidentifiable. */
static n4m_status_t check_design_rank(const double* qr, int64_t p, int32_t m) {
    const size_t width = (size_t)m;
    const size_t square = width * width;
    double* work = (double*)calloc(3 * square + width, sizeof(double));
    if (work == NULL) return N4M_ERR_OUT_OF_MEMORY;
    for (size_t i = 0; i < width; ++i) {
        const size_t start = i * width + i;
        memcpy(work + start, qr + start, (width - i) * sizeof(double));
    }
    double* u = work + square;
    double* vt = u + square;
    double* singular = vt + square;
    n4m_status_t st = n4m_svd_compact(work, m, m, u, singular, vt);
    if (st == N4M_OK && singular[m - 1] <= (double)p * DBL_EPSILON * singular[0]) {
        st = N4M_ERR_NUMERICAL_FAILURE;
    }
    free(work);
    return st;
}

n4m_status_t n4m_pp_emsc_state_fit(n4m_pp_emsc_state_t* state,
                                    const double* X,
                                    int64_t rows, int64_t cols) {
    if (state == NULL || X == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < (int64_t)(state->degree + 2)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int32_t m = state->m;
    const int64_t p = cols;
    const int32_t degree = state->degree;

    double* basis = (double*)malloc((size_t)p * (size_t)m * sizeof(double));
    if (basis == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    const int32_t nuisance = degree + 1;
    double* poly = (double*)malloc((size_t)p * (size_t)nuisance * sizeof(double));
    if (poly == NULL) {
        free(basis);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double* tau = (double*)malloc((size_t)m * sizeof(double));
    if (tau == NULL) {
        free(basis);
        free(poly);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double* reference = (double*)malloc((size_t)p * sizeof(double));
    if (reference == NULL) {
        free(basis);
        free(poly);
        free(tau);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    /* Column 0 = reference = mean(X, axis=0). */
    const double rows_d = (double)rows;
    for (int64_t j = 0; j < p; ++j) {
        double acc = 0.0;
        for (int64_t i = 0; i < rows; ++i) {
            acc += X[(size_t)i * (size_t)cols + (size_t)j];
        }
        reference[j] = acc / rows_d;
        if (!isfinite(reference[j])) {
            free(basis);
            free(poly);
            free(tau);
            free(reference);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        basis[(size_t)j * (size_t)m + 0u] = reference[j];
    }
    /* Columns 1..degree+1 = t^0, t^1, ..., t^degree with t scaled to [-1, 1]. */
    for (int64_t j = 0; j < p; ++j) {
        const double t = -1.0 + 2.0 * (double)j / (double)(p - 1);
        double power = 1.0;
        for (int32_t d = 0; d <= degree; ++d) {
            basis[(size_t)j * (size_t)m + (size_t)(d + 1)] = power;
            /* Cache for the subtraction step. */
            poly[(size_t)j * (size_t)nuisance + (size_t)d] = power;
            power *= t;
        }
    }

    /* In-place Householder QR. */
    {
        n4m_status_t qst = n4m_householder_qr(basis, p, (int64_t)m, tau);
        if (qst == N4M_OK) qst = check_design_rank(basis, p, m);
        if (qst != N4M_OK) {
            free(basis);
            free(poly);
            free(tau);
            free(reference);
            return qst;
        }
    }

    /* Commit. */
    free(state->basis_qr);
    free(state->tau);
    free(state->reference);
    free(state->poly_basis);
    state->cols       = cols;
    state->basis_qr   = basis;
    state->tau        = tau;
    state->reference  = reference;
    state->poly_basis = poly;
    state->fitted     = 1;
    return N4M_OK;
}

n4m_status_t n4m_pp_emsc_state_apply(const n4m_pp_emsc_state_t* state,
                                      const double* X,
                                      int64_t rows, int64_t cols,
                                      double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted) {
        return N4M_ERR_NOT_FITTED;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cols != state->cols) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }

    const int32_t m = state->m;
    const int32_t nuisance = state->degree + 1;

    /* Working buffers. The Q^T application overwrites a copy of x_i;
     * coefficients c live in a separate length-m buffer. */
    double* qt_x = (double*)malloc((size_t)cols * sizeof(double));
    if (qt_x == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double* c = (double*)malloc((size_t)m * sizeof(double));
    if (c == NULL) {
        free(qt_x);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    for (int64_t i = 0; i < rows; ++i) {
        const double* xrow = X + (size_t)i * (size_t)cols;
        /* The slope of a constant row is a rounding error that grows with its level. */
        int64_t same = 1;
        while (same < cols && xrow[same] == xrow[0]) ++same;
        if (same >= cols) {
            free(qt_x);
            free(c);
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        memcpy(qt_x, xrow, (size_t)cols * sizeof(double));
        {
            const n4m_status_t qst = n4m_apply_qt(
                state->basis_qr, cols, (int64_t)m, state->tau, qt_x);
            if (qst != N4M_OK) {
                free(qt_x);
                free(c);
                return qst;
            }
        }

        const n4m_status_t st = n4m_back_solve_R(state->basis_qr, cols,
                                                  (int64_t)m, qt_x, c);
        if (st != N4M_OK) {
            free(qt_x);
            free(c);
            return st;
        }
        if (fabs(c[0]) <= DBL_EPSILON) {
            free(qt_x);
            free(c);
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        /* Use true division by c[0] (not multiplication by 1/c[0]) to preserve
         * NumPy's per-element rounding sequence; matches the same discipline
         * applied across the Phase 2/3 scatter and derivative engines. */
        const double c0    = c[0];
        double*      orow  = out + (size_t)i * (size_t)cols;

        for (int64_t j = 0; j < cols; ++j) {
            const double* prow = state->poly_basis +
                                  (size_t)j * (size_t)nuisance;
            double poly_val = 0.0;
            for (int32_t d = 0; d < nuisance; ++d) {
                poly_val += c[d + 1] * prow[d];
            }
            orow[j] = (xrow[j] - poly_val) / c0;
        }
    }

    free(qt_x);
    free(c);
    return N4M_OK;
}
