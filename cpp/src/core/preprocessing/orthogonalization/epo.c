/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * External Parameter Orthogonalization (EPO), Roger et al. (2003).
 *
 * See epo.h: every fit reduces to k orthonormal directions P (rows of
 * `P`, k x cols) of a difference matrix D, and the transform is the
 * projection (x - m)(I - P P') + m. The regression fit also keeps B and
 * mean(d) for the explicit known-d correction.
 */

#include "epo.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/svd.h"

enum { EPO_SOURCE_REGRESSION = 0, EPO_SOURCE_DIFFERENCES = 1 };

struct n4m_pp_epo_state_t {
    int     fitted;
    int     scale;
    int     source;     /* EPO_SOURCE_* */
    int64_t cols;
    double* X_mean;     /* length cols (all-zeros when scale=0) */
    double  d_mean;     /* regression source only (0 otherwise) */
    double* B;          /* length cols — regression row (zeros otherwise) */
    int64_t k;          /* number of removed directions */
    double* P;          /* k x cols row-major, orthonormal rows (NULL when k=0) */
};

static const double kEPO_VAR_FLOOR = 1e-20;

n4m_pp_epo_state_t* n4m_pp_epo_state_new(int scale) {
    n4m_pp_epo_state_t* s = (n4m_pp_epo_state_t*)calloc(1, sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->scale = scale ? 1 : 0;
    return s;
}

static void epo_clear(n4m_pp_epo_state_t* s) {
    free(s->X_mean);
    free(s->B);
    free(s->P);
    s->X_mean = NULL;
    s->B = NULL;
    s->P = NULL;
    s->fitted = 0;
    s->k = 0;
}

void n4m_pp_epo_state_free(n4m_pp_epo_state_t* state) {
    if (state == NULL) return;
    epo_clear(state);
    free(state);
}

int n4m_pp_epo_state_is_fitted(const n4m_pp_epo_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

int64_t n4m_pp_epo_state_n_components(const n4m_pp_epo_state_t* state) {
    return (state != NULL && state->fitted) ? state->k : -1;
}

/* Column means of X (zeros when !scale) into a new buffer. */
static double* column_means(const double* X, int64_t rows, int64_t cols, int scale) {
    double* mean = (double*)calloc((size_t)cols, sizeof(double));
    if (mean == NULL || !scale) return mean;
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            mean[j] += X[(size_t)i * (size_t)cols + (size_t)j];
        }
    }
    for (int64_t j = 0; j < cols; ++j) mean[j] /= (double)rows;
    return mean;
}

/* Unit direction B / ||B|| (scaled norm), NULL with *k = 0 when B == 0. */
static n4m_status_t regression_direction(const double* B, int64_t cols, double** out_P,
                                         int64_t* out_k) {
    double largest = 0.0;
    for (int64_t j = 0; j < cols; ++j) largest = fmax(largest, fabs(B[j]));
    *out_P = NULL;
    *out_k = 0;
    if (!(largest > 0.0)) return N4M_OK;
    double sum = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double v = B[j] / largest;
        sum += v * v;
    }
    const double norm = largest * sqrt(sum);
    double* P = (double*)malloc((size_t)cols * sizeof(double));
    if (P == NULL) return N4M_ERR_OUT_OF_MEMORY;
    for (int64_t j = 0; j < cols; ++j) P[j] = B[j] / norm;
    *out_P = P;
    *out_k = 1;
    return N4M_OK;
}

static void epo_commit(n4m_pp_epo_state_t* s, int source, int64_t cols, double* X_mean,
                       double d_mean, double* B, int64_t k, double* P) {
    epo_clear(s);
    s->source = source;
    s->cols = cols;
    s->X_mean = X_mean;
    s->d_mean = d_mean;
    s->B = B;
    s->k = k;
    s->P = P;
    s->fitted = 1;
}

n4m_status_t n4m_pp_epo_state_fit(n4m_pp_epo_state_t* state,
                                   const double* X,
                                   const double* d,
                                   int64_t rows, int64_t cols) {
    if (state == NULL || X == NULL || d == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 2 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    double* X_mean = column_means(X, rows, cols, state->scale);
    double* B      = (double*)malloc((size_t)cols * sizeof(double));
    if (X_mean == NULL || B == NULL) {
        free(X_mean); free(B);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double d_mean = 0.0;
    if (state->scale) {
        for (int64_t i = 0; i < rows; ++i) d_mean += d[i];
        d_mean /= (double)rows;
    }
    double dd = 0.0;
    for (int64_t i = 0; i < rows; ++i) {
        const double e = d[i] - d_mean;
        dd += e * e;
    }
    if (dd < kEPO_VAR_FLOOR) {
        free(X_mean); free(B);
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    for (int64_t j = 0; j < cols; ++j) {
        double s = 0.0;
        for (int64_t i = 0; i < rows; ++i) {
            const double xc = X[(size_t)i * (size_t)cols + (size_t)j] - X_mean[j];
            s += (d[i] - d_mean) * xc;
        }
        B[j] = s / dd;
    }
    double* P = NULL;
    int64_t k = 0;
    const n4m_status_t st = regression_direction(B, cols, &P, &k);
    if (st != N4M_OK) {
        free(X_mean); free(B);
        return st;
    }
    epo_commit(state, EPO_SOURCE_REGRESSION, cols, X_mean, d_mean, B, k, P);
    return N4M_OK;
}

/* First k right singular vectors of D (d_rows x cols) into a new k x cols
 * buffer, refusing fewer than k resolved directions. */
static n4m_status_t leading_directions(const double* D, int64_t d_rows, int64_t cols, int64_t k,
                                       double** out_P) {
    *out_P = NULL;
    for (int64_t i = 0; i < d_rows * cols; ++i) {
        if (!isfinite(D[i])) return N4M_ERR_NUMERICAL_FAILURE;
    }
    const int64_t r = d_rows < cols ? d_rows : cols;
    double* A  = (double*)malloc((size_t)d_rows * (size_t)cols * sizeof(double));
    double* U  = (double*)malloc((size_t)d_rows * (size_t)r * sizeof(double));
    double* S  = (double*)malloc((size_t)r * sizeof(double));
    double* Vt = (double*)malloc((size_t)r * (size_t)cols * sizeof(double));
    double* P  = (double*)malloc((size_t)k * (size_t)cols * sizeof(double));
    n4m_status_t st = N4M_OK;
    if (A == NULL || U == NULL || S == NULL || Vt == NULL || P == NULL) {
        st = N4M_ERR_OUT_OF_MEMORY;
    }
    if (st == N4M_OK) {
        memcpy(A, D, (size_t)d_rows * (size_t)cols * sizeof(double));
        st = n4m_svd_compact(A, d_rows, cols, U, S, Vt);
    }
    if (st == N4M_OK) {
        /* Resolution bound of n4m_svd_compact (svd.h accuracy contract). */
        const double resolved =
            16.0 * (double)(d_rows > cols ? d_rows : cols) * DBL_EPSILON * S[0];
        if (!(S[0] > 0.0) || !(S[k - 1] > resolved)) st = N4M_ERR_NUMERICAL_FAILURE;
    }
    if (st == N4M_OK) {
        memcpy(P, Vt, (size_t)k * (size_t)cols * sizeof(double));
        *out_P = P;
        P = NULL;
    }
    free(A); free(U); free(S); free(Vt); free(P);
    return st;
}

n4m_status_t n4m_pp_epo_state_fit_differences(n4m_pp_epo_state_t* state,
                                               const double* X, int64_t rows,
                                               const double* D, int64_t d_rows,
                                               int64_t cols, int64_t k) {
    if (state == NULL || X == NULL || D == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || d_rows < 1 || cols < 1 || k < 1 || k > d_rows || k > cols) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    double* P = NULL;
    n4m_status_t st = leading_directions(D, d_rows, cols, k, &P);
    if (st != N4M_OK) return st;
    double* X_mean = column_means(X, rows, cols, state->scale);
    double* B = (double*)calloc((size_t)cols, sizeof(double));
    if (X_mean == NULL || B == NULL) {
        free(P); free(X_mean); free(B);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    epo_commit(state, EPO_SOURCE_DIFFERENCES, cols, X_mean, 0.0, B, k, P);
    return N4M_OK;
}

static int cmp_code(const void* a, const void* b) {
    const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
    return (x > y) - (x < y);
}

n4m_status_t n4m_pp_epo_state_fit_groups(n4m_pp_epo_state_t* state,
                                          const double* X,
                                          const int64_t* groups,
                                          int64_t rows, int64_t cols,
                                          int64_t k) {
    if (state == NULL || X == NULL || groups == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 2 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Dense group index through the sorted distinct codes. */
    int64_t* codes = (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    int64_t* index = (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    double* D = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    if (codes == NULL || index == NULL || D == NULL) {
        free(codes); free(index); free(D);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    memcpy(codes, groups, (size_t)rows * sizeof(int64_t));
    qsort(codes, (size_t)rows, sizeof(int64_t), cmp_code);
    int64_t n_groups = 0;
    for (int64_t i = 0; i < rows; ++i) {
        if (i == 0 || codes[i] != codes[i - 1]) codes[n_groups++] = codes[i];
    }
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t* hit = (const int64_t*)bsearch(&groups[i], codes, (size_t)n_groups,
                                                     sizeof(int64_t), cmp_code);
        index[i] = hit - codes;
    }
    double* sums = (double*)calloc((size_t)n_groups * (size_t)cols, sizeof(double));
    int64_t* counts = (int64_t*)calloc((size_t)n_groups, sizeof(int64_t));
    if (sums == NULL || counts == NULL) {
        free(codes); free(index); free(D); free(sums); free(counts);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < rows; ++i) {
        counts[index[i]] += 1;
        for (int64_t j = 0; j < cols; ++j) {
            sums[(size_t)index[i] * (size_t)cols + (size_t)j] +=
                X[(size_t)i * (size_t)cols + (size_t)j];
        }
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double c = (double)counts[index[i]];
        for (int64_t j = 0; j < cols; ++j) {
            D[(size_t)i * (size_t)cols + (size_t)j] =
                X[(size_t)i * (size_t)cols + (size_t)j] -
                sums[(size_t)index[i] * (size_t)cols + (size_t)j] / c;
        }
    }
    free(codes); free(index); free(sums); free(counts);
    if (k < 1 || k > rows - n_groups || k > cols) {
        /* Each group of size c spans at most c - 1 difference directions. */
        free(D);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const n4m_status_t st =
        n4m_pp_epo_state_fit_differences(state, X, rows, D, rows, cols, k);
    free(D);
    return st;
}

n4m_status_t n4m_pp_epo_state_apply(const n4m_pp_epo_state_t* state,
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
    double* score = NULL;
    if (state->k > 0) {
        score = (double*)malloc((size_t)state->k * sizeof(double));
        if (score == NULL) return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double* x = X + (size_t)i * (size_t)cols;
        double* o = out + (size_t)i * (size_t)cols;
        /* Scores of the centred row on P, read before `out` may overwrite X. */
        for (int64_t a = 0; a < state->k; ++a) {
            const double* p = state->P + (size_t)a * (size_t)cols;
            double s = 0.0;
            for (int64_t j = 0; j < cols; ++j) s += (x[j] - state->X_mean[j]) * p[j];
            score[a] = s;
        }
        for (int64_t j = 0; j < cols; ++j) {
            double removed = 0.0;
            for (int64_t a = 0; a < state->k; ++a) {
                removed += score[a] * state->P[(size_t)a * (size_t)cols + (size_t)j];
            }
            o[j] = ((x[j] - state->X_mean[j]) - removed) + state->X_mean[j];
        }
    }
    free(score);
    return N4M_OK;
}

n4m_status_t n4m_pp_epo_state_apply_with_d(const n4m_pp_epo_state_t* state,
                                            const double* X,
                                            const double* d,
                                            int64_t rows, int64_t cols,
                                            double* out) {
    if (state == NULL || X == NULL || d == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted) {
        return N4M_ERR_NOT_FITTED;
    }
    if (state->source != EPO_SOURCE_REGRESSION) {
        return N4M_ERR_UNSUPPORTED;
    }
    return n4m_pp_epo_state_apply(state, X, rows, cols, out);
}

n4m_status_t n4m_pp_epo_state_save(const n4m_pp_epo_state_t* state,
                                   n4m_state_writer_t* w) {
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    n4m_state_write_f64_array(w, state->X_mean, state->cols);
    n4m_state_write_f64(w, state->d_mean);
    n4m_state_write_f64_array(w, state->B, state->cols);
    /* A regression state keeps the Methods 1.6 layout (P follows from B);
     * a difference-matrix state appends its source and P. */
    if (state->source == EPO_SOURCE_DIFFERENCES) {
        n4m_state_write_i64(w, state->source);
        n4m_state_write_f64_array(w, state->P, state->k * state->cols);
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_epo_state_load(n4m_pp_epo_state_t* state,
                                   n4m_state_reader_t* r, int64_t n_features) {
    double* X_mean = NULL;
    double* B = NULL;
    double* P = NULL;
    double d_mean = 0.0;
    int64_t source = EPO_SOURCE_REGRESSION;
    int64_t k = 0;
    n4m_status_t st = n4m_state_read_f64_array_new(r, n_features, &X_mean);
    if (st == N4M_OK && !n4m_state_read_f64(r, &d_mean)) st = N4M_ERR_CORRUPT_BUFFER;
    if (st == N4M_OK) st = n4m_state_read_f64_array_new(r, n_features, &B);
    /* Without scaling, fit centres neither X nor d. */
    if (st == N4M_OK && !state->scale && d_mean != 0.0) st = N4M_ERR_CORRUPT_BUFFER;
    for (int64_t j = 0; st == N4M_OK && !state->scale && j < n_features; ++j) {
        if (X_mean[j] != 0.0) st = N4M_ERR_CORRUPT_BUFFER;
    }
    if (st == N4M_OK && n4m_state_remaining(r) == 0) {
        /* Regression state (the Methods 1.6 layout): direction B / ||B||. */
        st = regression_direction(B, n_features, &P, &k);
    } else if (st == N4M_OK) {
        int64_t length = 0;
        if (!n4m_state_read_i64(r, &source) || source != EPO_SOURCE_DIFFERENCES ||
            !n4m_state_peek_array_length(r, n_features * n_features, &length) || length == 0 ||
            length % n_features != 0) {
            st = N4M_ERR_CORRUPT_BUFFER;
        } else {
            k = length / n_features;
            st = n4m_state_read_f64_array_new(r, length, &P);
        }
    }
    if (st != N4M_OK) {
        free(X_mean);
        free(B);
        free(P);
        return st;
    }
    epo_commit(state, (int)source, n_features, X_mean, d_mean, B, k, P);
    return N4M_OK;
}
