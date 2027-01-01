/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * HighLeverage sample filter — reference implementation.
 *
 * For the documented algorithm see ``high_leverage.h``. Two numerical paths:
 *
 *   - HAT  : ``M = X_c^T X_c + reg * I = R^T R`` (where
 *            reg = 1e-10 * trace(X_c^T X_c) / cols), then
 *                h_i = ||R^-T x_i||^2
 *
 *   - PCA  : the top k = n_components principal directions of X_c,
 *            from the smaller of ``X_c^T X_c`` and ``X_c X_c^T``, then
 *                scores_ij = (x_c_i) . V[:, j]
 *                h_i      = sum_j scores_ij^2 / (lambda_j + reg)
 *
 * Centring: when ``center`` is non-zero the per-column training mean is
 * stored on the state and subtracted from both fit and transform inputs.
 *
 * Tikhonov regularisation matches the nirs4all 0.8.x reference to within
 * the contracted 1e-9 abs / 1e-10 rel tolerance.
 *
 * Pure C, no dependencies. INTERNAL.
 */

#include "high_leverage.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/dense.h"
#include "core/common/svd.h"

struct n4m_filter_leverage_state_t {
    /* Constructor parameters. */
    int32_t method;
    double  threshold_multiplier;
    int     use_absolute;
    double  absolute_threshold;
    int32_t n_components;
    int     center;

    /* Fitted state. */
    int     fitted;
    int     effective_method;  /* method actually used (hat or pca after auto-fallback) */
    int64_t fit_cols;
    int32_t k;                 /* number of effective components (pca) or cols (hat) */

    /* center == 0 implies all-zero mean buffer. Always allocated. */
    double* mean;              /* (cols,) */

    /* HAT path. */
    double* R;                 /* (cols, cols) row-major, upper Cholesky factor */

    /* PCA path. */
    double* components;        /* (k, cols) row-major */
    double* inv_eigvals;       /* (k,) = 1 / (lambda_j + reg) */

    double  threshold;
};

n4m_filter_leverage_state_t* n4m_filter_leverage_state_new(
    int32_t method,
    double  threshold_multiplier,
    int     use_absolute,
    double  absolute_threshold,
    int32_t n_components,
    int     center) {
    if (method != N4M_FILTER_LEVERAGE_METHOD_HAT &&
        method != N4M_FILTER_LEVERAGE_METHOD_PCA) {
        return NULL;
    }
    if (use_absolute) {
        if (!(absolute_threshold > 0.0 && absolute_threshold < 1.0)) {
            return NULL;
        }
    } else {
        if (!(threshold_multiplier > 0.0)) {
            return NULL;
        }
    }
    n4m_filter_leverage_state_t* s =
        (n4m_filter_leverage_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    memset(s, 0, sizeof(*s));
    s->method               = method;
    s->threshold_multiplier = threshold_multiplier;
    s->use_absolute         = use_absolute ? 1 : 0;
    s->absolute_threshold   = absolute_threshold;
    s->n_components         = n_components;
    s->center               = center ? 1 : 0;
    s->threshold            = (double)NAN;
    return s;
}

void n4m_filter_leverage_state_free(n4m_filter_leverage_state_t* state) {
    if (state == NULL) return;
    free(state->mean);
    free(state->R);
    free(state->components);
    free(state->inv_eigvals);
    free(state);
}

int n4m_filter_leverage_state_is_fitted(const n4m_filter_leverage_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

double n4m_filter_leverage_state_threshold(
    const n4m_filter_leverage_state_t* state) {
    if (state == NULL || !state->fitted) return (double)NAN;
    return state->threshold;
}

/* Not finite when X is not: every leverage is then NaN and no sample is kept. */
static double regularisation(const double* Xc, int64_t rows, int64_t cols) {
    double trace = 0.0;
    for (int64_t i = 0; i < rows * cols; ++i) trace += Xc[i] * Xc[i];
    return 1e-10 * trace / (double)cols;
}

/* N4M_ERR_NUMERICAL_FAILURE when M is not positive definite to rounding. */
static n4m_status_t fit_hat(n4m_filter_leverage_state_t* state,
                              const double* Xc, int64_t rows, int64_t cols) {
    double* M = (double*)calloc((size_t)cols * (size_t)cols, sizeof(double));
    if (M == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    const n4m_strided_t by_rows = {Xc, cols, 1}, by_columns = {Xc, 1, cols};
    n4m_status_t st =
        n4m_multiply_add(cols, cols, rows, 1.0, by_columns, by_rows, M, cols, N4M_UPPER);
    if (st == N4M_OK) {
        const double reg = regularisation(Xc, rows, cols);
        for (int64_t i = 0; i < cols; ++i) {
            M[(size_t)i * (size_t)cols + (size_t)i] += reg;
        }
        if (isfinite(reg)) st = n4m_cholesky(M, cols);
    }
    if (st != N4M_OK) {
        free(M);
        return st;
    }
    state->effective_method = N4M_FILTER_LEVERAGE_METHOD_HAT;
    state->k = (int32_t)cols;
    state->R = M;
    return N4M_OK;
}

/* PCA path: the top-k components (k, cols) and 1/(lambda_j + reg). */
static n4m_status_t fit_pca(n4m_filter_leverage_state_t* state,
                             const double* Xc, int64_t rows, int64_t cols, int64_t requested) {
    state->effective_method = N4M_FILTER_LEVERAGE_METHOD_PCA;
    int64_t k = requested;
    if (k > rows - 1) k = rows - 1;
    if (k > cols)     k = cols;
    double* comps = (double*)calloc((size_t)k * (size_t)cols, sizeof(double));
    double* inv_eig = (double*)calloc((size_t)k, sizeof(double));
    double* U = (double*)malloc((size_t)rows * (size_t)k * sizeof(double));
    const double reg = regularisation(Xc, rows, cols);
    n4m_status_t st = N4M_OK;
    if (comps == NULL || inv_eig == NULL || U == NULL) {
        st = N4M_ERR_OUT_OF_MEMORY;
    } else if (isfinite(reg)) {
        st = (rows < cols) ? n4m_svd_truncated_dual_wide(Xc, rows, cols, k, U, inv_eig, comps)
                           : n4m_svd_truncated_tall_gram(Xc, rows, cols, k, U, inv_eig, comps);
    }
    free(U);
    if (st == N4M_OK) {
        for (int64_t i = 0; i < k; ++i) {
            const double denom = inv_eig[i] * inv_eig[i] + reg;
            if (denom <= 0.0) st = N4M_ERR_NUMERICAL_FAILURE;
            inv_eig[i] = 1.0 / denom;
        }
    }
    if (st != N4M_OK) {
        free(comps); free(inv_eig);
        return st;
    }
    state->components  = comps;
    state->inv_eigvals = inv_eig;
    state->k           = (int32_t)k;
    return N4M_OK;
}

/* Compute per-sample leverages on a (rows, cols) row-major matrix that has
 * already been centred (Xc). Writes to ``out`` of length rows. */
static n4m_status_t compute_leverages(const n4m_filter_leverage_state_t* state,
                                       const double* Xc, int64_t rows,
                                       int64_t cols, double* out) {
    const int64_t k = (int64_t)state->k;
    double* scores = (double*)malloc((size_t)k * sizeof(double));
    if (scores == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const double* xrow = Xc + (size_t)r * (size_t)cols;
        double h = 0.0;
        if (state->effective_method == N4M_FILTER_LEVERAGE_METHOD_HAT) {
            /* R' z = x, one row of R at a time. */
            memcpy(scores, xrow, (size_t)cols * sizeof(double));
            for (int64_t i = 0; i < cols; ++i) {
                const double* row = state->R + (size_t)i * (size_t)cols;
                const double z = scores[i] / row[i];
                for (int64_t j = i + 1; j < cols; ++j) scores[j] -= z * row[j];
                h += z * z;
            }
        } else {
            n4m_multiply_vector(state->components, k, cols, cols, xrow, scores);
            for (int64_t i = 0; i < k; ++i) {
                h += scores[i] * scores[i] * state->inv_eigvals[i];
            }
        }
        out[r] = h;
    }
    free(scores);
    return N4M_OK;
}

n4m_status_t n4m_filter_leverage_state_fit(n4m_filter_leverage_state_t* state,
                                            const double* X,
                                            int64_t rows, int64_t cols) {
    if (state == NULL || X == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 2 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* With rows - 1 components every calibration row has the same leverage,
     * so there is no default number of components. */
    const int pca = state->method == N4M_FILTER_LEVERAGE_METHOD_PCA || cols >= rows;
    if (pca && state->n_components <= 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Reset previous fit state. */
    free(state->mean);        state->mean = NULL;
    free(state->R);           state->R = NULL;
    free(state->components);  state->components  = NULL;
    free(state->inv_eigvals); state->inv_eigvals = NULL;
    state->fitted   = 0;
    state->fit_cols = cols;

    /* Compute the centring vector. */
    state->mean = (double*)malloc((size_t)cols * sizeof(double));
    if (state->mean == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    if (state->center) {
        for (int64_t j = 0; j < cols; ++j) {
            double s = 0.0;
            for (int64_t i = 0; i < rows; ++i) {
                s += X[(size_t)i * (size_t)cols + (size_t)j];
            }
            state->mean[j] = s / (double)rows;
        }
    } else {
        for (int64_t j = 0; j < cols; ++j) state->mean[j] = 0.0;
    }
    /* Build the centred matrix. */
    double* Xc = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    if (Xc == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    if (state->center) {
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = 0; j < cols; ++j) {
                Xc[(size_t)i * (size_t)cols + (size_t)j] =
                    X[(size_t)i * (size_t)cols + (size_t)j] - state->mean[j];
            }
        }
    } else {
        memcpy(Xc, X, (size_t)rows * (size_t)cols * sizeof(double));
    }

    /* Decide effective method: PCA if requested or if rows <= cols. */
    n4m_status_t st;
    if (pca) {
        st = fit_pca(state, Xc, rows, cols, state->n_components);
    } else {
        st = fit_hat(state, Xc, rows, cols);
        /* The same leverages from all the components. */
        if (st == N4M_ERR_NUMERICAL_FAILURE) st = fit_pca(state, Xc, rows, cols, cols);
    }
    if (st != N4M_OK) {
        free(Xc);
        return st;
    }

    /* Compute training-time leverages to derive the threshold. */
    double* lev = (double*)malloc((size_t)rows * sizeof(double));
    if (lev == NULL) {
        free(Xc);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    st = compute_leverages(state, Xc, rows, cols, lev);
    if (st != N4M_OK) {
        free(lev); free(Xc);
        return st;
    }
    if (state->use_absolute) {
        state->threshold = state->absolute_threshold;
    } else {
        double sum = 0.0;
        for (int64_t i = 0; i < rows; ++i) sum += lev[i];
        const double mean_lev = sum / (double)rows;
        state->threshold = state->threshold_multiplier * mean_lev;
    }
    free(lev);
    free(Xc);
    state->fitted = 1;
    return N4M_OK;
}

n4m_status_t n4m_filter_leverage_state_leverages(
    const n4m_filter_leverage_state_t* state,
    const double* X, int64_t rows, int64_t cols, double* out) {
    if (state == NULL || X == NULL || out == NULL) return N4M_ERR_NULL_POINTER;
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    if (cols != state->fit_cols) return N4M_ERR_SHAPE_MISMATCH;
    if (rows < 0 || cols < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (rows == 0) return N4M_OK;
    if (!state->center) return compute_leverages(state, X, rows, cols, out);
    double* Xc = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    if (Xc == NULL) return N4M_ERR_OUT_OF_MEMORY;
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            Xc[(size_t)i * (size_t)cols + (size_t)j] =
                X[(size_t)i * (size_t)cols + (size_t)j] - state->mean[j];
        }
    }
    const n4m_status_t st = compute_leverages(state, Xc, rows, cols, out);
    free(Xc);
    return st;
}

n4m_status_t n4m_filter_leverage_state_apply(
    const n4m_filter_leverage_state_t* state,
    const double* X, int64_t rows, int64_t cols,
    uint8_t* mask_out,
    int64_t* out_n_samples,
    int64_t* out_n_kept,
    int64_t* out_n_excluded) {
    if (state == NULL || X == NULL || mask_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted) {
        return N4M_ERR_NOT_FITTED;
    }
    if (cols != state->fit_cols) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0) {
        if (out_n_samples)  *out_n_samples  = 0;
        if (out_n_kept)     *out_n_kept     = 0;
        if (out_n_excluded) *out_n_excluded = 0;
        return N4M_OK;
    }
    double* lev = (double*)malloc((size_t)rows * sizeof(double));
    if (lev == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const n4m_status_t st = n4m_filter_leverage_state_leverages(state, X, rows, cols, lev);
    if (st != N4M_OK) {
        free(lev);
        return st;
    }
    int64_t kept = 0;
    for (int64_t i = 0; i < rows; ++i) {
        const uint8_t keep = (lev[i] <= state->threshold) ? 1 : 0;
        mask_out[i] = keep;
        kept += keep;
    }
    if (out_n_samples)  *out_n_samples  = rows;
    if (out_n_kept)     *out_n_kept     = kept;
    if (out_n_excluded) *out_n_excluded = rows - kept;
    free(lev);
    return N4M_OK;
}

n4m_status_t n4m_filter_leverage_state_save(const n4m_filter_leverage_state_t* state,
                                            n4m_state_writer_t* w) {
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    const int64_t cols = state->fit_cols;
    n4m_state_write_i64(w, state->effective_method);
    n4m_state_write_i64(w, state->k);
    n4m_state_write_f64_array(w, state->mean, cols);
    if (state->effective_method == N4M_FILTER_LEVERAGE_METHOD_HAT) {
        n4m_state_write_f64_array(w, state->R, cols * cols);
    } else {
        n4m_state_write_f64_array(w, state->components, (int64_t)state->k * cols);
        n4m_state_write_f64_array(w, state->inv_eigvals, state->k);
    }
    n4m_state_write_f64(w, state->threshold);
    return N4M_OK;
}

n4m_status_t n4m_filter_leverage_state_load(n4m_filter_leverage_state_t* state,
                                            n4m_state_reader_t* r, int64_t n_features) {
    int64_t method = -1;
    int64_t k = 0;
    if (!n4m_state_read_i64(r, &method) || !n4m_state_read_i64(r, &k) ||
        (method != N4M_FILTER_LEVERAGE_METHOD_HAT && method != N4M_FILTER_LEVERAGE_METHOD_PCA) ||
        k < 1 || k > n_features ||
        (method == N4M_FILTER_LEVERAGE_METHOD_HAT && k != n_features)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    double* mean = NULL;
    double* a = NULL;
    double* b = NULL;
    double threshold = 0.0;
    n4m_status_t st = n4m_state_read_f64_array_new(r, n_features, &mean);
    if (st == N4M_OK) {
        st = method == N4M_FILTER_LEVERAGE_METHOD_HAT
            ? n4m_state_read_f64_array_new(r, n_features * n_features, &a)
            : n4m_state_read_f64_array_new(r, k * n_features, &a);
    }
    if (st == N4M_OK && method == N4M_FILTER_LEVERAGE_METHOD_PCA) {
        st = n4m_state_read_f64_array_new(r, k, &b);
    }
    if (st == N4M_OK && (!n4m_state_read_f64(r, &threshold) || !isfinite(threshold))) {
        st = N4M_ERR_CORRUPT_BUFFER;
    }
    /* The state agrees with the configuration: PCA was requested or is the
     * hat fallback; a PCA keeps at most the requested components, or all of them for a hat matrix; an absolute threshold is kept as is; no centring leaves a
     * zero mean. */
    if (st == N4M_OK &&
        ((state->method == N4M_FILTER_LEVERAGE_METHOD_PCA &&
          method != N4M_FILTER_LEVERAGE_METHOD_PCA) ||
         (method == N4M_FILTER_LEVERAGE_METHOD_PCA &&
          k > state->n_components &&
          !(state->method == N4M_FILTER_LEVERAGE_METHOD_HAT && k == n_features)) ||
         (state->use_absolute && threshold != state->absolute_threshold))) {
        st = N4M_ERR_CORRUPT_BUFFER;
    }
    for (int64_t j = 0; st == N4M_OK && !state->center && j < n_features; ++j) {
        if (mean[j] != 0.0) st = N4M_ERR_CORRUPT_BUFFER;
    }
    if (st != N4M_OK) {
        free(mean); free(a); free(b);
        return st;
    }
    free(state->mean);
    free(state->R);
    free(state->components);
    free(state->inv_eigvals);
    state->mean = mean;
    state->R = NULL;
    state->components = NULL;
    state->inv_eigvals = NULL;
    if (method == N4M_FILTER_LEVERAGE_METHOD_HAT) {
        state->R = a;
    } else {
        state->components = a;
        state->inv_eigvals = b;
    }
    state->effective_method = (int)method;
    state->k = (int32_t)k;
    state->fit_cols = n_features;
    state->threshold = threshold;
    state->fitted = 1;
    return N4M_OK;
}
