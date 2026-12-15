/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */

#include "wavelet_svd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "band_projection.h"

struct n4m_pp_wavelet_svd_state_t {
    int32_t per_level;

    n4m_wavelet_family_t family;
    n4m_wavelet_mode_t   mode;
    int32_t              max_level;
    double               n_components_param;

    int      fitted;
    int32_t  actual_level;
    int64_t  flat_dim;
    int64_t  n_components;
    int64_t  n_features_in;
    double*  components;   /* k' x flat_dim */
};

void n4m_pp_wavelet_svd_configure(n4m_pp_wavelet_svd_state_t* state, int32_t per_level) {
    state->per_level = per_level;
}

n4m_pp_wavelet_svd_state_t* n4m_pp_wavelet_svd_state_new(
    n4m_wavelet_family_t family,
    n4m_wavelet_mode_t   mode,
    int32_t              max_level,
    double               n_components_param) {
    if (max_level < 0) return NULL;
    if (!(n_components_param > 0.0)) return NULL;
    n4m_pp_wavelet_svd_state_t* s =
        (n4m_pp_wavelet_svd_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->per_level = 0;
    s->family             = family;
    s->mode               = mode;
    s->max_level          = max_level;
    s->n_components_param = n_components_param;
    s->fitted             = 0;
    s->actual_level       = 0;
    s->flat_dim           = 0;
    s->n_components       = 0;
    s->n_features_in      = 0;
    s->components         = NULL;
    return s;
}

void n4m_pp_wavelet_svd_state_free(n4m_pp_wavelet_svd_state_t* state) {
    if (state == NULL) return;
    free(state->components);
    free(state);
}

int n4m_pp_wavelet_svd_state_is_fitted(
    const n4m_pp_wavelet_svd_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

int64_t n4m_pp_wavelet_svd_state_n_components(
    const n4m_pp_wavelet_svd_state_t* state) {
    return (state != NULL && state->fitted) ? state->n_components : 0;
}

/* Truncated-SVD k-selection: count >= 1 OR variance ratio in (0, 1). */
static int64_t svd_select_k(double param, int64_t k_full,
                             const double* var_ratio) {
    if (param >= 1.0) {
        int64_t k = (int64_t)param;
        if (k < 1) k = 1;
        if (k > k_full) k = k_full;
        return k;
    }
    double cum = 0.0;
    for (int64_t i = 0; i < k_full; ++i) {
        cum += var_ratio[i];
        if (cum >= param) return i + 1;
    }
    return k_full;
}

n4m_status_t n4m_pp_wavelet_svd_state_fit(
    n4m_pp_wavelet_svd_state_t* state,
    const double* X, int64_t rows, int64_t cols) {
    if (state == NULL || X == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 2 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int32_t max_lvl = n4m_wavelet_dwt_max_level(cols, state->family);
    const int32_t level   = (state->max_level < max_lvl) ? state->max_level
                                                          : max_lvl;
    int64_t flat_dim = 0;
    int64_t* coef_lengths = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    int64_t* offsets      = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    if (coef_lengths == NULL || offsets == NULL) {
        free(coef_lengths); free(offsets);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    n4m_status_t st = n4m_wavelet_wavedec_lengths(
        cols, state->family, state->mode, level, &flat_dim, coef_lengths);
    if (st != N4M_OK) {
        free(coef_lengths); free(offsets);
        return st;
    }
    offsets[0] = 0;
    {
        int64_t acc = coef_lengths[0];
        for (int32_t k = 1; k <= level; ++k) {
            offsets[k] = acc;
            acc += coef_lengths[k];
        }
    }
    if (flat_dim < 1) {
        free(coef_lengths); free(offsets);
        return N4M_ERR_INVALID_ARGUMENT;
    }

    double* F = (double*)malloc((size_t)rows * (size_t)flat_dim * sizeof(double));
    if (F == NULL) {
        free(coef_lengths); free(offsets);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double* row = X + (size_t)i * (size_t)cols;
        st = n4m_wavelet_wavedec(row, cols, state->family, state->mode,
                                  level, F + (size_t)i * (size_t)flat_dim,
                                  coef_lengths, offsets, flat_dim);
        if (st != N4M_OK) {
            free(F); free(coef_lengths); free(offsets);
            return st;
        }
    }
    if (state->per_level) {
        double* projection = NULL;
        int64_t count = 0;
        st = band_projection(F, rows, flat_dim, level + 1, coef_lengths,
                             state->n_components_param, 0, NULL, &count, &projection);
        free(F); free(coef_lengths); free(offsets);
        if (st != N4M_OK) return st;
        free(state->components);
        state->components = projection;
        state->actual_level = level;
        state->flat_dim = flat_dim;
        state->n_components = count;
        state->n_features_in = cols;
        state->fitted = 1;
        return N4M_OK;
    }
    free(coef_lengths); free(offsets);

    const int64_t m      = rows;
    const int64_t n      = flat_dim;
    const int64_t k_full = (m < n) ? m : n;
    double* U  = (double*)malloc((size_t)m * (size_t)k_full * sizeof(double));
    double* S  = (double*)malloc((size_t)k_full * sizeof(double));
    double* Vt = (double*)malloc((size_t)k_full * (size_t)n * sizeof(double));
    if (U == NULL || S == NULL || Vt == NULL) {
        free(U); free(S); free(Vt); free(F);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    st = n4m_svd_compact(F, m, n, U, S, Vt);
    free(F);
    if (st != N4M_OK) {
        free(U); free(S); free(Vt);
        return st;
    }
    double* evar      = (double*)malloc((size_t)k_full * sizeof(double));
    double* var_ratio = (double*)malloc((size_t)k_full * sizeof(double));
    if (evar == NULL || var_ratio == NULL) {
        free(evar); free(var_ratio);
        free(U); free(S); free(Vt);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    /* sklearn TruncatedSVD ranks by squared singular values directly
     * (no centering, so the "total variance" equals sum(S^2)). */
    double total = 0.0;
    for (int64_t i = 0; i < k_full; ++i) {
        evar[i] = S[i] * S[i];
        total  += evar[i];
    }
    if (total > 0.0) {
        const double inv = 1.0 / total;
        for (int64_t i = 0; i < k_full; ++i) var_ratio[i] = evar[i] * inv;
    } else {
        for (int64_t i = 0; i < k_full; ++i) var_ratio[i] = 0.0;
    }
    const int64_t k_kept =
        svd_select_k(state->n_components_param, k_full, var_ratio);
    double* components =
        (double*)malloc((size_t)k_kept * (size_t)n * sizeof(double));
    if (components == NULL) {
        free(evar); free(var_ratio);
        free(U); free(S); free(Vt);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    memcpy(components, Vt, (size_t)k_kept * (size_t)n * sizeof(double));
    free(evar); free(var_ratio);
    free(U); free(S); free(Vt);

    free(state->components);
    state->actual_level   = level;
    state->flat_dim       = n;
    state->n_components   = k_kept;
    state->n_features_in  = cols;
    state->components     = components;
    state->fitted         = 1;
    return N4M_OK;
}

n4m_status_t n4m_pp_wavelet_svd_state_apply(
    const n4m_pp_wavelet_svd_state_t* state,
    const double* X, int64_t rows, int64_t cols,
    int64_t out_cols, double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    if (rows < 0 || cols < 1 || out_cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cols != state->n_features_in) return N4M_ERR_SHAPE_MISMATCH;
    if (out_cols != state->n_components) return N4M_ERR_SHAPE_MISMATCH;
    if (rows == 0) return N4M_OK;

    const int32_t level = state->actual_level;
    int64_t* coef_lengths = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    int64_t* offsets      = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    if (coef_lengths == NULL || offsets == NULL) {
        free(coef_lengths); free(offsets);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    int64_t total_flat = 0;
    n4m_status_t st = n4m_wavelet_wavedec_lengths(
        cols, state->family, state->mode, level, &total_flat, coef_lengths);
    if (st != N4M_OK || total_flat != state->flat_dim) {
        free(coef_lengths); free(offsets);
        return (st != N4M_OK) ? st : N4M_ERR_SHAPE_MISMATCH;
    }
    offsets[0] = 0;
    {
        int64_t acc = coef_lengths[0];
        for (int32_t k = 1; k <= level; ++k) {
            offsets[k] = acc;
            acc += coef_lengths[k];
        }
    }
    double* flat = (double*)malloc((size_t)state->flat_dim * sizeof(double));
    if (flat == NULL) {
        free(coef_lengths); free(offsets);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double* row = X + (size_t)i * (size_t)cols;
        st = n4m_wavelet_wavedec(row, cols, state->family, state->mode,
                                  level, flat, coef_lengths, offsets,
                                  state->flat_dim);
        if (st != N4M_OK) {
            free(flat); free(coef_lengths); free(offsets);
            return st;
        }
        double* orow = out + (size_t)i * (size_t)out_cols;
        for (int64_t k = 0; k < state->n_components; ++k) {
            const double* comp_k =
                state->components + (size_t)k * (size_t)state->flat_dim;
            double acc = 0.0;
            for (int64_t j = 0; j < state->flat_dim; ++j) {
                acc += flat[j] * comp_k[j];
            }
            orow[k] = acc;
        }
    }
    free(flat); free(coef_lengths); free(offsets);
    return N4M_OK;
}

n4m_status_t n4m_pp_wavelet_svd_state_save(
    const n4m_pp_wavelet_svd_state_t* state, n4m_state_writer_t* w) {
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    n4m_state_write_i64(w, state->n_components);
    n4m_state_write_f64_array(w, state->components,
                              state->n_components * state->flat_dim);
    return N4M_OK;
}

/* An integer request (n_components >= 1) keeps at most that many components;
 * a variance ratio (< 1) leaves the count to the data. */
static int within_request(double requested, int64_t k) {
    return requested < 1.0 || (double)k <= requested;
}

n4m_status_t n4m_pp_wavelet_svd_state_load(
    n4m_pp_wavelet_svd_state_t* state, n4m_state_reader_t* r, int64_t n_features) {
    /* Level and flattened width, as fit derives them from the input width. */
    const int32_t max_lvl = n4m_wavelet_dwt_max_level(n_features, state->family);
    const int32_t level   = (state->max_level < max_lvl) ? state->max_level
                                                          : max_lvl;
    int64_t* coef_lengths = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    if (coef_lengths == NULL) return N4M_ERR_OUT_OF_MEMORY;
    int64_t flat_dim = 0;
    n4m_status_t st = n4m_wavelet_wavedec_lengths(
        n_features, state->family, state->mode, level, &flat_dim, coef_lengths);
    free(coef_lengths);
    if (st != N4M_OK || flat_dim < 1) return N4M_ERR_CORRUPT_BUFFER;

    double* components = NULL;
    int64_t k = 0;
    st = (n4m_state_read_i64(r, &k) && k >= 1 && k <= flat_dim &&
                           within_request(state->n_components_param, state->per_level ? (k + level) / (level + 1) : k))
             ? n4m_state_read_f64_array_new(r, k * flat_dim, &components)
             : N4M_ERR_CORRUPT_BUFFER;
    if (st != N4M_OK) {
        return st;
    }
    free(state->components);
    state->actual_level  = level;
    state->flat_dim      = flat_dim;
    state->n_components  = k;
    state->n_features_in = n_features;
    state->components    = components;
    state->fitted        = 1;
    return N4M_OK;
}
