/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */

#include "wavelet_denoise.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/flat_row.h"

struct n4m_pp_wavelet_denoise_state_t {
    n4m_wavelet_family_t              family;
    n4m_wavelet_mode_t                mode;
    int32_t                            level;
    n4m_pp_wavelet_threshold_mode_t   threshold_mode;
    n4m_pp_wavelet_noise_estimator_t  noise_estimator;
    double mad_divisor;
    int exclude_zero_details;
    int nan_on_empty;
};

n4m_pp_wavelet_denoise_state_t* n4m_pp_wavelet_denoise_state_new(
    n4m_wavelet_family_t              family,
    n4m_wavelet_mode_t                mode,
    int32_t                            level,
    n4m_pp_wavelet_threshold_mode_t   threshold_mode,
    n4m_pp_wavelet_noise_estimator_t  noise_estimator) {
    return n4m_pp_wavelet_denoise_state_new_ex(
        family, level, threshold_mode, mode, noise_estimator, 0.6745, 0, 0);
}

n4m_pp_wavelet_denoise_state_t* n4m_pp_wavelet_denoise_state_new_ex(
    n4m_wavelet_family_t family, int32_t level, n4m_pp_wavelet_threshold_mode_t threshold_mode,
    n4m_wavelet_mode_t mode, n4m_pp_wavelet_noise_estimator_t noise_estimator,
    double mad_divisor, int exclude_zero_details, int nan_on_empty) {
    if (level < 0) return NULL;
    n4m_pp_wavelet_denoise_state_t* s =
        (n4m_pp_wavelet_denoise_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->family          = family;
    s->mode            = mode;
    s->level           = level;
    s->threshold_mode  = threshold_mode;
    s->noise_estimator = noise_estimator;
    s->mad_divisor     = mad_divisor;
    s->exclude_zero_details = exclude_zero_details;
    s->nan_on_empty = nan_on_empty;
    return s;
}

void n4m_pp_wavelet_denoise_state_free(n4m_pp_wavelet_denoise_state_t* state) {
    free(state);
}

static void swap_double(double* a, double* b) {
    const double t = *a;
    *a = *b;
    *b = t;
}

static int64_t partition(double* buf, int64_t left, int64_t right,
                         int64_t pivot_index) {
    const double pivot = buf[pivot_index];
    swap_double(buf + pivot_index, buf + right);
    int64_t store = left;
    for (int64_t i = left; i < right; ++i) {
        if (buf[i] < pivot) {
            swap_double(buf + store, buf + i);
            ++store;
        }
    }
    swap_double(buf + right, buf + store);
    return store;
}

static double select_kth(double* buf, int64_t n, int64_t k) {
    int64_t left = 0;
    int64_t right = n - 1;
    while (left < right) {
        const int64_t pivot_guess = left + (right - left) / 2;
        const int64_t pivot = partition(buf, left, right, pivot_guess);
        if (k == pivot) {
            return buf[k];
        }
        if (k < pivot) {
            right = pivot - 1;
        } else {
            left = pivot + 1;
        }
    }
    return buf[left];
}

static double median_inplace(double* buf, int64_t n) {
    if (n <= 0) return 0.0;
    if (n & 1) return select_kth(buf, n, n / 2);
    const double hi = select_kth(buf, n, n / 2);
    const double lo = select_kth(buf, n, n / 2 - 1);
    return 0.5 * (lo + hi);
}

static void apply_threshold(double* buf, int64_t n, double thr,
                             n4m_pp_wavelet_threshold_mode_t mode) {
    if (mode == N4M_PP_WD_THRESHOLD_SOFT) {
        for (int64_t i = 0; i < n; ++i) {
            const double v = buf[i];
            const double a = fabs(v);
            if (a <= thr) {
                buf[i] = 0.0;
            } else {
                /* Sign preserved; (a - thr) magnitude. */
                buf[i] = (v > 0.0 ? 1.0 : -1.0) * (a - thr);
            }
        }
    } else {  /* hard */
        for (int64_t i = 0; i < n; ++i) {
            if (fabs(buf[i]) <= thr) buf[i] = 0.0;
        }
    }
}

n4m_status_t n4m_pp_wavelet_denoise_state_apply(
    const n4m_pp_wavelet_denoise_state_t* state,
    const double* X, int64_t rows, int64_t cols,
    double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0) return N4M_OK;

    const int32_t max_level =
        n4m_wavelet_dwt_max_level(cols, state->family);
    int32_t level = state->level;
    if (level > max_level) level = max_level;
    if (level < 1) {
        /* No detail levels -> just copy input. */
        memcpy(out, X, (size_t)rows * (size_t)cols * sizeof(double));
        return N4M_OK;
    }

    /* Compute per-row buffer sizes. */
    int64_t* coef_lengths = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    int64_t* offsets      = (int64_t*)malloc((size_t)(level + 1) * sizeof(int64_t));
    if (coef_lengths == NULL || offsets == NULL) {
        free(coef_lengths); free(offsets);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    int64_t total = 0;
    n4m_status_t st = n4m_wavelet_wavedec_lengths(
        cols, state->family, state->mode, level, &total, coef_lengths);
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
    double* coeffs = (double*)malloc((size_t)total * sizeof(double));
    /* Scratch for median (finest detail length). */
    double* mscratch =
        (double*)malloc((size_t)coef_lengths[level] * sizeof(double));
    int64_t dec_work_len = 0;
    int64_t rec_work_len = 0;
    st = n4m_wavelet_wavedec_workspace_length(
        cols, state->family, state->mode, level, &dec_work_len);
    if (st == N4M_OK) {
        st = n4m_wavelet_waverec_workspace_length(cols, level, &rec_work_len);
    }
    if (st != N4M_OK) {
        free(coeffs); free(mscratch);
        free(coef_lengths); free(offsets);
        return st;
    }
    double* work =
        (double*)malloc((size_t)(dec_work_len + rec_work_len) * sizeof(double));
    if (coeffs == NULL || mscratch == NULL || work == NULL) {
        free(coeffs); free(mscratch); free(work);
        free(coef_lengths); free(offsets);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double* dec_work = work;
    double* rec_work = work + dec_work_len;

    const double universal_factor = sqrt(2.0 * log((double)cols));

    for (int64_t i = 0; i < rows; ++i) {
        const double* row = X + (size_t)i * (size_t)cols;
        double*       row_out = out + (size_t)i * (size_t)cols;
        /* A flat row has no detail, except where zeros continue it. The two
         * settings of the packages read the rounding of the details. */
        if (state->mode != N4M_WAVELET_MODE_ZERO && !state->exclude_zero_details &&
            !state->nan_on_empty && n4m_row_is_flat(row, cols)) {
            n4m_fill_row(row_out, cols, row[0]);
            continue;
        }
        st = n4m_wavelet_wavedec_with_workspace(
            row, cols, state->family, state->mode, level,
            coeffs, coef_lengths, offsets, total, dec_work, dec_work_len);
        if (st != N4M_OK) {
            free(coeffs); free(mscratch); free(work);
            free(coef_lengths); free(offsets);
            return st;
        }
        /* Finest detail occupies coeffs[offsets[level] : offsets[level] +
         * coef_lengths[level]]. */
        const int64_t fd_len = coef_lengths[level];
        const double* fd     = coeffs + offsets[level];
        double sigma;
        if (state->noise_estimator == N4M_PP_WD_NOISE_MEDIAN) {
            int64_t n_detail = 0;
            for (int64_t j = 0; j < fd_len; ++j) {
                if (!state->exclude_zero_details || fd[j] != 0.0)
                    mscratch[n_detail++] = fabs(fd[j]);
            }
            /* A NaN threshold propagates through soft shrinkage. Hard
             * shrinkage leaves coefficients below no finite threshold. */
            if (n_detail == 0 && state->nan_on_empty &&
                state->threshold_mode == N4M_PP_WD_THRESHOLD_SOFT) {
                for (int64_t j = 0; j < cols; ++j) row_out[j] = (double)NAN;
                continue;
            }
            sigma = median_inplace(mscratch, n_detail) / state->mad_divisor;
        } else {  /* std (ddof=0, matching np.std default) */
            double mean = 0.0;
            for (int64_t j = 0; j < fd_len; ++j) mean += fd[j];
            mean /= (double)fd_len;
            double var = 0.0;
            for (int64_t j = 0; j < fd_len; ++j) {
                const double d = fd[j] - mean;
                var += d * d;
            }
            var /= (double)fd_len;
            sigma = sqrt(var);
        }
        const double thr = sigma * universal_factor;
        for (int32_t k = 1; k <= level; ++k) {
            apply_threshold(coeffs + offsets[k], coef_lengths[k], thr,
                             state->threshold_mode);
        }
        /* Reconstruct directly into row_out. */
        st = n4m_wavelet_waverec_with_workspace(
            coeffs, coef_lengths, offsets, level,
            state->family, state->mode, cols, row_out, rec_work, rec_work_len);
        if (st != N4M_OK) {
            free(coeffs); free(mscratch); free(work);
            free(coef_lengths); free(offsets);
            return st;
        }
    }

    free(coeffs); free(mscratch); free(work);
    free(coef_lengths); free(offsets);
    return N4M_OK;
}
