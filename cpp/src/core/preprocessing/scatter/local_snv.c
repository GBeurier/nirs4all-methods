/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "local_snv.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>

struct n4m_pp_lsnv_state_t {
    int32_t                 window;
    n4m_pp_lsnv_pad_mode_t  pad_mode;
    double                  constant_value;
    int                     truncate;
    int32_t                 ddof;
    int                     nan_on_constant;
};

n4m_pp_lsnv_state_t* n4m_pp_lsnv_state_new(int32_t window,
                                           n4m_pp_lsnv_pad_mode_t pad_mode,
                                           double constant_value) {
    return n4m_pp_lsnv_state_new_ex(window, (int32_t)pad_mode, constant_value, 0, 0, 0);
}

n4m_pp_lsnv_state_t* n4m_pp_lsnv_state_new_ex(int32_t window, int32_t pad_mode,
                                            double constant_value, int truncate, int32_t ddof, int nan_on_constant) {
    if (window < 3 || (window % 2) == 0 || ddof < 0 || ddof >= window / 2 + 1) {
        return NULL;
    }
    if (pad_mode != N4M_PP_LSNV_PAD_REFLECT &&
        pad_mode != N4M_PP_LSNV_PAD_EDGE &&
        pad_mode != N4M_PP_LSNV_PAD_CONSTANT) {
        return NULL;
    }
    n4m_pp_lsnv_state_t* s = (n4m_pp_lsnv_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->window         = window;
    s->pad_mode       = (n4m_pp_lsnv_pad_mode_t)pad_mode;
    s->constant_value = constant_value;
    s->truncate       = truncate;
    s->ddof           = ddof;
    s->nan_on_constant = nan_on_constant;
    return s;
}

void n4m_pp_lsnv_state_free(n4m_pp_lsnv_state_t* state) {
    free(state);
}

/* Reflect padding for index k in the padded row, where the unpadded row
 * spans [half, half + m). NumPy's "reflect" mode mirrors WITHOUT repeating
 * the edge element, and iterates if the pad width exceeds m-1. The
 * effective period is 2*(m-1) for m > 1; for m == 1 the only value is
 * row[0].
 *
 * Bringing the (possibly negative) offset `off = k - half` into the canonical
 * [0, m) range:
 *   - take `off mod period` (Euclidean, always positive)
 *   - if the result is >= m, reflect it back via `period - off_mod` */
static inline double lsnv_reflect(const double* row, int64_t m, int64_t k,
                                  int64_t half) {
    if (m == 1) {
        return row[0];
    }
    const int64_t period = 2 * (m - 1);
    int64_t off = k - half;
    /* Positive remainder modulo `period`. */
    off = ((off % period) + period) % period;
    if (off >= m) {
        off = period - off;
    }
    return row[off];
}

static inline double lsnv_edge(const double* row, int64_t m, int64_t k,
                               int64_t half) {
    if (k < half) {
        return row[0];
    }
    if (k >= half + m) {
        return row[m - 1];
    }
    return row[k - half];
}

n4m_status_t n4m_pp_lsnv_apply(const n4m_pp_lsnv_state_t* state,
                               const double* X, int64_t rows, int64_t cols,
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
    const int64_t w     = (int64_t)state->window;
    const int64_t half  = w / 2;
    if (state->truncate && w / 2 >= cols) return N4M_ERR_INVALID_ARGUMENT;
    const int64_t padded = cols + 2 * half;
    double* pad_row = (double*)malloc((size_t)padded * sizeof(*pad_row));
    if (pad_row == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }

    for (int64_t i = 0; i < rows; ++i) {
        const double* row_in  = X + (size_t)i * (size_t)cols;
        double*       row_out = out + (size_t)i * (size_t)cols;

        /* Build the padded row according to the requested boundary mode. */
        switch (state->pad_mode) {
            case N4M_PP_LSNV_PAD_REFLECT:
                for (int64_t k = 0; k < padded; ++k) {
                    pad_row[k] = lsnv_reflect(row_in, cols, k, half);
                }
                break;
            case N4M_PP_LSNV_PAD_EDGE:
                for (int64_t k = 0; k < padded; ++k) {
                    pad_row[k] = lsnv_edge(row_in, cols, k, half);
                }
                break;
            case N4M_PP_LSNV_PAD_CONSTANT:
            default:
                for (int64_t k = 0; k < half; ++k) {
                    pad_row[k] = state->constant_value;
                }
                for (int64_t k = 0; k < cols; ++k) {
                    pad_row[half + k] = row_in[k];
                }
                for (int64_t k = 0; k < half; ++k) {
                    pad_row[half + cols + k] = state->constant_value;
                }
                break;
        }

        for (int64_t j = 0; j < cols; ++j) {
            const double* window = pad_row + j;
            const double center = window[half];
            const int64_t first = state->truncate && j < half ? half - j : 0;
            const int64_t last = state->truncate && j + half >= cols ? cols + half - j : w;
            const int64_t count = last - first;
            double scale = 0.0;
            for (int64_t k = first; k < last; ++k) {
                scale = fmax(scale, fabs(window[k] - center));
            }

            /* Work in differences from the center to retain small variations
             * at large offsets. Scale before squaring to avoid underflow
             * and overflow. Halve first when the subtraction overflowed. */
            const double shrink = isinf(scale) ? 0.5 : 1.0;
            if (isinf(scale)) {
                scale = DBL_MAX;
            } else if (scale == 0.0) {
                scale = 1.0;
            }
            const double origin = shrink * center;
            double sum = 0.0;
            for (int64_t k = first; k < last; ++k) {
                sum += (shrink * window[k] - origin) / scale;
            }
            const double mean = sum / (double)count;
            double centered_sum_sq = 0.0;
            for (int64_t k = first; k < last; ++k) {
                const double centered = (shrink * window[k] - origin) / scale - mean;
                centered_sum_sq += centered * centered;
            }
            const double std = sqrt(centered_sum_sq / (double)(count - state->ddof));
            /* A constant window has no scatter to remove. */
            row_out[j] = std == 0.0 ? (state->nan_on_constant ? (double)NAN : 0.0) : -mean / std;
        }
    }

    free(pad_row);
    return N4M_OK;
}
