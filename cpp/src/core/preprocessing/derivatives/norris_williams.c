/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * The direct C API replicates the edge samples on both the smoothing
 * and gap-difference passes.
 */

#include "norris_williams.h"

#include <stdlib.h>
#include <string.h>

#include "core/common/flat_row.h"
#include "core/common/padding.h"

/* Yang, Pan & Zhang (2019), section 2.3, equations 1-4. At least one
 * neighbour at distance gap must exist for every output position. */
static void centered_difference(const double* x, double* y, int64_t n, int32_t gap, double delta) {
    for (int64_t j = 0; j < n; ++j) {
        const int64_t left = j < gap ? j : j - gap;
        const int64_t right = j >= n - gap ? j : j + gap;
        y[j] = (x[right] - x[left]) / ((double)(right - left) * delta);
    }
}

n4m_status_t n4m_pp_norris_williams_centered(
    int32_t segment, int32_t gap, int32_t order, double delta,
    const double* X, int64_t rows, int64_t cols, double* out) {
    if (gap > cols / 2) return N4M_ERR_SHAPE_MISMATCH;
    double* smooth = (double*)malloc((size_t)cols * sizeof(double));
    if (smooth == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const int64_t half = segment / 2;
    for (int64_t i = 0; i < rows; ++i) {
        const double* row = X + i * cols;
        double* result = out + i * cols;
        if (n4m_row_is_flat(row, cols)) {
            n4m_fill_row(result, cols, 0.0);
            continue;
        }
        for (int64_t j = 0; j < cols; ++j) {
            const int64_t start = j < half ? 0 : j - half;
            const int64_t end = j >= cols - half ? cols : j + half + 1;
            double sum = 0.0;
            for (int64_t k = start; k < end; ++k) sum += row[k];
            smooth[j] = sum / (double)(end - start);
        }
        centered_difference(smooth, result, cols, gap, delta);
        if (order == 2) {
            centered_difference(result, smooth, cols, gap, delta);
            memcpy(result, smooth, (size_t)cols * sizeof(double));
        }
    }
    free(smooth);
    return N4M_OK;
}

n4m_status_t n4m_pp_norris_williams_separated(
    int32_t segment, int32_t gap, int32_t order, double delta,
    const double* X, int64_t rows, int64_t cols, double* out) {
    const int64_t spacing = (int64_t)segment + gap;
    const int64_t width = cols - order * spacing - segment + 1;
    const double unit = (double)spacing * delta;
    const double divisor = segment * (order == 2 ? unit * unit : unit);
    if (width <= 0) return N4M_ERR_SHAPE_MISMATCH;
    for (int64_t i = 0; i < rows; ++i) {
        const double* row = X + (size_t)i * (size_t)cols;
        double* result = out + (size_t)i * (size_t)width;
        for (int64_t j = 0; j < width; ++j) {
            double value = 0.0;
            for (int32_t k = 0; k < segment; ++k) {
                if (order == 1) {
                    value += row[j + spacing + k] - row[j + k];
                } else {
                    value += row[j + 2 * spacing + k] - 2.0 * row[j + spacing + k] + row[j + k];
                }
            }
            result[j] = value / divisor;
        }
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_norris_williams_fused(
    int32_t segment, int32_t gap, int32_t order, double delta,
    const double* X, int64_t rows, int64_t cols, double* out) {
    const int64_t length = (int64_t)segment + gap - 1;
    double* stencil = (double*)calloc((size_t)length, sizeof(double));
    if (stencil == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const double base = (1.0 / (double)segment) / (double)gap;
    for (int32_t k = 0; k < segment; ++k) {
        if (order == 1 && gap > 1) {
            stencil[k] += base;
            stencil[(int64_t)k + gap - 1] -= base;
        } else if (gap > 1) {
            stencil[k] += base;
            stencil[(int64_t)k + gap - 1] += base;
            stencil[(int64_t)k + gap / 2] -= 2.0 * base;
        } else {
            stencil[k] = order == 1 ? -base : -2.0 * base;
        }
    }
    const double unit = order == 2 ? delta * delta : delta;
    for (int64_t i = 0; i < rows; ++i) {
        const double* row = X + (size_t)i * (size_t)cols;
        double* result = out + (size_t)i * (size_t)cols;
        /* With a gap of 1 the coefficients of this preset do not add up to 0. */
        if (gap > 1 && n4m_row_is_flat(row, cols)) {
            n4m_fill_row(result, cols, 0.0);
            continue;
        }
        for (int64_t j = 0; j < cols; ++j) {
            double value = 0.0;
            for (int64_t k = 0; k < length; ++k) {
                if (stencil[k] == 0.0) continue;
                const int64_t at = j + length / 2 - k;
                const int64_t index = at < 0 ? 0 : (at < cols ? at : cols - 1);
                value += stencil[k] * row[index];
            }
            result[j] = value / unit;
        }
    }
    free(stencil);
    return N4M_OK;
}

struct n4m_pp_norris_williams_state_t {
    int32_t segment;
    int32_t gap;
    int32_t derivative_order;
    double  delta;
};

n4m_pp_norris_williams_state_t*
n4m_pp_norris_williams_state_new(int32_t segment, int32_t gap,
                                  int32_t derivative_order, double delta) {
    if (segment < 1 || (segment % 2) == 0) {
        return NULL;
    }
    if (gap < 1) {
        return NULL;
    }
    if (derivative_order != 1 && derivative_order != 2) {
        return NULL;
    }
    if (delta == 0.0) {
        return NULL;
    }
    n4m_pp_norris_williams_state_t* s =
        (n4m_pp_norris_williams_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->segment          = segment;
    s->gap              = gap;
    s->derivative_order = derivative_order;
    s->delta            = delta;
    return s;
}

void n4m_pp_norris_williams_state_free(
    n4m_pp_norris_williams_state_t* state) {
    free(state);
}

/* Centred moving average (segment size, edge-padded) on a single row.
 * `dst` and `src` may not alias. */
static void nw_segment_smooth(const double* src, double* dst,
                              int64_t cols, int32_t segment) {
    if (segment <= 1) {
        memcpy(dst, src, (size_t)cols * sizeof(double));
        return;
    }
    const int32_t half = segment / 2;
    const double seg_d = (double)segment;
    for (int64_t j = 0; j < cols; ++j) {
        double acc = 0.0;
        /* Window is [j - half, j - half + segment) on the padded row. */
        for (int32_t k = 0; k < segment; ++k) {
            const int64_t idx = j - (int64_t)half + (int64_t)k;
            int64_t resolved;
            if (idx < 0)            resolved = 0;
            else if (idx >= cols)   resolved = cols - 1;
            else                    resolved = idx;
            acc += src[resolved];
        }
        dst[j] = acc / seg_d;
    }
}

/* Gap derivative with edge padding on a single row.
 *   out[j] = (padded[j + 2*gap] - padded[j]) / (2*gap*delta)
 * Equivalent index in the unpadded row: `idx_right = j + gap` and
 * `idx_left = j - gap` (mapping back from the padding to the original
 * coordinate system).  Both clamp to [0, cols - 1]. */
static void nw_gap_derivative(const double* src, double* dst,
                              int64_t cols, int32_t gap, double delta) {
    const double denom = 2.0 * (double)gap * delta;
    for (int64_t j = 0; j < cols; ++j) {
        const int64_t r_idx = j + gap;
        const int64_t l_idx = j - gap;
        const double r =
            (r_idx >= cols) ? src[cols - 1] : src[r_idx];
        const double l = (l_idx < 0) ? src[0] : src[l_idx];
        dst[j] = (r - l) / denom;
    }
}

n4m_status_t n4m_pp_norris_williams_state_apply(
    const n4m_pp_norris_williams_state_t* state,
    const double* X, int64_t rows, int64_t cols, double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }
    /* Two row scratch buffers to ping-pong between smoothing and gap diff.
     * For derivative_order == 2 we apply the smooth + gap pipeline twice. */
    double* buf_a = (double*)malloc((size_t)cols * sizeof(double));
    double* buf_b = (double*)malloc((size_t)cols * sizeof(double));
    if (buf_a == NULL || buf_b == NULL) {
        free(buf_a); free(buf_b);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const double* row_in = X + (size_t)r * (size_t)cols;
        double*       row_out = out + (size_t)r * (size_t)cols;
        /* First smooth+diff pass uses row_in as the source. */
        nw_segment_smooth(row_in, buf_a, cols, state->segment);
        nw_gap_derivative(buf_a, buf_b, cols, state->gap, state->delta);
        if (state->derivative_order == 2) {
            nw_segment_smooth(buf_b, buf_a, cols, state->segment);
            nw_gap_derivative(buf_a, buf_b, cols, state->gap, state->delta);
        }
        memcpy(row_out, buf_b, (size_t)cols * sizeof(double));
    }
    free(buf_a);
    free(buf_b);
    return N4M_OK;
}
