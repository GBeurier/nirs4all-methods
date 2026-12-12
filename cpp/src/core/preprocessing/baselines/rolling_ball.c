/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Fixed-width morphological opening followed by optional box smoothing.
 * The default uses the available samples at each edge. The compatibility
 * profile extrapolates the opened envelope before smoothing.
 */

#include "rolling_ball.h"

#include <stdlib.h>

struct n4m_pp_rolling_ball_state_t {
    int32_t half_window;
    int32_t smooth_half_window;
    int32_t extrapolate_edges;
};

n4m_pp_rolling_ball_state_t* n4m_pp_rolling_ball_state_new(
    int32_t half_window, int32_t smooth_half_window, int32_t extrapolate_edges) {
    if (half_window < 1 || smooth_half_window < 0) {
        return NULL;
    }
    n4m_pp_rolling_ball_state_t* s =
        (n4m_pp_rolling_ball_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->half_window        = half_window;
    s->smooth_half_window = smooth_half_window;
    s->extrapolate_edges = extrapolate_edges;
    return s;
}

void n4m_pp_rolling_ball_state_free(n4m_pp_rolling_ball_state_t* state) {
    free(state);
}

static void min_filter(const double* src, double* dst, int64_t n, int32_t w) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t lo = (i - w >= 0) ? (i - w) : 0;
        const int64_t hi = (i + w < n)  ? (i + w) : (n - 1);
        double m = src[lo];
        for (int64_t j = lo + 1; j <= hi; ++j) {
            if (src[j] < m) m = src[j];
        }
        dst[i] = m;
    }
}

static void max_filter(const double* src, double* dst, int64_t n, int32_t w) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t lo = (i - w >= 0) ? (i - w) : 0;
        const int64_t hi = (i + w < n)  ? (i + w) : (n - 1);
        double m = src[lo];
        for (int64_t j = lo + 1; j <= hi; ++j) {
            if (src[j] > m) m = src[j];
        }
        dst[i] = m;
    }
}

/* Least-squares line on equally spaced samples, represented about their
 * midpoint. The one-sample profile extends that sample as a constant. */
typedef struct edge_line {
    double mean;
    double slope;
    double midpoint;
} edge_line;

static edge_line fit_edge(const double* src, int64_t count) {
    if (count == 1) return (edge_line){src[0], 0.0, 0.0};
    const double midpoint = (double)(count - 1) / 2.0;
    double mean = 0.0, covariance = 0.0, variance = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        const double x = (double)i - midpoint;
        mean += src[i];
        covariance += x * (src[i] - src[0]);
        variance += x * x;
    }
    return (edge_line){mean / (double)count, covariance / variance, midpoint};
}

static void moving_avg(const double* src, double* dst, int64_t n, int32_t w,
                       int32_t extrapolate_edges) {
    const int64_t count = w < n ? w : n;
    edge_line left = {0.0, 0.0, 0.0}, right = left;
    if (extrapolate_edges) {
        left = fit_edge(src, count);
        right = fit_edge(src + (n - count), count);
        right.midpoint += (double)(n - count);
    }
    for (int64_t i = 0; i < n; ++i) {
        const int64_t lo = (i - w >= 0) ? (i - w) : 0;
        const int64_t hi = (i + w < n) ? (i + w) : (n - 1);
        double sum = 0.0;
        for (int64_t j = lo; j <= hi; ++j) sum += src[j];
        if (extrapolate_edges) {
            /* The sum of a line over a range equals its midpoint value
             * times the length, so no padded array is needed. */
            const int64_t before = lo - (i - w);
            const int64_t after = i + w - hi;
            if (before > 0) {
                const double midpoint = -((double)before + 1.0) / 2.0;
                sum += (double)before * (left.mean + left.slope * (midpoint - left.midpoint));
            }
            if (after > 0) {
                const double midpoint = (double)n + ((double)after - 1.0) / 2.0;
                sum += (double)after * (right.mean + right.slope * (midpoint - right.midpoint));
            }
            dst[i] = sum / (2.0 * w + 1.0);
        } else {
            dst[i] = sum / (double)(hi - lo + 1);
        }
    }
}

n4m_status_t n4m_pp_rolling_ball_state_apply(
    const n4m_pp_rolling_ball_state_t* state,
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

    const int32_t W = state->half_window;
    const int32_t S = state->smooth_half_window;

    double* buf_a = (double*)malloc((size_t)cols * sizeof(double));
    double* buf_b = (double*)malloc((size_t)cols * sizeof(double));
    if (!buf_a || !buf_b) {
        free(buf_a); free(buf_b);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    for (int64_t r = 0; r < rows; ++r) {
        const double* y = X + (size_t)r * (size_t)cols;
        /* erosion */
        min_filter(y, buf_a, cols, W);
        /* dilation */
        max_filter(buf_a, buf_b, cols, W);
        const double* z;
        if (S > 0) {
            moving_avg(buf_b, buf_a, cols, S, state->extrapolate_edges);
            z = buf_a;
        } else {
            z = buf_b;
        }
        double* orow = out + (size_t)r * (size_t)cols;
        for (int64_t i = 0; i < cols; ++i) {
            orow[i] = y[i] - z[i];
        }
    }

    free(buf_a); free(buf_b);
    return N4M_OK;
}
