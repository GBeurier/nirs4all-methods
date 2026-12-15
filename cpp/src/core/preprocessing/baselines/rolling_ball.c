/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Fixed-width morphological opening followed by optional box smoothing.
 * The default uses the available samples at each edge. The compatibility
 * profile extrapolates the opened envelope before smoothing.
 */

#include "rolling_ball.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct n4m_pp_rolling_ball_state_t {
    int32_t half_window;
    int32_t smooth_half_window;
    int32_t extrapolate_edges;
    int32_t per_channel_radius;
    int32_t staggered_windows;
    int32_t round_background;
    int64_t n_widths;
    /* Explicit int64_t widths follow the aligned state in the same allocation. */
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
    s->per_channel_radius = 0;
    s->staggered_windows = 0;
    s->round_background = 0;
    s->n_widths = 0;
    return s;
}

n4m_pp_rolling_ball_state_t* n4m_pp_rolling_ball_state_new_per_channel(
    const int64_t* widths, int64_t n_widths, int32_t round_background) {
    if ((uint64_t)n_widths > (SIZE_MAX - sizeof(n4m_pp_rolling_ball_state_t)) / sizeof(*widths)) {
        return NULL;
    }
    const size_t width_bytes = (size_t)n_widths * sizeof(*widths);
    n4m_pp_rolling_ball_state_t* s =
        (n4m_pp_rolling_ball_state_t*)malloc(sizeof(*s) + width_bytes);
    if (s == NULL) return NULL;
    s->half_window = 0;
    s->smooth_half_window = 0;
    s->extrapolate_edges = 0;
    s->per_channel_radius = 1;
    s->staggered_windows = 0;
    s->round_background = round_background;
    s->n_widths = n_widths;
    if (n_widths > 0) memcpy(s + 1, widths, width_bytes);
    return s;
}

n4m_pp_rolling_ball_state_t* n4m_pp_rolling_ball_state_new_staggered(
    int32_t half_window, int32_t smooth_half_window, int32_t round_background) {
    n4m_pp_rolling_ball_state_t* state =
        n4m_pp_rolling_ball_state_new(half_window, smooth_half_window, 0);
    if (state) {
        state->staggered_windows = 1;
        state->round_background = round_background;
    }
    return state;
}

void n4m_pp_rolling_ball_state_set_round(n4m_pp_rolling_ball_state_t* state, int32_t enabled) {
    state->round_background = enabled;
}

n4m_status_t n4m_pp_rolling_ball_check_width(
    const n4m_pp_rolling_ball_state_t* state, int64_t width) {
    if (state->staggered_windows &&
        (width < 2 * (int64_t)state->half_window + 2 ||
         width < 2 * (int64_t)state->smooth_half_window + 2)) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    return state->n_widths == 0 || state->n_widths == width ? N4M_OK : N4M_ERR_SHAPE_MISMATCH;
}

void n4m_pp_rolling_ball_state_free(n4m_pp_rolling_ball_state_t* state) {
    free(state);
}

static void min_filter(const double* src, double* dst, int64_t n, int32_t fixed_width,
                       const int64_t* widths) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t w = widths ? widths[i] : fixed_width;
        const int64_t lo = (i - w >= 0) ? (i - w) : 0;
        const int64_t hi = (i + w < n)  ? (i + w) : (n - 1);
        double m = src[lo];
        for (int64_t j = lo + 1; j <= hi; ++j) {
            if (src[j] < m) m = src[j];
        }
        dst[i] = m;
    }
}

static void max_filter(const double* src, double* dst, int64_t n, int32_t fixed_width,
                       const int64_t* widths) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t w = widths ? widths[i] : fixed_width;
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

static void moving_avg(const double* src, double* dst, int64_t n, int32_t fixed_width,
                       int32_t extrapolate_edges, const int64_t* widths) {
    const int64_t count = fixed_width < n ? fixed_width : n;
    edge_line left = {0.0, 0.0, 0.0}, right = left;
    if (extrapolate_edges) {
        left = fit_edge(src, count);
        right = fit_edge(src + (n - count), count);
        right.midpoint += (double)(n - count);
    }
    for (int64_t i = 0; i < n; ++i) {
        const int64_t w = widths ? widths[i] : fixed_width;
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
            dst[i] = sum / (2.0 * (double)w + 1.0);
        } else {
            dst[i] = sum / (double)(hi - lo + 1);
        }
    }
}

static double round_half_even(double value) {
    const double lower = floor(value);
    const double fraction = value - lower;
    if (fraction < 0.5) return lower;
    if (fraction > 0.5) return lower + 1.0;
    return fmod(lower, 2.0) == 0.0 ? lower : lower + 1.0;
}

static int64_t kneen_half_width(int64_t channel) {
    const double offset = 4.123;
    const double slope = 0.0204;
    const double energy = (double)channel * slope + offset;
    const double width = (((energy * 0.4 + 0.2 - offset) / slope) + 5.0) / 2.0;
    /* A negative radius from the calibration formula gives an empty window.
     * Use radius zero at channels below the model's useful energy range. */
    return width > 0.0 ? (int64_t)round_half_even(width) : 0;
}

static double extreme(double a, double b, int maximum) {
    return maximum ? fmax(a, b) : fmin(a, b);
}

/* R baseline 1.3-7 uses alternating edge spans and tests a distinct
 * outgoing index in the interior shortcut. Indices below are zero-based. */
static void staggered_extrema(const double* x, double* out, int64_t n, int64_t w, int maximum) {
    int64_t end = (w + 2) / 2 + 1;
    double previous = x[0];
    for (int64_t j = 1; j < end; ++j) previous = extreme(previous, x[j], maximum);
    out[0] = previous;
    for (int64_t i = 1; i < w; ++i) {
        const int64_t next = end + 1 + ((i + 1) % 2);
        for (; end < next; ++end) previous = extreme(previous, x[end], maximum);
        out[i] = previous;
    }
    for (int64_t i = w; i < n - w; ++i, ++end) {
        const double incoming = x[end];
        if (extreme(previous, incoming, maximum) == incoming && x[end - w - 1] != previous) {
            previous = incoming;
        } else {
            previous = x[i - w];
            for (int64_t j = i - w + 1; j <= i + w; ++j)
                previous = extreme(previous, x[j], maximum);
        }
        out[i] = previous;
    }
    int64_t start = n - 2 * w - 2;
    for (int64_t i = n - w; i < n; ++i) {
        const int64_t next = start + 1 + (i % 2);
        double removed = x[start];
        for (; ++start < next;) removed = extreme(removed, x[start], maximum);
        if (extreme(removed, previous, maximum) == removed) {
            previous = x[start];
            for (int64_t j = start + 1; j < n; ++j)
                previous = extreme(previous, x[j], maximum);
        }
        out[i] = previous;
    }
}

static double staggered_sum(const double* x, int64_t begin, int64_t end) {
    long double sum = 0.0L;
    for (int64_t j = begin; j < end; ++j) sum += (long double)x[j];
    return (double)sum;
}

static void staggered_smooth(const double* x, double* out, int64_t n, int64_t w) {
    int64_t end = (w + 1) / 2;
    double sum = staggered_sum(x, 0, end);
    for (int64_t i = 0; i < w; ++i) {
        const int64_t next = end + 1 + ((i + 1) % 2);
        sum += staggered_sum(x, end, next);
        out[i] = sum / (double)next;
        end = next;
    }
    const double full_count = (double)(2 * w + 1);
    sum = staggered_sum(x, 0, 2 * w + 1);
    out[w] = sum / full_count;
    for (int64_t i = w + 1; i < n - w; ++i) {
        sum = sum - x[i - w - 1] + x[i + w];
        out[i] = sum / full_count;
    }
    /* baseline 1.3-7 subtracts this sample twice and retains its predecessor. */
    int64_t start = n - 2 * w;
    sum -= x[start];
    out[n - w] = sum / (double)(2 * w);
    for (int64_t i = n - w + 1; i < n; ++i) {
        const int64_t next = start + 1 + (i % 2);
        sum -= staggered_sum(x, start, next);
        out[i] = sum / (double)(n - next);
        start = next;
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
    const n4m_status_t width_status = n4m_pp_rolling_ball_check_width(state, cols);
    if (width_status != N4M_OK) return width_status;

    const int32_t W = state->half_window;
    const int32_t S = state->smooth_half_window;

    if (state->staggered_windows) {
        for (size_t i = 0; i < (size_t)rows * (size_t)cols; ++i)
            if (!isfinite(X[i])) return N4M_ERR_INVALID_ARGUMENT;
    }

    double* buf_a = (double*)malloc((size_t)cols * sizeof(double));
    double* buf_b = (double*)malloc((size_t)cols * sizeof(double));
    const int allocate_widths = state->per_channel_radius && state->n_widths == 0;
    int64_t* computed_widths = allocate_widths ? (int64_t*)malloc((size_t)cols * sizeof(int64_t)) : NULL;
    if (!buf_a || !buf_b || (allocate_widths && !computed_widths)) {
        free(buf_a); free(buf_b);
        free(computed_widths);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; computed_widths && i < cols; ++i) {
        computed_widths[i] = kneen_half_width(i + 1);
    }
    const int64_t* widths = state->n_widths > 0 ? (const int64_t*)(state + 1) : computed_widths;

    for (int64_t r = 0; r < rows; ++r) {
        const double* y = X + (size_t)r * (size_t)cols;
        const double* z;
        if (state->staggered_windows) {
            staggered_extrema(y, buf_a, cols, W, 0);
            staggered_extrema(buf_a, buf_b, cols, W, 1);
            staggered_smooth(buf_b, buf_a, cols, S);
            z = buf_a;
        } else {
            min_filter(y, buf_a, cols, W, widths);
            max_filter(buf_a, buf_b, cols, W, widths);
            if (S > 0 || widths)
                moving_avg(buf_b, buf_a, cols, S, state->extrapolate_edges, widths);
            z = S > 0 || widths ? buf_a : buf_b;
        }
        double* orow = out + (size_t)r * (size_t)cols;
        for (int64_t i = 0; i < cols; ++i) {
            const double background = state->round_background ? round_half_even(z[i]) : z[i];
            orow[i] = y[i] - background;
        }
    }

    free(buf_a); free(buf_b);
    free(computed_widths);
    return N4M_OK;
}
