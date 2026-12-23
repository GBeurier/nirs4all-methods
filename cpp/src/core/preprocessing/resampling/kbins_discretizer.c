/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * IntegerKBinsDiscretizer — sklearn.preprocessing.KBinsDiscretizer with
 * `encode='ordinal'` and integer output, fit/transform contract.
 *
 * Reference:
 *   - sklearn.preprocessing._discretization.KBinsDiscretizer.{fit, transform}
 *   - nirs4all.operators.transforms.targets.IntegerKBinsDiscretizer
 *
 * Per-column algorithm (uniform):
 *   col_min, col_max = X[:, j].min(), X[:, j].max()
 *   edges = linspace(col_min, col_max, n_bins + 1)
 *
 * Per-column algorithm (quantile):
 *   pcts  = linspace(0, 100, n_bins + 1)
 *   edges = np.percentile(X[:, j], pcts)  # linear interpolation
 *
 * After computing edges, sklearn drops entries with width <= 1e-8 (per
 * column). We mirror this dedup step so the inner-edge searchsorted is
 * stable across degenerate inputs (e.g. a constant column).
 *
 * Transform per column j:
 *   out[:, j] = searchsorted(inner_edges_j, X[:, j], side='right')
 * with `inner_edges_j = edges_j[1:-1]` (length n_bins_j - 1).
 *
 * Fit refuses NaN and infinite values, transform refuses NaN. In transform an
 * infinite value lies beyond every edge and gets the lowest or the highest bin.
 */

#include "kbins_discretizer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define N4M_KBINS_WIDTH_FLOOR 1e-8

struct n4m_pp_kbins_disc_state_t {
    int32_t  n_bins;
    int32_t  strategy;   /* 0 uniform, 1 quantile, 2 Lloyd */
    int      fitted;
    int64_t  cols;
    /* For each column j of the fit matrix, `edges[j]` is a length-`n_edges[j]`
     * array of bin edges (including the two outer endpoints). The inner-edge
     * search uses edges[j][1 .. n_edges[j]-2]. */
    int32_t* n_edges;       /* per-column edge count, length cols */
    double** edges;         /* per-column edge arrays, length cols */
};

n4m_pp_kbins_disc_state_t* n4m_pp_kbins_disc_state_new(int32_t n_bins,
                                                        int32_t strategy) {
    if (n_bins < 2) {
        return NULL;
    }
    if (strategy < 0 || strategy > 2) {
        return NULL;
    }
    n4m_pp_kbins_disc_state_t* s =
        (n4m_pp_kbins_disc_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->n_bins   = n_bins;
    s->strategy = strategy;
    s->fitted   = 0;
    s->cols     = 0;
    s->n_edges  = NULL;
    s->edges    = NULL;
    return s;
}

static void free_edges(n4m_pp_kbins_disc_state_t* s) {
    if (s->edges != NULL) {
        for (int64_t j = 0; j < s->cols; ++j) {
            free(s->edges[j]);
        }
        free(s->edges);
        s->edges = NULL;
    }
    free(s->n_edges);
    s->n_edges = NULL;
}

void n4m_pp_kbins_disc_state_free(n4m_pp_kbins_disc_state_t* state) {
    if (state == NULL) return;
    free_edges(state);
    free(state);
}

const double* n4m_pp_kbins_disc_edges(const n4m_pp_kbins_disc_state_t* state,
                                      int64_t column, int32_t* length) {
    if (!state->fitted || column < 0 || column >= state->cols) return NULL;
    *length = state->n_edges[column];
    return state->edges[column];
}

int n4m_pp_kbins_disc_state_is_fitted(const n4m_pp_kbins_disc_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

/* Dedup edges in-place: drop edges[i] when (edges[i] - edges[i-1]) <= 1e-8.
 * Always keeps edges[0]. Returns the new length. */
static int32_t dedup_edges(double* edges, int32_t n) {
    if (n <= 1) return n;
    int32_t w = 1;
    for (int32_t r = 1; r < n; ++r) {
        if ((edges[r] - edges[w - 1]) > N4M_KBINS_WIDTH_FLOOR) {
            edges[w++] = edges[r];
        }
    }
    return w;
}

/* numpy.percentile(arr, q) with linear interpolation (default). q is in
 * [0, 100]. arr is sorted ascending in-place by the caller. */
static double percentile_linear(const double* sorted, int64_t n, double q) {
    if (n == 1) return sorted[0];
    /* Index in [0, n-1] using q/100. */
    const double t = (q / 100.0) * (double)(n - 1);
    int64_t i = (int64_t)floor(t);
    if (i < 0) i = 0;
    if (i >= n - 1) {
        return sorted[n - 1];
    }
    const double frac = t - (double)i;
    return sorted[i] + frac * (sorted[i + 1] - sorted[i]);
}

static int compare_double(const void* a, const void* b) {
    const double da = *(const double*)a;
    const double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

/* One-dimensional Lloyd iteration from uniform bin midpoints. The sorted
 * centres define the Voronoi boundaries. Reject empty clusters instead of
 * fabricating a centre or silently switching strategies. */
static n4m_status_t lloyd_edges(const double* x, int64_t n, int32_t k, double* edges) {
    if (k > n) return N4M_ERR_INVALID_ARGUMENT;
    double* centres = (double*)malloc((size_t)k * sizeof(double));
    double* sums = (double*)malloc((size_t)k * sizeof(double));
    int64_t* counts = (int64_t*)malloc((size_t)k * sizeof(int64_t));
    n4m_status_t st = N4M_OK;
    if (!centres || !sums || !counts) { st = N4M_ERR_OUT_OF_MEMORY; goto finish; }
    for (int32_t j = 0; j < k; ++j) centres[j] = 0.5 * (edges[j] + edges[j + 1]);
    for (int iter = 0; iter < 300; ++iter) {
        memset(sums, 0, (size_t)k * sizeof(double));
        memset(counts, 0, (size_t)k * sizeof(int64_t));
        for (int64_t i = 0; i < n; ++i) {
            int32_t j = 0;
            while (j + 1 < k && x[i] > edges[j + 1]) ++j;
            sums[j] += x[i];
            ++counts[j];
        }
        int changed = 0;
        for (int32_t j = 0; j < k; ++j) {
            if (!counts[j]) { st = N4M_ERR_INVALID_ARGUMENT; goto finish; }
            const double next = sums[j] / (double)counts[j];
            if (centres[j] != next) changed = 1;
            centres[j] = next;
        }
        for (int32_t j = 1; j < k; ++j) edges[j] = 0.5 * (centres[j-1] + centres[j]);
        if (!changed) break;
    }
finish:
    free(centres); free(sums); free(counts);
    return st;
}

n4m_status_t n4m_pp_kbins_disc_state_fit(n4m_pp_kbins_disc_state_t* state,
                                          const double* X,
                                          int64_t rows, int64_t cols) {
    if (state == NULL || X == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Edges computed from NaN or an infinite value can be NaN, which moves
     * other rows to another bin. Refused before the prior fit is torn down. */
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            if (!isfinite(X[(size_t)i * (size_t)cols + (size_t)j])) {
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
    }
    /* Tear down any prior fit (refit semantics). */
    free_edges(state);
    state->cols    = cols;
    state->n_edges = (int32_t*)malloc((size_t)cols * sizeof(int32_t));
    state->edges   = (double**)calloc((size_t)cols, sizeof(double*));
    if (state->n_edges == NULL || state->edges == NULL) {
        free_edges(state);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    const int32_t n_bins = state->n_bins;
    const int32_t n_init = n_bins + 1;
    double* col_buf = (double*)malloc((size_t)rows * sizeof(double));
    if (col_buf == NULL) {
        free_edges(state);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t j = 0; j < cols; ++j) {
        double* e = (double*)malloc((size_t)n_init * sizeof(double));
        if (e == NULL) {
            free(col_buf);
            free_edges(state);
            return N4M_ERR_OUT_OF_MEMORY;
        }
        if (state->strategy != 1) {
            /* Uniform: linspace(col_min, col_max, n_bins + 1). */
            double col_min = X[(size_t)j];
            double col_max = col_min;
            for (int64_t i = 1; i < rows; ++i) {
                const double v = X[(size_t)i * (size_t)cols + (size_t)j];
                if (v < col_min) col_min = v;
                if (v > col_max) col_max = v;
            }
            if (n_init == 1) {
                e[0] = col_min;
            } else {
                const double step = (col_max - col_min) / (double)(n_init - 1);
                e[0] = col_min;
                for (int32_t k = 1; k < n_init - 1; ++k) {
                    e[k] = col_min + step * (double)k;
                }
                e[n_init - 1] = col_max;
                if (state->strategy == 2 && col_max != col_min) {
                    for (int64_t i = 0; i < rows; ++i) col_buf[i] = X[i * cols + j];
                    const n4m_status_t st = lloyd_edges(col_buf, rows, n_bins, e);
                    if (st != N4M_OK) {
                        free(e); free(col_buf); free_edges(state);
                        return st;
                    }
                }
            }
        } else {
            /* Quantile: sort the column then linear-interp percentiles. */
            for (int64_t i = 0; i < rows; ++i) {
                col_buf[i] = X[(size_t)i * (size_t)cols + (size_t)j];
            }
            qsort(col_buf, (size_t)rows, sizeof(double), compare_double);
            for (int32_t k = 0; k < n_init; ++k) {
                const double q = 100.0 * (double)k / (double)(n_init - 1);
                e[k] = percentile_linear(col_buf, rows, q);
            }
        }
        /* sklearn drops bins narrower than 1e-8 (per column). */
        const int32_t kept = dedup_edges(e, n_init);
        state->edges[j]   = e;
        state->n_edges[j] = kept;
    }
    free(col_buf);
    state->fitted = 1;
    return N4M_OK;
}

/* searchsorted(edges_inner, x, side='right') — leftmost i s.t. edges[i] > x. */
static int32_t searchsorted_right(const double* edges, int32_t n, double x) {
    int32_t lo = 0;
    int32_t hi = n;
    while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (edges[mid] <= x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

n4m_status_t n4m_pp_kbins_disc_state_apply(
    const n4m_pp_kbins_disc_state_t* state,
    const double* X,
    int64_t rows, int64_t cols,
    int32_t* out) {
    if (state == NULL || out == NULL) {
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
    if (rows > 0 && cols > 0 && X == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }
    for (int64_t j = 0; j < cols; ++j) {
        const double* col_edges = state->edges[j];
        const int32_t n_e       = state->n_edges[j];
        /* Inner edges = col_edges[1 .. n_e - 1) — length n_e - 2. When n_e
         * <= 2 (degenerate column with 1 or 2 edges left after dedup), all
         * outputs collapse to 0. */
        const double*  inner = (n_e > 2) ? (col_edges + 1) : NULL;
        const int32_t  n_in  = (n_e > 2) ? (n_e - 2) : 0;
        for (int64_t i = 0; i < rows; ++i) {
            const double v =
                X[(size_t)i * (size_t)cols + (size_t)j];
            if (isnan(v)) {
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[(size_t)i * (size_t)cols + (size_t)j] =
                searchsorted_right(inner, n_in, v);
        }
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_kbins_disc_state_save(const n4m_pp_kbins_disc_state_t* state,
                                          n4m_state_writer_t* w) {
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    for (int64_t j = 0; j < state->cols; ++j) {
        n4m_state_write_f64_array(w, state->edges[j], state->n_edges[j]);
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_kbins_disc_state_load(n4m_pp_kbins_disc_state_t* state,
                                          n4m_state_reader_t* r, int64_t n_features) {
    free_edges(state);
    state->fitted  = 0;
    state->cols    = n_features;
    state->n_edges = (int32_t*)malloc((size_t)n_features * sizeof(int32_t));
    state->edges   = (double**)calloc((size_t)n_features, sizeof(double*));
    if (state->n_edges == NULL || state->edges == NULL) {
        free_edges(state);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t j = 0; j < n_features; ++j) {
        /* Fit keeps between 1 and n_bins + 1 strictly increasing edges. */
        int64_t n = 0;
        n4m_status_t st = n4m_state_peek_array_length(r, state->n_bins + 1, &n)
                              ? n4m_state_read_f64_array_new(r, n, &state->edges[j])
                              : N4M_ERR_CORRUPT_BUFFER;
        if (st == N4M_OK && n < 1) st = N4M_ERR_CORRUPT_BUFFER;
        for (int64_t k = 1; st == N4M_OK && k < n; ++k) {
            if (!(state->edges[j][k] > state->edges[j][k - 1])) st = N4M_ERR_CORRUPT_BUFFER;
        }
        if (st != N4M_OK) {
            free_edges(state);
            return st;
        }
        state->n_edges[j] = (int32_t)n;
    }
    state->fitted = 1;
    return N4M_OK;
}
