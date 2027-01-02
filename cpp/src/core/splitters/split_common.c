/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Shared engine helpers for the Phase 11 sample-partitioning splitters.
 *
 * The max-min selection mirrors the reference implementation in
 * nirs4all.operators.splitters._max_min_distance_split: the two farthest
 * points are picked first via argmax over the flattened distance matrix,
 * then the next sample is chosen to maximise the minimum distance to the
 * already-selected set. NumPy's argmax breaks ties at the first occurrence
 * — we do the same here so the integer index outputs are byte-identical to
 * the NumPy reference.
 */

#include "split_common.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Result allocation.
 *
 * We pack the train and test index arrays into one single allocation so the
 * public destroy function only has to call free() once.
 * ------------------------------------------------------------------------ */
n4m_status_t n4m_split_result_alloc(n4m_split_result_t* out,
                                    int64_t n_train, int64_t n_test) {
    if (out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n_train < 0 || n_test < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out->train_idx = NULL;
    out->test_idx  = NULL;
    out->n_train   = 0;
    out->n_test    = 0;
    out->_owner    = NULL;

    const size_t total = (size_t)(n_train + n_test);
    if (total == 0) {
        return N4M_OK;
    }
    int64_t* buf = (int64_t*)malloc(total * sizeof(int64_t));
    if (buf == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    out->_owner    = buf;
    out->train_idx = (n_train > 0) ? buf : NULL;
    out->test_idx  = (n_test > 0) ? (buf + n_train) : NULL;
    out->n_train   = n_train;
    out->n_test    = n_test;
    return N4M_OK;
}

void n4m_split_result_clear(n4m_split_result_t* r) {
    if (r == NULL) return;
    r->train_idx = NULL;
    r->test_idx  = NULL;
    r->n_train   = 0;
    r->n_test    = 0;
    r->_owner    = NULL;
}

void n4m_split_result_free(n4m_split_result_t* r) {
    if (r == NULL) return;
    free(r->_owner);
    n4m_split_result_clear(r);
}

/* --------------------------------------------------------------------------
 * test_size → (n_train, n_test).
 *
 * sklearn's `_validate_shuffle_split` rounds n_test = ceil(test_size * N).
 * We replicate the float branch (we never accept an integer test_size in
 * the C ABI for simplicity).
 * ------------------------------------------------------------------------ */
n4m_status_t n4m_split_compute_train_test_count(int64_t n_samples,
                                                double test_size,
                                                int64_t* out_n_train,
                                                int64_t* out_n_test) {
    if (out_n_train == NULL || out_n_test == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    *out_n_train = 0;
    *out_n_test  = 0;
    if (n_samples < 2) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!(test_size > 0.0) || !(test_size < 1.0) || !isfinite(test_size)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const double prod = test_size * (double)n_samples;
    int64_t n_test = (int64_t)ceil(prod);
    if (n_test < 1) n_test = 1;
    if (n_test >= n_samples) n_test = n_samples - 1;
    int64_t n_train = n_samples - n_test;
    if (n_train < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    *out_n_train = n_train;
    *out_n_test  = n_test;
    return N4M_OK;
}

double n4m_split_pair_distance(const double* x, const double* y, int64_t cols, int32_t metric) {
    double sum = 0.0, xx = 0.0, yy = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        if (metric == 1) {
            sum += fabs(x[j] - y[j]);
        } else {
            sum += x[j] * y[j];
            xx += x[j] * x[j];
            yy += y[j] * y[j];
        }
    }
    if (metric == 1) return sum;
    if (xx == 0.0 || yy == 0.0) return 1.0;
    return fmax(0.0, 1.0 - sum / (sqrt(xx) * sqrt(yy)));
}

n4m_status_t n4m_split_euclidean_dist_to_point(const double* X,
                                                int64_t rows, int64_t cols,
                                                const double* r, double* out) {
    if (X == NULL || r == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < rows; ++i) {
        double s = 0.0;
        for (int64_t k = 0; k < cols; ++k) {
            const double d = X[i * cols + k] - r[k];
            s += d * d;
        }
        out[i] = sqrt(s);
    }
    return N4M_OK;
}

static void x_distances(const n4m_split_distances_t* d, int64_t block, int64_t i,
                        double out[N4M_PACK]) {
    const double* x = d->X + i * d->x.cols;
    if (d->metric == 4) {
        const double* values = d->x.blocks + block * d->x.cols * N4M_PACK;
        for (int l = 0; l < N4M_PACK; ++l) out[l] = 0.0;
        for (int64_t c = 0; c < d->x.cols; ++c, values += N4M_PACK) {
            for (int l = 0; l < N4M_PACK; ++l)
                out[l] = fmax(out[l], fabs(values[l] - x[c]));
        }
    } else if (d->metric == 1) {
        n4m_block_absolute_distances(&d->x, block, x, out);
    } else if (d->metric == 0) {
        n4m_block_squared_distances(&d->x, block, x, out);
        for (int l = 0; l < N4M_PACK; ++l) out[l] = sqrt(out[l]);
    } else {
        n4m_block_products(&d->x, block, x, out);
        const double* norms = d->norms + block * N4M_PACK;
        for (int l = 0; l < N4M_PACK; ++l) {
            out[l] = d->norms[i] == 0.0 || norms[l] == 0.0
                         ? 1.0 : fmax(0.0, 1.0 - out[l] / (d->norms[i] * norms[l]));
        }
    }
    if (i / N4M_PACK == block) out[i % N4M_PACK] = 0.0;
}

static void y_distances(const n4m_split_distances_t* d, int64_t block, int64_t i,
                        double out[N4M_PACK]) {
    n4m_block_squared_distances(&d->y, block, d->Y + i * d->y.cols, out);
    for (int l = 0; l < N4M_PACK; ++l) out[l] = sqrt(out[l]);
}

static void y_differences(const n4m_split_distances_t* d, int64_t block, int64_t i,
                          double out[N4M_PACK]) {
    const double* y = d->Y + i * d->y.cols;
    const double* values = d->y.blocks + block * d->y.cols * N4M_PACK;
    for (int l = 0; l < N4M_PACK; ++l) out[l] = 0.0;
    for (int64_t c = 0; c < d->y.cols; ++c, values += N4M_PACK) {
        for (int l = 0; l < N4M_PACK; ++l) {
            if (values[l] != y[c]) out[l] = 1.0;
        }
    }
}

void n4m_split_block_distances(const n4m_split_distances_t* d, int64_t block, int64_t i,
                               double out[N4M_PACK]) {
    x_distances(d, block, i, out);
    for (int l = 0; l < N4M_PACK; ++l) out[l] *= d->scale_x;
    if (d->use_y == N4M_SPLIT_X_ONLY) return;
    double part[N4M_PACK];
    (d->use_y == N4M_SPLIT_Y_EUCLIDEAN ? y_distances : y_differences)(d, block, i, part);
    for (int l = 0; l < N4M_PACK; ++l) out[l] += part[l] * d->scale_y;
}

typedef void (*distances_fn)(const n4m_split_distances_t*, int64_t, int64_t, double*);

/* The largest distance, zero when all the samples are equal. The pair is the
 * first one in the order of the rows when several are at this distance. */
static double farthest_pair(const n4m_split_distances_t* d, distances_fn distances,
                            int64_t* first, int64_t* second) {
    double largest = 0.0;
    double row[N4M_PACK];
    for (int64_t block = 0; block < d->x.count; ++block) {
        const int64_t start = block * N4M_PACK;
        const int64_t end = start + N4M_PACK < d->rows ? start + N4M_PACK : d->rows;
        for (int64_t i = 0; i < end - 1; ++i) {
            distances(d, block, i, row);
            for (int64_t j = i < start ? start : i + 1; j < end; ++j) {
                const double value = row[j - start];
                if (value > largest || (value == largest && value > 0.0 && i < *first)) {
                    largest = value;
                    *first = i;
                    *second = j;
                }
            }
        }
    }
    return largest;
}

n4m_status_t n4m_split_distances_init(n4m_split_distances_t* d, const double* X, int64_t rows,
                                      int64_t cols_x, int32_t metric, int normalise,
                                      const double* Y, int64_t cols_y, int32_t use_y) {
    memset(d, 0, sizeof(*d));
    d->X = X;
    d->Y = Y;
    d->rows = rows;
    d->metric = metric;
    d->use_y = use_y;
    d->scale_x = d->scale_y = 1.0;
    if (metric == 3) {
        /* Correlation distance is cosine distance between centered rows.
         * Center here, after constructing any group representatives. */
        d->centered = (double*)malloc((size_t)rows * (size_t)cols_x * sizeof(double));
        if (!d->centered) return N4M_ERR_OUT_OF_MEMORY;
        for (int64_t i = 0; i < rows; ++i) {
            const double* row = X + i * cols_x;
            double mean = 0.0;
            for (int64_t c = 0; c < cols_x; ++c) mean += row[c] - row[0];
            mean /= (double)cols_x;
            double norm = 0.0;
            for (int64_t c = 0; c < cols_x; ++c) {
                const double z = (row[c] - row[0]) - mean;
                d->centered[i * cols_x + c] = z;
                norm += z * z;
            }
            if (!(norm > 0.0)) {
                n4m_split_distances_free(d);
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        d->X = X = d->centered;
    }
    n4m_status_t st = n4m_pack_rows(X, rows, cols_x, &d->x);
    if (st == N4M_OK && use_y != N4M_SPLIT_X_ONLY) st = n4m_pack_rows(Y, rows, cols_y, &d->y);
    d->norms = (double*)calloc((size_t)(rows + N4M_PACK), sizeof(double));
    if (d->norms == NULL) st = N4M_ERR_OUT_OF_MEMORY;
    if (st == N4M_OK) {
        for (int64_t i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (int64_t c = 0; c < cols_x; ++c) sum += X[i * cols_x + c] * X[i * cols_x + c];
            d->norms[i] = sqrt(sum);
        }
        int64_t i = 0, j = 0;
        const double x_max = normalise ? farthest_pair(d, x_distances, &i, &j) : 0.0;
        const double y_max =
            use_y == N4M_SPLIT_Y_EUCLIDEAN ? farthest_pair(d, y_distances, &i, &j) : 0.0;
        if (x_max > 0.0) d->scale_x = 1.0 / x_max;
        if (y_max > 0.0) d->scale_y = 1.0 / y_max;
    }
    if (st != N4M_OK) n4m_split_distances_free(d);
    return st;
}

void n4m_split_distances_free(n4m_split_distances_t* d) {
    n4m_packed_rows_free(&d->x);
    n4m_packed_rows_free(&d->y);
    free(d->centered);
    d->centered = NULL;
    free(d->norms);
    d->norms = NULL;
}

n4m_status_t n4m_split_set_init(n4m_split_set_t* set, int64_t rows, int64_t capacity) {
    const size_t blocks = (size_t)((rows + N4M_PACK - 1) / N4M_PACK);
    set->bound = (double*)malloc((size_t)rows * sizeof(double));
    set->top = (double*)malloc(blocks * sizeof(double));
    set->seen = (int64_t*)calloc(blocks, sizeof(int64_t));
    set->members = (int64_t*)malloc((size_t)capacity * sizeof(int64_t));
    set->size = 0;
    if (!set->bound || !set->top || !set->seen || !set->members) {
        n4m_split_set_free(set);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t j = 0; j < rows; ++j) set->bound[j] = HUGE_VAL;
    for (size_t b = 0; b < blocks; ++b) set->top[b] = HUGE_VAL;
    return N4M_OK;
}

void n4m_split_set_free(n4m_split_set_t* set) {
    free(set->bound);
    free(set->top);
    free(set->seen);
    free(set->members);
    memset(set, 0, sizeof(*set));
}

void n4m_split_set_add(n4m_split_set_t* set, int64_t sample) {
    set->members[set->size++] = sample;
}

void n4m_split_set_refresh_top(n4m_split_set_t* set, int64_t rows, int64_t block,
                               const char* taken) {
    const int64_t start = block * N4M_PACK;
    const int64_t end = start + N4M_PACK < rows ? start + N4M_PACK : rows;
    set->top[block] = -1.0;
    for (int64_t j = start; j < end; ++j) {
        if (!taken[j] && set->bound[j] > set->top[block]) set->top[block] = set->bound[j];
    }
}

int64_t n4m_split_set_farthest(const n4m_split_distances_t* d, n4m_split_set_t* set,
                               const char* taken) {
    double best = -1.0;
    int64_t winner = -1;
    double row[N4M_PACK];
    for (int64_t block = 0; block < d->x.count; ++block) {
        if (!(set->top[block] > best)) continue;
        const int64_t start = block * N4M_PACK;
        const int64_t width = d->rows - start < N4M_PACK ? d->rows - start : N4M_PACK;
        double* bound = set->bound + start;
        for (int64_t m = set->seen[block]; m < set->size; ++m) {
            n4m_split_block_distances(d, block, set->members[m], row);
            for (int64_t l = 0; l < width; ++l) {
                if (row[l] < bound[l]) bound[l] = row[l];
            }
        }
        set->seen[block] = set->size;
        n4m_split_set_refresh_top(set, d->rows, block, taken);
        if (!(set->top[block] > best)) continue;
        best = set->top[block];
        for (winner = start; taken[winner] || set->bound[winner] != best; ++winner) {
        }
    }
    return winner;
}

double n4m_split_rng_uniform01(n4m_rng_pcg64* rng) {
    /* NumPy convention: (u64 >> 11) * 2^-53. The literal 9007199254740992.0
     * == 2^53. */
    const uint64_t u = n4m_pcg64_engine_next_uint64(rng);
    return (double)(u >> 11) * (1.0 / 9007199254740992.0);
}

/* --------------------------------------------------------------------------
 * Max-min subset selection.
 *
 * Replicates the algorithm in nirs4all.operators.splitters.KennardStoneSplitter
 * (also reused by SPXYSplitter). Internally:
 *
 *   1. Find (i*, j*) = argmax of the distances D (NumPy order: row-major
 *      flat index of the first maximum). Add both to the train set.
 *   2. For step k = 2..train_size - 1:
 *      min_distances[j] = min over picked p of D[p, j] for each j not yet
 *      in the train set; pick the j with the largest min_distance.
 *
 * Tie-breaking: NumPy's argmax / argmin returns the first occurrence on
 * ties. We follow the same convention (`>` and `<` strictly, never `>=`).
 *
 * The minimum distances are brought up to date only when they can still win
 * (see n4m_split_set_t).
 * ------------------------------------------------------------------------ */
n4m_status_t n4m_split_max_min_selection(const n4m_split_distances_t* d,
                                          int64_t train_size,
                                          int64_t* train_idx,
                                          int64_t* test_idx) {
    if (d == NULL || train_idx == NULL || test_idx == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    const int64_t n = d->rows;
    if (n < 2 || train_size < 2 || train_size > n) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    char* in_train = (char*)calloc((size_t)n, sizeof(char));
    n4m_split_set_t set;
    n4m_status_t st = n4m_split_set_init(&set, n, train_size);
    if (in_train == NULL) st = N4M_ERR_OUT_OF_MEMORY;
    if (st == N4M_OK) {
        /* Step 1: the two farthest points. Equal samples start from (0, 1). */
        train_idx[0] = 0;
        train_idx[1] = 1;
        (void)farthest_pair(d, n4m_split_block_distances, &train_idx[0], &train_idx[1]);
    }
    for (int64_t k = 0; k < train_size && st == N4M_OK; ++k) {
        /* Step 2: then the farthest from those already chosen. */
        if (k >= 2) train_idx[k] = n4m_split_set_farthest(d, &set, in_train);
        if (train_idx[k] < 0) {
            st = N4M_ERR_NUMERICAL_FAILURE;
            break;
        }
        in_train[train_idx[k]] = 1;
        n4m_split_set_add(&set, train_idx[k]);
        n4m_split_set_refresh_top(&set, n, train_idx[k] / N4M_PACK, in_train);
    }
    n4m_split_set_free(&set);
    if (st != N4M_OK) {
        free(in_train);
        return st;
    }

    /* Step 3: fill the test set with everything not in train, in
     * ascending order (matches the NumPy reference where index_test starts
     * as np.arange(N) and elements are removed by position). */
    int64_t t = 0;
    for (int64_t j = 0; j < n; ++j) {
        if (!in_train[j]) {
            test_idx[t++] = j;
        }
    }

    free(in_train);
    return N4M_OK;
}
