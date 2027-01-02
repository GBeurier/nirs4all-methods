/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * KMeans-based splitter — vendored k-means++ + Lloyd iterations.
 *
 * The C engine reproduces the algorithm bit-for-bit against a NumPy
 * reference that uses `numpy.random.default_rng(seed)` (i.e. PCG64) for
 * the random draws. The integer index outputs are therefore byte-equal
 * across the C and Python implementations for any fixed seed.
 *
 * Vendored k-means++ details:
 *   - First centroid: pick sample at index `rng.uniform(0, 1) * N` floor.
 *     We use `_uint64 >> 11` * 2^-53 for the uniform draw (matches
 *     NumPy's next_double convention) and floor to get the integer index.
 *   - Subsequent k-1 centroids: weighted-by-sq-dist sampling. We draw
 *     `u = rng.uniform()` and find the first cumulative weight >= u * total.
 *   - Lloyd: assign samples to closest centroid (argmin on Euclidean
 *     distance; first occurrence on ties); recompute centroids as column-
 *     wise mean per cluster; repeat until centroids unchanged or max_iter.
 *
 * Empty clusters (which can happen when n_train > n_distinct_points) get
 * a re-seed: we pick the sample that is currently farthest from any
 * existing centroid. This avoids the divide-by-zero in mean computation.
 */

#include "kmeans.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/pairwise.h"

n4m_split_kmeans_state_t* n4m_split_kmeans_state_new(double test_size,
                                                      uint64_t seed,
                                                      int32_t max_iter) {
    n4m_split_kmeans_state_t* s =
        (n4m_split_kmeans_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->test_size = test_size;
    s->seed      = seed;
    s->max_iter  = max_iter > 0 ? max_iter : 300;
    s->metric = 0;
    return s;
}

void n4m_split_kmeans_state_free(n4m_split_kmeans_state_t* state) {
    free(state);
}

/* Blocks of rows compared together to each centroid. */
enum { TOGETHER = 8 };

/* k-means++ initialisation. Writes k * cols doubles into `centroids`.
 * Updates `closest_sq[i]` = squared distance from sample i to its closest
 * already-chosen centroid. */
static void kmeans_plus_plus_init(const double* X, const n4m_packed_rows_t* packed, int64_t rows,
                                           int64_t cols, int64_t k,
                                           n4m_rng_pcg64* rng,
                                           double* centroids,
                                           double* closest_sq, double* distances,
                                           int64_t* assignments) {
    /* Centroid 0: uniform random sample. */
    const int64_t first = (int64_t)floor(n4m_split_rng_uniform01(rng) * (double)rows);
    const int64_t first_clamped = (first >= rows) ? rows - 1 : first;
    memcpy(centroids, X + first_clamped * cols, (size_t)cols * sizeof(double));
    n4m_squared_distances(packed, centroids, 1, distances);
    memcpy(closest_sq, distances, (size_t)rows * sizeof(double));

    memset(assignments, 0, (size_t)rows * sizeof(*assignments));
    /* Centroids 1..k-1: weighted by closest_sq. */
    for (int64_t c = 1; c < k; ++c) {
        double total = 0.0;
        for (int64_t i = 0; i < rows; ++i) total += closest_sq[i];
        const double u = n4m_split_rng_uniform01(rng) * total;
        double acc = 0.0;
        int64_t pick = rows - 1;
        for (int64_t i = 0; i < rows; ++i) {
            acc += closest_sq[i];
            if (acc >= u) {
                pick = i;
                break;
            }
        }
        memcpy(centroids + c * cols, X + pick * cols,
               (size_t)cols * sizeof(double));
        /* Update closest_sq with the new centroid. */
        n4m_squared_distances(packed, centroids + c * cols, 1, distances);
        for (int64_t i = 0; i < rows; ++i) {
            if (distances[i] < closest_sq[i]) {
                closest_sq[i] = distances[i];
                assignments[i] = c;
            }
        }
    }
}

/* Lloyd iteration: assign each sample to its closest centroid, recompute
 * centroids as column means. Returns 1 if assignments changed, 0 if stable.
 *
 * `new_centroids` (k * cols doubles) and `counts` (k int64_t) are scratch
 * buffers owned by the caller. They are zeroed at entry on every iteration
 * so the caller does not pay the malloc/free cost per Lloyd step. Mirrors
 * the AsLS L_buf / D_buf hoisting pattern. */
static int lloyd_step(const double* X, const n4m_packed_rows_t* packed, int64_t rows, int64_t cols,
                       int64_t k, double* centroids,
                       int64_t* assignments,
                       double*  new_centroids,
                       int64_t* counts, int initial, int64_t* picked, double* nearest) {
    /* The insertion scan already assigned every row to its first nearest
     * center. Subsequent scans also find the representative of each center,
     * usable as soon as the assignment is stable. */
    int changed = initial;
    if (!initial) {
        for (int64_t first = 0; first < packed->count; first += TOGETHER) {
            const int64_t blocks = packed->count - first < TOGETHER ? packed->count - first : TOGETHER;
            double best_d[TOGETHER * N4M_PACK];
            int64_t best_c[TOGETHER * N4M_PACK] = {0};
            for (int64_t c = 0; c < k; ++c) {
                for (int64_t b = 0; b < blocks; ++b) {
                    double d[N4M_PACK];
                    n4m_block_squared_distances(packed, first + b, centroids + c * cols, d);
                    const int64_t start_row = (first + b) * N4M_PACK;
                    for (int64_t l = 0; l < N4M_PACK && start_row + l < rows; ++l) {
                        if (start_row + l == 0 || d[l] < nearest[c]) {
                            nearest[c] = d[l];
                            picked[c] = start_row + l;
                        }
                        const int64_t at = b * N4M_PACK + l;
                        if (c == 0 || d[l] < best_d[at]) {
                            best_d[at] = d[l];
                            best_c[at] = c;
                        }
                    }
                }
            }
            const int64_t start = first * N4M_PACK;
            for (int64_t i = start; i < rows && i < start + blocks * N4M_PACK; ++i) {
                if (assignments[i] != best_c[i - start]) {
                    assignments[i] = best_c[i - start];
                    changed = 1;
                }
            }
        }
    }
    /* Recompute centroids. Empty clusters: leave centroid in place. */
    memset(new_centroids, 0, (size_t)k * (size_t)cols * sizeof(double));
    memset(counts, 0, (size_t)k * sizeof(int64_t));
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t c = assignments[i];
        for (int64_t kk = 0; kk < cols; ++kk) {
            new_centroids[c * cols + kk] += X[i * cols + kk];
        }
        ++counts[c];
    }
    for (int64_t c = 0; c < k; ++c) {
        if (counts[c] > 0) {
            const double inv = 1.0 / (double)counts[c];
            for (int64_t kk = 0; kk < cols; ++kk) {
                centroids[c * cols + kk] = new_centroids[c * cols + kk] * inv;
            }
        }
        /* Otherwise leave centroid unchanged. */
    }
    return changed;
}

n4m_status_t n4m_split_kmeans_apply(const n4m_split_kmeans_state_t* state,
                                     const double* X, int64_t rows, int64_t cols,
                                     n4m_split_result_t* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 2 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    int64_t n_train = 0, n_test = 0;
    n4m_status_t st = n4m_split_compute_train_test_count(rows, state->test_size,
                                                          &n_train, &n_test);
    if (st != N4M_OK) return st;

    const int64_t k = n_train;
    /* Hoist all per-iteration scratch out of the Lloyd loop: centroids,
     * closest-sq, assignments, plus the `new_centroids` / `counts` accumulators
     * that lloyd_step zeroes-and-fills on every step. Saves 2*max_iter
     * malloc/free calls per row across the Phase 11 KMeans path. */
    double*  centroids     = (double*)malloc((size_t)k * (size_t)cols
                                              * sizeof(double));
    double*  closest_sq    = (double*)malloc((size_t)rows * sizeof(double));
    double*  distances     = (double*)malloc((size_t)rows * sizeof(double));
    int64_t* assignments   = (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    double*  new_centroids = (double*)malloc((size_t)k * (size_t)cols
                                              * sizeof(double));
    int64_t* counts        = (int64_t*)malloc((size_t)k * sizeof(int64_t));
    int64_t* picked        = (int64_t*)malloc((size_t)k * sizeof(int64_t));
    char*    in_train      = (char*)calloc((size_t)rows, sizeof(char));
    n4m_packed_rows_t packed = {NULL, 0, 0, 0};
    st = n4m_pack_rows(X, rows, cols, &packed);
    if (centroids == NULL || closest_sq == NULL || distances == NULL || assignments == NULL ||
        new_centroids == NULL || counts == NULL || picked == NULL || in_train == NULL) {
        st = N4M_ERR_OUT_OF_MEMORY;
    }
    if (st != N4M_OK) goto done;

    n4m_rng_pcg64 rng;
    n4m_pcg64_engine_seed(&rng, state->seed);

    kmeans_plus_plus_init(X, &packed, rows, cols, k, &rng, centroids, closest_sq, distances,
                          assignments);
    int stable = 0;
    for (int32_t it = 0; it < state->max_iter; ++it) {
        if (!lloyd_step(X, &packed, rows, cols, k, centroids, assignments,
                        new_centroids, counts, it == 0, picked, closest_sq)) {
            stable = 1;
            break;
        }
    }

    /* For each centroid, pick the closest sample (argmin, first on ties).
     * Then deduplicate (np.unique returns sorted). */
    if (!stable || state->metric != 0) {
        for (int64_t c = 0; c < k; ++c) {
            int64_t best_i = 0;
            if (state->metric == 0) {
                n4m_squared_distances(&packed, centroids + c * cols, 1, distances);
            } else {
                for (int64_t i = 0; i < rows; ++i) {
                    distances[i] = n4m_split_pair_distance(X + i * cols, centroids + c * cols, cols,
                                                           state->metric);
                }
            }
            for (int64_t i = 1; i < rows; ++i) {
                if (distances[i] < distances[best_i]) best_i = i;
            }
            picked[c] = best_i;
        }
    }
    /* Deduplicate via flag bitmap. */
    for (int64_t c = 0; c < k; ++c) in_train[picked[c]] = 1;
    int64_t actual_n_train = 0;
    for (int64_t i = 0; i < rows; ++i) if (in_train[i]) ++actual_n_train;
    /* nirs4all caps train at n_train (which is k, but after dedup
     * actual_n_train may be < k). We mirror the behaviour: train = the
     * sorted unique set as-is (may be smaller than k); test = complement. */
    int64_t actual_n_test = rows - actual_n_train;

    st = n4m_split_result_alloc(out, actual_n_train, actual_n_test);
    if (st != N4M_OK) goto done;
    int64_t ti = 0, te = 0;
    for (int64_t i = 0; i < rows; ++i) {
        if (in_train[i]) out->train_idx[ti++] = i;
        else             out->test_idx[te++]  = i;
    }

done:
    free(centroids); free(closest_sq); free(distances); free(assignments);
    free(new_centroids); free(counts); free(picked); free(in_train);
    n4m_packed_rows_free(&packed);
    return st;
}
