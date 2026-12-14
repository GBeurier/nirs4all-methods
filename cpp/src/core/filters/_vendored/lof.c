/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Local Outlier Factor — vendored minimal implementation. See header.
 *
 * State held after fit:
 *   - train_X    : copy of training matrix.
 *   - k_distance : per-training-sample distance to its k-th nearest neighbour.
 *   - lrd        : local reachability density per training sample.
 *
 * Scoring uses the same kNN search against the training set with the cached
 * lrd values.
 */

#include "lof.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct n4m_lof_t {
    double* train_X;
    int64_t rows;
    int64_t cols;
    int     k;
    double density_offset;
    double* k_distance;   /* (rows,) */
    double* lrd;          /* (rows,) */
    double* training_scores; /* training-only LOF, excludes self */
    int     include_ties; /* k-distance neighbourhoods (Breunig et al. 2000) */
};

/* Compute squared Euclidean distance between two rows of length cols. */
static double sq_eucl(const double* a, const double* b, int64_t cols) {
    double s = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double d = a[j] - b[j];
        s += d * d;
    }
    return s;
}

/* Partial selection (Hoare partition) — find the k smallest values in
 * ``dist[0..n)`` and reorder both ``dist`` and ``idx`` so the first k
 * positions hold them. After the call the first k positions are in
 * ascending order. Stable ties broken by sample index. O(n + k log k). */
static void partial_sort_k_with_indices(double* dist, int32_t* idx,
                                          int32_t n, int k) {
    if (k <= 0) return;
    if (k > n) k = n;
    /* Linear partial-selection: for each of the k slots find the smallest
     * remaining (with sample-index tie-break) and swap to the front. */
    for (int i = 0; i < k; ++i) {
        int best = i;
        double best_d = dist[i];
        int32_t best_idx = idx[i];
        for (int j = i + 1; j < n; ++j) {
            const double d = dist[j];
            const int32_t ij = idx[j];
            if (d < best_d || (d == best_d && ij < best_idx)) {
                best = j;
                best_d = d;
                best_idx = ij;
            }
        }
        if (best != i) {
            const double td = dist[i]; dist[i] = dist[best]; dist[best] = td;
            const int32_t ti = idx[i]; idx[i] = idx[best]; idx[best] = ti;
        }
    }
}

n4m_lof_t* n4m_lof_new(void) {
    n4m_lof_t* l = (n4m_lof_t*)calloc(1, sizeof(n4m_lof_t));
    return l;
}

void n4m_lof_free(n4m_lof_t* lof) {
    if (lof == NULL) return;
    free(lof->train_X);
    free(lof->k_distance);
    free(lof->lrd);
    free(lof->training_scores);
    free(lof);
}

static double local_density(double mean, double offset) {
    return mean + offset == 0.0 ? (double)INFINITY : 1.0 / (mean + offset);
}

static n4m_status_t fit_training(n4m_lof_t* lof, const double* X, int64_t rows,
                                 int64_t cols, int k, int include_ties, double density_offset) {
    if (lof == NULL) return N4M_ERR_NULL_POINTER;
    if (rows < 2 || rows > INT32_MAX || cols < 1) return N4M_ERR_INVALID_ARGUMENT;
    if (X == NULL) return N4M_ERR_NULL_POINTER;
    if (k < 1) return N4M_ERR_INVALID_ARGUMENT;
    if ((int64_t)k > rows - 1) k = (int)(rows - 1);

    free(lof->train_X);
    free(lof->k_distance);
    free(lof->lrd);
    free(lof->training_scores);
    lof->train_X = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    lof->k_distance = (double*)malloc((size_t)rows * sizeof(double));
    lof->lrd = (double*)malloc((size_t)rows * sizeof(double));
    lof->training_scores = (double*)malloc((size_t)rows * sizeof(double));
    if (lof->train_X == NULL || lof->k_distance == NULL || lof->lrd == NULL || lof->training_scores == NULL) {
        free(lof->train_X);   lof->train_X = NULL;
        free(lof->k_distance);lof->k_distance = NULL;
        free(lof->lrd); lof->lrd = NULL;
        free(lof->training_scores); lof->training_scores = NULL;
        return N4M_ERR_OUT_OF_MEMORY;
    }
    memcpy(lof->train_X, X, (size_t)rows * (size_t)cols * sizeof(double));
    lof->rows = rows;
    lof->cols = cols;
    lof->k = k;
    lof->include_ties = include_ties;
    lof->density_offset = density_offset;

    /* Build the k-distance + neighbour list for every training sample. */
    double* dist_buf = (double*)malloc((size_t)rows * sizeof(double));
    int32_t* idx_buf = (int32_t*)malloc((size_t)rows * sizeof(int32_t));
    if (dist_buf == NULL || idx_buf == NULL) {
        free(dist_buf); free(idx_buf);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    /* We store the kNN indices in a flat (rows, k) buffer so we can compute
     * lrd in two passes. */
    int32_t* knn = include_ties ? NULL :
        (int32_t*)malloc((size_t)rows * (size_t)k * sizeof(int32_t));
    if (!include_ties && knn == NULL) {
        free(dist_buf); free(idx_buf);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double* xi = lof->train_X + (size_t)i * (size_t)cols;
        int32_t n_valid = 0;
        for (int64_t j = 0; j < rows; ++j) {
            if (j == i) continue;
            const double* xj = lof->train_X + (size_t)j * (size_t)cols;
            dist_buf[n_valid] = sqrt(sq_eucl(xi, xj, cols));
            idx_buf[n_valid] = (int32_t)j;
            ++n_valid;
        }
        partial_sort_k_with_indices(dist_buf, idx_buf, n_valid, k);
        lof->k_distance[i] = dist_buf[k - 1];
        if (knn != NULL)
            memcpy(knn + (size_t)i * (size_t)k, idx_buf, (size_t)k * sizeof(int32_t));
    }

    /* lrd_i = 1 / mean reach-distance(i, j) for j in N_k(i). */
    const int64_t candidate_count = include_ties ? rows : k;
    for (int64_t i = 0; i < rows; ++i) {
        const double* xi = lof->train_X + (size_t)i * (size_t)cols;
        double sum = 0.0;
        int64_t count = 0;
        for (int64_t t = 0; t < candidate_count; ++t) {
            const int64_t j = include_ties ? t : knn[(size_t)i * (size_t)k + (size_t)t];
            const double* xj = lof->train_X + (size_t)j * (size_t)cols;
            const double dij = sqrt(sq_eucl(xi, xj, cols));
            if (include_ties && (j == i || dij > lof->k_distance[i])) continue;
            const double reach = (lof->k_distance[j] > dij)
                                  ? lof->k_distance[j] : dij;
            sum += reach;
            ++count;
        }
        const double mean = sum / (double)count;
        lof->lrd[i] = local_density(mean, density_offset);
    }

    for (int64_t i = 0; i < rows; ++i) {
        double sum = 0.0;
        int64_t count = 0;
        const double* xi = lof->train_X + (size_t)i * (size_t)cols;
        for (int64_t t = 0; t < candidate_count; ++t) {
            const int64_t j = include_ties ? t : knn[(size_t)i * (size_t)k + (size_t)t];
            if (include_ties) {
                const double* xj = lof->train_X + (size_t)j * (size_t)cols;
                if (j == i || sqrt(sq_eucl(xi, xj, cols)) > lof->k_distance[i]) continue;
            }
            sum += lof->lrd[j];
            ++count;
        }
        const double value = (sum / (double)count) / lof->lrd[i];
        lof->training_scores[i] = isnan(value) ? 1.0 : value;
    }
    free(knn);
    free(dist_buf);
    free(idx_buf);
    return N4M_OK;
}

n4m_status_t n4m_lof_fit(n4m_lof_t* lof, const double* X,
                        int64_t rows, int64_t cols, int k, double density_offset) {
    return fit_training(lof, X, rows, cols, k, 0, density_offset);
}

n4m_status_t n4m_lof_fit_with_ties(n4m_lof_t* lof, const double* X,
                                  int64_t rows, int64_t cols, int k, double density_offset) {
    return fit_training(lof, X, rows, cols, k, 1, density_offset);
}

/* Query score in a k-distance neighbourhood: every training row at or within
 * the query's k-distance, no additive constant, and the training convention
 * for infinite densities (an undefined ratio is 1). ``dist`` and ``idx`` are
 * scratch buffers of ``rows`` entries. */
static double query_score_with_ties(const n4m_lof_t* lof, const double* xi,
                                    double* dist, int32_t* idx) {
    const int64_t rows = lof->rows;
    const int64_t cols = lof->cols;
    for (int64_t j = 0; j < rows; ++j) {
        dist[j] = sqrt(sq_eucl(xi, lof->train_X + (size_t)j * (size_t)cols, cols));
        idx[j] = (int32_t)j;
    }
    partial_sort_k_with_indices(dist, idx, (int32_t)rows, lof->k);
    const double k_distance = dist[lof->k - 1];
    double reach_sum = 0.0;
    double lrd_sum = 0.0;
    int64_t count = 0;
    for (int64_t j = 0; j < rows; ++j) {
        const double dij = sqrt(sq_eucl(xi, lof->train_X + (size_t)j * (size_t)cols, cols));
        if (dij > k_distance) continue;
        reach_sum += (lof->k_distance[j] > dij) ? lof->k_distance[j] : dij;
        lrd_sum += lof->lrd[j];
        ++count;
    }
    const double mean = reach_sum / (double)count;
    const double lrd_i = local_density(mean, lof->density_offset);
    const double value = (lrd_sum / (double)count) / lrd_i;
    return isnan(value) ? 1.0 : value;
}

n4m_status_t n4m_lof_score(const n4m_lof_t* lof,
                            const double* X_new, int64_t rows_new,
                            int64_t cols,
                            double* scores) {
    if (lof == NULL || scores == NULL) return N4M_ERR_NULL_POINTER;
    if (rows_new < 0 || cols < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (rows_new == 0) return N4M_OK;
    if (X_new == NULL) return N4M_ERR_NULL_POINTER;
    if (cols != lof->cols) return N4M_ERR_SHAPE_MISMATCH;
    if (lof->lrd == NULL) return N4M_ERR_NOT_FITTED;
    const int k = lof->k;
    const int64_t train_rows = lof->rows;
    double* dist_buf = (double*)malloc((size_t)train_rows * sizeof(double));
    int32_t* idx_buf = (int32_t*)malloc((size_t)train_rows * sizeof(int32_t));
    if (dist_buf == NULL || idx_buf == NULL) {
        free(dist_buf); free(idx_buf);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t r = 0; r < rows_new; ++r) {
        const double* xi = X_new + (size_t)r * (size_t)cols;
        if (lof->include_ties) {
            scores[r] = query_score_with_ties(lof, xi, dist_buf, idx_buf);
            continue;
        }
        /* Compute all train distances; sort top-k. */
        for (int64_t j = 0; j < train_rows; ++j) {
            const double* xj = lof->train_X + (size_t)j * (size_t)cols;
            dist_buf[j] = sqrt(sq_eucl(xi, xj, cols));
            idx_buf[j] = (int32_t)j;
        }
        partial_sort_k_with_indices(dist_buf, idx_buf,
                                       (int32_t)train_rows, k);
        /* reach-distance(i, j) = max(k_distance(j), d(i, j)). */
        double sum = 0.0;
        for (int t = 0; t < k; ++t) {
            const int32_t j = idx_buf[t];
            const double d = dist_buf[t];
            const double reach = (lof->k_distance[j] > d)
                                  ? lof->k_distance[j] : d;
            sum += reach;
        }
        const double mean = sum / (double)k;
        const double lrd_i = local_density(mean, lof->density_offset);
        /* LOF = mean lrd_j / lrd_i, j in N_k(i). */
        double lof_sum = 0.0;
        for (int t = 0; t < k; ++t) {
            const int32_t j = idx_buf[t];
            lof_sum += lof->lrd[j];
        }
        const double lof_mean = lof_sum / (double)k;
        const double value = lof_mean / lrd_i;
        scores[r] = isnan(value) ? 1.0 : value;
    }
    free(dist_buf);
    free(idx_buf);
    return N4M_OK;
}

n4m_status_t n4m_lof_training_scores(const n4m_lof_t* lof, double* scores) {
    if (lof == NULL || scores == NULL)
        return N4M_ERR_NULL_POINTER;
    if (lof->training_scores == NULL)
        return N4M_ERR_NOT_FITTED;
    memcpy(scores, lof->training_scores, (size_t)lof->rows * sizeof(double));
    return N4M_OK;
}

int n4m_lof_matches_training(const n4m_lof_t* lof, const double* X, int64_t rows, int64_t cols) {
    if (rows != lof->rows || cols != lof->cols) return 0;
    for (size_t i = 0; i < (size_t)rows * (size_t)cols; ++i) {
        if (X[i] != lof->train_X[i]) return 0;
    }
    return 1;
}
