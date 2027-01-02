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

#include "core/common/pairwise.h"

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

/* Distances between row i of X (count x cols) and every training row. `buffer` holds
 * those of N4M_PACK rows, and i goes from 0 to count - 1. */
static const double* distances(const n4m_packed_rows_t* train, const double* X, int64_t count,
                               int64_t i, double* buffer) {
    const int64_t at = i % N4M_PACK;
    if (at == 0) {
        const int64_t queries = count - i < N4M_PACK ? count - i : N4M_PACK;
        n4m_squared_distances(train, X + i * train->cols, queries, buffer);
        for (int64_t j = 0; j < queries * train->rows; ++j) buffer[j] = sqrt(buffer[j]);
    }
    return buffer + at * train->rows;
}

/* A neighbourhood: k rows listed in `near`, or every row but `self` within `k_distance`
 * when `near` is NULL. Returns the means of the reach distances and of the densities. */
typedef struct {
    double reach;
    double density;
} neighbourhood_t;

static neighbourhood_t neighbourhood(const n4m_lof_t* lof, const double* dist, const int64_t* near,
                                     double k_distance, int64_t self) {
    double reach = 0.0;
    double density = 0.0;
    int64_t count = 0;
    const int64_t candidates = near ? lof->k : lof->rows;
    for (int64_t t = 0; t < candidates; ++t) {
        const int64_t j = near ? near[t] : t;
        if (!near && (j == self || dist[j] > k_distance)) continue;
        reach += lof->k_distance[j] > dist[j] ? lof->k_distance[j] : dist[j];
        density += lof->lrd[j];
        ++count;
    }
    return (neighbourhood_t){reach / (double)count, density / (double)count};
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

    /* The k nearest rows are kept only when they are the whole neighbourhood. */
    const int64_t lists = include_ties ? 1 : rows;
    n4m_packed_rows_t train = {0};
    n4m_status_t st = n4m_pack_rows(lof->train_X, rows, cols, &train);
    double* buffer = (double*)malloc(N4M_PACK * (size_t)rows * sizeof(double));
    double* smallest = (double*)malloc((size_t)k * sizeof(double));
    int64_t* near = (int64_t*)malloc((size_t)lists * (size_t)k * sizeof(int64_t));
    if (buffer == NULL || smallest == NULL || near == NULL) st = N4M_ERR_OUT_OF_MEMORY;
    if (st == N4M_OK) {
        for (int64_t i = 0; i < rows; ++i) {
            const double* dist = distances(&train, lof->train_X, rows, i, buffer);
            n4m_smallest(dist, rows, i, k, smallest, near + (include_ties ? 0 : i * k));
            lof->k_distance[i] = smallest[k - 1];
            lof->lrd[i] = 0.0;
        }
        /* lrd = 1 / mean reach-distance(i, j) = max(k_distance(j), d(i, j)) for j in N_k(i). */
        for (int64_t i = 0; i < rows; ++i) {
            const double* dist = distances(&train, lof->train_X, rows, i, buffer);
            const int64_t* list = include_ties ? NULL : near + i * k;
            lof->training_scores[i] = local_density(
                neighbourhood(lof, dist, list, lof->k_distance[i], i).reach, density_offset);
        }
        memcpy(lof->lrd, lof->training_scores, (size_t)rows * sizeof(double));
        for (int64_t i = 0; i < rows; ++i) {
            const double* dist = distances(&train, lof->train_X, rows, i, buffer);
            const int64_t* list = include_ties ? NULL : near + i * k;
            const double value =
                neighbourhood(lof, dist, list, lof->k_distance[i], i).density / lof->lrd[i];
            lof->training_scores[i] = isnan(value) ? 1.0 : value;
        }
    }
    n4m_packed_rows_free(&train);
    free(buffer);
    free(smallest);
    free(near);
    return st;
}

n4m_status_t n4m_lof_fit(n4m_lof_t* lof, const double* X,
                        int64_t rows, int64_t cols, int k, double density_offset) {
    return fit_training(lof, X, rows, cols, k, 0, density_offset);
}

n4m_status_t n4m_lof_fit_with_ties(n4m_lof_t* lof, const double* X,
                                  int64_t rows, int64_t cols, int k, double density_offset) {
    return fit_training(lof, X, rows, cols, k, 1, density_offset);
}

/* A query has the neighbourhood rule and the conventions of the training rows. */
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
    n4m_packed_rows_t train = {0};
    n4m_status_t st = n4m_pack_rows(lof->train_X, lof->rows, cols, &train);
    double* buffer = (double*)malloc(N4M_PACK * (size_t)lof->rows * sizeof(double));
    double* smallest = (double*)malloc((size_t)lof->k * sizeof(double));
    int64_t* near = (int64_t*)malloc((size_t)lof->k * sizeof(int64_t));
    if (buffer == NULL || smallest == NULL || near == NULL) st = N4M_ERR_OUT_OF_MEMORY;
    for (int64_t r = 0; st == N4M_OK && r < rows_new; ++r) {
        const double* dist = distances(&train, X_new, rows_new, r, buffer);
        n4m_smallest(dist, lof->rows, -1, lof->k, smallest, near);
        const neighbourhood_t around =
            neighbourhood(lof, dist, lof->include_ties ? NULL : near, smallest[lof->k - 1], -1);
        const double value = around.density / local_density(around.reach, lof->density_offset);
        scores[r] = isnan(value) ? 1.0 : value;
    }
    n4m_packed_rows_free(&train);
    free(buffer);
    free(smallest);
    free(near);
    return st;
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

void n4m_lof_save(const n4m_lof_t* lof, n4m_state_writer_t* w) {
    n4m_state_write_i64(w, lof->k);
    n4m_state_write_i64(w, lof->include_ties);
    n4m_state_write_f64(w, lof->density_offset);
    n4m_state_write_f64_array(w, lof->train_X, lof->rows * lof->cols);
    n4m_state_write_f64_array(w, lof->k_distance, lof->rows);
    n4m_state_write_f64_array(w, lof->lrd, lof->rows);
    n4m_state_write_f64_array(w, lof->training_scores, lof->rows);
}

n4m_status_t n4m_lof_load(n4m_lof_t* lof,
                          n4m_state_reader_t* r,
                          int64_t rows,
                          int64_t cols,
                          int neighbors,
                          int ties,
                          double offset) {
    int64_t k, saved_ties;
    double saved_offset;
    if (!n4m_state_read_i64(r, &k) || k != (neighbors < rows ? neighbors : rows - 1)
        || !n4m_state_read_i64(r, &saved_ties) || saved_ties != ties
        || !n4m_state_read_f64(r, &saved_offset) || saved_offset != offset
        || rows > INT64_MAX / cols)
        return N4M_ERR_CORRUPT_BUFFER;
    lof->rows = rows;
    lof->cols = cols;
    lof->k = (int)k;
    lof->include_ties = ties;
    lof->density_offset = offset;
    n4m_status_t st = n4m_state_read_finite_array_new(r, rows * cols, &lof->train_X);
    if (st == N4M_OK)
        st = n4m_state_read_f64_array_new(r, rows, &lof->k_distance);
    if (st == N4M_OK)
        st = n4m_state_read_f64_array_new(r, rows, &lof->lrd);
    if (st == N4M_OK)
        st = n4m_state_read_f64_array_new(r, rows, &lof->training_scores);
    if (st != N4M_OK)
        return st;
    /* Duplicate points can have infinite density, and outliers infinite LOF. */
    for (int64_t i = 0; i < rows; ++i) {
        if (!(lof->k_distance[i] >= 0 && lof->lrd[i] >= 0 && lof->training_scores[i] >= 0))
            return N4M_ERR_CORRUPT_BUFFER;
    }
    return N4M_OK;
}
