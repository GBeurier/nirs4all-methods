/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * SPXY K-Fold splitter — alternating max-min fold assignment.
 *
 * Implements the algorithm in nirs4all.operators.splitters.SPXYFold._assign_to_folds:
 *
 *   1. centroid_distances = D.mean(axis=1)           (length n_samples)
 *   2. init_indices = argsort(centroid_distances)[-n_splits:]
 *      (ascending order, so init_indices[k] is the (n_samples - n_splits + k)-th
 *      smallest centroid distance — i.e. the n_splits samples farthest
 *      from the dataset centroid).
 *   3. fold_assignment[init_indices[k]] = k for k in [0, n_splits).
 *   4. Loop: while there are unassigned samples, cycle through folds
 *      0..n_splits-1; for each fold pick the unassigned sample maximising
 *      its minimum distance to the current fold's members. Skip folds that
 *      have reached max_size = ceil(n / n_splits).
 *
 * Tie-breaking: NumPy's argmax / argsort use stable first-occurrence
 * ordering. We follow the same convention by iterating sample indices
 * ascending and using strict > / < comparisons.
 */

#include "spxy_fold.h"

#include <stdlib.h>
#include <string.h>

n4m_split_spxy_fold_state_t* n4m_split_spxy_fold_state_new(int32_t n_splits,
                                                            int32_t use_y) {
    if (n_splits < 2) return NULL;
    n4m_split_spxy_fold_state_t* s =
        (n4m_split_spxy_fold_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->n_splits = n_splits;
    s->use_y    = use_y;
    s->metric = 0;
    return s;
}

void n4m_split_spxy_fold_state_free(n4m_split_spxy_fold_state_t* state) {
    free(state);
}

static n4m_status_t distances_init(const n4m_split_spxy_fold_state_t* s, const double* X,
                                   int64_t rows, int64_t cols_x, const double* Y, int64_t cols_y,
                                   n4m_split_distances_t* d) {
    if (s->use_y != N4M_SPLIT_X_ONLY && Y == NULL) return N4M_ERR_NULL_POINTER;
    return n4m_split_distances_init(d, X, rows, cols_x, s->metric, 1, Y, cols_y, s->use_y);
}

n4m_status_t n4m_split_spxy_holdout(const n4m_split_spxy_fold_state_t* s,
                                    const double* X, int64_t rows, int64_t cols_x,
                                    const double* Y, int64_t cols_y, double fraction,
                                    int32_t* assignment) {
    int64_t train = 0, test = 0;
    n4m_status_t st = n4m_split_compute_train_test_count(rows, fraction, &train, &test);
    if (st != N4M_OK || train < 2) return N4M_ERR_INVALID_ARGUMENT;
    int64_t* indices = (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    if (!indices) return N4M_ERR_OUT_OF_MEMORY;
    n4m_split_distances_t d;
    st = distances_init(s, X, rows, cols_x, Y, cols_y, &d);
    if (st == N4M_OK) {
        st = n4m_split_max_min_selection(&d, train, indices, indices + train);
        n4m_split_distances_free(&d);
    }
    if (st == N4M_OK) {
        for (int64_t i = 0; i < rows; ++i) assignment[indices[i]] = i < train ? 1 : 0;
    }
    free(indices);
    return st;
}

static void assign(n4m_split_set_t* folds, int32_t count, int32_t fold, int64_t sample,
                   int64_t rows, char* assigned, int32_t* fold_assignment) {
    fold_assignment[sample] = fold;
    assigned[sample] = 1;
    n4m_split_set_add(&folds[fold], sample);
    for (int32_t k = 0; k < count; ++k) {
        n4m_split_set_refresh_top(&folds[k], rows, sample / N4M_PACK, assigned);
    }
}

n4m_status_t n4m_split_spxy_fold_assign(const n4m_split_spxy_fold_state_t* s,
                                         const double* X, int64_t rows,
                                         int64_t cols_x,
                                         const double* Y, int64_t cols_y,
                                         int32_t* fold_assignment) {
    if (s == NULL || X == NULL || fold_assignment == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (s->n_splits < 2 || rows < 2 || cols_x < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (s->n_splits > rows) {
        /* Match nirs4all: refuse rather than wrap. */
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int32_t K = s->n_splits;

    n4m_split_distances_t d;
    n4m_status_t st = distances_init(s, X, rows, cols_x, Y, cols_y, &d);
    if (st != N4M_OK) return st;
    double*  centroid   = (double*)calloc((size_t)rows, sizeof(double));
    int64_t* farthest   = (int64_t*)malloc((size_t)K * sizeof(int64_t));
    char*    assigned   = (char*)calloc((size_t)rows, sizeof(char));
    n4m_split_set_t* folds = (n4m_split_set_t*)calloc((size_t)K, sizeof(*folds));
    const int64_t max_size = rows / K + ((rows % K) != 0 ? 1 : 0);
    if (centroid == NULL || farthest == NULL || assigned == NULL || folds == NULL) {
        st = N4M_ERR_OUT_OF_MEMORY;
    }
    for (int32_t k = 0; k < K && st == N4M_OK; ++k) st = n4m_split_set_init(&folds[k], rows, max_size);
    if (st != N4M_OK) goto cleanup;

    /* Initialise fold_assignment to -1. */
    for (int64_t i = 0; i < rows; ++i) fold_assignment[i] = -1;

    /* Step 1: init folds with the K samples farthest from the others on average,
     * from the nearest of them to the farthest, ties by index. */
    double row[N4M_PACK];
    for (int64_t block = 0; block < d.x.count; ++block) {
        const int64_t left = rows - block * N4M_PACK;
        for (int64_t i = 0; i < rows; ++i) {
            n4m_split_block_distances(&d, block, i, row);
            for (int64_t l = 0; l < N4M_PACK && l < left; ++l) centroid[i] += row[l];
        }
    }
    for (int64_t i = 0; i < rows; ++i) centroid[i] /= (double)rows;
    for (int64_t i = 0; i < rows; ++i) {
        int64_t at = i;
        if (i >= K) {
            if (centroid[farthest[0]] > centroid[i]) continue;
            at = K - 1;
            memmove(farthest, farthest + 1, (size_t)at * sizeof(int64_t));
        }
        for (; at > 0 && centroid[farthest[at - 1]] > centroid[i]; --at) {
            farthest[at] = farthest[at - 1];
        }
        farthest[at] = i;
    }
    for (int32_t k = 0; k < K; ++k) assign(folds, K, k, farthest[k], rows, assigned, fold_assignment);

    /* Step 2: cycle through the folds. Each takes the farthest free sample. */
    for (int64_t remaining = rows - K; remaining > 0; ) {
        for (int32_t k = 0; k < K && remaining > 0; ++k) {
            if (folds[k].size >= max_size) continue;
            const int64_t best = n4m_split_set_farthest(&d, &folds[k], assigned);
            if (best < 0) {
                st = N4M_ERR_NUMERICAL_FAILURE;
                goto cleanup;
            }
            assign(folds, K, k, best, rows, assigned, fold_assignment);
            --remaining;
        }
    }

cleanup:
    for (int32_t k = 0; k < K && folds != NULL; ++k) n4m_split_set_free(&folds[k]);
    free(centroid); free(farthest); free(assigned); free(folds);
    n4m_split_distances_free(&d);
    return st;
}

n4m_status_t n4m_split_spxy_fold_extract(const int32_t* fold_assignment,
                                          int64_t rows, int32_t fold_idx,
                                          n4m_split_result_t* out) {
    if (fold_assignment == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || fold_idx < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    int64_t n_test = 0;
    for (int64_t i = 0; i < rows; ++i) {
        if (fold_assignment[i] == fold_idx) ++n_test;
    }
    int64_t n_train = rows - n_test;
    if (n_train < 1 || n_test < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_status_t st = n4m_split_result_alloc(out, n_train, n_test);
    if (st != N4M_OK) return st;
    int64_t ti = 0, te = 0;
    for (int64_t i = 0; i < rows; ++i) {
        if (fold_assignment[i] == fold_idx) {
            out->test_idx[te++] = i;
        } else {
            out->train_idx[ti++] = i;
        }
    }
    return N4M_OK;
}
