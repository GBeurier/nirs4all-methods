/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * LocalMixupAugmenter — pick a neighbor for each sample and mix it in.
 *
 * For each sample i:
 *   1. Find the k nearest other rows by squared Euclidean distance,
 *      breaking distance ties by row index.
 *   2. Draw a uniform integer in [0, k) to pick which neighbor.
 *   3. Draw Beta(alpha, alpha) for lambda.
 *   4. out[i] = lam * X[i] + (1 - lam) * X[neighbor_idx], and the same
 *      mix of the targets when they are given.

 */

#include "local_mixup.h"
#include "mixup.h"

#include <stdlib.h>

#include "core/augmentation/aug_rng_utils.h"
#include "core/augmentation/spectral/spectral_common.h"
#include "core/common/pairwise.h"

struct n4m_aug_local_mixup_state_t {
    double  alpha;
    int32_t k_neighbors;
};

n4m_aug_local_mixup_state_t* n4m_aug_local_mixup_state_new(double alpha,
                                                            int32_t k_neighbors) {
    if (!(alpha > 0.0) || k_neighbors <= 0) {
        return NULL;
    }
    n4m_aug_local_mixup_state_t* s =
        (n4m_aug_local_mixup_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->alpha = alpha;
    s->k_neighbors = k_neighbors;
    return s;
}

void n4m_aug_local_mixup_state_free(n4m_aug_local_mixup_state_t* s) {
    free(s);
}

n4m_status_t n4m_aug_local_mixup_apply_impl(
    const n4m_aug_local_mixup_state_t* state,
    n4m_rng_pcg64* rng,
    const double* X, int64_t rows, int64_t cols,
    const double* Y, int64_t y_cols,
    double* out, double* out_y, int64_t* out_partner, double* out_weight) {
    if (state == NULL || rng == NULL || X == NULL || out == NULL ||
        (Y != NULL && out_y == NULL)) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0 || (Y != NULL && y_cols < 0)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }
    const int32_t k = state->k_neighbors;
    if ((int64_t)k + 1 > rows) {
        /* Not enough rows to provide k distinct non-self neighbors. */
        return N4M_ERR_INVALID_ARGUMENT;
    }

    /* Distances from N4M_PACK rows to all of them and the k nearest rows of one; the drawn
     * neighbour and weight of every row. */
    n4m_packed_rows_t packed = {0};
    n4m_status_t st = n4m_pack_rows(X, rows, cols, &packed);
    double*  dist    = (double*)malloc(N4M_PACK * (size_t)rows * sizeof(double));
    double*  smallest = (double*)malloc((size_t)k * sizeof(double));
    int64_t* idx     = (int64_t*)malloc((size_t)k * sizeof(int64_t));
    int64_t* partner = out_partner != NULL ? out_partner : (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    double* lam = out_weight != NULL ? out_weight : (double*)malloc((size_t)rows * sizeof(double));
    if (st != N4M_OK || dist == NULL || smallest == NULL || idx == NULL || partner == NULL ||
        lam == NULL) {
        n4m_packed_rows_free(&packed);
        free(dist);
        free(smallest);
        free(idx);
        if (out_partner == NULL) free(partner);
        if (out_weight == NULL) free(lam);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    n4m_aug_randint_state_t randint_state;
    n4m_aug_randint_state_reset(&randint_state, rng);

    for (int64_t i = 0; i < rows; ++i) {
        const int64_t at = i % N4M_PACK;
        if (at == 0) {
            n4m_squared_distances(&packed, X + (size_t)i * (size_t)cols,
                                  rows - i < N4M_PACK ? rows - i : N4M_PACK, dist);
        }
        n4m_smallest(dist + at * rows, rows, i, k, smallest, idx);

        const int64_t pick = n4m_aug_randint(&randint_state, 0, k);
        partner[i] = idx[pick];
        lam[i] = n4m_aug_rng_beta(rng, state->alpha, state->alpha);
    }

    st = n4m_aug_mix_rows(X, rows, cols, partner, lam, out);
    if (st == N4M_OK && Y != NULL && y_cols > 0) {
        st = n4m_aug_mix_rows(Y, rows, y_cols, partner, lam, out_y);
    }
    n4m_packed_rows_free(&packed);
    free(dist);
    free(smallest);
    free(idx);
    if (out_partner == NULL) free(partner);
    if (out_weight == NULL) free(lam);
    return st;
}
