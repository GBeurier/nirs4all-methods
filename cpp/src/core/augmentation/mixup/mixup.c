/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * MixupAugmenter — within-batch convex combination of pairs of spectra.
 *
 * For an input X of shape (n_samples, n_features) the algorithm draws:
 *   indices : permutation of [0, n_samples)         via Fisher-Yates
 *   lam[i]  : Beta(alpha, alpha) for i in [0, n_samples)
 * and writes
 *   out[i]  = lam[i] * X[i] + (1 - lam[i]) * X[indices[i]]
 *
 * The output has the SAME shape as the input — every output row is a mix
 * of two input rows from the same batch. Targets given with X are mixed
 * with the same partners and weights.
 */

#include "mixup.h"

#include <stdlib.h>
#include <string.h>

#include "core/augmentation/aug_rng_utils.h"
#include "core/augmentation/spectral/spectral_common.h"

struct n4m_aug_mixup_state_t {
    double alpha;
};

n4m_aug_mixup_state_t* n4m_aug_mixup_state_new(double alpha) {
    if (!(alpha > 0.0)) {
        return NULL;
    }
    n4m_aug_mixup_state_t* s =
        (n4m_aug_mixup_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->alpha = alpha;
    return s;
}

void n4m_aug_mixup_state_free(n4m_aug_mixup_state_t* s) {
    free(s);
}

static uint32_t mixup_next_uint32(n4m_aug_randint_state_t* state) {
    if (state->buf_has_high) {
        state->buf_has_high = 0;
        return (uint32_t)(state->buf_value >> 32);
    }
    state->buf_value = n4m_pcg64_engine_next_uint64(state->rng);
    state->buf_has_high = 1;
    return (uint32_t)(state->buf_value & 0xFFFFFFFFu);
}

static int64_t mixup_permutation_index(n4m_aug_randint_state_t* state,
                                       int64_t high) {
    uint32_t mask = (uint32_t)(high - 1);
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    for (;;) {
        const uint32_t r = mixup_next_uint32(state) & mask;
        if ((int64_t)r < high) {
            return (int64_t)r;
        }
    }
}

n4m_status_t n4m_aug_mix_rows(const double* src, int64_t rows, int64_t cols,
                              const int64_t* partner, const double* lam, double* dst) {
    /* Stage through a buffer when dst aliases src: later rows read partners
     * that earlier rows would have overwritten. */
    double* staged = dst;
    if (dst == src) {
        staged = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
        if (staged == NULL) {
            return N4M_ERR_OUT_OF_MEMORY;
        }
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double l = lam[i];
        const double cl = 1.0 - l;
        const double* a = src + (size_t)i * (size_t)cols;
        const double* b = src + (size_t)partner[i] * (size_t)cols;
        double*       o = staged + (size_t)i * (size_t)cols;
        for (int64_t j = 0; j < cols; ++j) {
            o[j] = l * a[j] + cl * b[j];
        }
    }
    if (staged != dst) {
        memcpy(dst, staged, (size_t)rows * (size_t)cols * sizeof(double));
        free(staged);
    }
    return N4M_OK;
}

n4m_status_t n4m_aug_mixup_apply_impl(const n4m_aug_mixup_state_t* state,
                                      n4m_rng_pcg64* rng,
                                      const double* X, int64_t rows, int64_t cols,
                                      const double* Y, int64_t y_cols,
                                      double* out, double* out_y,
                                      int64_t* out_partner, double* out_weight) {
    if (state == NULL || rng == NULL) return N4M_ERR_NULL_POINTER;
    n4m_draws draws;
    n4m_draws_init_pcg64_borrowed(&draws, rng);
    return n4m_aug_mixup_run(&draws, rng, state->alpha, 0, X, rows, cols, Y, y_cols, out,
                            out_y, out_partner, out_weight);
}

n4m_status_t n4m_aug_mixup_run(n4m_draws* draws, n4m_rng_pcg64* rng,
                              double alpha, int per_batch,
                              const double* X, int64_t rows, int64_t cols,
                              const double* Y, int64_t y_cols,
                              double* out, double* out_y,
                              int64_t* out_partner, double* out_weight) {
    if (draws == NULL || rng == NULL || X == NULL || out == NULL ||
        (Y != NULL && out_y == NULL)) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!(alpha > 0.0) || rows < 0 || cols < 0 || (Y != NULL && y_cols < 0)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }

    int64_t* indices = out_partner != NULL ? out_partner : (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    double* lam = out_weight != NULL ? out_weight : (double*)malloc((size_t)rows * sizeof(double));
    if (indices == NULL || lam == NULL) {
        if (out_partner == NULL) free(indices);
        if (out_weight == NULL) free(lam);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    n4m_status_t st = N4M_OK;
    if (per_batch) {
        st = n4m_draws_beta(draws, "mixup.beta", alpha, alpha, lam, 1);
        if (st == N4M_OK) {
            for (int64_t i = 1; i < rows; ++i) lam[i] = lam[0];
        }
    }
    if (st == N4M_OK && n4m_draws_is_external(draws)) {
        st = n4m_draws_permutation(draws, "mixup.partners", rows, indices);
    } else if (st == N4M_OK) {
        /* Retain the seeded shuffle's private half-word cache. */
        for (int64_t i = 0; i < rows; ++i) indices[i] = i;
        n4m_aug_randint_state_t randint_state;
        n4m_aug_randint_state_reset(&randint_state, rng);
        for (int64_t i = rows - 1; i > 0; --i) {
            const int64_t j = mixup_permutation_index(&randint_state, i + 1);
            const int64_t tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }
    }
    if (st == N4M_OK && !per_batch)
        st = n4m_draws_beta(draws, "mixup.beta", alpha, alpha, lam, (size_t)rows);
    if (st == N4M_OK) st = n4m_aug_mix_rows(X, rows, cols, indices, lam, out);
    if (st == N4M_OK && Y != NULL && y_cols > 0) {
        st = n4m_aug_mix_rows(Y, rows, y_cols, indices, lam, out_y);
    }
    if (out_partner == NULL) free(indices);
    if (out_weight == NULL) free(lam);
    return st;
}
