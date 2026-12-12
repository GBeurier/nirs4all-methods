/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for the MixupAugmenter — within-batch convex combination
 * of pairs of spectra weighted by a Beta(alpha, alpha) random variable.
 *
 * Reference: nirs4all.operators.augmentation.spectral.MixupAugmenter.
 *
 * Algorithm (matches numpy reference exactly when the same PCG64 stream is
 * supplied):
 *
 *   indices = rng.permutation(n_samples)           # shuffled row indices
 *   lam     = rng.beta(alpha, alpha, size=(n_samples, 1))
 *   out[i]  = lam[i] * X[i] + (1 - lam[i]) * X[indices[i]]
 *   out_y[i] = lam[i] * Y[i] + (1 - lam[i]) * Y[indices[i]]   (when Y is given)
 *
 * MixupAugmenter combines TWO samples within the same batch — the output
 * has the same number of rows as the input, and every output row is a
 * convex combination of two source rows from X.
 *
 * The RNG handle is supplied by the caller; the augmenter does not own it.
 * RNG draws advance the supplied stream so consecutive _apply calls produce
 * independent shuffles and lam vectors.
 */
#ifndef N4M_CORE_AUG_MIXUP_H
#define N4M_CORE_AUG_MIXUP_H

#include "n4m/n4m.h"

#include "core/common/draws.h"
#include "core/common/rng_pcg64.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_aug_mixup_state_t n4m_aug_mixup_state_t;

n4m_aug_mixup_state_t* n4m_aug_mixup_state_new(double alpha);
void                   n4m_aug_mixup_state_free(n4m_aug_mixup_state_t* state);

/* Y (rows x y_cols, row-major) is optional: with Y == NULL, y_cols and out_y
 * are ignored. The same draw mixes X and Y; out may alias X, out_y may alias
 * Y. Optional partner and weight buffers receive one entry per row. */
n4m_status_t n4m_aug_mixup_apply_impl(const n4m_aug_mixup_state_t* state,
                                      n4m_rng_pcg64* rng,
                                      const double* X, int64_t rows, int64_t cols,
                                      const double* Y, int64_t y_cols,
                                      double* out, double* out_y,
                                      int64_t* out_partner, double* out_weight);

/* Per-row draws: partner permutation then rows beta weights.
 * Per-batch draws: one beta weight then the partner permutation. */
n4m_status_t n4m_aug_mixup_run(n4m_draws* draws, n4m_rng_pcg64* rng,
                              double alpha, int per_batch,
                              const double* X, int64_t rows, int64_t cols,
                              const double* Y, int64_t y_cols,
                              double* out, double* out_y,
                              int64_t* out_partner, double* out_weight);

/* dst[i] = lam[i] * src[i] + (1 - lam[i]) * src[partner[i]] over row-major
 * rows x cols; dst may alias src. */
n4m_status_t n4m_aug_mix_rows(const double* src, int64_t rows, int64_t cols,
                              const int64_t* partner, const double* lam, double* dst);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_AUG_MIXUP_H */
