/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * GaussianAdditiveNoise — Phase 15 augmenter (n4m_aug_gaussian_noise_*).
 *
 * Adds per-sample std-scaled Gaussian noise:
 *
 *     stds[i] = std(X[i, :])                # biased estimator, ddof=0
 *     noise[i, j] = N_ij * stds[i] * sigma  # N_ij ~ N(0,1)
 *     out  = X + noise
 *
 * The `N_ij` matrix is drawn from a single
 * `n4m_pcg64_engine_standard_normal_fill(n_samples * n_features)` call so the
 * draw order is deterministic and matches the Python reference exactly.
 *
 * Mirrors the `variation_scope="sample"` default of
 * `nirs4all.operators.augmentation.spectral.GaussianAdditiveNoise`.
 * `smoothing_kernel_width` is fixed at 1 (no kernel smoothing) — the kernel
 * variant is deferred to a follow-up phase.
 *
 * Draw records (the `draws` fit input, see core/common/draws.h), in order:
 *   0  gaussian_noise.normal   normal(0, 1, rows * cols), row-major
 *      (= `rng.normal(0, 1, size=X.shape)` of the Python operator).
 */
#ifndef N4M_CORE_AUG_NOISE_GAUSSIAN_NOISE_H
#define N4M_CORE_AUG_NOISE_GAUSSIAN_NOISE_H

#include <stdint.h>

#include "n4m/n4m.h"
#include "core/common/draws.h"
#include "core/common/rng_pcg64.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_aug_gaussian_noise_state_t n4m_aug_gaussian_noise_state_t;

n4m_aug_gaussian_noise_state_t* n4m_aug_gaussian_noise_state_new(
    n4m_rng_pcg64* rng, double sigma);

void n4m_aug_gaussian_noise_state_free(n4m_aug_gaussian_noise_state_t* state);

/* The augmentation on one draw source: out = X + N * std_row * sigma. */
n4m_status_t n4m_aug_gaussian_noise_run(
    n4m_draws* draws, double sigma, int batch, double width,
    const double* X, int64_t rows, int64_t cols, double* out);

n4m_status_t n4m_aug_gaussian_noise_state_apply(
    n4m_aug_gaussian_noise_state_t* state,
    const double* X, int64_t rows, int64_t cols, double* out);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_AUG_NOISE_GAUSSIAN_NOISE_H */
