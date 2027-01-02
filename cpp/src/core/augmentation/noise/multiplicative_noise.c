/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * MultiplicativeNoise — reference implementation.
 *
 * Draws one Gaussian sample per row, scales by `sigma_gain`, and broadcasts
 * the resulting per-sample factor across the row:
 *
 *     standard_normal_fill(rng, eps, n_samples)
 *     out[i, j] = X[i, j] * (1 + sigma_gain * eps[i])
 */

#include "multiplicative_noise.h"

#include <stdlib.h>

struct n4m_aug_multiplicative_noise_state_t {
    n4m_rng_pcg64* rng;   /* borrowed; not owned. */
    double sigma_gain;
};

n4m_aug_multiplicative_noise_state_t* n4m_aug_multiplicative_noise_state_new(
    n4m_rng_pcg64* rng, double sigma_gain) {
    n4m_aug_multiplicative_noise_state_t* s =
        (n4m_aug_multiplicative_noise_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->rng        = rng;
    s->sigma_gain = sigma_gain;
    return s;
}

void n4m_aug_multiplicative_noise_state_free(
    n4m_aug_multiplicative_noise_state_t* state) {
    free(state);
}

n4m_status_t n4m_aug_multiplicative_noise_state_apply(
    n4m_aug_multiplicative_noise_state_t* state,
    const double* X, int64_t rows, int64_t cols, double* out) {
    if (state == NULL || state->rng == NULL) return N4M_ERR_NULL_POINTER;
    n4m_draws draws;
    n4m_draws_init_pcg64_borrowed(&draws, state->rng);
    return n4m_aug_multiplicative_noise_run(&draws, state->sigma_gain, 0, 0, X, rows, cols, out);
}

n4m_status_t n4m_aug_multiplicative_noise_run(
    n4m_draws* draws, double sigma_gain, int batch, int per_channel,
    const double* X, int64_t rows, int64_t cols, double* out) {
    if (draws == NULL || X == NULL || out == NULL)             return N4M_ERR_NULL_POINTER;
    if (rows < 0 || cols < 0)                 return N4M_ERR_INVALID_ARGUMENT;
    if (rows == 0 || cols == 0)               return N4M_OK;

    const size_t stride = per_channel ? (size_t)cols : 1u;
    const size_t count = stride * (batch ? 1u : (size_t)rows);
    double* eps = (double*)malloc(count * sizeof(double));
    if (eps == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const n4m_status_t status =
        n4m_draws_normal(draws, "multiplicative_noise.normal", 0.0, 1.0, eps, count);
    if (status != N4M_OK) {
        free(eps);
        return status;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const size_t start = batch ? 0u : (size_t)i * stride;
        const size_t off = (size_t)i * (size_t)cols;
        if (per_channel) {
            for (size_t j = 0; j < (size_t)cols; ++j)
                out[off + j] = X[off + j] * (1.0 + sigma_gain * eps[start + j]);
        } else {
            const double gain = 1.0 + sigma_gain * eps[start];
            for (size_t j = 0; j < (size_t)cols; ++j)
                out[off + j] = X[off + j] * gain;
        }
    }

    free(eps);
    return N4M_OK;
}
