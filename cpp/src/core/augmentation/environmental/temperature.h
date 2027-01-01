/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for TemperatureAugmenter — region-specific NIR
 * temperature-induced spectral effects.
 *
 *
 * Six O-H / C-H / N-H / water regions each have a (shift, intensity,
 * broadening) coefficient. For each sample:
 *   delta_t = uniform[temperature_low, temperature_high] (if range set)
 *             else fixed temperature_delta
 *   weights of a region = sigmoid_window(wl, wl_min, wl_max, edge_width=20);
 *     where regions overlap their coefficients are averaged
 *   if enable_shift:     row = np.interp(wl - delta_t*shift, wl, row)
 *   if enable_intensity: row = row * (1 + delta_t*intensity)
 *   if enable_broadening and delta_t > 0: local Gaussian average that makes a
 *     band of sigma = (wl_max - wl_min)/4 (1 + delta_t*broadening) times as wide
 *
 * Mode `region_specific = 0` applies the average (shift, intensity,
 * broadening) coefficients uniformly across all wavelengths instead.
 */
#ifndef N4M_CORE_AUG_TEMPERATURE_H
#define N4M_CORE_AUG_TEMPERATURE_H

#include "n4m/n4m.h"

#include "core/common/rng_pcg64.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_aug_temperature_state_t n4m_aug_temperature_state_t;

n4m_aug_temperature_state_t* n4m_aug_temperature_state_new(
    double temperature_delta,
    int   use_temp_range, double temp_low, double temp_high,
    int   enable_shift, int enable_intensity, int enable_broadening,
    int   region_specific);
void n4m_aug_temperature_state_free(n4m_aug_temperature_state_t* state);

n4m_status_t n4m_aug_temperature_apply_impl(
    const n4m_aug_temperature_state_t* state,
    n4m_rng_pcg64* rng,
    const double* X, int64_t rows, int64_t cols,
    const double* wavelengths,    /* must be non-NULL */
    double* out);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_AUG_TEMPERATURE_H */
