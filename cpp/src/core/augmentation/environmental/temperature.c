/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * TemperatureAugmenter — region-specific NIR temperature effects.
 *
 * The six TEMPERATURE_REGION_PARAMS literal-based regions are encoded as
 * (wl_min, wl_max, shift_per_degree, intensity_per_degree,
 *  broadening_per_degree) tuples baked into this implementation.
 */

#include "temperature.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/augmentation/aug_rng_utils.h"
#include "core/augmentation/environmental/aug_interp.h"

/* TEMPERATURE_REGION_PARAMS — must match nirs4all.environmental in name
 * order (Python insertion-ordered dict iteration). */
typedef struct region_params {
    double wl_min;
    double wl_max;
    double shift_per_degree;
    double intensity_per_degree;
    double broadening_per_degree;
} region_params;

static const region_params kTempRegions[6] = {
    /* oh_1st_overtone */    {1400.0, 1520.0, -0.30, -0.002,  0.001},
    /* oh_combination */     {1900.0, 2000.0, -0.40, -0.003,  0.0012},
    /* ch_1st_overtone */    {1650.0, 1780.0, -0.05, -0.0005, 0.0008},
    /* nh_1st_overtone */    {1490.0, 1560.0, -0.20, -0.0015, 0.001},
    /* water_free */         {1380.0, 1420.0, -0.10,  0.003,  0.0008},
    /* water_bound */        {1440.0, 1500.0, -0.35, -0.004,  0.0015},
};

struct n4m_aug_temperature_state_t {
    double  temperature_delta;
    int     use_temp_range;
    double  temp_low;
    double  temp_high;
    int     enable_shift;
    int     enable_intensity;
    int     enable_broadening;
    int     region_specific;
};

n4m_aug_temperature_state_t* n4m_aug_temperature_state_new(
    double temperature_delta,
    int   use_temp_range, double temp_low, double temp_high,
    int   enable_shift, int enable_intensity, int enable_broadening,
    int   region_specific) {
    if (use_temp_range && temp_high < temp_low) {
        return NULL;
    }
    n4m_aug_temperature_state_t* s =
        (n4m_aug_temperature_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->temperature_delta = temperature_delta;
    s->use_temp_range    = use_temp_range ? 1 : 0;
    s->temp_low          = temp_low;
    s->temp_high         = temp_high;
    s->enable_shift      = enable_shift ? 1 : 0;
    s->enable_intensity  = enable_intensity ? 1 : 0;
    s->enable_broadening = enable_broadening ? 1 : 0;
    s->region_specific   = region_specific ? 1 : 0;
    return s;
}

void n4m_aug_temperature_state_free(n4m_aug_temperature_state_t* state) {
    free(state);
}

/* Effects per degree at each channel. The variance added by the broadening for
 * dt > 0 is var1 * dt + var2 * dt^2, in squared axis units: a band that is
 * sigma wide becomes (1 + b dt) sigma wide. The region is taken as the band
 * centre plus or minus two sigma. */
typedef struct temperature_fields {
    double* shift;
    double* intensity;
    double* var1;
    double* var2;
} temperature_fields;

static double band_variance(const region_params* p) {
    const double sigma = (p->wl_max - p->wl_min) / 4.0;
    return sigma * sigma;
}

static void region_fields(const double* wl, int64_t cols, temperature_fields f) {
    const double k = 10.0 / 20.0;  /* edges of the regions, per nm */
    for (int64_t j = 0; j < cols; ++j) {
        double total = 0.0, shift = 0.0, intensity = 0.0, var1 = 0.0, var2 = 0.0;
        for (int r = 0; r < 6; ++r) {
            const region_params* p = &kTempRegions[r];
            const double w = 1.0 / (1.0 + exp(-k * (wl[j] - p->wl_min)))
                           / (1.0 + exp( k * (wl[j] - p->wl_max)));
            const double b = p->broadening_per_degree;
            total     += w;
            shift     += w * p->shift_per_degree;
            intensity += w * p->intensity_per_degree;
            var1      += w * 2.0 * b * band_variance(p);
            var2      += w * b * b * band_variance(p);
        }
        /* Regions overlap: average their effects there. */
        if (total < 1.0) total = 1.0;
        f.shift[j]     = shift / total;
        f.intensity[j] = intensity / total;
        f.var1[j]      = var1 / total;
        f.var2[j]      = var2 / total;
    }
}

static void uniform_fields(int64_t cols, temperature_fields f) {
    double shift = 0.0, intensity = 0.0, var1 = 0.0, var2 = 0.0;
    for (int r = 0; r < 6; ++r) {
        const region_params* p = &kTempRegions[r];
        const double b = p->broadening_per_degree;
        shift     += p->shift_per_degree / 6.0;
        intensity += p->intensity_per_degree / 6.0;
        var1      += 2.0 * b * band_variance(p) / 6.0;
        var2      += b * b * band_variance(p) / 6.0;
    }
    for (int64_t j = 0; j < cols; ++j) {
        f.shift[j] = shift;
        f.intensity[j] = intensity;
        f.var1[j] = var1;
        f.var2[j] = var2;
    }
}

/* row[j], the row being mirrored at its ends. */
static double mirrored(const double* row, int64_t cols, int64_t j) {
    const int64_t period = 2 * cols;
    j %= period;
    if (j < 0) j += period;
    return row[j < cols ? j : period - 1 - j];
}

/* Gaussian average of the variance `var`, in squared channels, around channel
 * j. A sampled Gaussian is too narrow below about 0.6 channels: three points
 * with the exact variance replace it. */
static double blurred(const double* row, int64_t cols, int64_t j, double var) {
    if (var < 0.4) {
        return (1.0 - var) * row[j] + 0.5 * var * (mirrored(row, cols, j - 1) +
                                                   mirrored(row, cols, j + 1));
    }
    const int64_t radius = (int64_t)(4.0 * sqrt(var) + 0.5);
    double sum = row[j], total = 1.0;
    for (int64_t d = 1; d <= radius; ++d) {
        const double w = exp(-0.5 * (double)(d * d) / var);
        sum   += w * (mirrored(row, cols, j - d) + mirrored(row, cols, j + d));
        total += 2.0 * w;
    }
    return sum / total;
}

n4m_status_t n4m_aug_temperature_apply_impl(
    const n4m_aug_temperature_state_t* state,
    n4m_rng_pcg64* rng,
    const double* X, int64_t rows, int64_t cols,
    const double* wavelengths,
    double* out) {
    if (state == NULL || rng == NULL || X == NULL || out == NULL
        || wavelengths == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }

    /* Draw per-sample delta_t. */
    double* deltas = (double*)malloc((size_t)rows * sizeof(double));
    double* buffer = (double*)malloc(6 * (size_t)cols * sizeof(double));
    if (deltas == NULL || buffer == NULL) {
        free(deltas); free(buffer);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    if (state->use_temp_range) {
        n4m_aug_rng_uniform_fill(rng, state->temp_low, state->temp_high,
                                 deltas, (size_t)rows);
    } else {
        for (int64_t i = 0; i < rows; ++i) deltas[i] = state->temperature_delta;
    }

    const temperature_fields f = {buffer, buffer + cols, buffer + 2 * cols,
                                  buffer + 3 * cols};
    double* at  = buffer + 4 * cols;
    double* tmp = buffer + 5 * cols;
    if (state->region_specific) {
        region_fields(wavelengths, cols, f);
    } else {
        uniform_fields(cols, f);
    }

    for (int64_t i = 0; i < rows; ++i) {
        const double dt = deltas[i];
        const double* xrow = X + (size_t)i * (size_t)cols;
        double* row = out + (size_t)i * (size_t)cols;
        if (state->enable_shift) {
            /* The value at a channel comes from where its band was before. */
            for (int64_t j = 0; j < cols; ++j) at[j] = wavelengths[j] - dt * f.shift[j];
            n4m_aug_np_interp(at, cols, wavelengths, xrow, cols, tmp);
        } else {
            memcpy(tmp, xrow, (size_t)cols * sizeof(double));
        }
        if (state->enable_intensity) {
            for (int64_t j = 0; j < cols; ++j) tmp[j] *= 1.0 + dt * f.intensity[j];
        }
        if (state->enable_broadening && dt > 0.0 && cols > 1) {
            for (int64_t j = 0; j < cols; ++j) {
                const int64_t lo = j > 0 ? j - 1 : 0, hi = j + 1 < cols ? j + 1 : j;
                const double step = (wavelengths[hi] - wavelengths[lo]) / (double)(hi - lo);
                row[j] = blurred(tmp, cols, j, dt * (f.var1[j] + dt * f.var2[j]) / (step * step));
            }
        } else {
            memcpy(row, tmp, (size_t)cols * sizeof(double));
        }
    }

    free(deltas);
    free(buffer);
    return N4M_OK;
}
