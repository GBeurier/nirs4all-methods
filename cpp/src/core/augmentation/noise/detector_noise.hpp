// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Noise of a photodetector, with the linear camera model of EMVA 1288 (release
// 4.0) in electrons. For a channel of transmittance (or reflectance) T:
//   n = Poisson(N0 T + D) + N(0, read^2) + flicker      shot, dark, read, 1/f
//   n = min(max(n, 0), full_well)                       saturation
//   n = round(n / step) step, step = full_well / (2^bits - 1)     quantisation
//   T' = (n - D) / N0
// and T = 10^-A, A' = -log10 T' for absorbance, with n - D kept at one electron
// or more. The flicker is Gaussian with a power spectrum f^-exponent over the
// channels, read in time order (Timmer and Koenig 1995, Astron. Astrophys. 300,
// 707), of period 2p, and `flicker` is its expected rms.
#pragma once

#include <cstdint>

#include "core/common/rng_pcg64.h"
#include "n4m/n4m.h"

namespace n4m::core {

struct DetectorNoise {
    bool absorbance;         // unit of X, else T itself
    double reference;        // N0, electrons for T = 1
    double dark;             // D, electrons
    bool shot;               // false: N0 T + D without the Poisson law
    double read;             // rms electrons
    double flicker;          // rms electrons
    double flicker_exponent;
    double full_well;        // electrons, 0: no limit
    std::int64_t adc_bits;   // 0: no quantisation
};

// Draws the Poisson matrix, then the read noise matrix (both row by row), then
// 2p - 1 normals of flicker for each row. A term of zero size draws nothing.
// Returns the reason of a refusal, or null.
const char* detector_noise(const DetectorNoise& detector,
                           n4m_rng_pcg64* rng,
                           const double* X,
                           std::int64_t rows,
                           std::int64_t cols,
                           double* out);

}  // namespace n4m::core
