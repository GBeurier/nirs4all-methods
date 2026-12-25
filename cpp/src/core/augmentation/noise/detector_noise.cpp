// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/augmentation/noise/detector_noise.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "core/augmentation/aug_rng_utils.h"

namespace n4m::core {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Adds to every row of n the first p points of
//   sum_k s_k (a_k cos(2 pi j k / 2p) + b_k sin(2 pi j k / 2p)), k = 1..p,
// s_k^2 proportional to k^-exponent with sum rms^2, a_k and b_k standard normal
// (drawn a_1, b_1, a_2, ...; the last frequency has no sine).
void add_flicker(double rms, double exponent, n4m_rng_pcg64* rng, std::size_t rows, std::size_t p,
                 double* n) {
    std::vector<double> size(p), cosine(2 * p), sine(2 * p), draws(2 * p - 1);
    double power = 0.0;
    for (std::size_t k = 0; k < p; ++k) {
        size[k] = std::pow(static_cast<double>(k + 1), -0.5 * exponent);
        power += size[k] * size[k];
    }
    for (double& s : size) s *= rms / std::sqrt(power);
    for (std::size_t m = 0; m < 2 * p; ++m) {
        const double angle = kPi * static_cast<double>(m) / static_cast<double>(p);
        cosine[m] = std::cos(angle);
        sine[m] = std::sin(angle);
    }
    for (std::size_t i = 0; i < rows; ++i) {
        n4m_pcg64_engine_standard_normal_fill(rng, draws.data(), draws.size());
        for (std::size_t j = 0; j < p; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0, m = j; k < p; ++k, m = (m + j) % (2 * p))
                sum += size[k] * (draws[2 * k] * cosine[m] +
                                  (k + 1 < p ? draws[2 * k + 1] * sine[m] : 0.0));
            n[i * p + j] += sum;
        }
    }
}

}  // namespace

const char* detector_noise(const DetectorNoise& detector,
                           n4m_rng_pcg64* rng,
                           const double* X,
                           std::int64_t rows,
                           std::int64_t cols,
                           double* out) {
    constexpr double kMostElectrons = 1e15;  // beyond it a double skips integers
    const auto p = static_cast<std::size_t>(cols);
    const std::size_t size = static_cast<std::size_t>(rows) * p;
    if (detector.adc_bits > 0 && !(detector.full_well > 0.0))
        return "adc_bits needs full_well, the range of the converter";
    for (std::size_t i = 0; i < size; ++i) {
        const double light = detector.absorbance ? std::pow(10.0, -X[i]) : X[i];
        out[i] = detector.reference * light + detector.dark;
        if (!(light >= 0.0) || !(out[i] <= kMostElectrons))
            return "X must give between 0 and 1e15 electrons in every channel";
    }
    if (detector.shot)
        for (std::size_t i = 0; i < size; ++i) out[i] = n4m_aug_rng_poisson(rng, out[i]);
    if (detector.read > 0.0)
        for (std::size_t i = 0; i < size; ++i)
            out[i] += detector.read * n4m_aug_rng_standard_normal(rng);
    if (detector.flicker > 0.0)
        add_flicker(detector.flicker, detector.flicker_exponent, rng,
                    static_cast<std::size_t>(rows), p, out);
    const double step = detector.adc_bits > 0
                            ? detector.full_well /
                                  (std::ldexp(1.0, static_cast<int>(detector.adc_bits)) - 1.0)
                            : 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        double n = out[i];
        if (detector.full_well > 0.0) n = std::min(std::max(n, 0.0), detector.full_well);
        if (step > 0.0) n = std::nearbyint(n / step) * step;
        n -= detector.dark;
        out[i] = detector.absorbance ? -std::log10(std::max(n, 1.0) / detector.reference)
                                     : n / detector.reference;
    }
    return nullptr;
}

}  // namespace n4m::core
