// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

// Powers of two that bring working data near 1, so that the guards of a fit do not
// depend on the units of the data. The scaling is exact.
namespace n4m::core::detail {

inline void scale_by_power_of_two(std::vector<double>& values, int e) noexcept {
    if (e == 0) return;
    if (e >= -1022 && e <= 1023) {
        const double power = std::ldexp(1.0, e);
        for (double& v : values) v *= power;
    } else {
        for (double& v : values) v = std::ldexp(v, e);
    }
}

// Rescales `values` by the exact power of two that puts their largest |value|
// in [1, 2) and returns the exponent removed (0 for an all-zero array).
inline int scale_to_unit_magnitude(std::vector<double>& values) noexcept {
    // Eight running maxima, so that the loop is vectorized.
    std::array<double, 8> maxima{};
    std::size_t i = 0;
    for (; i + maxima.size() <= values.size(); i += maxima.size()) {
        for (std::size_t k = 0; k < maxima.size(); ++k) {
            const double magnitude = std::fabs(values[i + k]);
            maxima[k] = maxima[k] < magnitude ? magnitude : maxima[k];
        }
    }
    double largest = *std::max_element(maxima.begin(), maxima.end());
    for (; i < values.size(); ++i) largest = std::max(largest, std::fabs(values[i]));
    if (!(largest > 0.0) || !std::isfinite(largest)) return 0;
    const int e = std::ilogb(largest);
    scale_by_power_of_two(values, -e);
    return e;
}

// The power of two nearest to the root of a mean square. 1 for a zero mean square.
inline double nearest_power_of_two(double mean_square) noexcept {
    if (!(mean_square > 0.0) || !std::isfinite(mean_square)) return 1.0;
    return std::ldexp(1.0, static_cast<int>(std::lround(0.5 * std::log2(mean_square))));
}

}  // namespace n4m::core::detail
