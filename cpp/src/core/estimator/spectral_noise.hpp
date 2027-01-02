// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace n4m::estimator {
inline double quantile(std::vector<double> x, double q) {
    const double at = static_cast<double>(x.size() - 1) * q;
    const auto lo = static_cast<std::size_t>(std::floor(at));
    const auto hi = static_cast<std::size_t>(std::ceil(at));
    auto pivot = x.begin() + static_cast<std::ptrdiff_t>(hi);
    std::nth_element(x.begin(), pivot, x.end());
    if (lo != hi)
        x[lo] = *std::max_element(x.begin(), pivot);
    return x[lo] * (1.0 - (at - static_cast<double>(lo))) + x[hi] * (at - static_cast<double>(lo));
}

inline double noise_sigma(std::vector<double>& second) {
    const double center = quantile(second, .5);
    for (double& v : second)
        v = std::abs(v - center);
    return quantile(second, .5) * 1.4826 / std::sqrt(6.0);
}
}  // namespace n4m::estimator
