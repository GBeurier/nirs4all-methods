// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Exponent-managed centring shared by the statistics kernels: exact
// power-of-two rescaling and translation-stable centring, so a scale is
// always chosen from centred variation, never from raw magnitudes.
#ifndef N4M_CORE_COMMON_CENTRING_HPP
#define N4M_CORE_COMMON_CENTRING_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace n4m::core {

// Exponent e of a power of two bounding max|v|: max|v| * 2^-e in [1/2, 1).
// 0 when every value is zero.
inline int bounding_exponent(const std::vector<double>& values) noexcept {
    double largest = 0.0;
    for (double v : values) largest = std::max(largest, std::abs(v));
    int exponent = 0;
    if (largest > 0.0) std::frexp(largest, &exponent);
    return exponent;
}

// In-place centering without cancellation of a large common offset: shift
// by the first value (exact for nearby values), subtract the mean, then the
// residual mean.
inline void center_in_place(std::vector<double>& v) noexcept {
    if (v.empty()) return;
    const double origin = v[0];
    double mean = 0.0;
    for (double& x : v) {
        x -= origin;
        mean += x;
    }
    mean /= static_cast<double>(v.size());
    double residual = 0.0;
    for (double& x : v) {
        x -= mean;
        residual += x;
    }
    residual /= static_cast<double>(v.size());
    for (double& x : v) x -= residual;
}

// Frobenius norm of the rounding error in the columns e = (x - mean) / scale (no
// scale: 1) after `steps` operations. The stored x carry eps |x|, which centring
// uncovers when the mean is much larger than the spread. A column that varies by less
// than sqrt(eps) of its mean counts for that share: it must not hide the others.
inline double rounding_error(const std::vector<double>& e, const std::vector<double>& mean,
                             const std::vector<double>& scale, std::size_t steps) noexcept {
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const std::size_t cols = mean.size(), rows = cols > 0 ? e.size() / cols : 0;
    double total = 0.0, raw = 0.0;
    for (std::size_t c = 0; c < cols; ++c) {
        double ss = 0.0;
        for (std::size_t r = 0; r < rows; ++r) ss += e[r * cols + c] * e[r * cols + c];
        const double m = scale.empty() ? mean[c] : mean[c] / scale[c];
        total += ss;
        raw += std::min(static_cast<double>(rows) * m * m, ss / eps);
    }
    return eps * (static_cast<double>(steps) * std::sqrt(total) + 2.0 * std::sqrt(raw));
}

}  // namespace n4m::core

#endif  // N4M_CORE_COMMON_CENTRING_HPP
