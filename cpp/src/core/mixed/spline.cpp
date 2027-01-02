// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "spline.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/common/spd.hpp"

namespace n4m::core::mixed {
Spline::Spline(const Vector& given)
    : knots(given), origin(given.front()), unit((given.back() - given.front()) / 9) {
    const size_t m = knots.size(), w = m - 2;
    for (double& z : knots)
        z = (z - origin) / unit;
    // The three entries of a column of Q.
    auto slope = [&](size_t j) {
        return 1 / (knots[j + 1] - knots[j]);
    };
    auto q = [&](size_t row, size_t c) {
        return row == c       ? slope(c)
               : row == c + 1 ? -slope(c) - slope(c + 1)
               : row == c + 2 ? slope(c + 1)
                              : 0;
    };
    Vector R(w * w), G(w * w), d(w);
    for (size_t i = 0; i < w; ++i) {
        R[i * w + i] = (knots[i + 2] - knots[i]) / 3;
        if (i + 1 < w)
            R[i * w + i + 1] = R[(i + 1) * w + i] = (knots[i + 2] - knots[i + 1]) / 6;
        for (size_t j = i; j < std::min(w, i + 3); ++j)
            for (size_t h = j; h <= i + 2; ++h)
                G[i * w + j] = G[j * w + i] += q(h, i) * q(h, j);
    }
    if (spd::eigen(R.data(), w, d.data()) != N4M_OK || *std::min_element(d.begin(), d.end()) <= 0
        || spd::factor(G.data(), w, w) != w)
        throw std::invalid_argument("the knots of a spline are too close together");
    Vector root(w * w), inner(w * w);
    for (size_t i = 0; i < w; ++i)
        for (size_t h = 0; h < w; ++h)
            for (size_t j = 0; j < w; ++j) {
                const double z = R[i * w + h] * R[j * w + h];
                root[i * w + j] += z * std::sqrt(d[h]);
                inner[i * w + j] += z / std::sqrt(d[h]);
            }
    spd::solve(G.data(), w, w, root.data(), w, w, false);
    spd::solve(G.data(), w, w, root.data(), w, w, true);
    values.resize(m * w);
    bending.resize(m * w);
    for (size_t i = 0; i < m; ++i)
        for (size_t c = i < 2 ? 0 : i - 2; c < std::min(w, i + 1); ++c)
            for (size_t j = 0; j < w; ++j)
                values[i * w + j] += q(i, c) * root[c * w + j];
    std::copy(inner.begin(), inner.end(), bending.begin() + static_cast<std::ptrdiff_t>(w));
}

Vector Spline::at(double x) const {
    const size_t m = knots.size(), w = m - 2;
    const double t = (x - origin) / unit, z = std::clamp(t, knots.front(), knots.back());
    const auto above = std::upper_bound(knots.begin(), knots.end(), z);
    const size_t j = std::clamp<size_t>(static_cast<size_t>(above - knots.begin()), 1, m - 1) - 1;
    const double h = knots[j + 1] - knots[j], b = (z - knots[j]) / h, a = 1 - b;
    const double left = (a * a * a - a) * h * h / 6, right = (b * b * b - b) * h * h / 6;
    Vector out(w);
    for (size_t c = 0; c < w; ++c) {
        const double low = values[j * w + c], high = values[(j + 1) * w + c],
                     from = bending[j * w + c], to = bending[(j + 1) * w + c];
        out[c] = a * low + b * high + left * from + right * to;
        if (t != z)
            out[c] += (t - z) * ((high - low) / h + (t < z ? -1 : 1) * h * (t < z ? to : from) / 6);
    }
    return out;
}
}  // namespace n4m::core::mixed
