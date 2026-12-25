// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/preprocessing/signal_conversion/attenuated_total_reflection.hpp"

#include <algorithm>
#include <cmath>

namespace n4m::core {

bool atr_factors(const AtrGeometry& g,
                 const std::vector<double>& wavelengths,
                 std::vector<double>& factors) {
    constexpr double kPi = 3.14159265358979323846;
    const auto positive = [](const std::vector<double>& values) {
        return std::all_of(values.begin(), values.end(),
                           [](double v) { return v > 0.0 && std::isfinite(v); });
    };
    if (!positive(wavelengths) ||
        !positive({g.crystal_index, g.sample_index, g.reflections, g.path_length, g.angle}) ||
        g.angle >= 90.0)
        return false;
    const double n21 = g.sample_index / g.crystal_index, n2 = n21 * n21;
    const double sine = std::sin(g.angle * kPi / 180.0), s2 = sine * sine;
    if (!(n21 < 1.0) || !(s2 > n2)) return false;
    // d_e over the wavelength in the crystal, for s light and for p light.
    const double s = n21 * std::sqrt(1.0 - s2) / (kPi * (1.0 - n2) * std::sqrt(s2 - n2));
    const double p = s * (2.0 * s2 - n2) / ((1.0 + n2) * s2 - n2);
    const double thickness = g.polarization == AtrPolarization::kPerpendicular ? s
                             : g.polarization == AtrPolarization::kParallel    ? p
                                                                               : 0.5 * (s + p);
    factors.clear();
    for (const double wavelength : wavelengths)
        factors.push_back(g.reflections * thickness * wavelength * 1e-6 / g.crystal_index /
                          g.path_length);
    return true;
}

}  // namespace n4m::core
