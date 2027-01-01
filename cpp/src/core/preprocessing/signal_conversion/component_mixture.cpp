// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/preprocessing/signal_conversion/component_mixture.hpp"

#include <algorithm>
#include <cmath>
#include <complex>

#include "core/common/dense.h"

namespace n4m::core {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Real part of w(z) = exp(-z^2) erfc(-i z) for x >= 0, y >= 0, by the trapezoidal
// rules of Al Azah and Chandler-Wilde (2021), SIAM J. Numer. Anal. 59, 2346, with
// N = 11. Two rules, with the nodes (k + 1/2) h and k h: the one whose nodes
// are far from x is taken, so no pole is near. For y < pi/h the residue of the
// pole of the integrand is added. Measured against scipy.special.wofz: absolute
// error 2e-15.
double faddeeva_real(double x, double y) noexcept {
    constexpr int kN = 11;
    static const double h = std::sqrt(kPi / (kN + 1));
    const std::complex<double> z(x, y), z2 = z * z, i(0.0, 1.0);
    const double phase = x / h - std::floor(x / h);
    const bool midpoint = y >= x || phase < 0.25 || phase > 0.75;
    std::complex<double> sum = 0.0;
    for (int k = midpoint ? 0 : 1; k <= kN; ++k) {
        const double t = (k + (midpoint ? 0.5 : 0.0)) * h;
        sum += std::exp(-t * t) / (z2 - t * t);
    }
    std::complex<double> w = 2.0 * i * h * z / kPi * sum;
    if (!midpoint) w += i * h / (kPi * z);
    if (y < kPi / h) {
        const std::complex<double> pole = std::exp(-2.0 * i * kPi * z / h);
        w += 2.0 * std::exp(-z2) / (midpoint ? 1.0 + pole : 1.0 - pole);
    }
    return w.real();
}

}  // namespace

double voigt_profile(double x, double sigma, double gamma) noexcept {
    if (sigma == 0.0) return gamma / kPi / (x * x + gamma * gamma);
    const double scale = 1.0 / (sigma * std::sqrt(2.0 * kPi));
    const double t = std::fabs(x) / sigma;
    if (gamma == 0.0) return scale * std::exp(-0.5 * t * t);
    const double y = gamma / sigma / std::sqrt(2.0);
    // Beyond these arguments w(z) = i / (sqrt(pi) z) to rounding: the Lorentzian.
    if (std::max(t, y) > 1e8) return gamma / kPi / (x * x + gamma * gamma);
    return scale * faddeeva_real(t / std::sqrt(2.0), y);
}

const char* band_table_error(const BandTable& bands, std::int64_t n_components) noexcept {
    const auto finite = [](const std::vector<double>& v) {
        return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
    };
    const std::size_t n = bands.center.size();
    const auto ordered = [&](auto wrong) {
        return std::adjacent_find(bands.axis.begin(), bands.axis.end(), wrong) == bands.axis.end();
    };
    if (bands.axis.empty() || !finite(bands.axis) ||
        (!ordered([](double a, double b) { return !(b > a); }) &&
         !ordered([](double a, double b) { return !(b < a); })))
        return "wavelengths must be finite and strictly increasing or strictly decreasing";
    if (n == 0 || bands.sigma.size() != n || bands.amplitude.size() != n ||
        (!bands.gamma.empty() && bands.gamma.size() != n) ||
        (!bands.component.empty() && bands.component.size() != n))
        return "the band parameters must have one value for each band";
    if (!finite(bands.center) || !finite(bands.amplitude))
        return "band_centers and band_amplitudes must be finite";
    for (std::size_t b = 0; b < n; ++b) {
        const double gamma = bands.gamma.empty() ? 0.0 : bands.gamma[b];
        if (!(bands.sigma[b] >= 0.0) || !(gamma >= 0.0) || !std::isfinite(bands.sigma[b] + gamma) ||
            !(bands.sigma[b] + gamma > 0.0))
            return "a band needs band_sigmas >= 0 and band_gammas >= 0, and one of them > 0";
    }
    for (std::int64_t k = 0; k < n_components; ++k) {
        if (bands.component.empty() ? k > 0
                                    : std::find(bands.component.begin(), bands.component.end(),
                                                k) == bands.component.end())
            return "every column of X needs a band in band_components (amplitude 0 for a "
                   "component that does not absorb)";
    }
    for (const std::int64_t k : bands.component)
        if (k < 0 || k >= n_components) return "band_components must be columns of X";
    return nullptr;
}

std::vector<double> component_spectra(const BandTable& bands, std::int64_t n_components) {
    const std::size_t p = bands.axis.size();
    std::vector<double> spectra(static_cast<std::size_t>(n_components) * p, 0.0);
    for (std::size_t b = 0; b < bands.center.size(); ++b) {
        const double sigma = bands.sigma[b], gamma = bands.gamma.empty() ? 0.0 : bands.gamma[b];
        const double scale =
            bands.amplitude[b] / (bands.area ? 1.0 : voigt_profile(0.0, sigma, gamma));
        const auto k = bands.component.empty() ? 0u : static_cast<std::size_t>(bands.component[b]);
        double* row = spectra.data() + k * p;
        for (std::size_t j = 0; j < p; ++j)
            row[j] += scale * voigt_profile(bands.axis[j] - bands.center[b], sigma, gamma);
    }
    return spectra;
}

n4m_status_t mix_components(const n4m_matrix_view_t& X,
                            const std::vector<double>& spectra,
                            n4m_matrix_view_t& out) {
    std::vector<double> mixed(static_cast<std::size_t>(X.rows * out.cols), 0.0);
    const n4m_status_t status = n4m_multiply_add(
        X.rows, out.cols, X.cols, 1.0,
        {static_cast<const double*>(X.data), X.row_stride, X.col_stride},
        {spectra.data(), out.cols, 1}, mixed.data(), out.cols, N4M_WHOLE);
    if (status != N4M_OK) return status;
    auto* absorbance = static_cast<double*>(out.data);
    for (std::int64_t i = 0; i < X.rows; ++i) {
        for (std::int64_t j = 0; j < out.cols; ++j) {
            absorbance[i * out.row_stride + j * out.col_stride] =
                mixed[static_cast<std::size_t>(i * out.cols + j)];
        }
    }
    return N4M_OK;
}

}  // namespace n4m::core
