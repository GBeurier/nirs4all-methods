// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/utilities/concentration_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "core/augmentation/aug_rng_utils.h"

namespace n4m::core {

namespace {

// Lower triangle L with L L' = R, for a positive semidefinite correlation matrix.
// A zero pivot (a component that the others determine) leaves a zero column.
const char* correlation_factor(const std::vector<double>& r, std::size_t k, std::vector<double>& l) {
    constexpr double kPivot = 1e-12, kResidual = 1e-6;
    if (r.size() != k * k) return "correlation must hold one value for each pair of components";
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double value = r[i * k + j];
            if (!(std::fabs(value) <= 1.0) || std::fabs(value - r[j * k + i]) > kPivot ||
                (i == j && std::fabs(value - 1.0) > kPivot))
                return "correlation must be symmetric with a unit diagonal and values in [-1, 1]";
        }
    }
    l.assign(k * k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        for (std::size_t i = j; i < k; ++i) {
            double rest = r[i * k + j];
            for (std::size_t m = 0; m < j; ++m) rest -= l[i * k + m] * l[j * k + m];
            const double pivot = i == j ? rest : l[j * k + j];
            if (i == j) {
                if (rest < -kPivot) return "correlation is not positive semidefinite";
                l[j * k + j] = rest > kPivot ? std::sqrt(rest) : 0.0;
            } else if (pivot > 0.0) {
                l[i * k + j] = rest / pivot;
            } else if (std::fabs(rest) > kResidual) {
                return "correlation is not positive semidefinite";
            }
        }
    }
    return nullptr;
}

}  // namespace

const char* sample_concentrations(ConcentrationLaw law,
                                  const double* table,
                                  std::int64_t n_components,
                                  std::int64_t table_cols,
                                  const std::vector<double>& correlation,
                                  std::int64_t n_samples,
                                  n4m_rng_pcg64* rng,
                                  double* out) {
    const auto k = static_cast<std::size_t>(n_components);
    const bool dirichlet = law == ConcentrationLaw::kDirichlet;
    const bool uniform = law == ConcentrationLaw::kUniform;
    if (table_cols != (dirichlet ? 1 : 2))
        return dirichlet ? "the Dirichlet law needs one column in X (alpha)"
               : uniform ? "the uniform law needs two columns in X (low, high)"
                         : "this law needs two columns in X (mu, sigma)";
    for (std::size_t c = 0; c < k; ++c) {
        const double first = table[c * static_cast<std::size_t>(table_cols)];
        const double last = table[(c + 1) * static_cast<std::size_t>(table_cols) - 1];
        if (!std::isfinite(first) || !std::isfinite(last)) return "X must be finite";
        if (dirichlet && !(first > 0.0)) return "alpha must be > 0";
        if (uniform && !(first >= 0.0 && last >= first)) return "X needs 0 <= low <= high";
        if (!dirichlet && !uniform && !(last >= 0.0)) return "sigma must be >= 0";
    }
    std::vector<double> factor;
    if (!correlation.empty()) {
        if (const char* error = correlation_factor(correlation, k, factor)) return error;
    }
    const bool closed = dirichlet || law == ConcentrationLaw::kLogisticNormal;
    std::vector<double> normal(k);
    for (std::int64_t i = 0; i < n_samples; ++i) {
        double* row = out + static_cast<std::size_t>(i) * k;
        if (uniform) {
            for (std::size_t c = 0; c < k; ++c)
                row[c] = n4m_aug_rng_uniform(rng, table[2 * c], table[2 * c + 1]);
            continue;
        }
        // The logarithm of each abundance.
        if (dirichlet) {
            for (std::size_t c = 0; c < k; ++c) row[c] = n4m_aug_rng_log_gamma(rng, table[c]);
        } else {
            n4m_pcg64_engine_standard_normal_fill(rng, normal.data(), k);
            for (std::size_t c = 0; c < k; ++c) {
                double g = factor.empty() ? normal[c] : 0.0;
                for (std::size_t m = 0; !factor.empty() && m <= c; ++m)
                    g += factor[c * k + m] * normal[m];
                row[c] = table[2 * c] + table[2 * c + 1] * g;
            }
        }
        // Dividing by the largest first keeps the sum finite and above zero.
        const double top = closed ? *std::max_element(row, row + k) : 0.0;
        double sum = 0.0;
        for (std::size_t c = 0; c < k; ++c) {
            row[c] = std::exp(row[c] - top);
            sum += row[c];
        }
        if (!std::isfinite(sum)) return "a log-normal concentration exceeds the range of double";
        for (std::size_t c = 0; closed && c < k; ++c) row[c] /= sum;
    }
    return nullptr;
}

}  // namespace n4m::core
