// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/utilities/target_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

#include "core/augmentation/aug_rng_utils.h"
#include "core/common/average_ranks.hpp"
#include "core/utilities/q_residuals.h"

namespace n4m::core {

namespace {

bool increasing(const std::vector<double>& v) {
    for (std::size_t i = 0; i < v.size(); ++i)
        if (!std::isfinite(v[i]) || (i > 0 && !(v[i] > v[i - 1]))) return false;
    return true;
}

const char* class_thresholds(const TargetOptions& options, const std::vector<double>& score,
                             std::vector<double>& cuts) {
    if (options.thresholds.empty() == options.class_weights.empty())
        return "classes need either thresholds or class_weights";
    if (!options.thresholds.empty()) {
        cuts = options.thresholds;
        return increasing(cuts) ? nullptr : "thresholds must be finite and strictly increasing";
    }
    const auto& shares = options.class_weights;
    if (shares.size() < 2 || !std::all_of(shares.begin(), shares.end(), [](double w) {
            return w > 0.0 && std::isfinite(w);
        }))
        return "class_weights must hold two or more values > 0";
    const double total = std::accumulate(shares.begin(), shares.end(), 0.0);
    std::vector<double> sorted = score;
    std::sort(sorted.begin(), sorted.end());
    double cumulative = 0.0;
    for (std::size_t c = 0; c + 1 < shares.size(); ++c) {
        cumulative += shares[c] / total;
        const double h = std::min(cumulative, 1.0) * static_cast<double>(sorted.size() - 1);
        const auto lo = static_cast<std::size_t>(h);
        const double next = sorted[std::min(lo + 1, sorted.size() - 1)];
        cuts.push_back(sorted[lo] + (h - std::floor(h)) * (next - sorted[lo]));
    }
    return increasing(cuts) && cuts.back() < sorted.back()
               ? nullptr
               : "the scores have too few distinct values for these class_weights";
}

}  // namespace

const char* sample_targets(const TargetOptions& options,
                           const double* C,
                           std::int64_t n,
                           std::int64_t k,
                           n4m_rng_pcg64* rng,
                           Targets& out) {
    const auto rows = static_cast<std::size_t>(n), cols = static_cast<std::size_t>(k);
    if (options.coefficients.size() != cols)
        return "coefficients must hold one value for each column of X";
    std::vector<double>& y = out.clean;
    y.assign(rows, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t c = 0; c < cols; ++c) y[i] += options.coefficients[c] * C[i * cols + c];
        if (!std::isfinite(y[i])) return "X must be finite";
    }
    const auto ends = std::minmax_element(y.begin(), y.end());
    const bool constant = !(*ends.second > *ends.first);
    const bool classes = options.law == TargetLaw::kClasses;
    if (constant && !classes && (options.law != TargetLaw::kLinear || !options.range.empty()))
        return "the weighted sum of the concentrations is the same in every row";
    if (!classes && options.law != TargetLaw::kLinear) {
        const std::vector<double> ranks = average_ranks(y.data(), rows);
        for (std::size_t i = 0; i < rows; ++i) {
            y[i] = ranks[i] / static_cast<double>(n + 1);
            if (options.law == TargetLaw::kUniform) continue;
            y[i] = -n4m_util_normal_upper_quantile(y[i]);
            if (options.law == TargetLaw::kLognormal) y[i] = std::exp(options.lognormal_sigma * y[i]);
        }
    }
    if (!options.range.empty()) {
        if (options.range.size() != 2 || !increasing(options.range))
            return "target_range must hold a low and a high value, low < high";
        const auto bounds = std::minmax_element(y.begin(), y.end());
        const double low = *bounds.first, width = *bounds.second - low;
        if (!(width > 0.0) || !std::isfinite(width)) return "the targets have no finite width";
        for (double& value : y)
            value = options.range[0] + (value - low) / width * (options.range[1] - options.range[0]);
    }
    out.noisy = y;
    if (options.noise_std > 0.0) {
        std::vector<double> noise(rows);
        n4m_aug_rng_normal_fill(rng, 0.0, options.noise_std, noise.data(), rows);
        for (std::size_t i = 0; i < rows; ++i) out.noisy[i] += noise[i];
    }
    if (!classes) return nullptr;
    if (const char* error = class_thresholds(options, out.noisy, out.thresholds)) return error;
    out.labels.resize(rows);
    for (std::size_t i = 0; i < rows; ++i)
        out.labels[i] = std::lower_bound(out.thresholds.begin(), out.thresholds.end(), out.noisy[i]) -
                        out.thresholds.begin();
    return nullptr;
}

}  // namespace n4m::core
