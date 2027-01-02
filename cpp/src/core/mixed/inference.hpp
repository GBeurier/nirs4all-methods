// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <functional>

#include "reml.hpp"

namespace n4m::core::mixed {
struct Effect {
    size_t term, level;
    double weight = 1;
};
struct Contrast {
    Vector fixed;
    std::vector<Effect> random{};
};
// The difference of two targets, effects they share together.
Contrast minus(Contrast, const Contrast&);
using Pairs = std::vector<std::pair<size_t, size_t>>;
struct Estimates {
    Vector value, covariance, se, reliability;
    // Non-estimable rows and undefined reliability have NaN entries.
    std::vector<bool> estimable;
};
struct Inference {
    Estimates means, differences;
};
// The same immutable term/kernel views as at fit. Conditional on fitted
// variances. O((h+d)*(cells+columns)+h*h+d*d) words for h targets and d pairs.
n4m_status_t contrast(
    const Data&, const Result&, const std::vector<Contrast>&, const Pairs&, Inference&) noexcept;
// Average rows over the supplied reference grid, equally by default.
n4m_status_t margin(const std::vector<Contrast>&, const Vector& weights, Contrast&) noexcept;
struct Delta {
    double value = 0;
    Vector gradient;
    std::optional<double> se;
};
// Caller supplies the expression and writes its gradient in input units.
using Expression = std::function<double(const Vector&, Vector&)>;
n4m_status_t variance_function(const Result&, const Expression&, Delta&) noexcept;
struct Criteria {
    double aic, bic;
};
n4m_status_t criteria(const Result&, Criteria&) noexcept;
}  // namespace n4m::core::mixed
