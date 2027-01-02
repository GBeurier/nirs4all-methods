// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "reduce.hpp"

namespace n4m::core::mixed {
// Input units, residual last. Equal bounds fix a component. Each row of
// equations imposes C theta = rhs, including arbitrary linear ties.
// Empty bounds mean zero and +infinity. Optional feasible start.
struct Constraints {
    Vector lower{}, upper{}, equations{}, rhs{}, start{};
};

// Internal coordinates theta/units = offset + basis' t. Orthonormal rows.
// O(k^2) scratch apart from input equations. Throws status inside fit.
struct VarianceMap {
    Vector lower, upper, offset, basis, start;
    // Correlations lie within (-1, 1) and start at 0.1, the other parameters
    // are variances. Starts that are NaN take their default.
    void
    prepare(const Constraints&, const Vector& units, const std::vector<bool>& correlation = {});
    Vector project(const Vector&) const;
    Vector free_basis(const std::vector<size_t>& active) const;
    Vector step(const Vector& point,
                const Vector& score,
                const Vector& ai,
                size_t df,
                std::vector<size_t>& active,
                size_t& rank,
                double& projected,
                double& relative) const;
};
}  // namespace n4m::core::mixed
