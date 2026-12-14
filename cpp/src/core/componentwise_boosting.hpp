// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include "n4m/n4m.h"

#include <cstdint>
#include <vector>

namespace n4m::core {

n4m_status_t fit_componentwise_boosting(
    const n4m_matrix_view_t& X, const n4m_matrix_view_t& y, std::int64_t steps, double nu,
    bool center, bool constant_intercept, bool unit_zero_scale,
    const std::vector<double>& offset,
    std::vector<double>& coefficients, double& intercept);

}  // namespace n4m::core
