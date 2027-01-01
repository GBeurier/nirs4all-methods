// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include <vector>

#include "n4m/n4m.h"

namespace n4m::core::detail {

enum class WeightSum { kFree, kOne };

// Exact minimum of w'Hw / 2 - c'w over w >= 0, with sum(w) = 1 for WeightSum::kOne.
// An active set lets in the variable with the most negative reduced gradient until
// none is left. H (k x k) is symmetric positive semidefinite; 1e-12 times its largest
// diagonal element is added to the diagonal, so that equal variables share the weight.
n4m_status_t solve_nonnegative_qp(std::vector<double> H, const std::vector<double>& c,
                                  WeightSum sum, std::vector<double>& weights);

}  // namespace n4m::core::detail
