// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <cstddef>
#include <vector>

#include "n4m/n4m.h"

namespace n4m::core {
struct RankQR {
    std::size_t rank = 0;
    double tolerance = 0;
    std::vector<std::size_t> order;
    std::vector<double> scales;
    // Independent rows of R, restored to input column order and units.
    std::vector<double> rows;
};
// Destructive thin QR. original_rows and norms refer to the full design before
// orthogonal compression. Null norms select the input column norms.
n4m_status_t rank_qr(double* a,
                     std::size_t m,
                     std::size_t p,
                     std::size_t original_rows,
                     const double* norms,
                     RankQR& out);
}  // namespace n4m::core
