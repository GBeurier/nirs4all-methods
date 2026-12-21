// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#ifndef N4M_CORE_COMMON_AVERAGE_RANKS_HPP
#define N4M_CORE_COMMON_AVERAGE_RANKS_HPP

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace n4m::core {

// Average ranks 1..n; tied values share the mean of their ranks. Values must
// not be NaN.
inline std::vector<double> average_ranks(const double* values, std::size_t n) {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(),
              [values](std::size_t a, std::size_t b) { return values[a] < values[b]; });
    std::vector<double> ranks(n);
    for (std::size_t start = 0; start < n;) {
        std::size_t end = start + 1;
        while (end < n && values[order[end]] == values[order[start]]) ++end;
        const double rank = 0.5 * static_cast<double>(start + 1 + end);
        for (std::size_t k = start; k < end; ++k) ranks[order[k]] = rank;
        start = end;
    }
    return ranks;
}

}  // namespace n4m::core

#endif  // N4M_CORE_COMMON_AVERAGE_RANKS_HPP
