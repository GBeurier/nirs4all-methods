// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace n4m::estimator {
// Ascending distinct identifiers and each row's index among them.
struct DenseCodes {
    std::vector<std::int64_t> ids;
    std::vector<std::int64_t> codes;
};

inline DenseCodes dense_codes(const std::int64_t* values, std::int64_t n) {
    DenseCodes dense;
    dense.ids.assign(values, values + n);
    std::sort(dense.ids.begin(), dense.ids.end());
    dense.ids.erase(std::unique(dense.ids.begin(), dense.ids.end()), dense.ids.end());
    dense.codes.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        dense.codes[static_cast<std::size_t>(i)] =
            std::lower_bound(dense.ids.begin(), dense.ids.end(), values[i]) - dense.ids.begin();
    }
    return dense;
}

}  // namespace n4m::estimator
