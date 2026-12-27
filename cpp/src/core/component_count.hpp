// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Number of components that a PLS fit used: it can stop before the number that was asked, when the
// spectra or the targets hold no further one.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace n4m::core {

// Published with the results of a fit.
inline constexpr const char* kComponentsUsed = "n_components_used";

// The columns of a row-major matrix with one column for each component that are not zero.
inline std::int32_t components_used(const std::vector<double>& matrix, std::size_t components) {
    std::int32_t used = 0;
    for (std::size_t c = 0; c < components; ++c) {
        std::size_t at = c;
        while (at < matrix.size() && matrix[at] == 0.0) at += components;
        if (at < matrix.size()) ++used;
    }
    return used;
}

}  // namespace n4m::core
