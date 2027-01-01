// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal helpers for n4m_matrix_view_t validation. The struct itself is
// declared in n4m/n4m.h and is part of the public C ABI; these helpers
// live behind the extern "C" wrappers in cpp/src/c_api/c_api_matrix.cpp.

#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "n4m/n4m.h"

namespace n4m::core {

// Returns the byte-size of a single element of the given dtype, or 0 for
// UNKNOWN / out-of-range values. (Pure helper shared with the version
// translation unit.)
[[nodiscard]] size_t dtype_size(n4m_dtype_t dtype) noexcept;

// Returns true if the dtype is one of the four valid public dtypes.
[[nodiscard]] bool dtype_is_valid(n4m_dtype_t dtype) noexcept;

// Validate a non-NULL view against the rules documented in n4m.h §4.
// The caller is responsible for handling the v == NULL case.
[[nodiscard]] n4m_status_t validate_nonnull_view(const n4m_matrix_view_t& v) noexcept;

// Copies row `row` of a validated f64 or f32 view to the v.cols values at `out`.
inline void copy_row(const n4m_matrix_view_t& v, std::size_t row, double* out) noexcept {
    const auto cols = static_cast<std::size_t>(v.cols);
    const auto first = static_cast<std::int64_t>(row) * v.row_stride;
    const auto step = v.col_stride;
    if (v.dtype == N4M_DTYPE_F64) {
        const double* in = static_cast<const double*>(v.data) + first;
        if (step == 1) {
            std::copy_n(in, cols, out);
        } else {
            for (std::size_t j = 0; j < cols; ++j) out[j] = in[static_cast<std::int64_t>(j) * step];
        }
    } else {
        const float* in = static_cast<const float*>(v.data) + first;
        for (std::size_t j = 0; j < cols; ++j) {
            out[j] = static_cast<double>(in[static_cast<std::int64_t>(j) * step]);
        }
    }
}

// Whether the n values are finite. Without an early exit the loop is vectorized.
[[nodiscard]] inline bool all_finite(const double* values, std::size_t n) noexcept {
    int other = 0;
    for (std::size_t i = 0; i < n; ++i) other |= !(std::fabs(values[i]) <= DBL_MAX);
    return other == 0;
}

}  // namespace n4m::core
