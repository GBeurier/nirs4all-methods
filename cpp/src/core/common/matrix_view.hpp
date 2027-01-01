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

// Whether the n values are finite.
[[nodiscard]] inline bool all_finite(const double* values, std::size_t n) noexcept {
    // x - x is zero, or NaN when x is not finite. Eight sums, so that the loop is vectorized.
    double sums[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (std::size_t k = 0; k < 8; ++k) sums[k] += values[i + k] - values[i + k];
    }
    for (; i < n; ++i) sums[0] += values[i] - values[i];
    double total = 0.0;
    for (double sum : sums) total += sum;
    return total == 0.0;
}

// Copies a validated f64 or f32 view row by row to `out`. Returns the position in `out`
// of the first value that is not finite, or v.rows * v.cols.
[[nodiscard]] inline std::size_t copy_finite(const n4m_matrix_view_t& v, double* out) noexcept {
    const auto rows = static_cast<std::size_t>(v.rows);
    const auto cols = static_cast<std::size_t>(v.cols);
    for (std::size_t row = 0; row < rows; ++row) {
        double* to = out + row * cols;
        copy_row(v, row, to);
        if (all_finite(to, cols)) continue;
        std::size_t col = 0;
        while (std::isfinite(to[col])) ++col;
        return row * cols + col;
    }
    return rows * cols;
}

}  // namespace n4m::core
