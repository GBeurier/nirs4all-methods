// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace n4m::core::detail {

// Autoscaling guard shared by every standardization (column standard
// deviation used as a divisor: PLS-family scale_x / scale_y, Ridge,
// StandardScale, sweeps, preprocessing pipelines). A scale that is not
// finite or below 10 * DBL_EPSILON is replaced by 1, the absolute rule of
// scikit-learn's _handle_zeros_in_scale (sklearn.preprocessing.scale,
// MinMaxScaler, MaxAbsScaler, RobustScaler). Such a column is constant up to
// rounding (for example the exactly-zero edge column of a mirror-mode
// Savitzky-Golay derivative, computed as +-1e-17): dividing by its spread
// would turn rounding noise into a unit-variance variable. A genuine variable
// whose spread is below 2.2e-15 in its own units is left unscaled too.
// The rounding of a column grows with its mean, so the absolute rule misses
// it for means above 1. A spread up to rows * DBL_EPSILON * |mean| is
// therefore also replaced, as in scikit-learn's StandardScaler
// (_is_constant_feature; its other term, rows * DBL_EPSILON * variance, only
// matters above 1e15 rows). Pass the mean that was subtracted, 0 if none.
constexpr double kMinAutoscale = 10.0 * std::numeric_limits<double>::epsilon();

inline double guarded_scale(double scale, double mean = 0.0, std::size_t rows = 0) noexcept {
    const double rounding = static_cast<double>(rows) *
                            std::numeric_limits<double>::epsilon() * std::fabs(mean);
    return (std::isfinite(scale) && scale >= kMinAutoscale && scale > rounding) ? scale : 1.0;
}

// Shared native statistics; existing callers retain population scaling (ddof=0).
inline void column_means(const std::vector<double>& mat, std::size_t rows,
                         std::size_t cols, std::vector<double>& means) {
    means.assign(cols, 0.0);
    if (rows == 0) return;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) means[c] += mat[r * cols + c];
    }
    const double inv = 1.0 / static_cast<double>(rows);
    for (double& m : means) m *= inv;
}

// Nonzero ddof is admitted by the fitted scaler boundary: ddof < rows.
inline void column_scales(const std::vector<double>& centered, std::size_t rows,
                          std::size_t cols, const std::vector<double>& means,
                          std::vector<double>& scales, std::size_t ddof = 0) {
    scales.assign(cols, 1.0);
    if (rows == 0) return;
    std::vector<double> squares(cols, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        const double* row = centered.data() + r * cols;
        for (std::size_t c = 0; c < cols; ++c) squares[c] += row[c] * row[c];
    }
    for (std::size_t c = 0; c < cols; ++c) {
        const double std_dev = std::sqrt(squares[c] / static_cast<double>(rows - ddof));
        scales[c] = guarded_scale(std_dev, means[c], rows);
    }
}

}  // namespace n4m::core::detail
