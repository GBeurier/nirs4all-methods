// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/componentwise_boosting.hpp"

#include <cmath>
#include <limits>

namespace n4m::core {

n4m_status_t fit_componentwise_boosting(
    const n4m_matrix_view_t& X, const n4m_matrix_view_t& y, std::int64_t steps, double nu,
    bool center, bool constant_intercept, bool unit_zero_scale,
    const std::vector<double>& offset,
    std::vector<double>& coefficients, double& intercept) {
    if (X.dtype != N4M_DTYPE_F64 || y.dtype != N4M_DTYPE_F64) return N4M_ERR_DTYPE_MISMATCH;
    if (X.rows <= 0 || X.cols <= 0 || steps < 0 || !(nu > 0.0 && nu <= 1.0)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (y.cols != 1 || y.rows != X.rows) return N4M_ERR_SHAPE_MISMATCH;
    if (offset.size() > 1 || (!offset.empty() && !std::isfinite(offset.front()))) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    const auto rows = static_cast<std::size_t>(X.rows);
    const auto cols = static_cast<std::size_t>(X.cols);
    const auto at = [](const n4m_matrix_view_t& matrix, std::size_t i, std::size_t j) {
        return static_cast<const double*>(matrix.data)[
            i * static_cast<std::size_t>(matrix.row_stride) +
            j * static_cast<std::size_t>(matrix.col_stride)];
    };
    std::vector<double> residual(rows);
    long double sum_y = 0.0L;
    for (std::size_t i = 0; i < rows; ++i) {
        residual[i] = at(y, i, 0);
        if (!std::isfinite(residual[i])) return N4M_ERR_INVALID_ARGUMENT;
        sum_y += static_cast<long double>(residual[i]);
    }
    intercept = offset.empty() ? static_cast<double>(sum_y / rows) : offset.front();
    for (double& value : residual) value -= intercept;

    // glmboost preserves a unique nonzero constant column as an intercept learner.
    // It centers all columns when this intercept cannot be identified uniquely.
    std::vector<double> means(cols, 0.0);
    std::size_t intercept_column = cols;
    std::size_t constant_columns = 0;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    for (std::size_t j = 0; j < cols; ++j) {
        long double sum = 0.0L;
        for (std::size_t i = 0; i < rows; ++i) {
            const double value = at(X, i, j);
            if (!std::isfinite(value)) return N4M_ERR_INVALID_ARGUMENT;
            sum += static_cast<long double>(value);
        }
        if (!center) continue;
        means[j] = static_cast<double>(sum / rows);
        if (constant_intercept) {
            double deviation = 0.0;
            double magnitude = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                const double value = at(X, i, j);
                deviation += std::abs(value - means[j]);
                magnitude += std::abs(value);
            }
            if (deviation < eps && magnitude > eps) {
                intercept_column = j;
                ++constant_columns;
            }
        }
    }
    if (constant_columns == 1) means[intercept_column] = 0.0;

    std::vector<double> norms(cols);
    for (std::size_t j = 0; j < cols; ++j) {
        double squared = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            const double value = at(X, i, j) - means[j];
            squared += value * value;
        }
        if (!std::isfinite(squared)) return N4M_ERR_INVALID_ARGUMENT;
        norms[j] = unit_zero_scale && squared < eps ? 1.0 : std::sqrt(squared);
    }
    coefficients.assign(cols, 0.0);
    for (std::int64_t step = 0; step < steps; ++step) {
        double best = 0.0;
        std::size_t selected = 0;
        for (std::size_t j = 0; j < cols; ++j) {
            if (norms[j] == 0.0) continue;
            double dot = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                dot += (at(X, i, j) - means[j]) * residual[i];
            }
            const double score = dot / norms[j];
            if (!std::isfinite(score)) return N4M_ERR_INVALID_ARGUMENT;
            if (std::abs(score) > std::abs(best)) {
                best = score;
                selected = j;
            }
        }
        if (best == 0.0) break;
        const double update = nu * best / norms[selected];
        coefficients[selected] += update;
        for (std::size_t i = 0; i < rows; ++i) {
            residual[i] -= update * (at(X, i, selected) - means[selected]);
        }
    }
    for (std::size_t j = 0; j < cols; ++j) intercept -= means[j] * coefficients[j];
    return N4M_OK;
}

}  // namespace n4m::core
