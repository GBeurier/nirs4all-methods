// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#include "core/common/matrix_view.hpp"
#include "core/common/status.hpp"
#include "core/utilities/nirs_metrics.h"

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

[[nodiscard]] unsigned long long ull(std::size_t value) noexcept {
    return static_cast<unsigned long long>(value);
}

[[nodiscard]] double read_value(const n4m_matrix_view_t& view,
                                std::size_t row,
                                std::size_t col) noexcept {
    const std::int64_t off =
        static_cast<std::int64_t>(row) * view.row_stride +
        static_cast<std::int64_t>(col) * view.col_stride;
    const std::size_t uoff = static_cast<std::size_t>(off);
    if (view.dtype == N4M_DTYPE_F64) {
        const auto* ptr = static_cast<const double*>(view.data);
        return ptr[uoff];
    }
    const auto* ptr = static_cast<const float*>(view.data);
    return static_cast<double>(ptr[uoff]);
}

[[nodiscard]] n4m_status_t validate_float_view(::n4m::core::Context& ctx,
                                               const n4m_matrix_view_t& view,
                                               const char* name) noexcept {
    const n4m_status_t status = ::n4m::core::validate_nonnull_view(view);
    if (status != N4M_OK) {
        ctx.set_errorf("%s matrix view is invalid: %s",
                       name,
                       ::n4m::core::status_to_string(status));
        return status;
    }
    if (view.dtype != N4M_DTYPE_F64 && view.dtype != N4M_DTYPE_F32) {
        ctx.set_errorf("%s dtype must be f64 or f32", name);
        return N4M_ERR_DTYPE_MISMATCH;
    }
    if (view.rows == 0 || view.cols == 0) {
        ctx.set_errorf("%s must contain at least one value", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t copy_checked(::n4m::core::Context& ctx,
                                        const n4m_matrix_view_t& view,
                                        const char* name,
                                        std::vector<double>& out) {
    const std::size_t rows = static_cast<std::size_t>(view.rows);
    const std::size_t cols = static_cast<std::size_t>(view.cols);
    if (cols != 0U &&
        rows > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) / cols) {
        ctx.set_errorf("%s shape is too large", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out.clear();
    out.resize(rows * cols);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double value = read_value(view, row, col);
            if (!std::isfinite(value)) {
                ctx.set_errorf("%s contains NaN or Inf at row %llu col %llu",
                               name,
                               ull(row),
                               ull(col));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[row * cols + col] = value;
        }
    }
    return N4M_OK;
}

}  // namespace

namespace n4m::core {

n4m_status_t compute_regression_metrics(Context& ctx,
                                        const n4m_matrix_view_t& observed,
                                        const n4m_matrix_view_t& predicted,
                                        RegressionMetrics& out) {
    try {
        out = RegressionMetrics{};
        n4m_status_t status = validate_float_view(ctx, observed, "observed");
        if (status != N4M_OK) {
            return status;
        }
        status = validate_float_view(ctx, predicted, "predicted");
        if (status != N4M_OK) {
            return status;
        }
        if (observed.rows != predicted.rows || observed.cols != predicted.cols) {
            ctx.set_errorf("observed shape (%lld, %lld) must match predicted shape (%lld, %lld)",
                           static_cast<long long>(observed.rows),
                           static_cast<long long>(observed.cols),
                           static_cast<long long>(predicted.rows),
                           static_cast<long long>(predicted.cols));
            return N4M_ERR_SHAPE_MISMATCH;
        }

        std::vector<double> y_true;
        std::vector<double> y_pred;
        status = copy_checked(ctx, observed, "observed", y_true);
        if (status != N4M_OK) {
            return status;
        }
        status = copy_checked(ctx, predicted, "predicted", y_pred);
        if (status != N4M_OK) {
            return status;
        }

        const std::size_t n = y_true.size();
        const double inv_n = 1.0 / static_cast<double>(n);
        double sum_true = 0.0;
        double sum_pred = 0.0;
        double sum_error = 0.0;
        double sum_abs_error = 0.0;
        const auto count = static_cast<std::int64_t>(n);
        const auto sums = n4m_regression_sums_impl(y_true.data(), y_pred.data(), count);
        for (std::size_t i = 0; i < n; ++i) {
            const double error = y_pred[i] - y_true[i];
            sum_true += y_true[i];
            sum_pred += y_pred[i];
            sum_error += error;
            sum_abs_error += std::fabs(error);
        }
        const double mean_true = sum_true * inv_n;
        const double mean_pred = sum_pred * inv_n;

        double pred_ss = 0.0;
        double pred_true_cov = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double centered_true = y_true[i] - mean_true;
            const double centered_pred = y_pred[i] - mean_pred;
            pred_ss += centered_pred * centered_pred;
            pred_true_cov += centered_pred * centered_true;
        }

        const double rmse = n4m_metric_sd_from_ss(sums.sse, count, 0);
        double mae = sum_abs_error * inv_n;
        double bias = sum_error * inv_n;
        const double r2 = n4m_metric_r2_from_sums(sums);
        double slope = (pred_ss <= kEps) ? 0.0 : (pred_true_cov / pred_ss);
        double intercept = mean_true - slope * mean_pred;
        if (sums.scaled || !std::isfinite(pred_ss) || !std::isfinite(intercept)) {
            n4m_metric_calibration_scaled(y_true.data(), y_pred.data(), count, &slope, &intercept);
        }
        // Keep the original reciprocal-multiply rounding on the ordinary path.
        if (!std::isfinite(mae)) n4m_metric_mae_impl(y_true.data(), y_pred.data(), count, &mae);
        if (!std::isfinite(bias)) n4m_metric_bias_impl(y_true.data(), y_pred.data(), count, &bias);
        double rpiq = 0.0;
        status = n4m_metric_rpiq_impl(y_true.data(), y_pred.data(), count, &rpiq);
        if (status != N4M_OK) {
            ctx.set_error("could not compute regression RPIQ");
            return status;
        }

        out.rows = observed.rows;
        out.cols = observed.cols;
        out.count = static_cast<std::int64_t>(n);
        out.rmse = rmse;
        out.mae = mae;
        out.bias = bias;
        out.r2 = r2;
        out.q2 = r2;
        out.slope = slope;
        out.intercept = intercept;
        out.rpd = n4m_metric_rpd_from_sums(sums, count);
        out.rpiq = rpiq;
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while computing regression metrics");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while computing regression metrics");
        return N4M_ERR_INTERNAL;
    }
}

}  // namespace n4m::core
