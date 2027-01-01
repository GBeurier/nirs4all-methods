// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/aom_operators.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/common/banded_solver.h"
#include "core/common/dense.h"
#include "core/common/matrix_view.hpp"
#include "core/common/status.hpp"

namespace {

[[nodiscard]] std::size_t idx(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

[[nodiscard]] n4m_status_t element_count(::n4m::core::Context& ctx,
                                         std::int64_t rows,
                                         std::int64_t cols,
                                         std::size_t& out) noexcept {
    if (rows < 0 || cols < 0) {
        ctx.set_error("AOM operator matrix shape is invalid");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto urows = static_cast<std::uint64_t>(rows);
    const auto ucols = static_cast<std::uint64_t>(cols);
    if (ucols != 0U &&
        urows > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) / ucols) {
        ctx.set_error("AOM operator matrix shape is too large");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = static_cast<std::size_t>(urows * ucols);
    return N4M_OK;
}

[[nodiscard]] double read_value(const n4m_matrix_view_t& view,
                                std::size_t row,
                                std::size_t col) noexcept {
    const std::int64_t off =
        static_cast<std::int64_t>(row) * view.row_stride +
        static_cast<std::int64_t>(col) * view.col_stride;
    const auto uoff = static_cast<std::size_t>(off);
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
    if (view.rows <= 0 || view.cols <= 0) {
        ctx.set_errorf("%s matrix must be non-empty", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t copy_matrix_checked(::n4m::core::Context& ctx,
                                               const n4m_matrix_view_t& src,
                                               std::vector<double>& out) {
    std::size_t n_values = 0;
    n4m_status_t status = element_count(ctx, src.rows, src.cols, n_values);
    if (status != N4M_OK) {
        return status;
    }
    out.assign(n_values, 0.0);
    const auto rows = static_cast<std::size_t>(src.rows);
    const auto cols = static_cast<std::size_t>(src.cols);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double value = read_value(src, row, col);
            if (!std::isfinite(value)) {
                ctx.set_error("AOM operator input contains NaN or Inf");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[idx(row, cols, col)] = value;
        }
    }
    return N4M_OK;
}

[[nodiscard]] bool solve_linear_system(std::vector<double> matrix,
                                       std::vector<double> rhs,
                                       std::size_t n,
                                       std::vector<double>& solution) {
    solution.assign(n, 0.0);
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        double pivot_abs = std::fabs(matrix[idx(col, n, col)]);
        for (std::size_t row = col + 1U; row < n; ++row) {
            const double candidate = std::fabs(matrix[idx(row, n, col)]);
            if (candidate > pivot_abs) {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if (pivot_abs <= std::numeric_limits<double>::epsilon()) {
            return false;
        }
        if (pivot != col) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(matrix[idx(col, n, j)], matrix[idx(pivot, n, j)]);
            }
            std::swap(rhs[col], rhs[pivot]);
        }
        const double diag = matrix[idx(col, n, col)];
        for (std::size_t j = col; j < n; ++j) {
            matrix[idx(col, n, j)] /= diag;
        }
        rhs[col] /= diag;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = matrix[idx(row, n, col)];
            for (std::size_t j = col; j < n; ++j) {
                matrix[idx(row, n, j)] -= factor * matrix[idx(col, n, j)];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    solution = std::move(rhs);
    return true;
}

[[nodiscard]] n4m_status_t require_no_params(::n4m::core::Context& ctx,
                                             const ::n4m::core::OperatorEntry& entry,
                                             const char* name) {
    if (!entry.params.empty()) {
        ctx.set_errorf("%s does not accept parameters", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t parse_integer_param(::n4m::core::Context& ctx,
                                               double raw,
                                               std::int32_t min_value,
                                               std::int32_t max_value,
                                               const char* name,
                                               std::int32_t& out) {
    const double rounded = std::round(raw);
    if (!std::isfinite(raw) || std::fabs(raw - rounded) > 1e-12 ||
        rounded < static_cast<double>(min_value) ||
        rounded > static_cast<double>(max_value)) {
        ctx.set_errorf("%s must be an integer in [%d, %d]",
                       name,
                       static_cast<int>(min_value),
                       static_cast<int>(max_value));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = static_cast<std::int32_t>(rounded);
    return N4M_OK;
}

[[nodiscard]] n4m_status_t parse_degree(::n4m::core::Context& ctx,
                                        const ::n4m::core::OperatorEntry& entry,
                                        std::int32_t& degree) {
    degree = 1;
    if (entry.params.empty()) {
        return N4M_OK;
    }
    if (entry.params.size() != 1U) {
        ctx.set_error("AOM detrend expects zero params or one degree param");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return parse_integer_param(ctx, entry.params[0], 0, 5, "AOM detrend degree", degree);
}

struct SavGolParams {
    std::int32_t window{5};
    std::int32_t poly_degree{2};
    std::int32_t derivative_order{0};
};

struct GaussianParams {
    double sigma{1.0};
    double truncate{4.0};
    bool normalize{true};
    bool density_normalize{false};
};

[[nodiscard]] double factorial(std::int32_t n) noexcept {
    double out = 1.0;
    for (std::int32_t i = 2; i <= n; ++i) {
        out *= static_cast<double>(i);
    }
    return out;
}

[[nodiscard]] n4m_status_t validate_savgol_params(::n4m::core::Context& ctx,
                                                  const SavGolParams& params) {
    if ((params.window % 2) == 0 || params.window < 3 || params.window > 501) {
        ctx.set_error("AOM Savitzky-Golay window length must be an odd integer in [3, 501]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (params.poly_degree < 0 || params.poly_degree >= params.window) {
        ctx.set_error("AOM Savitzky-Golay polynomial degree must be non-negative and smaller than the window length");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (params.derivative_order < 0 || params.derivative_order > 2) {
        ctx.set_error("AOM Savitzky-Golay derivative order must be 0, 1 or 2");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (params.derivative_order > params.poly_degree) {
        ctx.set_error("AOM Savitzky-Golay derivative order must not exceed polynomial degree");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t parse_savgol_smooth(::n4m::core::Context& ctx,
                                               const ::n4m::core::OperatorEntry& entry,
                                               SavGolParams& params) {
    params = SavGolParams{};
    params.derivative_order = 0;
    if (entry.params.empty()) {
        return validate_savgol_params(ctx, params);
    }
    if (entry.params.size() != 2U) {
        ctx.set_error("AOM Savitzky-Golay smooth expects zero params or window/poly_degree");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_status_t status = parse_integer_param(ctx,
                                              entry.params[0],
                                              3,
                                              501,
                                              "AOM Savitzky-Golay window length",
                                              params.window);
    if (status != N4M_OK) {
        return status;
    }
    status = parse_integer_param(ctx,
                                 entry.params[1],
                                 0,
                                 500,
                                 "AOM Savitzky-Golay polynomial degree",
                                 params.poly_degree);
    if (status != N4M_OK) {
        return status;
    }
    return validate_savgol_params(ctx, params);
}

[[nodiscard]] n4m_status_t parse_savgol_derivative(::n4m::core::Context& ctx,
                                                   const ::n4m::core::OperatorEntry& entry,
                                                   SavGolParams& params) {
    params = SavGolParams{};
    params.derivative_order = 1;
    if (entry.params.empty()) {
        return validate_savgol_params(ctx, params);
    }
    if (entry.params.size() != 3U) {
        ctx.set_error("AOM Savitzky-Golay derivative expects zero params or window/poly_degree/derivative_order");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_status_t status = parse_integer_param(ctx,
                                              entry.params[0],
                                              3,
                                              501,
                                              "AOM Savitzky-Golay window length",
                                              params.window);
    if (status != N4M_OK) {
        return status;
    }
    status = parse_integer_param(ctx,
                                 entry.params[1],
                                 0,
                                 500,
                                 "AOM Savitzky-Golay polynomial degree",
                                 params.poly_degree);
    if (status != N4M_OK) {
        return status;
    }
    status = parse_integer_param(ctx,
                                 entry.params[2],
                                 1,
                                 2,
                                 "AOM Savitzky-Golay derivative order",
                                 params.derivative_order);
    if (status != N4M_OK) {
        return status;
    }
    return validate_savgol_params(ctx, params);
}

[[nodiscard]] n4m_status_t compute_savgol_coeffs(::n4m::core::Context& ctx,
                                                 const SavGolParams& params,
                                                 std::vector<double>& coeffs) {
    const auto window = static_cast<std::size_t>(params.window);
    const auto terms = static_cast<std::size_t>(params.poly_degree) + 1U;
    const std::int32_t half = params.window / 2;

    std::vector<double> powers(window * terms, 1.0);
    for (std::size_t sample = 0; sample < window; ++sample) {
        const double x = static_cast<double>(static_cast<std::int32_t>(sample) - half);
        for (std::size_t term = 1; term < terms; ++term) {
            powers[idx(sample, terms, term)] =
                powers[idx(sample, terms, term - 1U)] * x;
        }
    }

    std::vector<double> gram(terms * terms, 0.0);
    for (std::size_t row_term = 0; row_term < terms; ++row_term) {
        for (std::size_t col_term = 0; col_term < terms; ++col_term) {
            double sum = 0.0;
            for (std::size_t sample = 0; sample < window; ++sample) {
                sum += powers[idx(sample, terms, row_term)] *
                       powers[idx(sample, terms, col_term)];
            }
            gram[idx(row_term, terms, col_term)] = sum;
        }
    }

    std::vector<double> rhs(terms, 0.0);
    rhs[static_cast<std::size_t>(params.derivative_order)] = factorial(params.derivative_order);

    std::vector<double> projection;
    if (!solve_linear_system(gram, rhs, terms, projection)) {
        ctx.set_error("failed to solve AOM Savitzky-Golay normal equations");
        return N4M_ERR_NUMERICAL_FAILURE;
    }

    coeffs.assign(window, 0.0);
    for (std::size_t sample = 0; sample < window; ++sample) {
        double coeff = 0.0;
        for (std::size_t term = 0; term < terms; ++term) {
            coeff += projection[term] * powers[idx(sample, terms, term)];
        }
        coeffs[sample] = coeff;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t parse_gaussian(::n4m::core::Context& ctx,
                                          const ::n4m::core::OperatorEntry& entry,
                                          GaussianParams& params) {
    params = GaussianParams{};
    if (entry.params.empty()) {
        return N4M_OK;
    }
    if (entry.params.size() != 1U && entry.params.size() != 2U && entry.params.size() != 3U) {
        ctx.set_error("AOM Gaussian expects sigma[, truncate[, normalization (0, 1 or 2)]]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    params.sigma = entry.params[0];
    if (entry.params.size() >= 2U) {
        params.truncate = entry.params[1];
    }
    if (entry.params.size() == 3U) {
        if (entry.params[2] != 0.0 && entry.params[2] != 1.0 && entry.params[2] != 2.0) {
            ctx.set_error("AOM Gaussian normalization must be 0 (none), 1 (sum), or 2 (density)");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        params.normalize = entry.params[2] == 1.0;
        params.density_normalize = entry.params[2] == 2.0;
    }
    if (!std::isfinite(params.sigma) || params.sigma <= 0.0) {
        ctx.set_error("AOM Gaussian sigma must be finite and positive");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(params.truncate) || params.truncate < 0.0) {
        ctx.set_error("AOM Gaussian truncate must be finite and non-negative");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto radius = static_cast<std::int32_t>(params.truncate * params.sigma + 0.5);
    if (radius < 0 || radius > 250) {
        ctx.set_error("AOM Gaussian kernel length must not exceed 501");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t build_gaussian_kernel(::n4m::core::Context& ctx,
                                                 const ::n4m::core::OperatorEntry& entry,
                                                 std::vector<double>& kernel) {
    GaussianParams params;
    n4m_status_t status = parse_gaussian(ctx, entry, params);
    if (status != N4M_OK) {
        return status;
    }
    const auto radius = static_cast<std::int32_t>(params.truncate * params.sigma + 0.5);
    const std::int32_t length = 2 * radius + 1;
    const double sigma2 = params.sigma * params.sigma;
    kernel.assign(static_cast<std::size_t>(length), 0.0);
    double total = 0.0;
    for (std::int32_t i = 0; i < length; ++i) {
        const double x = static_cast<double>(i - radius);
        const double value = std::exp(-0.5 * x * x / sigma2);
        kernel[static_cast<std::size_t>(i)] = value;
        total += value;
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        ctx.set_error("failed to build AOM Gaussian kernel");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    if (params.normalize) {
        for (double& value : kernel) value /= total;
    }
    if (params.density_normalize) {
        const double denominator = params.sigma * std::sqrt(2.0 * std::acos(-1.0));
        for (double& value : kernel) value /= denominator;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t apply_xcorr_zero_pad(const std::vector<double>& values,
                                                std::size_t rows,
                                                std::size_t cols,
                                                const std::vector<double>& kernel,
                                                std::vector<double>& out) {
    if (kernel.empty()) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::int64_t half = static_cast<std::int64_t>((kernel.size() - 1U) / 2U);
    out.assign(rows * cols, 0.0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            double sum = 0.0;
            for (std::size_t k = 0; k < kernel.size(); ++k) {
                const std::int64_t source =
                    static_cast<std::int64_t>(col) +
                    static_cast<std::int64_t>(k) - half;
                if (source >= 0 && source < static_cast<std::int64_t>(cols)) {
                    sum += kernel[k] * values[idx(row, cols, static_cast<std::size_t>(source))];
                }
            }
            out[idx(row, cols, col)] = sum;
        }
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t apply_savgol(::n4m::core::Context& ctx,
                                        const std::vector<double>& values,
                                        std::size_t rows,
                                        std::size_t cols,
                                        const SavGolParams& params,
                                        std::vector<double>& out) {
    std::vector<double> coeffs;
    n4m_status_t status = compute_savgol_coeffs(ctx, params, coeffs);
    if (status != N4M_OK) {
        return status;
    }
    return apply_xcorr_zero_pad(values, rows, cols, coeffs, out);
}

[[nodiscard]] n4m_status_t build_xcorr_banded_operator(
    ::n4m::core::Context& ctx,
    std::int64_t n_features,
    const std::vector<double>& kernel,
    ::n4m::core::BandedLinearOperator& out) {
    out = ::n4m::core::BandedLinearOperator{};
    if (n_features <= 0) {
        ctx.set_error("AOM banded operator requires a positive feature count");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (kernel.empty()) {
        ctx.set_error("AOM banded operator kernel must not be empty");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto p = static_cast<std::size_t>(n_features);
    if (p > static_cast<std::size_t>(
                std::numeric_limits<std::int32_t>::max() - 1)) {
        ctx.set_error("AOM banded operator feature count exceeds int32 storage");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (double value : kernel) {
        if (!std::isfinite(value)) {
            ctx.set_error("AOM banded operator kernel contains NaN or Inf");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }

    out.n_features = n_features;
    out.offsets.assign(p + 1U, 0);
    out.src_indices.reserve(p * kernel.size());
    out.coeffs.reserve(p * kernel.size());
    const std::int64_t half =
        static_cast<std::int64_t>((kernel.size() - 1U) / 2U);
    const auto max_entries =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    for (std::size_t col = 0; col < p; ++col) {
        out.offsets[col] =
            static_cast<std::int32_t>(out.src_indices.size());
        for (std::size_t k = 0; k < kernel.size(); ++k) {
            const double coeff = kernel[k];
            if (coeff == 0.0) {
                continue;
            }
            const std::int64_t source =
                static_cast<std::int64_t>(col) +
                static_cast<std::int64_t>(k) - half;
            if (source >= 0 && source < n_features) {
                if (out.src_indices.size() >= max_entries) {
                    ctx.set_error("AOM banded operator has too many non-zero entries");
                    out = ::n4m::core::BandedLinearOperator{};
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                out.src_indices.push_back(static_cast<std::int32_t>(source));
                out.coeffs.push_back(coeff);
            }
        }
    }
    out.offsets[p] = static_cast<std::int32_t>(out.src_indices.size());
    return N4M_OK;
}

[[nodiscard]] n4m_status_t build_finite_difference_kernel(
    ::n4m::core::Context& ctx,
    const ::n4m::core::OperatorEntry& entry,
    std::vector<double>& kernel);

[[nodiscard]] n4m_status_t build_norris_williams_kernel(
    ::n4m::core::Context& ctx,
    const ::n4m::core::OperatorEntry& entry,
    std::vector<double>& kernel);

[[nodiscard]] n4m_status_t build_fck_kernel(::n4m::core::Context& ctx,
                                            const ::n4m::core::OperatorEntry& entry,
                                            std::vector<double>& kernel);

[[nodiscard]] n4m_status_t apply_detrend_poly(::n4m::core::Context& ctx,
                                              const std::vector<double>& values,
                                              std::size_t rows,
                                              std::size_t cols,
                                              std::int32_t degree,
                                              std::vector<double>& out) {
    if (degree < 0) {
        ctx.set_error("AOM detrend degree must be non-negative");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (static_cast<std::size_t>(degree) >= cols) {
        ctx.set_error("AOM detrend degree must be smaller than the column count");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto terms = static_cast<std::size_t>(degree) + 1U;
    std::vector<double> x(cols, 0.0);
    for (std::size_t col = 0; col < cols; ++col) {
        x[col] = cols > 1U
            ? -1.0 + 2.0 * static_cast<double>(col) / static_cast<double>(cols - 1U)
            : 0.0;
    }

    std::vector<double> powers(cols * terms, 1.0);
    for (std::size_t col = 0; col < cols; ++col) {
        for (std::size_t term = 1; term < terms; ++term) {
            powers[idx(col, terms, term)] =
                powers[idx(col, terms, term - 1U)] * x[col];
        }
    }

    std::vector<double> gram(terms * terms, 0.0);
    for (std::size_t row_term = 0; row_term < terms; ++row_term) {
        for (std::size_t col_term = 0; col_term < terms; ++col_term) {
            double sum = 0.0;
            for (std::size_t col = 0; col < cols; ++col) {
                sum += powers[idx(col, terms, row_term)] *
                       powers[idx(col, terms, col_term)];
            }
            gram[idx(row_term, terms, col_term)] = sum;
        }
    }

    std::vector<double> projections(rows * terms, 0.0), rhs(terms), coeffs, trend(cols);
    const auto width = static_cast<std::int64_t>(cols);
    const auto count = static_cast<std::int64_t>(terms);
    const n4m_status_t status = n4m_multiply_add(
        static_cast<std::int64_t>(rows), count, width, 1.0, {values.data(), width, 1},
        {powers.data(), count, 1}, projections.data(), count, N4M_WHOLE);
    if (status != N4M_OK) return status;
    out.resize(rows * cols);
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(projections.data() + row * terms, terms, rhs.data());
        if (!solve_linear_system(gram, rhs, terms, coeffs)) {
            ctx.set_error("failed to solve AOM detrend normal equations");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        std::fill(trend.begin(), trend.end(), 0.0);
        for (std::size_t term = 0; term < terms; ++term) {
            for (std::size_t col = 0; col < cols; ++col) {
                trend[col] += coeffs[term] * powers[idx(col, terms, term)];
            }
        }
        for (std::size_t col = 0; col < cols; ++col) {
            out[idx(row, cols, col)] = values[idx(row, cols, col)] - trend[col];
        }
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t apply_finite_difference(::n4m::core::Context& ctx,
                                                   const ::n4m::core::OperatorEntry& entry,
                                                   const std::vector<double>& values,
                                                   std::size_t rows,
                                                   std::size_t cols,
                                                   std::vector<double>& out) {
    std::vector<double> kernel;
    n4m_status_t status = build_finite_difference_kernel(ctx, entry, kernel);
    if (status != N4M_OK) {
        return status;
    }
    return apply_xcorr_zero_pad(values, rows, cols, kernel, out);
}

[[nodiscard]] n4m_status_t build_finite_difference_kernel(
    ::n4m::core::Context& ctx,
    const ::n4m::core::OperatorEntry& entry,
    std::vector<double>& kernel) {
    std::int32_t order = 1;
    if (!entry.params.empty()) {
        if (entry.params.size() != 1U) {
            ctx.set_error("AOM finite difference expects zero params or one order param");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const n4m_status_t status = parse_integer_param(ctx,
                                                        entry.params[0],
                                                        1,
                                                        2,
                                                        "AOM finite difference order",
                                                        order);
        if (status != N4M_OK) {
            return status;
        }
    }
    if (order == 1) {
        kernel = {-0.5, 0.0, 0.5};
    } else {
        kernel = {1.0, -2.0, 1.0};
    }
    return N4M_OK;
}

struct NorrisWilliamsParams {
    std::int32_t smoothing{5};
    std::int32_t gap{5};
    std::int32_t derivative_order{1};
};

[[nodiscard]] n4m_status_t parse_norris_williams(::n4m::core::Context& ctx,
                                                 const ::n4m::core::OperatorEntry& entry,
                                                 NorrisWilliamsParams& params) {
    params = NorrisWilliamsParams{};
    if (entry.params.empty()) {
        return N4M_OK;
    }
    if (entry.params.size() != 3U) {
        ctx.set_error("AOM Norris-Williams expects zero params or smoothing/gap/derivative_order");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_status_t status = parse_integer_param(ctx,
                                              entry.params[0],
                                              1,
                                              101,
                                              "AOM Norris-Williams smoothing",
                                              params.smoothing);
    if (status != N4M_OK) {
        return status;
    }
    status = parse_integer_param(ctx,
                                 entry.params[1],
                                 1,
                                 101,
                                 "AOM Norris-Williams gap",
                                 params.gap);
    if (status != N4M_OK) {
        return status;
    }
    status = parse_integer_param(ctx,
                                 entry.params[2],
                                 1,
                                 2,
                                 "AOM Norris-Williams derivative order",
                                 params.derivative_order);
    if (status != N4M_OK) {
        return status;
    }
    if ((params.smoothing % 2) == 0) {
        ctx.set_error("AOM Norris-Williams smoothing must be odd");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] std::vector<double> convolve(const std::vector<double>& left,
                                           const std::vector<double>& right) {
    std::vector<double> out(left.size() + right.size() - 1U, 0.0);
    for (std::size_t i = 0; i < left.size(); ++i) {
        for (std::size_t j = 0; j < right.size(); ++j) {
            out[i + j] += left[i] * right[j];
        }
    }
    return out;
}

[[nodiscard]] n4m_status_t apply_norris_williams(::n4m::core::Context& ctx,
                                                 const ::n4m::core::OperatorEntry& entry,
                                                 const std::vector<double>& values,
                                                 std::size_t rows,
                                                 std::size_t cols,
                                                 std::vector<double>& out) {
    std::vector<double> kernel;
    n4m_status_t status = build_norris_williams_kernel(ctx, entry, kernel);
    if (status != N4M_OK) {
        return status;
    }
    return apply_xcorr_zero_pad(values, rows, cols, kernel, out);
}

[[nodiscard]] n4m_status_t build_norris_williams_kernel(
    ::n4m::core::Context& ctx,
    const ::n4m::core::OperatorEntry& entry,
    std::vector<double>& kernel) {
    NorrisWilliamsParams params;
    n4m_status_t status = parse_norris_williams(ctx, entry, params);
    if (status != N4M_OK) {
        return status;
    }
    std::vector<double> smooth(static_cast<std::size_t>(params.smoothing),
                               1.0 / static_cast<double>(params.smoothing));
    std::vector<double> gap_kernel(static_cast<std::size_t>(2 * params.gap + 1), 0.0);
    gap_kernel.front() = -1.0 / (2.0 * static_cast<double>(params.gap));
    gap_kernel.back() = 1.0 / (2.0 * static_cast<double>(params.gap));
    kernel = convolve(smooth, gap_kernel);
    if (params.derivative_order == 2) {
        kernel = convolve(kernel, gap_kernel);
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t apply_whittaker(::n4m::core::Context& ctx,
                                           const ::n4m::core::OperatorEntry& entry,
                                           const std::vector<double>& values,
                                           std::size_t rows,
                                           std::size_t cols,
                                           std::vector<double>& out) {
    double lambda = 1000.0;
    if (!entry.params.empty()) {
        if (entry.params.size() != 1U) {
            ctx.set_error("AOM Whittaker expects zero params or one lambda param");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        lambda = entry.params[0];
    }
    if (!std::isfinite(lambda) || lambda <= 0.0) {
        ctx.set_error("AOM Whittaker lambda must be finite and positive");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    const auto n = static_cast<std::int64_t>(cols);
    std::vector<double> main(cols), super1(cols), super2(cols), lower(2U * cols), pivots(cols);
    n4m_second_diff_penalty_pent5(n, lambda, main.data(), super1.data(), super2.data());
    for (double& value : main) value += 1.0;
    n4m_status_t status = n4m_banded5_factor_into(lower.data(), pivots.data(), main.data(),
                                                  super1.data(), super2.data(), n);
    out.resize(rows * cols);
    for (std::size_t row = 0; row < rows && status == N4M_OK; ++row) {
        status = n4m_banded5_solve_into(lower.data(), pivots.data(), n, values.data() + row * cols,
                                        out.data() + row * cols);
    }
    if (status != N4M_OK) ctx.set_error("failed to solve AOM Whittaker system");
    return status;
}

struct FckParams {
    double alpha{1.0};
    double scale{1.0};
    std::int32_t kernel_size{31};
    double sigma{3.0};
};

[[nodiscard]] n4m_status_t parse_fck(::n4m::core::Context& ctx,
                                     const ::n4m::core::OperatorEntry& entry,
                                     FckParams& params) {
    params = FckParams{};
    if (entry.params.empty()) {
        return N4M_OK;
    }
    if (entry.params.size() != 1U && entry.params.size() != 4U) {
        ctx.set_error("AOM FCK expects zero params, alpha, or alpha/scale/kernel_size/sigma");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    params.alpha = entry.params[0];
    if (entry.params.size() == 4U) {
        params.scale = entry.params[1];
        n4m_status_t status = parse_integer_param(ctx,
                                                  entry.params[2],
                                                  3,
                                                  501,
                                                  "AOM FCK kernel size",
                                                  params.kernel_size);
        if (status != N4M_OK) {
            return status;
        }
        params.sigma = entry.params[3];
    }
    if (!std::isfinite(params.alpha) || params.alpha < 0.0) {
        ctx.set_error("AOM FCK alpha must be finite and non-negative");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(params.scale) || params.scale <= 0.0) {
        ctx.set_error("AOM FCK scale must be finite and positive");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if ((params.kernel_size % 2) == 0) {
        ctx.set_error("AOM FCK kernel size must be odd");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(params.sigma) || params.sigma <= 0.0) {
        ctx.set_error("AOM FCK sigma must be finite and positive");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t apply_fck(::n4m::core::Context& ctx,
                                     const ::n4m::core::OperatorEntry& entry,
                                     const std::vector<double>& values,
                                     std::size_t rows,
                                     std::size_t cols,
                                     std::vector<double>& out) {
    std::vector<double> kernel;
    n4m_status_t status = build_fck_kernel(ctx, entry, kernel);
    if (status != N4M_OK) {
        return status;
    }
    return apply_xcorr_zero_pad(values, rows, cols, kernel, out);
}

[[nodiscard]] n4m_status_t apply_gaussian(::n4m::core::Context& ctx,
                                          const ::n4m::core::OperatorEntry& entry,
                                          const std::vector<double>& values,
                                          std::size_t rows,
                                          std::size_t cols,
                                          std::vector<double>& out) {
    std::vector<double> kernel;
    n4m_status_t status = build_gaussian_kernel(ctx, entry, kernel);
    if (status != N4M_OK) {
        return status;
    }
    return apply_xcorr_zero_pad(values, rows, cols, kernel, out);
}

[[nodiscard]] n4m_status_t build_fck_kernel(::n4m::core::Context& ctx,
                                            const ::n4m::core::OperatorEntry& entry,
                                            std::vector<double>& kernel) {
    FckParams params;
    n4m_status_t status = parse_fck(ctx, entry, params);
    if (status != N4M_OK) {
        return status;
    }

    const std::int32_t half = params.kernel_size / 2;
    kernel.assign(static_cast<std::size_t>(params.kernel_size), 0.0);
    for (std::int32_t i = 0; i < params.kernel_size; ++i) {
        const double x = static_cast<double>(i - half) * params.scale;
        const double gauss = std::exp(-0.5 * (x / params.sigma) * (x / params.sigma));
        if (params.alpha < 0.1) {
            kernel[static_cast<std::size_t>(i)] = gauss;
        } else {
            constexpr double kEps = 1e-8;
            const double sign = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
            const double frac = sign * std::pow(std::fabs(x) + kEps, params.alpha);
            kernel[static_cast<std::size_t>(i)] = gauss * frac;
        }
    }
    if (params.alpha >= 0.1) {
        double mean = 0.0;
        for (double value : kernel) {
            mean += value;
        }
        mean /= static_cast<double>(kernel.size());
        for (double& value : kernel) {
            value -= mean;
        }
    }
    double norm = 1e-8;
    for (double value : kernel) {
        norm += std::fabs(value);
    }
    for (double& value : kernel) {
        value /= norm;
    }
    return N4M_OK;
}

}  // namespace

namespace n4m::core {

n4m_status_t transform_aom_strict_operator(Context& ctx,
                                           const OperatorEntry& entry,
                                           const n4m_matrix_view_t& X,
                                           std::vector<double>& out) {
    n4m_status_t status = validate_float_view(ctx, X, "X");
    if (status != N4M_OK) {
        out.clear();
        return status;
    }

    std::vector<double> values;
    status = copy_matrix_checked(ctx, X, values);
    if (status != N4M_OK) {
        out.clear();
        return status;
    }

    const auto rows = static_cast<std::size_t>(X.rows);
    const auto cols = static_cast<std::size_t>(X.cols);
    switch (entry.kind) {
        case N4M_OP_IDENTITY:
            status = require_no_params(ctx, entry, "AOM identity");
            if (status == N4M_OK) {
                out = std::move(values);
            }
            break;
        case N4M_OP_DETREND_POLY: {
            std::int32_t degree = 1;
            status = parse_degree(ctx, entry, degree);
            if (status == N4M_OK) {
                status = apply_detrend_poly(ctx, values, rows, cols, degree, out);
            }
            break;
        }
        case N4M_OP_SAVGOL_SMOOTH: {
            SavGolParams params;
            status = parse_savgol_smooth(ctx, entry, params);
            if (status == N4M_OK) {
                status = apply_savgol(ctx, values, rows, cols, params, out);
            }
            break;
        }
        case N4M_OP_SAVGOL_DERIVATIVE: {
            SavGolParams params;
            status = parse_savgol_derivative(ctx, entry, params);
            if (status == N4M_OK) {
                status = apply_savgol(ctx, values, rows, cols, params, out);
            }
            break;
        }
        case N4M_OP_NORRIS_WILLIAMS:
            status = apply_norris_williams(ctx, entry, values, rows, cols, out);
            break;
        case N4M_OP_FINITE_DIFFERENCE:
            status = apply_finite_difference(ctx, entry, values, rows, cols, out);
            break;
        case N4M_OP_GAUSSIAN:
            status = apply_gaussian(ctx, entry, values, rows, cols, out);
            break;
        case N4M_OP_WHITTAKER:
            status = apply_whittaker(ctx, entry, values, rows, cols, out);
            break;
        case N4M_OP_FCK:
            status = apply_fck(ctx, entry, values, rows, cols, out);
            break;
        default:
            ctx.set_errorf("operator %d is not a supported strict-linear AOM operator",
                           static_cast<int>(entry.kind));
            status = N4M_ERR_UNSUPPORTED;
            break;
    }

    if (status != N4M_OK) {
        out.clear();
        return status;
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t build_aom_banded_operator(Context& ctx,
                                       const OperatorEntry& entry,
                                       std::int64_t n_features,
                                       BandedLinearOperator& out) {
    out = BandedLinearOperator{};
    if (n_features <= 0) {
        ctx.set_error("AOM banded operator requires a positive feature count");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    n4m_status_t status = N4M_OK;
    std::vector<double> kernel;
    switch (entry.kind) {
        case N4M_OP_IDENTITY:
            status = require_no_params(ctx, entry, "AOM identity");
            if (status != N4M_OK) {
                return status;
            }
            kernel = {1.0};
            break;
        case N4M_OP_SAVGOL_SMOOTH: {
            SavGolParams params;
            status = parse_savgol_smooth(ctx, entry, params);
            if (status != N4M_OK) {
                return status;
            }
            status = compute_savgol_coeffs(ctx, params, kernel);
            if (status != N4M_OK) {
                return status;
            }
            break;
        }
        case N4M_OP_SAVGOL_DERIVATIVE: {
            SavGolParams params;
            status = parse_savgol_derivative(ctx, entry, params);
            if (status != N4M_OK) {
                return status;
            }
            status = compute_savgol_coeffs(ctx, params, kernel);
            if (status != N4M_OK) {
                return status;
            }
            break;
        }
        case N4M_OP_NORRIS_WILLIAMS:
            status = build_norris_williams_kernel(ctx, entry, kernel);
            if (status != N4M_OK) {
                return status;
            }
            break;
        case N4M_OP_FINITE_DIFFERENCE:
            status = build_finite_difference_kernel(ctx, entry, kernel);
            if (status != N4M_OK) {
                return status;
            }
            break;
        case N4M_OP_GAUSSIAN:
            status = build_gaussian_kernel(ctx, entry, kernel);
            if (status != N4M_OK) {
                return status;
            }
            break;
        case N4M_OP_FCK:
            status = build_fck_kernel(ctx, entry, kernel);
            if (status != N4M_OK) {
                return status;
            }
            break;
        case N4M_OP_DETREND_POLY:
        case N4M_OP_WHITTAKER:
            ctx.set_error("AOM operator is not banded under the current moment route");
            return N4M_ERR_UNSUPPORTED;
        default:
            ctx.set_errorf("operator %d is not a supported banded AOM operator",
                           static_cast<int>(entry.kind));
            return N4M_ERR_UNSUPPORTED;
    }

    status = build_xcorr_banded_operator(ctx, n_features, kernel, out);
    if (status != N4M_OK) {
        out = BandedLinearOperator{};
        return status;
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t fold_aom_chain(Context& ctx,
                            const std::vector<OperatorEntry>& chain,
                            std::int64_t n_features,
                            std::int64_t n_targets,
                            const std::vector<double>& coefficients,
                            std::vector<double>& out) {
    if (n_features <= 0 || n_targets <= 0 ||
        coefficients.size() !=
            static_cast<std::size_t>(n_features) * static_cast<std::size_t>(n_targets)) {
        ctx.set_error("AOM coefficient folding received inconsistent dimensions");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto p = static_cast<std::size_t>(n_features);
    const auto q = static_cast<std::size_t>(n_targets);
    std::vector<double> rows(p * q), next;  // one target per row
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t t = 0; t < q; ++t) rows[t * p + j] = coefficients[j * q + t];
    }
    for (auto entry = chain.rbegin(); entry != chain.rend(); ++entry) {
        n4m_status_t status = N4M_OK;
        if (entry->kind == N4M_OP_IDENTITY || entry->kind == N4M_OP_DETREND_POLY ||
            entry->kind == N4M_OP_WHITTAKER) {  // symmetric operators
            const n4m_matrix_view_t view{rows.data(), n_targets, n_features, n_features, 1,
                                         N4M_DTYPE_F64, 0};
            status = transform_aom_strict_operator(ctx, *entry, view, next);
        } else {
            BandedLinearOperator op;
            status = build_aom_banded_operator(ctx, *entry, n_features, op);
            if (status == N4M_OK) next.assign(p * q, 0.0);
            for (std::size_t t = 0; t < q && status == N4M_OK; ++t) {
                const double* from = rows.data() + t * p;
                double* to = next.data() + t * p;
                for (std::size_t j = 0; j < p; ++j) {
                    const auto end = static_cast<std::size_t>(op.offsets[j + 1U]);
                    for (auto k = static_cast<std::size_t>(op.offsets[j]); k < end; ++k) {
                        to[op.src_indices[k]] += op.coeffs[k] * from[j];
                    }
                }
            }
        }
        if (status != N4M_OK) return status;
        rows.swap(next);
    }
    out.resize(p * q);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t t = 0; t < q; ++t) out[j * q + t] = rows[t * p + j];
    }
    return N4M_OK;
}

}  // namespace n4m::core
