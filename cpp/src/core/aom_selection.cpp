// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/aom_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "core/aom_operators.hpp"
#include "core/component_coefficients.hpp"
#include "core/common/dense.h"
#include "core/common/matrix_view.hpp"
#include "core/model.hpp"
#include "core/operator_entry.hpp"
#include "core/common/status.hpp"

namespace {

[[nodiscard]] std::size_t idx(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

[[nodiscard]] bool checked_matrix_size(std::int64_t rows,
                                       std::int64_t cols,
                                       std::size_t& out) noexcept {
    if (rows < 0 || cols < 0) {
        return false;
    }
    const auto urows = static_cast<std::size_t>(rows);
    const auto ucols = static_cast<std::size_t>(cols);
    if (ucols != 0U &&
        urows > std::numeric_limits<std::size_t>::max() / ucols) {
        return false;
    }
    out = urows * ucols;
    return true;
}

[[nodiscard]] n4m_matrix_view_t rowmajor_f64_view(std::vector<double>& values,
                                                  std::int64_t rows,
                                                  std::int64_t cols) noexcept {
    n4m_matrix_view_t view{};
    view.data = values.data();
    view.rows = rows;
    view.cols = cols;
    view.row_stride = cols > 0 ? cols : 1;
    view.col_stride = 1;
    view.dtype = N4M_DTYPE_F64;
    return view;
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

[[nodiscard]] n4m_status_t copy_rows(::n4m::core::Context& ctx,
                                     const n4m_matrix_view_t& view,
                                     const std::vector<std::int64_t>& rows,
                                     const char* name,
                                     std::vector<double>& out) {
    std::size_t n_values = 0;
    if (!checked_matrix_size(static_cast<std::int64_t>(rows.size()),
                             view.cols,
                             n_values)) {
        ctx.set_errorf("%s row selection shape is too large", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out.assign(n_values, 0.0);
    const auto n_rows = static_cast<std::uint64_t>(view.rows);
    const auto cols = static_cast<std::size_t>(view.cols);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const std::int64_t source = rows[i];
        if (source < 0 || static_cast<std::uint64_t>(source) >= n_rows) {
            ctx.set_errorf("%s row index out of range: %lld",
                           name,
                           static_cast<long long>(source));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto src_row = static_cast<std::size_t>(source);
        double* target = out.data() + i * cols;
        ::n4m::core::copy_row(view, src_row, target);
        if (!::n4m::core::all_finite(target, cols)) {
            ctx.set_errorf("%s contains NaN or Inf", name);
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t validate_plan(::n4m::core::Context& ctx,
                                         const ::n4m::core::ValidationPlan& plan,
                                         std::int64_t n_samples) {
    if (plan.folds.empty()) {
        ctx.set_error("AOM selection requires at least one validation fold");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (plan.n_samples != 0 && plan.n_samples != n_samples) {
        ctx.set_errorf("validation plan sample count (%lld) must match X rows (%lld)",
                       static_cast<long long>(plan.n_samples),
                       static_cast<long long>(n_samples));
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (n_samples <= 0) {
        ctx.set_error("AOM selection requires a positive sample count");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<std::uint8_t> mask;
    try {
        mask.assign(static_cast<std::size_t>(n_samples), 0U);
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory validating AOM selection plan");
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (std::size_t fold_idx = 0; fold_idx < plan.folds.size(); ++fold_idx) {
        const auto& fold = plan.folds[fold_idx];
        if (fold.train_indices.empty() || fold.test_indices.empty()) {
            ctx.set_errorf("AOM selection fold %lu has empty train or test split",
                           static_cast<unsigned long>(fold_idx));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::fill(mask.begin(), mask.end(), static_cast<std::uint8_t>(0));
        for (const auto sample : fold.train_indices) {
            if (sample < 0 || sample >= n_samples) {
                ctx.set_errorf("AOM selection fold %lu train index %lld out of [0, %lld)",
                               static_cast<unsigned long>(fold_idx),
                               static_cast<long long>(sample),
                               static_cast<long long>(n_samples));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            auto& slot = mask[static_cast<std::size_t>(sample)];
            if (slot != 0U) {
                ctx.set_errorf("AOM selection fold %lu train index %lld is duplicated",
                               static_cast<unsigned long>(fold_idx),
                               static_cast<long long>(sample));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            slot = 1U;
        }
        for (const auto sample : fold.test_indices) {
            if (sample < 0 || sample >= n_samples) {
                ctx.set_errorf("AOM selection fold %lu test index %lld out of [0, %lld)",
                               static_cast<unsigned long>(fold_idx),
                               static_cast<long long>(sample),
                               static_cast<long long>(n_samples));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            auto& slot = mask[static_cast<std::size_t>(sample)];
            if (slot == 1U) {
                ctx.set_errorf(
                    "AOM selection fold %lu has test index %lld overlapping train set",
                    static_cast<unsigned long>(fold_idx),
                    static_cast<long long>(sample));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            if (slot == 2U) {
                ctx.set_errorf("AOM selection fold %lu test index %lld is duplicated",
                               static_cast<unsigned long>(fold_idx),
                               static_cast<long long>(sample));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            slot = 2U;
        }
    }
    return N4M_OK;
}

// `max_components` is an upper limit: it is reduced to the columns and to the
// rows of the smallest training fold, the most that a fold can compute.
[[nodiscard]] n4m_status_t validate_request(::n4m::core::Context& ctx,
                                            const ::n4m::core::Config& cfg,
                                            const ::n4m::core::OperatorBank& bank,
                                            const n4m_matrix_view_t& X,
                                            const n4m_matrix_view_t& Y,
                                            const ::n4m::core::ValidationPlan& plan,
                                            std::int32_t& max_components) {
    n4m_status_t status = validate_float_view(ctx, X, "X");
    if (status != N4M_OK) {
        return status;
    }
    status = validate_float_view(ctx, Y, "Y");
    if (status != N4M_OK) {
        return status;
    }
    if (X.rows != Y.rows) {
        ctx.set_error("X and Y must have the same number of rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (bank.entries().empty()) {
        ctx.set_error("AOM selection requires at least one operator");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (bank.entries().size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        ctx.set_error("AOM operator count is too large");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (max_components < 1) {
        ctx.set_error("max_components must be >= 1");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cfg.algorithm != N4M_ALGO_PLS_REGRESSION ||
        cfg.solver != N4M_SOLVER_SIMPLS ||
        cfg.deflation != N4M_DEFLATION_REGRESSION) {
        ctx.set_error("AOM selection currently supports SIMPLS regression only");
        return N4M_ERR_UNSUPPORTED;
    }
    status = validate_plan(ctx, plan, X.rows);
    if (status != N4M_OK) {
        return status;
    }
    std::int64_t limit = X.cols;
    for (const auto& fold : plan.folds) {
        limit = std::min(limit, static_cast<std::int64_t>(fold.train_indices.size()));
    }
    max_components = static_cast<std::int32_t>(
        std::min<std::int64_t>(max_components, std::max<std::int64_t>(limit, 1)));
    return N4M_OK;
}

[[nodiscard]] n4m_status_t transform_with_operator(::n4m::core::Context& ctx,
                                                   const ::n4m::core::OperatorEntry& entry,
                                                   const n4m_matrix_view_t& apply_x,
                                                   std::vector<double>& transformed) {
    return ::n4m::core::transform_aom_strict_operator(ctx, entry, apply_x, transformed);
}

[[nodiscard]] double prefix_rmse(const ::n4m::core::Model& model,
                                 const std::vector<double>& coefficients_by_component,
                                 std::int32_t prefix,
                                 const std::vector<double>& X,
                                 const std::vector<double>& Y,
                                 std::size_t rows) {
    const auto p = static_cast<std::size_t>(model.n_features);
    const auto q = static_cast<std::size_t>(model.n_targets);
    const std::size_t block = static_cast<std::size_t>(prefix - 1) * p * q;
    double sumsq = 0.0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t target = 0; target < q; ++target) {
            double prediction = model.y_mean[target];
            for (std::size_t feature = 0; feature < p; ++feature) {
                const double centered = X[idx(row, p, feature)] - model.x_mean[feature];
                prediction += centered *
                    coefficients_by_component[block + idx(feature, q, target)];
            }
            const double residual = prediction - Y[idx(row, q, target)];
            sumsq += residual * residual;
        }
    }
    return std::sqrt(sumsq / static_cast<double>(rows * q));
}

[[nodiscard]] n4m_status_t score_operator(::n4m::core::Context& ctx,
                                          const ::n4m::core::Config& cfg,
                                          const ::n4m::core::OperatorEntry& entry,
                                          const n4m_matrix_view_t& X,
                                          const n4m_matrix_view_t& Y,
                                          const ::n4m::core::ValidationPlan& plan,
                                          std::int32_t max_components,
                                          std::vector<double>& curve) {
    const double inf = std::numeric_limits<double>::infinity();
    curve.assign(static_cast<std::size_t>(max_components), 0.0);
    std::vector<std::int32_t> counts(static_cast<std::size_t>(max_components), 0);
    std::vector<unsigned char> invalid(static_cast<std::size_t>(max_components), 0U);

    for (const auto& fold : plan.folds) {
        if (fold.train_indices.empty() || fold.test_indices.empty()) {
            ctx.set_error("AOM global selection received an empty validation fold");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        std::vector<double> train_x;
        std::vector<double> train_y;
        std::vector<double> test_x;
        std::vector<double> test_y;
        n4m_status_t status = copy_rows(ctx, X, fold.train_indices, "X train", train_x);
        if (status != N4M_OK) {
            return status;
        }
        status = copy_rows(ctx, Y, fold.train_indices, "Y train", train_y);
        if (status != N4M_OK) {
            return status;
        }
        status = copy_rows(ctx, X, fold.test_indices, "X test", test_x);
        if (status != N4M_OK) {
            return status;
        }
        status = copy_rows(ctx, Y, fold.test_indices, "Y test", test_y);
        if (status != N4M_OK) {
            return status;
        }

        n4m_matrix_view_t train_x_view = rowmajor_f64_view(train_x,
                                                           static_cast<std::int64_t>(fold.train_indices.size()),
                                                           X.cols);
        n4m_matrix_view_t train_y_view = rowmajor_f64_view(train_y,
                                                           static_cast<std::int64_t>(fold.train_indices.size()),
                                                           Y.cols);
        n4m_matrix_view_t test_x_view = rowmajor_f64_view(test_x,
                                                          static_cast<std::int64_t>(fold.test_indices.size()),
                                                          X.cols);

        std::vector<double> train_xt;
        std::vector<double> test_xt;
        status = transform_with_operator(ctx, entry, train_x_view, train_xt);
        if (status != N4M_OK) {
            return status;
        }
        status = transform_with_operator(ctx, entry, test_x_view, test_xt);
        if (status != N4M_OK) {
            return status;
        }

        n4m_matrix_view_t train_xt_view = rowmajor_f64_view(train_xt,
                                                            static_cast<std::int64_t>(fold.train_indices.size()),
                                                            X.cols);
        ::n4m::core::Config local_cfg = cfg;
        local_cfg.n_components = max_components;
        local_cfg.scale_x = 0;
        local_cfg.scale_y = 0;
        std::unique_ptr<::n4m::core::Model> model;
        status = ::n4m::core::fit_model(ctx, local_cfg, train_xt_view, train_y_view, model);
        if (status != N4M_OK || !model) {
            for (std::int32_t k = 0; k < max_components; ++k) {
                invalid[static_cast<std::size_t>(k)] = 1U;
            }
            continue;
        }

        std::vector<double> coefficients_by_component;
        status = ::n4m::core::compute_regression_coefficients_by_component(ctx,
                                                                               *model,
                                                                               coefficients_by_component);
        if (status != N4M_OK) {
            for (std::int32_t k = 0; k < max_components; ++k) {
                invalid[static_cast<std::size_t>(k)] = 1U;
            }
            continue;
        }

        const std::int32_t actual_components = std::min(model->n_components, max_components);
        for (std::int32_t k = 1; k <= actual_components; ++k) {
            const double rmse = prefix_rmse(*model,
                                            coefficients_by_component,
                                            k,
                                            test_xt,
                                            test_y,
                                            fold.test_indices.size());
            if (!std::isfinite(rmse)) {
                invalid[static_cast<std::size_t>(k - 1)] = 1U;
                continue;
            }
            curve[static_cast<std::size_t>(k - 1)] += rmse;
            counts[static_cast<std::size_t>(k - 1)] += 1;
        }
        for (std::int32_t k = actual_components + 1; k <= max_components; ++k) {
            invalid[static_cast<std::size_t>(k - 1)] = 1U;
        }
    }

    for (std::int32_t k = 0; k < max_components; ++k) {
        const auto pos = static_cast<std::size_t>(k);
        if (invalid[pos] != 0U ||
            counts[pos] != static_cast<std::int32_t>(plan.folds.size())) {
            curve[pos] = inf;
        } else {
            curve[pos] /= static_cast<double>(counts[pos]);
        }
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t fit_selected_predictions(::n4m::core::Context& ctx,
                                                    const ::n4m::core::Config& cfg,
                                                    const ::n4m::core::OperatorEntry& entry,
                                                    const n4m_matrix_view_t& X,
                                                    const n4m_matrix_view_t& Y,
                                                    std::int32_t n_components,
                                                    std::vector<double>& predictions,
                                                    std::vector<double>& coefficients,
                                                    std::vector<double>& input_coefficients,
                                                    std::vector<double>& intercept,
                                                    std::vector<double>& score_directions) {
    std::vector<double> xt;
    n4m_status_t status = transform_with_operator(ctx, entry, X, xt);
    if (status != N4M_OK) {
        return status;
    }
    n4m_matrix_view_t xt_view = rowmajor_f64_view(xt, X.rows, X.cols);
    ::n4m::core::Config local_cfg = cfg;
    local_cfg.n_components = n_components;
    local_cfg.scale_x = 0;
    local_cfg.scale_y = 0;
    std::unique_ptr<::n4m::core::Model> model;
    status = ::n4m::core::fit_model(ctx, local_cfg, xt_view, Y, model);
    if (status != N4M_OK || !model) {
        return status == N4M_OK ? N4M_ERR_INTERNAL : status;
    }
    const auto p = static_cast<std::size_t>(X.cols);
    const auto q = static_cast<std::size_t>(Y.cols);
    if (model->coefficients.size() != p * q ||
        model->x_mean.size() != p ||
        model->y_mean.size() != q) {
        ctx.set_error("AOM selected model returned inconsistent coefficient shapes");
        return N4M_ERR_INTERNAL;
    }
    coefficients = model->coefficients;

    std::vector<double> basis(p * p, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
        basis[idx(i, p, i)] = 1.0;
    }
    std::vector<double> operator_matrix;
    n4m_matrix_view_t basis_view = rowmajor_f64_view(basis, X.cols, X.cols);
    status = transform_with_operator(ctx, entry, basis_view, operator_matrix);
    if (status != N4M_OK) {
        return status;
    }
    if (operator_matrix.size() != p * p) {
        ctx.set_error("AOM selected operator matrix has inconsistent shape");
        return N4M_ERR_INTERNAL;
    }
    const auto k = static_cast<std::size_t>(model->n_components);
    input_coefficients.assign(p * q, 0.0);
    score_directions.assign(p * k, 0.0);
    for (std::size_t src = 0; src < p; ++src) {
        for (std::size_t mid = 0; mid < p; ++mid) {
            const double value = operator_matrix[idx(src, p, mid)];
            if (value == 0.0) {
                continue;
            }
            for (std::size_t target = 0; target < q; ++target) {
                input_coefficients[idx(src, q, target)] +=
                    value * coefficients[idx(mid, q, target)];
            }
            for (std::size_t comp = 0; comp < k; ++comp) {
                score_directions[idx(src, k, comp)] += value * model->rotations_r[idx(mid, k, comp)];
            }
        }
    }
    intercept.assign(q, 0.0);
    for (std::size_t target = 0; target < q; ++target) {
        double value = model->y_mean[target];
        for (std::size_t feature = 0; feature < p; ++feature) {
            value -= model->x_mean[feature] * coefficients[idx(feature, q, target)];
        }
        intercept[target] = value;
    }

    std::size_t pred_values = 0;
    if (!checked_matrix_size(X.rows, Y.cols, pred_values)) {
        ctx.set_error("AOM prediction matrix shape is too large");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    predictions.assign(pred_values, 0.0);
    n4m_matrix_view_t pred_view = rowmajor_f64_view(predictions, X.rows, Y.cols);
    return ::n4m::core::predict_into(ctx, *model, xt_view, pred_view);
}

// A^T of an operator, whose rows are the outputs of the unit vectors. Row i holds
// the `width` columns from first[i]: a filter with a short window has a narrow band.
struct StrictOperatorMatrix {
    std::vector<double> adjoint;
    std::vector<std::size_t> first;
    std::size_t width{0};
};

// The first components of a fit, and what the next one needs.
struct PopFit {
    std::size_t capacity{0};         // columns of the matrices below
    std::vector<double> weights_z;   // p x capacity
    std::vector<double> loadings_p;  // p x capacity
    std::vector<double> loadings_q;  // q x capacity
    std::vector<double> basis_v;     // p x capacity
    std::vector<double> covariance;  // p x q, deflated
    double x_norm{0.0};
    double covariance_norm{0.0};     // before the deflation
};

// One more component. Empty vectors when the direction has vanished.
struct PopComponent {
    std::vector<double> z;
    std::vector<double> p_load;
    std::vector<double> q_load;
    std::vector<double> v;
};

[[nodiscard]] n4m_status_t copy_all_rows(::n4m::core::Context& ctx,
                                         const n4m_matrix_view_t& view,
                                         const char* name,
                                         std::vector<double>& out) {
    std::vector<std::int64_t> rows(static_cast<std::size_t>(view.rows), 0);
    for (std::int64_t row = 0; row < view.rows; ++row) {
        rows[static_cast<std::size_t>(row)] = row;
    }
    return copy_rows(ctx, view, rows, name, out);
}

void column_means(const std::vector<double>& values,
                  std::size_t rows,
                  std::size_t cols,
                  std::vector<double>& means) {
    means.assign(cols, 0.0);
    if (rows == 0U) {
        return;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            means[col] += values[idx(row, cols, col)];
        }
    }
    const double denom = static_cast<double>(rows);
    for (double& value : means) {
        value /= denom;
    }
}

void center_by_means(const std::vector<double>& values,
                     std::size_t rows,
                     std::size_t cols,
                     const std::vector<double>& means,
                     std::vector<double>& centered) {
    centered.assign(rows * cols, 0.0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            centered[idx(row, cols, col)] = values[idx(row, cols, col)] - means[col];
        }
    }
}

[[nodiscard]] double squared_norm(const std::vector<double>& values) noexcept {
    double out = 0.0;
    for (double value : values) {
        out += value * value;
    }
    return out;
}

[[nodiscard]] bool invert_square_matrix(std::vector<double> a,
                                        std::size_t n,
                                        std::vector<double>& inverse) {
    inverse.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        inverse[idx(i, n, i)] = 1.0;
    }
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        double pivot_abs = std::fabs(a[idx(col, n, col)]);
        for (std::size_t row = col + 1U; row < n; ++row) {
            const double candidate = std::fabs(a[idx(row, n, col)]);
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
                std::swap(a[idx(col, n, j)], a[idx(pivot, n, j)]);
                std::swap(inverse[idx(col, n, j)], inverse[idx(pivot, n, j)]);
            }
        }
        const double diag = a[idx(col, n, col)];
        for (std::size_t j = 0; j < n; ++j) {
            a[idx(col, n, j)] /= diag;
            inverse[idx(col, n, j)] /= diag;
        }
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = a[idx(row, n, col)];
            if (factor == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < n; ++j) {
                a[idx(row, n, j)] -= factor * a[idx(col, n, j)];
                inverse[idx(row, n, j)] -= factor * inverse[idx(col, n, j)];
            }
        }
    }
    return true;
}

[[nodiscard]] n4m_status_t build_operator_matrices(
    ::n4m::core::Context& ctx,
    const ::n4m::core::OperatorBank& bank,
    std::int64_t cols,
    std::vector<StrictOperatorMatrix>& matrices) {
    const auto p = static_cast<std::size_t>(cols);
    constexpr std::size_t kPanel = 64;
    matrices.clear();
    matrices.reserve(bank.entries().size());
    for (const auto& entry : bank.entries()) {
        // Two passes: the width of the band, then its values.
        StrictOperatorMatrix matrix;
        matrix.first.assign(p, 0);
        for (const bool measure : {true, false}) {
            if (!measure) {
                matrix.adjoint.resize(p * matrix.width);
                for (auto& first : matrix.first) first = std::min(first, p - matrix.width);
            }
            for (std::size_t start = 0; start < p; start += kPanel) {
                const std::size_t rows = std::min(kPanel, p - start);
                std::vector<double> units(rows * p, 0.0), outputs;
                for (std::size_t i = 0; i < rows; ++i) units[idx(i, p, start + i)] = 1.0;
                const n4m_status_t status = ::n4m::core::transform_aom_strict_operator(
                    ctx, entry, rowmajor_f64_view(units, static_cast<std::int64_t>(rows), cols),
                    outputs);
                if (status != N4M_OK) {
                    matrices.clear();
                    return status;
                }
                for (std::size_t i = 0; i < rows; ++i) {
                    const double* row = outputs.data() + i * p;
                    std::size_t& first = matrix.first[start + i];
                    if (measure) {
                        std::size_t last = p;
                        while (last > 0 && row[last - 1] == 0.0) --last;
                        while (first < last && row[first] == 0.0) ++first;
                        matrix.width = std::max(matrix.width, last - first);
                    } else {
                        std::copy_n(row + first, matrix.width,
                                    matrix.adjoint.data() + (start + i) * matrix.width);
                    }
                }
            }
        }
        matrices.push_back(std::move(matrix));
    }
    return N4M_OK;
}

// out += A B for dense row-major matrices, or A' B.
void add_product(const double* A, bool transposed, std::size_t m, std::size_t n, std::size_t k,
                 const double* B, double* out) {
    const auto rows = static_cast<std::int64_t>(m);
    const auto cols = static_cast<std::int64_t>(n);
    const auto depth = static_cast<std::int64_t>(k);
    const n4m_strided_t left = transposed ? n4m_strided_t{A, 1, rows} : n4m_strided_t{A, depth, 1};
    if (n4m_multiply_add(rows, cols, depth, 1.0, left, {B, cols, 1}, out, cols, N4M_WHOLE) !=
        N4M_OK) {
        throw std::bad_alloc();
    }
}

void apply_covariance(const StrictOperatorMatrix& matrix,
                      const std::vector<double>& covariance,
                      std::size_t p,
                      std::size_t q,
                      std::vector<double>& out) {
    out.assign(p * q, 0.0);
    if (matrix.width == p) {
        add_product(matrix.adjoint.data(), true, p, q, p, covariance.data(), out.data());
        return;
    }
    for (std::size_t row = 0; row < p; ++row) {
        const double* band = matrix.adjoint.data() + row * matrix.width;
        for (std::size_t target = 0; target < q; ++target) {
            const double value = covariance[idx(row, q, target)];
            double* at = out.data() + idx(matrix.first[row], q, target);
            for (std::size_t k = 0; k < matrix.width; ++k) at[k * q] += band[k] * value;
        }
    }
}

void apply_adjoint(const StrictOperatorMatrix& matrix,
                   const std::vector<double>& direction,
                   std::size_t p,
                   std::vector<double>& out) {
    out.assign(p, 0.0);
    if (matrix.width == p) {
        add_product(matrix.adjoint.data(), false, p, 1, p, direction.data(), out.data());
        return;
    }
    for (std::size_t row = 0; row < p; ++row) {
        const double* band = matrix.adjoint.data() + row * matrix.width;
        const double* at = direction.data() + matrix.first[row];
        double sum = 0.0;
        for (std::size_t k = 0; k < matrix.width; ++k) sum += band[k] * at[k];
        out[row] = sum;
    }
}

// Leading left singular vector of the covariance, zero when it has vanished.
// One target keeps the covariance itself: its caller divides by the norm.
[[nodiscard]] n4m_status_t dominant_left_direction(::n4m::core::Context& ctx,
                                                   const std::vector<double>& covariance,
                                                   std::size_t p,
                                                   std::size_t q,
                                                   std::size_t component,
                                                   double vanished,
                                                   std::vector<double>& direction) {
    if (q == 1U) {
        direction = covariance;
        return N4M_OK;
    }
    direction.assign(p, 0.0);
    if (std::sqrt(squared_norm(covariance)) < vanished) {
        return N4M_OK;
    }
    return ::n4m::core::simpls_leading_direction(ctx, covariance, p, q, component, direction);
}

void start_pop(const std::vector<double>& X, const std::vector<double>& Y, std::size_t rows,
               std::size_t p, std::size_t q, std::size_t capacity, PopFit& fit) {
    fit.capacity = capacity;
    fit.weights_z.assign(p * capacity, 0.0);
    fit.loadings_p.assign(p * capacity, 0.0);
    fit.loadings_q.assign(q * capacity, 0.0);
    fit.basis_v.assign(p * capacity, 0.0);
    fit.covariance.assign(p * q, 0.0);
    add_product(X.data(), true, p, q, rows, Y.data(), fit.covariance.data());
    fit.x_norm = std::sqrt(squared_norm(X));
    fit.covariance_norm = std::sqrt(squared_norm(fit.covariance));
}

// Component `comp` of the fit with this operator.
[[nodiscard]] n4m_status_t next_pop_component(::n4m::core::Context& ctx,
                                              const StrictOperatorMatrix& matrix,
                                              const std::vector<double>& X,
                                              const std::vector<double>& Y,
                                              std::size_t rows,
                                              std::size_t p,
                                              std::size_t q,
                                              std::size_t comp,
                                              const PopFit& fit,
                                              PopComponent& out) {
    // Relative to the covariance of the first component and to each vector before its projection.
    constexpr double kEps = 1e-14;
    out = PopComponent{};
    std::vector<double> transformed_covariance;
    apply_covariance(matrix, fit.covariance, p, q, transformed_covariance);
    std::vector<double> direction;
    const n4m_status_t status =
        dominant_left_direction(ctx, transformed_covariance, p, q, comp,
                                kEps * fit.covariance_norm, direction);
    if (status != N4M_OK) return status;
    const double direction_norm = std::sqrt(squared_norm(direction));
    if (!(direction_norm > kEps * fit.covariance_norm)) return N4M_OK;
    for (double& value : direction) value /= direction_norm;

    const auto n64 = static_cast<std::int64_t>(rows);
    const auto p64 = static_cast<std::int64_t>(p);
    std::vector<double> z;
    apply_adjoint(matrix, direction, p, z);
    std::vector<double> score(rows, 0.0);
    n4m_multiply_vector(X.data(), n64, p64, p64, z.data(), score.data());
    const double score_norm = std::sqrt(squared_norm(score));
    if (!(score_norm > kEps * fit.x_norm * std::sqrt(squared_norm(z)))) return N4M_OK;
    for (double& value : score) value /= score_norm;
    for (double& value : z) value /= score_norm;

    std::vector<double> p_load(p, 0.0);
    n4m_multiply_transposed_vector(X.data(), n64, p64, p64, score.data(), p_load.data());
    std::vector<double> q_load(q, 0.0);
    const auto q64 = static_cast<std::int64_t>(q);
    n4m_multiply_transposed_vector(Y.data(), n64, q64, q64, score.data(), q_load.data());

    std::vector<double> v = p_load;
    for (std::size_t prev = 0; prev < comp; ++prev) {
        double projection = 0.0;
        for (std::size_t feature = 0; feature < p; ++feature) {
            projection += fit.basis_v[idx(feature, fit.capacity, prev)] * v[feature];
        }
        for (std::size_t feature = 0; feature < p; ++feature) {
            v[feature] -= projection * fit.basis_v[idx(feature, fit.capacity, prev)];
        }
    }
    const double v_norm = std::sqrt(squared_norm(v));
    if (!(v_norm > kEps * std::sqrt(squared_norm(p_load)))) return N4M_OK;
    for (double& value : v) value /= v_norm;
    out = {std::move(z), std::move(p_load), std::move(q_load), std::move(v)};
    return N4M_OK;
}

// Writes the weights and loadings of component `comp`, zero when it has vanished.
void set_pop_component(std::size_t p, std::size_t q, std::size_t comp,
                       const PopComponent& component, PopFit& fit) {
    const bool empty = component.z.empty();
    for (std::size_t feature = 0; feature < p; ++feature) {
        const std::size_t at = idx(feature, fit.capacity, comp);
        fit.weights_z[at] = empty ? 0.0 : component.z[feature];
        fit.loadings_p[at] = empty ? 0.0 : component.p_load[feature];
    }
    for (std::size_t target = 0; target < q; ++target) {
        fit.loadings_q[idx(target, fit.capacity, comp)] = empty ? 0.0 : component.q_load[target];
    }
}

// Keeps component `comp`: the next ones start from the deflated covariance.
void keep_pop_component(std::size_t p, std::size_t q, std::size_t comp,
                        const PopComponent& component, PopFit& fit) {
    set_pop_component(p, q, comp, component, fit);
    if (component.z.empty()) return;
    const std::vector<double>& v = component.v;
    for (std::size_t feature = 0; feature < p; ++feature) {
        fit.basis_v[idx(feature, fit.capacity, comp)] = v[feature];
    }
    std::vector<double> v_cov(q, 0.0);
    for (std::size_t feature = 0; feature < p; ++feature) {
        for (std::size_t target = 0; target < q; ++target) {
            v_cov[target] += v[feature] * fit.covariance[idx(feature, q, target)];
        }
    }
    for (std::size_t feature = 0; feature < p; ++feature) {
        for (std::size_t target = 0; target < q; ++target) {
            fit.covariance[idx(feature, q, target)] -= v[feature] * v_cov[target];
        }
    }
}

[[nodiscard]] n4m_status_t coefficients_for_prefix(::n4m::core::Context& ctx,
                                                   const PopFit& fit,
                                                   std::size_t p,
                                                   std::size_t q,
                                                   std::size_t prefix,
                                                   std::vector<double>& coefficients) {
    coefficients.assign(p * q, 0.0);
    if (prefix == 0U || prefix > fit.capacity) {
        ctx.set_error("POP coefficient prefix is out of range");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::size_t components = fit.capacity;
    std::vector<double> ptz(prefix * prefix, 0.0);
    for (std::size_t row_comp = 0; row_comp < prefix; ++row_comp) {
        for (std::size_t col_comp = 0; col_comp < prefix; ++col_comp) {
            double sum = 0.0;
            for (std::size_t feature = 0; feature < p; ++feature) {
                sum += fit.loadings_p[idx(feature, components, row_comp)] *
                       fit.weights_z[idx(feature, components, col_comp)];
            }
            ptz[idx(row_comp, prefix, col_comp)] = sum;
        }
    }
    std::vector<double> ptz_inv;
    if (!invert_square_matrix(ptz, prefix, ptz_inv)) {
        coefficients.clear();
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    for (std::size_t feature = 0; feature < p; ++feature) {
        for (std::size_t target = 0; target < q; ++target) {
            double coefficient = 0.0;
            for (std::size_t comp = 0; comp < prefix; ++comp) {
                double rotation = 0.0;
                for (std::size_t inner = 0; inner < prefix; ++inner) {
                    rotation += fit.weights_z[idx(feature, components, inner)] *
                                ptz_inv[idx(inner, prefix, comp)];
                }
                coefficient += rotation * fit.loadings_q[idx(target, components, comp)];
            }
            coefficients[idx(feature, q, target)] = coefficient;
        }
    }
    return N4M_OK;
}

// The centred rows of one fold.
struct PopFold {
    std::vector<double> train_x;
    std::vector<double> train_y;
    std::vector<double> test_x;
    std::vector<double> test_y;
    std::vector<double> y_mean;
    std::size_t train_rows{0};
    std::size_t test_rows{0};
};

[[nodiscard]] n4m_status_t read_pop_fold(::n4m::core::Context& ctx,
                                         const n4m_matrix_view_t& X,
                                         const n4m_matrix_view_t& Y,
                                         const ::n4m::core::ValidationFold& fold,
                                         PopFold& out) {
    if (fold.train_indices.empty() || fold.test_indices.empty()) {
        ctx.set_error("POP selection received an empty validation fold");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> train_x;
    std::vector<double> train_y;
    std::vector<double> test_x;
    n4m_status_t status = copy_rows(ctx, X, fold.train_indices, "X train", train_x);
    if (status == N4M_OK) status = copy_rows(ctx, Y, fold.train_indices, "Y train", train_y);
    if (status == N4M_OK) status = copy_rows(ctx, X, fold.test_indices, "X test", test_x);
    if (status == N4M_OK) status = copy_rows(ctx, Y, fold.test_indices, "Y test", out.test_y);
    if (status != N4M_OK) return status;
    const auto p = static_cast<std::size_t>(X.cols);
    const auto q = static_cast<std::size_t>(Y.cols);
    out.train_rows = fold.train_indices.size();
    out.test_rows = fold.test_indices.size();
    std::vector<double> x_mean;
    column_means(train_x, out.train_rows, p, x_mean);
    column_means(train_y, out.train_rows, q, out.y_mean);
    center_by_means(train_x, out.train_rows, p, x_mean, out.train_x);
    center_by_means(train_y, out.train_rows, q, out.y_mean, out.train_y);
    center_by_means(test_x, out.test_rows, p, x_mean, out.test_x);
    return N4M_OK;
}

[[nodiscard]] double pop_fold_rmse(const PopFold& fold, const std::vector<double>& coefficients,
                                   std::size_t p, std::size_t q) {
    double squared_error = 0.0;
    for (std::size_t row = 0; row < fold.test_rows; ++row) {
        for (std::size_t target = 0; target < q; ++target) {
            double prediction = fold.y_mean[target];
            for (std::size_t feature = 0; feature < p; ++feature) {
                prediction += fold.test_x[idx(row, p, feature)] *
                              coefficients[idx(feature, q, target)];
            }
            const double residual = fold.test_y[idx(row, q, target)] - prediction;
            squared_error += residual * residual;
        }
    }
    return std::sqrt(squared_error / static_cast<double>(fold.test_rows * q));
}

[[nodiscard]] n4m_status_t fit_pop_predictions(::n4m::core::Context& ctx,
                                               const std::vector<StrictOperatorMatrix>& matrices,
                                               const std::vector<std::int32_t>& op_indices,
                                               const n4m_matrix_view_t& X,
                                               const n4m_matrix_view_t& Y,
                                               std::vector<double>& predictions,
                                               std::vector<double>& coefficients,
                                               std::vector<double>& input_coefficients,
                                               std::vector<double>& intercept,
                                               std::vector<double>& score_directions) {
    const auto rows = static_cast<std::size_t>(X.rows);
    const auto p = static_cast<std::size_t>(X.cols);
    const auto q = static_cast<std::size_t>(Y.cols);
    std::vector<double> x_values;
    std::vector<double> y_values;
    n4m_status_t status = copy_all_rows(ctx, X, "X", x_values);
    if (status != N4M_OK) {
        return status;
    }
    status = copy_all_rows(ctx, Y, "Y", y_values);
    if (status != N4M_OK) {
        return status;
    }

    std::vector<double> x_mean;
    std::vector<double> y_mean;
    std::vector<double> x_centered;
    std::vector<double> y_centered;
    column_means(x_values, rows, p, x_mean);
    column_means(y_values, rows, q, y_mean);
    center_by_means(x_values, rows, p, x_mean, x_centered);
    center_by_means(y_values, rows, q, y_mean, y_centered);

    PopFit fit;
    start_pop(x_centered, y_centered, rows, p, q, op_indices.size(), fit);
    for (std::size_t comp = 0; comp < op_indices.size(); ++comp) {
        PopComponent component;
        status = next_pop_component(ctx, matrices[static_cast<std::size_t>(op_indices[comp])],
                                    x_centered, y_centered, rows, p, q, comp, fit, component);
        if (status != N4M_OK) return status;
        keep_pop_component(p, q, comp, component, fit);
    }
    status = coefficients_for_prefix(ctx, fit, p, q, op_indices.size(), coefficients);
    if (status != N4M_OK) {
        return status;
    }
    input_coefficients = coefficients;
    score_directions = fit.weights_z;
    intercept.assign(q, 0.0);
    for (std::size_t target = 0; target < q; ++target) {
        double value = y_mean[target];
        for (std::size_t feature = 0; feature < p; ++feature) {
            value -= x_mean[feature] * coefficients[idx(feature, q, target)];
        }
        intercept[target] = value;
    }

    predictions.assign(rows * q, 0.0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t target = 0; target < q; ++target) {
            double prediction = y_mean[target];
            for (std::size_t feature = 0; feature < p; ++feature) {
                prediction += (x_values[idx(row, p, feature)] - x_mean[feature]) *
                              coefficients[idx(feature, q, target)];
            }
            predictions[idx(row, q, target)] = prediction;
        }
    }
    return N4M_OK;
}

}  // namespace

namespace n4m::core {

n4m_status_t select_aom_global(Context& ctx,
                               const Config& cfg,
                               const OperatorBank& bank,
                               const n4m_matrix_view_t& X,
                               const n4m_matrix_view_t& Y,
                               const ValidationPlan& plan,
                               std::int32_t max_components,
                               AomGlobalSelectionResult& out,
                               std::int32_t min_components) {
    try {
        out = AomGlobalSelectionResult{};
        n4m_status_t status = validate_request(ctx, cfg, bank, X, Y, plan, max_components);
        if (status != N4M_OK) {
            return status;
        }

        const auto n_ops = bank.entries().size();
        out.n_operators = static_cast<std::int32_t>(n_ops);
        out.max_components = max_components;
        out.operator_scores.assign(n_ops, std::numeric_limits<double>::infinity());
        out.rmse_curves.assign(n_ops * static_cast<std::size_t>(max_components),
                               std::numeric_limits<double>::infinity());
        out.operator_kinds.reserve(n_ops);

        double best_score = std::numeric_limits<double>::infinity();
        std::int32_t best_op = 0;
        std::int32_t best_k = 1;

        for (std::size_t op = 0; op < n_ops; ++op) {
            const OperatorEntry& entry = bank.entries()[op];
            out.operator_kinds.push_back(static_cast<std::int64_t>(entry.kind));
            std::vector<double> curve;
            status = score_operator(ctx, cfg, entry, X, Y, plan, max_components, curve);
            if (status != N4M_OK) {
                out = AomGlobalSelectionResult{};
                return status;
            }
            for (std::int32_t k = 1; k <= max_components; ++k) {
                const double score = curve[static_cast<std::size_t>(k - 1)];
                out.rmse_curves[idx(op,
                                    static_cast<std::size_t>(max_components),
                                    static_cast<std::size_t>(k - 1))] = score;
                if (k < min_components) continue;
                if (score < out.operator_scores[op]) {
                    out.operator_scores[op] = score;
                }
                if (score < best_score) {
                    best_score = score;
                    best_op = static_cast<std::int32_t>(op);
                    best_k = k;
                }
            }
        }

        if (!std::isfinite(best_score)) {
            ctx.set_error("AOM global selection found no finite candidate score");
            out = AomGlobalSelectionResult{};
            return N4M_ERR_NUMERICAL_FAILURE;
        }

        out.selected_operator_index = best_op;
        out.selected_n_components = best_k;
        out.best_score = best_score;

        status = fit_selected_predictions(ctx,
                                          cfg,
                                          bank.entries()[static_cast<std::size_t>(best_op)],
                                          X,
                                          Y,
                                          best_k,
                                          out.predictions,
                                          out.coefficients,
                                          out.input_coefficients,
                                          out.intercept,
                                          out.score_directions);
        if (status != N4M_OK) {
            out = AomGlobalSelectionResult{};
            return status;
        }

        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running AOM global selection");
        out = AomGlobalSelectionResult{};
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while running AOM global selection");
        out = AomGlobalSelectionResult{};
        return N4M_ERR_INTERNAL;
    }
}

n4m_status_t select_aom_per_component(Context& ctx,
                                      const Config& cfg,
                                      const OperatorBank& bank,
                                      const n4m_matrix_view_t& X,
                                      const n4m_matrix_view_t& Y,
                                      const ValidationPlan& plan,
                                      std::int32_t max_components,
                                      AomPerComponentSelectionResult& out,
                                      std::int32_t min_components) {
    try {
        out = AomPerComponentSelectionResult{};
        n4m_status_t status = validate_request(ctx, cfg, bank, X, Y, plan, max_components);
        if (status != N4M_OK) {
            return status;
        }

        std::vector<StrictOperatorMatrix> matrices;
        status = build_operator_matrices(ctx, bank, X.cols, matrices);
        if (status != N4M_OK) {
            out = AomPerComponentSelectionResult{};
            return status;
        }

        const auto n_ops = bank.entries().size();
        out.n_operators = static_cast<std::int32_t>(n_ops);
        out.max_components = max_components;
        out.operator_kinds.reserve(n_ops);
        for (const OperatorEntry& entry : bank.entries()) {
            out.operator_kinds.push_back(static_cast<std::int64_t>(entry.kind));
        }
        out.component_scores.assign(static_cast<std::size_t>(max_components) * n_ops,
                                    std::numeric_limits<double>::infinity());
        out.prefix_scores.assign(static_cast<std::size_t>(max_components),
                                 std::numeric_limits<double>::infinity());

        const auto p = static_cast<std::size_t>(X.cols);
        const auto q = static_cast<std::size_t>(Y.cols);
        std::vector<PopFit> fits(plan.folds.size());
        std::vector<std::int32_t> selected;
        selected.reserve(static_cast<std::size_t>(max_components));
        for (std::int32_t component = 0; component < max_components; ++component) {
            const auto comp = static_cast<std::size_t>(component);
            std::vector<double> totals(n_ops, 0.0);
            // Every operator, tried after the components already chosen in each fold.
            std::vector<std::vector<PopComponent>> tried(plan.folds.size());
            for (std::size_t f = 0; f < plan.folds.size(); ++f) {
                PopFold fold;
                status = read_pop_fold(ctx, X, Y, plan.folds[f], fold);
                if (status == N4M_OK && component == 0) {
                    start_pop(fold.train_x, fold.train_y, fold.train_rows, p, q,
                              static_cast<std::size_t>(max_components), fits[f]);
                }
                tried[f].resize(n_ops);
                for (std::size_t op = 0; op < n_ops && status == N4M_OK; ++op) {
                    PopComponent& next = tried[f][op];
                    status = next_pop_component(ctx, matrices[op], fold.train_x, fold.train_y,
                                                fold.train_rows, p, q, comp, fits[f], next);
                    if (status != N4M_OK) break;
                    set_pop_component(p, q, comp, next, fits[f]);
                    std::vector<double> coefficients;
                    totals[op] += coefficients_for_prefix(ctx, fits[f], p, q, comp + 1U,
                                                          coefficients) == N4M_OK
                                      ? pop_fold_rmse(fold, coefficients, p, q)
                                      : std::numeric_limits<double>::infinity();
                }
                if (status != N4M_OK) {
                    out = AomPerComponentSelectionResult{};
                    return status;
                }
            }
            double best_score = std::numeric_limits<double>::infinity();
            std::int32_t best_op = 0;
            for (std::size_t op = 0; op < n_ops; ++op) {
                const double score = totals[op] / static_cast<double>(plan.folds.size());
                out.component_scores[idx(comp, n_ops, op)] = score;
                if (score < best_score) {
                    best_score = score;
                    best_op = static_cast<std::int32_t>(op);
                }
            }
            if (!std::isfinite(best_score) && component > 0 && component >= min_components) {
                max_components = component;  // the rank is reached: keep the components found
                break;
            }
            if (!std::isfinite(best_score)) {
                ctx.set_error("POP selection found no finite candidate score");
                out = AomPerComponentSelectionResult{};
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            selected.push_back(best_op);
            for (std::size_t f = 0; f < fits.size(); ++f) {
                keep_pop_component(p, q, comp, tried[f][static_cast<std::size_t>(best_op)], fits[f]);
            }
        }

        double best_prefix_score = std::numeric_limits<double>::infinity();
        std::int32_t best_k = 1;
        for (std::int32_t k = 1; k <= max_components; ++k) {
            // The search scored this prefix when it chose its last operator.
            const auto last = static_cast<std::size_t>(k - 1);
            const double score = out.component_scores[idx(
                last, n_ops, static_cast<std::size_t>(selected[last]))];
            out.prefix_scores[last] = score;
            if (k >= min_components && score < best_prefix_score) {
                best_prefix_score = score;
                best_k = k;
            }
        }
        if (!std::isfinite(best_prefix_score)) {
            ctx.set_error("POP selection found no finite prefix score");
            out = AomPerComponentSelectionResult{};
            return N4M_ERR_NUMERICAL_FAILURE;
        }

        out.selected_n_components = best_k;
        out.best_score = best_prefix_score;
        std::vector<std::int32_t> final_selected(selected.begin(), selected.begin() + best_k);
        out.selected_operator_indices.assign(final_selected.begin(), final_selected.end());

        status = fit_pop_predictions(ctx,
                                     matrices,
                                     final_selected,
                                     X,
                                     Y,
                                     out.predictions,
                                     out.coefficients,
                                     out.input_coefficients,
                                     out.intercept,
                                     out.score_directions);
        if (status != N4M_OK) {
            out = AomPerComponentSelectionResult{};
            return status;
        }

        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running POP selection");
        out = AomPerComponentSelectionResult{};
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while running POP selection");
        out = AomPerComponentSelectionResult{};
        return N4M_ERR_INTERNAL;
    }
}

}  // namespace n4m::core
