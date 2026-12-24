// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/interval_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include "core/cross_validation.hpp"
#include "core/common/matrix_view.hpp"
#include "core/common/status.hpp"
#include "core/segment_pls.hpp"
#include "core/utilities/nirs_metrics.h"

namespace {

void append_metrics_row(const ::n4m::core::RegressionMetrics& metrics,
                        std::vector<double>& out) {
    out.push_back(metrics.rmse);
    out.push_back(metrics.mae);
    out.push_back(metrics.bias);
    out.push_back(metrics.r2);
    out.push_back(metrics.q2);
    out.push_back(metrics.slope);
    out.push_back(metrics.intercept);
    out.push_back(metrics.rpd);
    out.push_back(metrics.rpiq);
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
    return N4M_OK;
}

[[nodiscard]] n4m_status_t validate_interval_request(
    ::n4m::core::Context& ctx,
    const ::n4m::core::Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const ::n4m::core::ValidationPlan& plan,
    std::int32_t interval_width,
    std::int32_t step) {
    n4m_status_t status = validate_float_view(ctx, X, "X");
    if (status != N4M_OK) {
        return status;
    }
    status = validate_float_view(ctx, Y, "Y");
    if (status != N4M_OK) {
        return status;
    }
    if (X.rows == 0 || X.cols == 0 || Y.cols == 0) {
        ctx.set_error("interval selection matrices must be non-empty");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (X.rows != Y.rows) {
        ctx.set_errorf("X rows (%lld) must match Y rows (%lld)",
                       static_cast<long long>(X.rows),
                       static_cast<long long>(Y.rows));
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (plan.n_samples != X.rows) {
        ctx.set_errorf("validation plan n_samples (%lld) must match X rows (%lld)",
                       static_cast<long long>(plan.n_samples),
                       static_cast<long long>(X.rows));
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (plan.folds.empty()) {
        ctx.set_error("interval selection requires at least one validation fold");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (interval_width < 1 || interval_width > X.cols) {
        ctx.set_errorf("interval_width must be in [1, %lld]; got %d",
                       static_cast<long long>(X.cols),
                       static_cast<int>(interval_width));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (step < 1) {
        ctx.set_errorf("interval step must be >= 1; got %d", static_cast<int>(step));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cfg.n_components < 1 || cfg.n_components > interval_width) {
        ctx.set_errorf("n_components must be in [1, interval_width]; got %d for width %d",
                       static_cast<int>(cfg.n_components),
                       static_cast<int>(interval_width));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t copy_interval(::n4m::core::Context& ctx,
                                         const n4m_matrix_view_t& X,
                                         std::int64_t start,
                                         std::int32_t width,
                                         std::vector<double>& out) {
    std::size_t n_values = 0;
    if (!checked_matrix_size(X.rows, width, n_values)) {
        ctx.set_error("interval selection matrix shape is too large");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out.assign(n_values, 0.0);
    const auto rows = static_cast<std::size_t>(X.rows);
    const auto ustart = static_cast<std::size_t>(start);
    const auto uwidth = static_cast<std::size_t>(width);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t local_col = 0; local_col < uwidth; ++local_col) {
            out[row * uwidth + local_col] = read_value(X, row, ustart + local_col);
        }
    }
    return N4M_OK;
}

}  // namespace

namespace n4m::core {

n4m_status_t cross_validate_intervals(Context& ctx,
                                      const Config& cfg,
                                      const n4m_matrix_view_t& X,
                                      const n4m_matrix_view_t& Y,
                                      const ValidationPlan& plan,
                                      std::int32_t interval_width,
                                      std::int32_t step,
                                      IntervalSelectionResult& out) {
    try {
        out = IntervalSelectionResult{};
        n4m_status_t status = validate_interval_request(ctx,
                                                        cfg,
                                                        X,
                                                        Y,
                                                        plan,
                                                        interval_width,
                                                        step);
        if (status != N4M_OK) {
            return status;
        }

        const std::int64_t p = X.cols;
        const std::int64_t width = interval_width;
        std::int32_t interval_index = 0;
        double best_rmse = std::numeric_limits<double>::infinity();

        for (std::int64_t start = 0; start + width <= p; start += step) {
            std::vector<double> interval_x;
            status = copy_interval(ctx, X, start, interval_width, interval_x);
            if (status != N4M_OK) {
                out = IntervalSelectionResult{};
                return status;
            }

            n4m_matrix_view_t interval_x_view = rowmajor_f64_view(interval_x,
                                                                  X.rows,
                                                                  interval_width);
            CrossValidationResult cv{};
            status = cross_validate_regression(ctx, cfg, interval_x_view, Y, plan, cv);
            if (status != N4M_OK) {
                out = IntervalSelectionResult{};
                return status;
            }

            out.intervals.push_back(start);
            out.intervals.push_back(width);
            out.rmse.push_back(cv.metrics.rmse);
            out.metrics_by_interval.push_back(cv.metrics);
            append_metrics_row(cv.metrics, out.metrics_matrix);
            if (cv.metrics.rmse < best_rmse) {
                best_rmse = cv.metrics.rmse;
                out.best_interval_index = interval_index;
                out.best_start = start;
                out.best_length = width;
            }
            ++interval_index;
        }

        if (out.intervals.empty()) {
            ctx.set_error("interval selection produced no candidate intervals");
            out = IntervalSelectionResult{};
            return N4M_ERR_INVALID_ARGUMENT;
        }

        out.interval_width = interval_width;
        out.step = step;
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running interval selection");
        out = IntervalSelectionResult{};
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while running interval selection");
        out = IntervalSelectionResult{};
        return N4M_ERR_INTERNAL;
    }
}

namespace {

struct IntervalScore {
    std::int32_t components{0};
    double rmse{std::numeric_limits<double>::infinity()};
    RegressionMetrics metrics;
    double loss{std::numeric_limits<double>::infinity()};
};

n4m_status_t score_stepwise_interval(Context& ctx, Config cfg, const selpls::Matrix& x,
    const n4m_matrix_view_t& y, const ValidationPlan& plan,
    const std::vector<std::int64_t>& columns, const StepwiseIntervalOptions& options, IntervalScore& out) {
    auto model_x = selpls::select_columns(x, columns);
    auto view = rowmajor_f64_view(model_x.v, x.rows, model_x.cols);
    const auto shortest = std::min_element(
        plan.folds.begin(), plan.folds.end(),
        [](const auto& a, const auto& b) { return a.train_indices.size() < b.train_indices.size(); });
    const auto max_components = std::min<std::int64_t>(
        {cfg.n_components, model_x.cols,
         static_cast<std::int64_t>(shortest->train_indices.size()) - 1});
    if (max_components < 1) {
        ctx.set_error("iPLS needs at least two calibration rows and one selected channel");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    cfg.algorithm = N4M_ALGO_PLS_REGRESSION;
    cfg.solver = N4M_SOLVER_SIMPLS;
    cfg.deflation = N4M_DEFLATION_REGRESSION;
    cfg.center_x = cfg.center_y = 1;
    cfg.scale_x = cfg.scale_y = 0;
    std::vector<double> prev_rmse(static_cast<std::size_t>(y.cols));
    const auto first = options.fixed_rank ? static_cast<std::int32_t>(max_components) : 1;
    for (std::int32_t k = first; k <= max_components; ++k) {
        cfg.n_components = k;
        CrossValidationResult fit;
        const auto status = cross_validate_regression(ctx, cfg, view, y, plan, fit);
        if (status != N4M_OK) return status;
        std::vector<double> rmse(static_cast<std::size_t>(y.cols));
        for (std::int64_t j = 0; j < y.cols; ++j) {
            double sse = 0.0;
            for (std::int64_t i = 0; i < y.rows; ++i) {
                const double error = fit.predictions[static_cast<std::size_t>(i * y.cols + j)] -
                    read_value(y, static_cast<std::size_t>(i), static_cast<std::size_t>(j));
                sse += error * error;
            }
            rmse[static_cast<std::size_t>(j)] = std::sqrt(sse / static_cast<double>(y.rows));
        }
        if (k > first) {
            const double required = options.wold && max_components > 2 ? std::sqrt(0.95) : 1.0;
            for (std::size_t j = 0; j < rmse.size(); ++j)
                if (rmse[j] > required * prev_rmse[j] ||
                    (max_components == 2 && rmse[j] == prev_rmse[j])) return N4M_OK;
        }
        double loss = rmse.front();
        if (options.r2) {
            double total = 0.0;
            std::vector<double> truth, pred;
            for (const auto& fold : plan.folds) {
                if (fold.test_indices.size() < 2) {
                    ctx.set_error("interval R-squared needs at least two observations per fold");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                for (std::int64_t j = 0; j < y.cols; ++j) {
                    truth.clear();
                    pred.clear();
                    for (auto i : fold.test_indices) {
                        truth.push_back(read_value(y, static_cast<std::size_t>(i), static_cast<std::size_t>(j)));
                        pred.push_back(fit.predictions[static_cast<std::size_t>(i * y.cols + j)]);
                    }
                    const auto sums = n4m_regression_sums_impl(truth.data(), pred.data(),
                        static_cast<std::int64_t>(truth.size()));
                    total += n4m_metric_r2_from_sums(sums);
                }
            }
            loss = -total / static_cast<double>(plan.folds.size()) / static_cast<double>(y.cols);
            if (!std::isfinite(loss)) {
                ctx.set_error("undefined validation R-squared for interval selection");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
        }
        out = {k, rmse.front(), fit.metrics, loss};
        prev_rmse = std::move(rmse);
    }
    return N4M_OK;
}

}  // namespace

n4m_status_t select_stepwise_intervals(
    Context& ctx, const Config& cfg, const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y, const ValidationPlan& plan,
    const StepwiseIntervalOptions& options, n4m_method_result_t** out) {
    *out = nullptr;
    const auto inputs = validate_regression_cv_inputs(ctx, X, Y, plan);
    if (inputs != N4M_OK) return inputs;
    if (Y.cols != 1 && !options.r2) {
        ctx.set_error("stepwise interval iPLS compares the RMSE of one response; "
                      "select for each target or set scoring=r2");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    selpls::Matrix x;
    const auto dense = selpls::read_dense(ctx, X, "X", x);
    if (dense != N4M_OK) return dense;
    std::vector<std::int64_t> intervals;
    if (options.backward) {
        if (options.n_intervals < 2 || options.n_intervals > X.cols ||
            options.min_intervals >= options.n_intervals) {
            ctx.set_error("stepwise interval backward iPLS requires at least one removal");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        intervals = segment_pls::equal_intervals(X.cols, options.n_intervals);
    } else {
        for (std::int64_t start = 0; start + options.width <= X.cols; start += options.step) {
            intervals.push_back(start);
            intervals.push_back(options.width);
        }
    }
    const auto count = static_cast<std::int64_t>(intervals.size() / 2);
    if (count < 2) {
        ctx.set_error("stepwise interval iPLS requires at least two intervals");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<std::int64_t> candidates(static_cast<std::size_t>(count)), active, best;
    std::iota(candidates.begin(), candidates.end(), std::int64_t{0});
    if (options.backward) active = candidates;
    std::vector<std::int64_t> all_columns(static_cast<std::size_t>(X.cols));
    std::iota(all_columns.begin(), all_columns.end(), std::int64_t{0});
    IntervalScore global;
    auto status = score_stepwise_interval(ctx, cfg, x, Y, plan, all_columns, options, global);
    if (status != N4M_OK) return status;
    std::vector<double> path{global.rmse}, first_rmse, first_metrics, active_counts{
        static_cast<double>(options.backward ? count : 0)};
    std::vector<std::int64_t> components{global.components}, first_components, changes;
    const auto max_steps = std::min<std::int64_t>(
        options.max_steps, options.backward ? count - options.min_intervals : count);
    std::int64_t best_step = 0;
    std::vector<double> scores;
    double best_loss = std::numeric_limits<double>::infinity();
    double previous = best_loss;
    for (std::int64_t i = 0; i < max_steps; ++i) {
        IntervalScore winner;
        std::size_t change = 0;
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            auto trial = active;
            if (options.backward) {
                trial.erase(trial.begin() + static_cast<std::ptrdiff_t>(j));
            } else {
                trial.push_back(candidates[j]);
            }
            const auto columns = segment_pls::interval_columns(intervals, trial);
            IntervalScore fit;
            status = score_stepwise_interval(ctx, cfg, x, Y, plan, columns, options, fit);
            if (status != N4M_OK) return status;
            if (i == 0) {
                first_rmse.push_back(fit.rmse);
                if (options.r2) scores.push_back(-fit.loss);
                first_components.push_back(fit.components);
                append_metrics_row(fit.metrics, first_metrics);
            }
            if (fit.loss < winner.loss) {
                winner = fit;
                change = j;
            }
        }
        if (!options.full_path && winner.loss > previous) break;
        previous = winner.loss;
        const auto id = candidates[change];
        if (options.backward) {
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(change));
        } else {
            active.push_back(id);
        }
        changes.push_back(id);
        candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(change));
        path.push_back(winner.rmse);
        components.push_back(winner.components);
        active_counts.push_back(static_cast<double>(active.size()));
        // mdatools uses the full model as a diagnostic only, never as the winner.
        if (best_step == 0 || winner.loss < best_loss) {
            best_loss = winner.loss;
            best_step = i + 1;
            best = active;
        }
    }
    auto result = std::make_unique<n4m_method_result_s>();
    if (options.best_only && best.size() > 1) {
        result->set_int64_vector("candidate_interval_indices", best);
        IntervalScore winner;
        auto id = best.front();
        for (auto candidate : best) {
            const auto columns = segment_pls::interval_columns(intervals, {candidate});
            IntervalScore fit;
            status = score_stepwise_interval(ctx, cfg, x, Y, plan, columns, options, fit);
            if (status != N4M_OK) return status;
            if (fit.loss < winner.loss) {
                winner = fit;
                id = candidate;
            }
        }
        best.assign(1, id);
        best_loss = winner.loss;
        result->set_scalar("best_rmse", winner.rmse);
    } else {
        result->set_scalar("best_rmse", path[static_cast<std::size_t>(best_step)]);
    }
    if (options.r2) {
        result->set_scalar("best_r2", -best_loss);
        result->set_double_matrix("first_step_r2", std::move(scores), 1, count);
    }
    auto selected = segment_pls::interval_columns(intervals, best);
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    result->set_int64_vector("selected_indices", selected);
    result->set_int64_vector("selected_feature_indices", selected);
    result->set_int64_vector("selected_interval_indices", best);
    result->set_int64_vector("intervals", std::move(intervals));
    result->set_int64_vector(options.backward ? "removed_intervals" : "added_intervals", changes);
    const auto path_length = static_cast<std::int64_t>(path.size());
    result->set_scalar("best_step", static_cast<double>(best_step));
    result->set_scalar("best_interval_index", static_cast<double>(best.front()));
    result->set_scalar("best_start", static_cast<double>(selected.front()));
    result->set_scalar("best_length", static_cast<double>(selected.size()));
    result->set_scalar("n_intervals", static_cast<double>(count));
    result->set_double_matrix("rmse_path", std::move(path), 1, path_length);
    result->set_double_matrix("active_counts", std::move(active_counts), 1, path_length);
    result->set_int64_vector("components_path", std::move(components));
    result->set_int64_vector("window_components", std::move(first_components));
    result->set_double_matrix("rmse", std::move(first_rmse), 1, count);
    result->set_double_matrix("metrics_matrix", std::move(first_metrics), count, 9);
    *out = result.release();
    ctx.clear_error();
    return N4M_OK;
}

}  // namespace n4m::core
