// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/pso_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "core/cross_validation.hpp"
#include "core/common/matrix_view.hpp"
#include "core/model.hpp"
#include "core/common/status.hpp"
#include "core/common/draws.hpp"

namespace {

[[nodiscard]] std::size_t idx(std::size_t row, std::size_t cols,
                              std::size_t col) noexcept {
    return row * cols + col;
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

[[nodiscard]] n4m_status_t validate_request(::n4m::core::Context& ctx,
        const ::n4m::core::Config& cfg,
        const n4m_matrix_view_t& X,
        const n4m_matrix_view_t& Y,
        const ::n4m::core::ValidationPlan& plan,
        std::int32_t n_swarm,
        std::int32_t n_iterations,
        double w, double c1, double c2, double v_max) {
    n4m_status_t status = validate_float_view(ctx, X, "X");
    if (status != N4M_OK) return status;
    status = validate_float_view(ctx, Y, "Y");
    if (status != N4M_OK) return status;
    if (X.rows == 0 || X.cols == 0 || Y.cols == 0) {
        ctx.set_error("PSO-PLS matrices must be non-empty");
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
        ctx.set_error("PSO-PLS requires at least one validation fold");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_swarm < 2) {
        ctx.set_errorf("n_swarm must be >= 2; got %d", n_swarm);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_iterations < 1) {
        ctx.set_errorf("n_iterations must be >= 1; got %d", n_iterations);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cfg.n_components < 1 ||
        static_cast<std::int64_t>(cfg.n_components) > X.cols) {
        ctx.set_errorf("n_components must be in [1, %lld]; got %d",
                       static_cast<long long>(X.cols),
                       static_cast<int>(cfg.n_components));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(w) || w < 0.0 || w > 1.0) {
        ctx.set_error("inertia w must be in [0, 1]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(c1) || c1 < 0.0 || c1 > 4.0) {
        ctx.set_error("cognitive c1 must be in [0, 4]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(c2) || c2 < 0.0 || c2 > 4.0) {
        ctx.set_error("social c2 must be in [0, 4]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(v_max) || v_max <= 0.0) {
        ctx.set_error("v_max must be strictly positive");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (X.cols > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
        ctx.set_error("PSO-PLS feature count exceeds int32 result storage");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t copy_columns(::n4m::core::Context& ctx,
                                         const n4m_matrix_view_t& X,
                                         const std::vector<std::int64_t>& columns,
                                         std::vector<double>& out) {
    if (columns.empty()) {
        ctx.set_error("PSO-PLS column selection must not be empty");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto rows = static_cast<std::size_t>(X.rows);
    const auto cols = columns.size();
    out.assign(rows * cols, 0.0);
    for (std::size_t local_col = 0; local_col < cols; ++local_col) {
        const std::int64_t original_col = columns[local_col];
        if (original_col < 0 || original_col >= X.cols) {
            ctx.set_error("PSO-PLS column index out of range");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto src_col = static_cast<std::size_t>(original_col);
        for (std::size_t row = 0; row < rows; ++row) {
            const double value = read_value(X, row, src_col);
            if (!std::isfinite(value)) {
                ctx.set_error("PSO-PLS X contains NaN or Inf");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[idx(row, cols, local_col)] = value;
        }
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t subset_rmse(::n4m::core::Context& ctx,
                                        const ::n4m::core::Config& cfg,
                                        const n4m_matrix_view_t& X,
                                        const n4m_matrix_view_t& Y,
                                        const ::n4m::core::ValidationPlan& plan,
                                        const std::vector<std::int64_t>& columns,
                                        double& out) {
    std::vector<double> subset_x;
    n4m_status_t status = copy_columns(ctx, X, columns, subset_x);
    if (status != N4M_OK) return status;
    n4m_matrix_view_t subset_view =
        rowmajor_f64_view(subset_x, X.rows,
                           static_cast<std::int64_t>(columns.size()));
    ::n4m::core::CrossValidationResult cv;
    status = ::n4m::core::cross_validate_regression(
        ctx, cfg, subset_view, Y, plan, cv);
    if (status != N4M_OK) return status;
    out = cv.metrics.rmse;
    return N4M_OK;
}

// Mask -> sorted index list (used to feed subset_rmse and the gbest export).
void mask_to_indices(const std::vector<std::uint8_t>& mask,
                     std::vector<std::int64_t>& out) {
    out.clear();
    out.reserve(mask.size());
    for (std::size_t d = 0; d < mask.size(); ++d) {
        if (mask[d] != 0U) {
            out.push_back(static_cast<std::int64_t>(d));
        }
    }
}

// Declared repair (not part of the binary PSO of Kennedy & Eberhart 1997):
// a position selecting fewer than `min_active` variables gets
// min_active - count further variables, drawn uniformly without
// replacement among its unselected variables (one draw record, only when
// the repair triggers). The repaired position is the particle's position.
[[nodiscard]] n4m_status_t repair_mask(::n4m::core::Context& ctx,
                                       ::n4m::core::DrawSource& draws,
                                       std::uint8_t* mask, std::size_t p,
                                       std::size_t min_active, std::int64_t& repairs) {
    std::vector<std::int64_t> zeros;
    std::size_t active = 0;
    for (std::size_t d = 0; d < p; ++d) {
        if (mask[d] != 0U) {
            ++active;
        } else {
            zeros.push_back(static_cast<std::int64_t>(d));
        }
    }
    if (active >= min_active) return N4M_OK;
    std::vector<std::int64_t> picks;
    const n4m_status_t st = draws.distinct(ctx, "repair (variables added to a short position)",
                                           min_active - active, zeros.size(), {}, picks);
    if (st != N4M_OK) return st;
    for (std::int64_t k : picks) mask[static_cast<std::size_t>(zeros[static_cast<std::size_t>(k)])] = 1U;
    ++repairs;
    return N4M_OK;
}

double sigmoid(double v) noexcept { return 1.0 / (1.0 + std::exp(-v)); }

}  // namespace

namespace n4m::core {

// Binary PSO (Kennedy & Eberhart 1997) with a global-best topology and
// synchronous updates:
//   initialisation: every bit uniform on {0, 1} (one record of n d choices
//   among 2), the declared repair per particle, velocities uniform on
//   [-v_max, v_max] (one record of n d uniforms u, v = 2 v_max u - v_max);
//   step t = 0..n_iterations: evaluate every particle (CV RMSE of PLS on its
//   variables); a particle's best moves to its position when the RMSE is
//   strictly smaller; the global best is the first particle of least
//   personal-best RMSE, computed once all particles are evaluated; then,
//   except after the last evaluation,
//     v = clamp(w v + c1 r1 (pbest - x) + c2 r2 (gbest - x), +-v_max) with
//     r1, r2 one record of n d uniforms each, x = [u < 1 / (1 + e^-v)] with u
//     one record of n d uniforms, then the declared repair per particle.
// Records are row-major (particle, variable). The selection is the global
// best position.
n4m_status_t select_by_pso(Context& ctx,
                            const Config& cfg,
                            const n4m_matrix_view_t& X,
                            const n4m_matrix_view_t& Y,
                            const ValidationPlan& plan,
                            std::int32_t n_swarm_in,
                            std::int32_t n_iterations_in,
                            double w,
                            double c1,
                            double c2,
                            double v_max,
                            DrawSource& draws,
                            PsoSelectionResult& out) {
    out = PsoSelectionResult{};
    n4m_status_t status = validate_request(ctx, cfg, X, Y, plan,
                                            n_swarm_in, n_iterations_in,
                                            w, c1, c2, v_max);
    if (status != N4M_OK) return status;

    const auto p = static_cast<std::size_t>(X.cols);
    const auto n_swarm = static_cast<std::size_t>(n_swarm_in);
    const auto n_iter = static_cast<std::size_t>(n_iterations_in);
    const auto np = n_swarm * p;
    const auto min_active =
        std::min(p, static_cast<std::size_t>(std::max<std::int32_t>(1, cfg.n_components)));

    std::vector<std::uint8_t> pos(np, 0U), pbest_x(np, 0U), gbest_x(p, 0U);
    std::vector<double> vel(np, 0.0);
    std::vector<double> pbest_rmse(n_swarm, std::numeric_limits<double>::infinity());
    std::vector<std::uint64_t> inc_count(p, 0U);
    std::vector<std::int64_t> idx_buf, bits;
    std::vector<double> r1, r2, u;
    std::int64_t repairs = 0;

    status = draws.choices(ctx, "initial positions (n_swarm x p bits)", np, 2, {}, bits);
    if (status != N4M_OK) return status;
    for (std::size_t k = 0; k < np; ++k) pos[k] = bits[k] != 0 ? 1U : 0U;
    for (std::size_t i = 0; i < n_swarm; ++i) {
        status = repair_mask(ctx, draws, &pos[i * p], p, min_active, repairs);
        if (status != N4M_OK) return status;
    }
    status = draws.uniforms(ctx, "initial velocities (n_swarm x p uniforms)", np, u);
    if (status != N4M_OK) return status;
    for (std::size_t k = 0; k < np; ++k) vel[k] = 2.0 * v_max * u[k] - v_max;

    out.best_rmse_by_iteration.assign(n_iter + 1, 0.0);
    out.mean_rmse_by_iteration.assign(n_iter + 1, 0.0);
    std::size_t gbest = 0;
    for (std::size_t t = 0;; ++t) {
        double sum_rmse = 0.0;
        for (std::size_t i = 0; i < n_swarm; ++i) {
            idx_buf.clear();
            for (std::size_t d = 0; d < p; ++d) {
                if (pos[i * p + d] != 0U) {
                    idx_buf.push_back(static_cast<std::int64_t>(d));
                    ++inc_count[d];
                }
            }
            double rmse = std::numeric_limits<double>::infinity();
            status = subset_rmse(ctx, cfg, X, Y, plan, idx_buf, rmse);
            if (status != N4M_OK) return status;
            sum_rmse += rmse;
            if (rmse < pbest_rmse[i]) {
                pbest_rmse[i] = rmse;
                std::copy(pos.begin() + static_cast<std::ptrdiff_t>(i * p),
                          pos.begin() + static_cast<std::ptrdiff_t>((i + 1) * p),
                          pbest_x.begin() + static_cast<std::ptrdiff_t>(i * p));
            }
        }
        gbest = static_cast<std::size_t>(
            std::min_element(pbest_rmse.begin(), pbest_rmse.end()) - pbest_rmse.begin());
        std::copy(pbest_x.begin() + static_cast<std::ptrdiff_t>(gbest * p),
                  pbest_x.begin() + static_cast<std::ptrdiff_t>((gbest + 1) * p), gbest_x.begin());
        out.best_rmse_by_iteration[t] = pbest_rmse[gbest];
        out.mean_rmse_by_iteration[t] = sum_rmse / static_cast<double>(n_swarm);
        if (t == n_iter) break;
        status = draws.uniforms(ctx, "cognitive coefficients r1 (n_swarm x p uniforms)", np, r1);
        if (status == N4M_OK) {
            status = draws.uniforms(ctx, "social coefficients r2 (n_swarm x p uniforms)", np, r2);
        }
        if (status != N4M_OK) return status;
        for (std::size_t i = 0; i < n_swarm; ++i) {
            for (std::size_t d = 0; d < p; ++d) {
                const std::size_t k = i * p + d;
                const double x = pos[k];
                double v = w * vel[k] + c1 * r1[k] * (pbest_x[k] - x) +
                           c2 * r2[k] * (gbest_x[d] - x);
                if (v <= -v_max) v = -v_max;
                if (v >= v_max) v = v_max;
                vel[k] = v;
            }
        }
        status = draws.uniforms(ctx, "position thresholds (n_swarm x p uniforms)", np, u);
        if (status != N4M_OK) return status;
        for (std::size_t k = 0; k < np; ++k) pos[k] = u[k] < sigmoid(vel[k]) ? 1U : 0U;
        for (std::size_t i = 0; i < n_swarm; ++i) {
            status = repair_mask(ctx, draws, &pos[i * p], p, min_active, repairs);
            if (status != N4M_OK) return status;
        }
    }
    status = draws.finish(ctx);
    if (status != N4M_OK) return status;

    const double denom = static_cast<double>(n_swarm * (n_iter + 1));
    out.inclusion_frequencies.assign(p, 0.0);
    for (std::size_t d = 0; d < p; ++d) {
        out.inclusion_frequencies[d] = static_cast<double>(inc_count[d]) / denom;
    }
    for (std::size_t d = 0; d < p; ++d) {
        if (gbest_x[d] != 0U) out.selected_indices.push_back(static_cast<std::int64_t>(d));
    }
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(Y.cols);
    out.n_components = cfg.n_components;
    out.n_swarm = n_swarm_in;
    out.n_iterations = n_iterations_in;
    out.w = w;
    out.c1 = c1;
    out.c2 = c2;
    out.v_max = v_max;
    out.best_rmse = pbest_rmse[gbest];
    out.n_repairs = repairs;
    return N4M_OK;
}

n4m_status_t select_by_pso(Context& ctx, const Config& cfg, const n4m_matrix_view_t& X,
                           const n4m_matrix_view_t& Y, const ValidationPlan& plan,
                           std::int32_t n_swarm, std::int32_t n_iterations, double w, double c1,
                           double c2, double v_max, DrawSource& draws, MethodResult& out) {
    PsoSelectionResult res;
    const n4m_status_t st = select_by_pso(ctx, cfg, X, Y, plan, n_swarm, n_iterations, w, c1, c2,
                                          v_max, draws, res);
    if (st != N4M_OK) return st;
    const auto p = static_cast<std::int64_t>(res.n_features);
    const auto steps = static_cast<std::int64_t>(res.best_rmse_by_iteration.size());
    out.set_double_matrix("inclusion_frequencies", std::move(res.inclusion_frequencies), 1, p);
    out.set_double_matrix("best_rmse_by_iteration", std::move(res.best_rmse_by_iteration), 1,
                          steps);
    out.set_double_matrix("mean_rmse_by_iteration", std::move(res.mean_rmse_by_iteration), 1,
                          steps);
    out.set_int64_vector("selected_indices", std::move(res.selected_indices));
    out.set_scalar("n_features", static_cast<double>(res.n_features));
    out.set_scalar("n_targets", static_cast<double>(res.n_targets));
    out.set_scalar("n_components", static_cast<double>(res.n_components));
    out.set_scalar("n_swarm", static_cast<double>(res.n_swarm));
    out.set_scalar("n_iterations", static_cast<double>(res.n_iterations));
    out.set_scalar("w", res.w);
    out.set_scalar("c1", res.c1);
    out.set_scalar("c2", res.c2);
    out.set_scalar("v_max", res.v_max);
    out.set_scalar("n_repairs", static_cast<double>(res.n_repairs));
    out.set_scalar("best_rmse", res.best_rmse);
    return N4M_OK;
}

}  // namespace n4m::core
