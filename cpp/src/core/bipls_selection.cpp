// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/bipls_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <numeric>
#include <vector>

#include "core/segment_pls.hpp"

namespace n4m::core {

namespace {

// Fewest columns of any model on the path: the min_intervals shortest ones.
std::int64_t smallest_model(const std::vector<std::int64_t>& intervals, std::int32_t keep) {
    std::vector<std::int64_t> lengths;
    for (std::size_t i = 1; i < intervals.size(); i += 2) lengths.push_back(intervals[i]);
    std::sort(lengths.begin(), lengths.end());
    return std::accumulate(lengths.begin(), lengths.begin() + keep, std::int64_t{0});
}

}  // namespace

n4m_status_t select_by_bipls(Context& ctx,
                             const Config& cfg,
                             const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y,
                             const ValidationPlan& plan,
                             std::int32_t n_intervals,
                             std::int32_t min_intervals,
                             BiplsSelectionResult& out) {
    try {
        out = BiplsSelectionResult{};
        selpls::Matrix x, y;
        n4m_status_t status = selpls::read_dense(ctx, X, "X", x);
        if (status != N4M_OK) return status;
        status = selpls::read_dense(ctx, Y, "Y", y);
        if (status != N4M_OK) return status;
        if (x.rows != y.rows || plan.n_samples != x.rows) {
            ctx.set_error("biPLS X, Y and the validation plan must have the same rows");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (n_intervals < 1 || n_intervals > x.cols) {
            ctx.set_errorf("n_intervals must be in [1, %lld]; got %d",
                           static_cast<long long>(x.cols), static_cast<int>(n_intervals));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (min_intervals < 1 || min_intervals > n_intervals) {
            ctx.set_errorf("min_intervals must be in [1, n_intervals = %d]; got %d",
                           static_cast<int>(n_intervals), static_cast<int>(min_intervals));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const std::int64_t lv = cfg.n_components;
        const std::vector<std::int64_t> intervals = segment_pls::equal_intervals(x.cols, n_intervals);
        if (lv < 1 || smallest_model(intervals, min_intervals) < lv) {
            ctx.set_errorf("n_components must be in [1, %lld], the columns of the smallest "
                           "model on the path; got %lld",
                           static_cast<long long>(smallest_model(intervals, min_intervals)),
                           static_cast<long long>(lv));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<std::vector<std::int64_t>> segments;
        status = segment_pls::plan_segments(ctx, plan, x.rows, segments);
        if (status != N4M_OK) return status;
        for (const auto& test : segments) {
            if (x.rows - static_cast<std::int64_t>(test.size()) <= lv) {
                ctx.set_error("every calibration segment needs more rows than n_components");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }

        const auto score = [&](const std::vector<std::int64_t>& active) {
            const auto columns = segment_pls::interval_columns(intervals, active);
            return segment_pls::first_local_minimum(
                segment_pls::pls_val_rmse(selpls::select_columns(x, columns), y, lv, segments));
        };

        std::vector<std::int64_t> active(static_cast<std::size_t>(n_intervals));
        std::iota(active.begin(), active.end(), std::int64_t{0});
        segment_pls::FirstMinimum current = score(active);
        out.rmse_path.push_back(current.rmse);
        out.components_path.push_back(current.components);
        out.active_counts.push_back(n_intervals);
        std::size_t best = 0;
        std::vector<std::int64_t> best_active = active;
        while (active.size() > static_cast<std::size_t>(min_intervals)) {
            // bipls sorts the leave-one-out RMSEs stably: the first minimum wins.
            std::size_t chosen = 0;
            segment_pls::FirstMinimum chosen_fit{0, 0.0};
            for (std::size_t k = 0; k < active.size(); ++k) {
                std::vector<std::int64_t> trial = active;
                trial.erase(trial.begin() + static_cast<std::ptrdiff_t>(k));
                const segment_pls::FirstMinimum fit = score(trial);
                if (!std::isfinite(fit.rmse)) {
                    ctx.set_error("biPLS produced a non-finite RMSECV (degenerate interval model)");
                    out = BiplsSelectionResult{};
                    return N4M_ERR_NUMERICAL_FAILURE;
                }
                if (k == 0 || fit.rmse < chosen_fit.rmse) {
                    chosen = k;
                    chosen_fit = fit;
                }
            }
            out.removed_intervals.push_back(active[chosen]);
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(chosen));
            out.rmse_path.push_back(chosen_fit.rmse);
            out.components_path.push_back(chosen_fit.components);
            out.active_counts.push_back(static_cast<std::int64_t>(active.size()));
            if (chosen_fit.rmse < out.rmse_path[best]) {
                best = out.rmse_path.size() - 1;
                best_active = active;
            }
        }

        out.intervals = intervals;
        out.selected_interval_indices = best_active;
        out.selected_feature_indices = segment_pls::interval_columns(intervals, best_active);
        out.n_intervals = n_intervals;
        out.min_intervals = min_intervals;
        out.best_step = static_cast<std::int32_t>(best);
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running biPLS selection");
        out = BiplsSelectionResult{};
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while running biPLS selection");
        out = BiplsSelectionResult{};
        return N4M_ERR_INTERNAL;
    }
}

}  // namespace n4m::core
