// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/emcuve_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "core/uve_selection.hpp"

namespace {

[[nodiscard]] std::vector<std::int64_t> rank_selected(
    const std::vector<double>& vote_frequencies,
    const std::vector<double>& mean_scores,
    double vote_threshold) {
    std::vector<std::int64_t> selected;
    selected.reserve(vote_frequencies.size());
    for (std::size_t feature = 0; feature < vote_frequencies.size(); ++feature) {
        if (vote_frequencies[feature] >= vote_threshold) {
            selected.push_back(static_cast<std::int64_t>(feature));
        }
    }
    std::stable_sort(selected.begin(),
                     selected.end(),
                     [&vote_frequencies, &mean_scores](std::int64_t lhs, std::int64_t rhs) {
                         const auto left = static_cast<std::size_t>(lhs);
                         const auto right = static_cast<std::size_t>(rhs);
                         if (vote_frequencies[left] == vote_frequencies[right]) {
                             if (mean_scores[left] == mean_scores[right]) {
                                 return lhs < rhs;
                             }
                             return mean_scores[left] > mean_scores[right];
                         }
                         return vote_frequencies[left] > vote_frequencies[right];
                     });
    return selected;
}

}  // namespace

namespace n4m::core {

n4m_status_t select_by_emcuve(Context& ctx, const Config& cfg, const n4m_matrix_view_t& X,
                              const n4m_matrix_view_t& Y, const EmcuveParams& params,
                              DrawSource& draws, EmcuveSelectionResult& out) {
    try {
        out = EmcuveSelectionResult{};
        if (params.n_ensembles < 1 || params.n_runs < 2) {
            ctx.set_error("EMCUVE requires n_ensembles >= 1 and n_runs >= 2");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (!(params.vote_threshold > 0.0 && params.vote_threshold <= 1.0)) {
            ctx.set_error("vote_threshold must be in (0, 1]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (params.threshold_mode != N4M_EMCUVE_THRESHOLD_ABS_MAX &&
            params.threshold_mode != N4M_EMCUVE_THRESHOLD_MAX_ABS) {
            ctx.set_error("EMCUVE threshold_mode must be abs_max or max_abs");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (X.rows < 2 || X.rows > std::numeric_limits<std::int32_t>::max()) {
            ctx.set_error("EMCUVE requires between 2 and INT32_MAX calibration rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        const auto min_size = std::max<std::int64_t>(2, std::int64_t{cfg.n_components} + 1);
        const auto sample_size = params.sample_size == 0
            ? std::max(min_size, X.rows * 3 / 4)
            : params.sample_size;
        if (sample_size < min_size || sample_size > X.rows) {
            ctx.set_error("sample_size must exceed n_components, be at least 2 and at most X.rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        Config pls = cfg;
        pls.algorithm = N4M_ALGO_PLS_REGRESSION;
        pls.deflation = N4M_DEFLATION_REGRESSION;
        pls.center_x = pls.center_y = 1;
        pls.scale_x = pls.scale_y = 0;
        const auto cutoff = params.threshold_mode == N4M_EMCUVE_THRESHOLD_ABS_MAX
            ? UveCutoff::abs_max : UveCutoff::max_abs;

        // Only training indices are used by the shared UVE coefficient fit.
        ValidationPlan plan;
        plan.n_samples = X.rows;
        plan.folds.resize(static_cast<std::size_t>(params.n_runs));
        EmcuveSelectionResult result;
        const auto ensemble_count = static_cast<std::size_t>(params.n_ensembles);
        result.noise_thresholds.reserve(ensemble_count);
        for (std::size_t ensemble = 0; ensemble < ensemble_count; ++ensemble) {
            for (auto& fold : plan.folds) {
                const auto status = draws.distinct(ctx, "EMCUVE calibration subset",
                    static_cast<std::size_t>(sample_size), static_cast<std::size_t>(X.rows),
                    {}, fold.train_indices);
                if (status != N4M_OK) return status;
            }

            UveSelectionResult member;
            const auto status = select_by_uve(ctx, pls, X, Y, plan, params.noise_features,
                params.noise_scale, params.noise_seed, draws, member, false, cutoff);
            if (status != N4M_OK) return status;

            if (ensemble == 0) {
                result.n_features = member.n_features;
                result.n_targets = member.n_targets;
                result.n_noise_features = member.n_noise_features;
                result.mean_real_stability_scores.assign(member.real_stability_scores.size(), 0.0);
                result.vote_frequencies.assign(member.real_stability_scores.size(), 0.0);
            }
            result.noise_thresholds.push_back(member.noise_threshold);
            for (std::size_t feature = 0; feature < result.mean_real_stability_scores.size();
                 ++feature) {
                result.mean_real_stability_scores[feature] += member.real_stability_scores[feature];
            }
            for (const auto feature : member.selected_indices) {
                result.vote_frequencies[static_cast<std::size_t>(feature)] += 1.0;
            }
        }

        const auto divisor = static_cast<double>(ensemble_count);
        for (auto& score : result.mean_real_stability_scores) score /= divisor;
        for (auto& votes : result.vote_frequencies) votes /= divisor;
        result.selected_indices = rank_selected(result.vote_frequencies,
            result.mean_real_stability_scores, params.vote_threshold);
        result.selected_count = static_cast<std::int32_t>(result.selected_indices.size());
        result.sample_size = static_cast<std::int32_t>(sample_size);
        result.n_repeats = params.n_runs;
        result.n_ensembles = params.n_ensembles;
        result.noise_seed = params.noise_seed;
        result.vote_threshold = params.vote_threshold;
        out = std::move(result);
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running EMCUVE selection");
        out = EmcuveSelectionResult{};
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while running EMCUVE selection");
        out = EmcuveSelectionResult{};
        return N4M_ERR_INTERNAL;
    }
}

}  // namespace n4m::core
