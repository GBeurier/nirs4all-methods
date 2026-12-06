// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <array>
#include <memory>
#include <vector>

#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/ranking/ranking.hpp"
#include "n4m/component_analysis.h"

namespace n4m::estimator {

n4m_status_t run_ranking(n4m_context_t* ctx, const Params& params, const FitInputs& inputs,
                        n4m_method_result_t** out) {
    const auto& scores = *inputs.X;
    if (scores.cols > ranking::kMaxCandidates ||
        scores.rows > ranking::kMaxScoreCells / scores.cols ||
        (params.get_int("method") == N4M_RANKING_BRADLEY_TERRY &&
         scores.cols > ranking::kMaxBradleyTerryCandidates)) {
        set_error(ctx, "ranking exceeds the supported score matrix size");
        return N4M_ERR_UNSUPPORTED;
    }

    std::vector<uint8_t> present(static_cast<std::size_t>(scores.rows * scores.cols), 1);
    if (inputs.X_target) {
        const auto& mask = *inputs.X_target;
        if (mask.rows != scores.rows || mask.cols != scores.cols) {
            set_error(ctx, "ranking presence mask must match the score matrix");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        std::vector<double> storage;
        const auto view = contiguous_view(mask, storage);
        const auto* values = static_cast<const double*>(view.data);
        for (std::size_t i = 0; i < present.size(); ++i) {
            if (values[i] != 0.0 && values[i] != 1.0) {
                set_error(ctx, "ranking presence mask must contain only zeroes and ones");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            present[i] = static_cast<uint8_t>(values[i]);
        }
    }

    n4m_ranking_options_v1_t options{};
    n4m_ranking_options_init_v1(&options);
    options.method = static_cast<int32_t>(params.get_int("method"));
    options.higher_is_better = params.get_bool("higher_is_better");
    options.tie_tolerance = params.get_double("tie_tolerance");
    options.initial_mean = params.get_double("initial_mean");
    options.k_factor = params.get_double("k_factor");
    options.elo_scale = params.get_double("elo_scale");
    options.prior_sigma = params.get_double("prior_sigma");
    options.beta = params.get_double("beta");
    options.dynamics = params.get_double("dynamics");
    options.draw_margin = params.get_double("draw_margin");
    options.regularization = params.get_double("regularization");
    options.convergence_tolerance = params.get_double("convergence_tolerance");
    options.max_iterations = params.get_int("max_iterations");

    std::vector<double> candidates(static_cast<std::size_t>(scores.cols * 10));
    std::vector<double> summary(9);
    const auto status = n4m_ranking_compute_v1(&scores, present.data(), &options, candidates.data(),
                                                scores.cols * 10, summary.data(), 9);
    if (status != N4M_OK) {
        set_error(ctx, "ranking rejected the scores, mask or options");
        return status;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("candidates", std::move(candidates), scores.cols, 10);
    result->set_double_matrix("summary", std::move(summary), 1, 9);
    *out = result.release();
    return N4M_OK;
}

n4m_status_t run_relative_gain(n4m_context_t* ctx, const Params&, const FitInputs& inputs,
                              n4m_method_result_t** out) {
    const auto& paired = *inputs.X;
    if (paired.cols != 2 && paired.cols != 3) {
        set_error(ctx, "relative gain requires baseline and candidate loss columns and an optional variance column");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (paired.rows > ranking::kMaxRelativeGainPairs) {
        set_error(ctx, "relative gain exceeds the supported pair count");
        return N4M_ERR_UNSUPPORTED;
    }

    const auto rows = static_cast<std::size_t>(paired.rows);
    const auto columns = static_cast<std::size_t>(paired.cols);
    std::vector<uint8_t> present(rows, 1);
    if (inputs.labels) {
        for (std::size_t i = 0; i < rows; ++i) {
            const auto value = inputs.labels[i];
            if (value != 0 && value != 1) {
                set_error(ctx, "relative gain presence mask must contain only zeroes and ones");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            present[i] = static_cast<uint8_t>(value);
        }
    }
    std::vector<double> storage;
    const auto view = contiguous_view(paired, storage);
    const auto* values = static_cast<const double*>(view.data);
    std::vector<double> baseline(rows), candidate(rows), variances(columns == 3 ? rows : 0);
    for (std::size_t i = 0; i < rows; ++i) {
        baseline[i] = values[i * columns];
        candidate[i] = values[i * columns + 1];
        if (!variances.empty()) variances[i] = values[i * columns + 2];
    }
    std::array<double, 8> values_out{};
    const auto status = n4m_ranking_relative_gain_v1(
        baseline.data(), candidate.data(), present.data(),
        variances.empty() ? nullptr : variances.data(), paired.rows, values_out.data(), values_out.size());
    if (status != N4M_OK) {
        set_error(ctx, "relative gain rejected the losses, presence mask or variances");
        return status;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    constexpr std::array<const char*, 8> names{
        "n", "mean_gain", "sample_sd", "pooled_gain", "standard_error", "tau_squared", "q", "i_squared",
    };
    for (std::size_t i = 0; i < names.size(); ++i) result->set_scalar(names[i], values_out[i]);
    *out = result.release();
    return N4M_OK;
}

n4m_status_t run_normalize_loss(n4m_context_t* ctx, const Params&, const FitInputs& inputs,
                                n4m_method_result_t** out) {
    if (inputs.X->cols != 1 || inputs.Y->cols != 1) {
        set_error(ctx, "normalize loss requires one loss and one baseline per sample");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> loss_storage, baseline_storage;
    const auto losses = contiguous_view(*inputs.X, loss_storage);
    const auto baselines = contiguous_view(*inputs.Y, baseline_storage);
    std::vector<double> ratios(static_cast<std::size_t>(losses.rows));
    const auto status = n4m_component_normalize_loss_v1(
        static_cast<const double*>(losses.data), static_cast<const double*>(baselines.data),
        losses.rows, ratios.data());
    if (status != N4M_OK) {
        set_error(ctx, "normalize loss requires nonnegative losses and positive baselines with finite ratios");
        return status;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("loss_ratios", std::move(ratios), losses.rows, 1);
    *out = result.release();
    return N4M_OK;
}

}  // namespace n4m::estimator
