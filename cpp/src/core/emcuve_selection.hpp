// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal deterministic ensemble MC-UVE selector.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/uve_selection.hpp"

namespace n4m::core {

struct EmcuveParams {
    std::int32_t sample_size;
    std::int32_t n_runs;
    std::int32_t noise_features;
    double noise_scale;
    std::uint64_t noise_seed;
    std::int32_t n_ensembles;
    double vote_threshold;
    std::int32_t threshold_mode;
};

struct EmcuveSelectionResult {
    std::int32_t sample_size{0};
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_repeats{0};
    std::int32_t n_noise_features{0};
    std::int32_t n_ensembles{0};
    std::int32_t selected_count{0};
    std::uint64_t noise_seed{0};
    double vote_threshold{0.0};

    std::vector<double> mean_real_stability_scores;
    std::vector<double> vote_frequencies;
    std::vector<double> noise_thresholds;
    std::vector<std::int64_t> selected_indices;
};

[[nodiscard]] n4m_status_t select_by_emcuve(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const EmcuveParams& params,
    DrawSource& draws,
    EmcuveSelectionResult& out);

}  // namespace n4m::core

