// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal block-weighted MB-PLS kernel.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"

namespace n4m::core {

enum class MbBlockWeight { sqrt_width, none, sum_squares, uniform_inertia };

n4m_status_t predict_mb_query(n4m_context_t* ctx, const n4m_model_t* model,
                               const n4m_matrix_view_t& x, bool standardize, n4m_matrix_view_t& out);

struct MbPlsResult {
    std::int64_t n_samples{0};
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_components{0};
    std::int32_t n_components_used{0};
    std::int32_t n_blocks{0};

    std::vector<double> predictions;   // row-major n_samples x n_targets
    std::vector<double> coefficients;  // row-major n_features x n_targets, original X scale
    std::vector<double> intercept;     // n_targets
    std::vector<double> x_mean;        // n_features, original X scale
    std::vector<double> x_scale;       // n_features, original X scale
    std::vector<double> block_weights; // n_blocks
};

[[nodiscard]] n4m_status_t fit_predict_mb_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const std::int64_t* block_sizes,
    std::size_t n_blocks,
    MbPlsResult& out,
    MbBlockWeight weighting = MbBlockWeight::sqrt_width);

[[nodiscard]] n4m_status_t mb_pls_result(
    n4m_context_t* ctx, const n4m_config_t* cfg, const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y, const std::int64_t* block_sizes, std::int64_t n_blocks,
    MbBlockWeight weighting, n4m_method_result_t** out);

}  // namespace n4m::core
