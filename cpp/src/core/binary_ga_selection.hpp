// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct BinaryGaParams {
    std::int64_t population_size;
    std::int64_t generations;
    std::int64_t zero_to_one_ratio;
    bool use_parent_fitness;
    bool first_widest = false;
};

// Draws: initialization/retries use binary draws; each evaluated support of
// size >= 2 takes a CV row permutation. Each nonelite crossover draws two
// ranked parents and a split point, with binary retries for an empty child.
// Mutation consumes one uniform per nonelite bit and a binary draw on reset.
n4m_status_t select_by_binary_ga(Context& ctx, const n4m_matrix_view_t& X,
                              const n4m_matrix_view_t& Y, const BinaryGaParams& params,
                              DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
