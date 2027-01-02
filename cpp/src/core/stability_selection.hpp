// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal coefficient-stability selectors:
//   - select_by_coefficient_stability: mean / sd of the coefficients over the
//     training rows of the plan's folds (the kernel of selection.uve);
//   - select_by_mcuve: MC-UVE (Cai, Li and Shao 2008) as implemented by
//     libPLS 1.95 mcuvepls(X, y, A, method, N, ratio):
//       K = floor(m ratio), A = min(m, p, A);
//       run g = 1..N: perm = randperm(m) (one permutation record), cal =
//       perm(1:K); C(g, :) = the regression vector of libPLS pls(X(cal, :),
//       y(cal), A, method) on the pretreated scale;
//       MEAN = mean(C), SD = std(C) (N - 1), RI = MEAN ./ SD (IEEE division);
//       SortedVariable = the order of sort(-RI) (stable, NaN last).
//     mcuvepls returns a ranking only; the selection is the top_k variables
//     of decreasing |RI| (stable, NaN last), the reliability magnitude of
//     UVE.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"
#include "core/validation.hpp"

namespace n4m::core {

struct StabilitySelectionResult {
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_repeats{0};
    std::int32_t top_k{0};

    // Row-major n_features x n_targets.
    std::vector<double> mean_coefficients;
    std::vector<double> std_coefficients;

    // Per-feature max abs(mean/std) across targets, then exact top-k indices.
    std::vector<double> stability_scores;
    std::vector<std::int64_t> selected_indices;
};

[[nodiscard]] n4m_status_t select_by_coefficient_stability(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const ValidationPlan& plan,
    std::int32_t top_k,
    StabilitySelectionResult& out);

struct McuveParams {
    std::int32_t n_components{2};                             // A
    selpls::Pretreat pretreatment{selpls::Pretreat::center};  // method
    std::int32_t n_runs{1000};                                // N
    double ratio{0.75};                                       // calibration fraction
    std::int32_t top_k{10};
    double assessment_fraction{0.0};  // Cai et al. when positive
};

[[nodiscard]] n4m_status_t select_by_mcuve(Context& ctx, const n4m_matrix_view_t& X,
                                           const n4m_matrix_view_t& Y, const McuveParams& params,
                                           DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
