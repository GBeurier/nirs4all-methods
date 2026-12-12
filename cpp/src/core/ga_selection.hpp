// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// GA-PLS variable selection of Leardi & Lupianez Gonzalez (1998) and
// Leardi (2000), as implemented by the authors' MATLAB gapls.m (PLS-Genetic
// Algorithm toolbox): hybrid genetic algorithm with backward stepwise
// elimination, repeated over independent runs, followed by a stepwise over
// the variables sorted by their frequency of selection. The fitness is
// Leardi's plsgacv: the % of y variance explained in cross-validation with
// venetian-blind deletion groups.

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

// The fixed settings of gapls.m (the defaults) plus the number of
// evaluations per run (the `evaluat` argument).
struct GaParams {
    std::int32_t autoscaling{2};         // aut: 0 raw data, 1 column centring, 2 autoscaling
    std::int32_t n_deletion_groups{5};   // ng: venetian-blind CV groups
    std::int32_t population_size{30};    // cr: chromosomes
    double initial_variables_mean{5.0};  // probsel = initial_variables_mean / p
    std::int32_t max_variables{30};      // maxvar: variables per chromosome at most
    double mutation_probability{0.01};   // probmut
    double crossover_probability{0.5};   // probcross
    std::int32_t backward_frequency{100};  // freqb: backward stepwise every freqb evaluations
    std::int32_t n_runs{100};            // runs
    std::int32_t max_components{15};     // components of the all-variable CV (the GA maximum)
    // evaluat. The toolbox manual (mangapls) sets it per data set from the
    // gaplsopt randomisation test, between 50 and a maximum of 200; 200 is
    // also the length of the gaplsopt(dataset, 2) trial runs.
    std::int32_t n_evaluations{200};
};

// X is n x p, Y is n x 1. Outputs (MethodResult):
//   selected_indices        int64, 0-based ascending: the variables of the
//                           final-stepwise model with the maximum CV variance
//   selection_frequency     1 x p, number of runs whose best chromosome holds
//                           each variable (variable order)
//   variable_order          int64 p, 0-based, by decreasing frequency (stable)
//   final_stepwise          4 x m: number of variables, % CV explained
//                           variance, components, sep, for every frequency
//                           cut (the gapls `fin` table)
//   best_response_by_run    1 x runs: response of the best chromosome
//   best_components_by_run  1 x runs: its number of components
//   max_response_by_run     1 x runs: best response evaluated in the run
//   evaluations_by_run      1 x runs: evaluations counted in the run
//   best_chromosome_by_run  runs x p: 0/1 best chromosome of each run
//   scalars: all_variables_components, all_variables_response, best_response,
//            best_components, best_n_variables, n_features, n_runs, n_evaluations
[[nodiscard]] n4m_status_t select_by_ga(Context& ctx, const n4m_matrix_view_t& X,
                                        const n4m_matrix_view_t& Y, const GaParams& params,
                                        DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
