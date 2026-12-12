// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// VISSA, the variable iterative space shrinkage approach (Deng, Yun, Liang
// and Yi, Analyst 139 (2014) 4836-4845), as implemented by the authors'
// MATLAB code linked from the paper (SourceForge "multivariateanalysis/
// VISSA", vissa.m + vissa_round.m + plscvfold.m + pls_nipals.m, Baichuan
// Deng, 3 April 2014).
//
// Version choice. The paper links this 2014 code, which predates the
// submission (24 April 2014) and implements the two rules of the paper:
// every step shrinks the variable space (weighted binary matrix sampling
// with weights from the best sub-models) and is kept only while it
// outperforms the previous one (inner steps and outer rounds both stop at
// the first non-improving mean RMSECV). The later File Exchange version
// ("revised August 19th 2014", BSD-2, 2015 files) is a different procedure,
// not a correction of this one: it drops the outer rounds, ranks the
// variables (informative / uninformative / interfering, with a misspelt
// variable that loses the interfering ranking when two or more variables
// are eliminated in one step) and adds a final prefix-RMSECV filter that the
// paper does not describe; its default is 1000 sub-models with a ratio
// rule. It is therefore not ported.
//
// Parameters (the authors' defaults): nLV_max = 10 (n_components),
// fold = 5 (n_folds), method = 'center' (pretreatment), num_bms = 5000
// (n_submodels) and ratio = 0.05.

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

struct VissaParams {
    std::int32_t n_components{10};                            // nLV_max
    std::int32_t n_folds{5};                                  // fold
    selpls::Pretreat pretreatment{selpls::Pretreat::center};  // method (X and y)
    std::int32_t n_submodels{5000};                           // num_bms
    double ratio{0.05};                                       // ratio of best sub-models
};

// One response. Outputs:
//   selected_indices        final variables (0-based, ascending)
//   rmsecv_by_round         1 x R, minRMSECV of every vissa_round call
//   variable_mask_by_round  (R_kept + 1) x p, Variable_index' (row 0 = all)
//   steps_by_round          1 x R, binary matrix samplings per round
//   mean_rmsecv_by_step     1 x S, meanRMSECV of every step, rounds in order
//   weights_by_step         S x p, weights after every step (0 outside the
//                           round's variable space)
//   final_rmsecv, n_rounds, n_steps, n_selected_submodels, n_features
// Random calls, in order: for every step of every round and every variable
// of the round's space, one permutation(n_submodels) (randperm(num_bms)).
[[nodiscard]] n4m_status_t select_by_vissa(Context& ctx, const n4m_matrix_view_t& X,
                                           const n4m_matrix_view_t& Y, const VissaParams& params,
                                           DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
