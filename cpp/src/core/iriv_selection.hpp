// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// IRIV — Iteratively Retaining Informative Variables (Yun et al. 2014,
// Analytica Chimica Acta 807, 36-43), as implemented by the authors in
// libPLS 1.95 iriv(X, y, A_max, fold, method).

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

struct IrivParams {
    bool report_infeasible = false;
    bool centered_rounds = false;  // the rounds only center X, also under autoscaling
    std::int32_t max_components{10};                          // A_max
    std::int32_t n_folds{5};                                  // fold
    selpls::Pretreat pretreatment{selpls::Pretreat::center};  // method
};

// Draw records, in call order: per round and per attempt at the binary
// matrix, one permutation(row) for each retained variable (randperm(row)).
[[nodiscard]] n4m_status_t select_by_iriv(Context& ctx, const n4m_matrix_view_t& X,
                                          const n4m_matrix_view_t& Y, const IrivParams& params,
                                          DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
