// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "spec.hpp"

namespace n4m::estimator {
n4m_status_t check_doses(n4m_context_t*, const n4m_matrix_view_t&);
n4m_status_t select_markers(n4m_context_t*, const Params&, const FitInputs&, n4m_method_result_t**);
}  // namespace n4m::estimator
