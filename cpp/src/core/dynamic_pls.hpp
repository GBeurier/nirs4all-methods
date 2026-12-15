// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include "core/common/context.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

[[nodiscard]] n4m_status_t dynamic_pls(Context& ctx, const n4m_matrix_view_t& X,
                         const n4m_matrix_view_t& Y, const n4m_matrix_view_t& query,
                         std::int64_t rank, std::int64_t lags, bool scale,
                         double tol, std::int64_t limit, MethodResult& out);

}  // namespace n4m::core
