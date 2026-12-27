// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The number of components that a fit used, for the adapters without another result.
#pragma once

#include <cstdint>
#include <memory>

#include "core/component_count.hpp"
#include "core/method_result.hpp"
#include "core/model.hpp"

namespace n4m::estimator {

inline std::unique_ptr<n4m_method_result_t> components_result(std::int32_t used) {
    auto result = std::make_unique<n4m_method_result_t>();
    result->set_scalar(core::kComponentsUsed, used);
    return result;
}

// OPLS refuses a component that it cannot find, and stores its two kinds of components apart.
inline std::unique_ptr<n4m_method_result_t> components_result(const core::Model& model) {
    if (model.algorithm == N4M_ALGO_OPLS) return nullptr;
    return components_result(
        core::components_used(model.weights_w, static_cast<std::size_t>(model.n_components)));
}

}  // namespace n4m::estimator
