// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/component_analysis.h"
#include <algorithm>
#include "core/ranking/ranking.hpp"
#include <new>
#include <vector>
extern "C" N4M_API n4m_status_t n4m_component_normalize_loss_v1(
    const double* values, const double* baselines, int64_t n, double* output) {
    if (!values || !baselines || !output) return N4M_ERR_NULL_POINTER;
    try {
        // Publish only a fully validated vector, including for aliased inputs.
        std::vector<double> result;
        const auto status = n4m::ranking::normalize_loss(values, baselines, n, result);
        if (status != N4M_OK) return status;
        std::copy(result.begin(), result.end(), output);
        return N4M_OK;
    } catch (const std::bad_alloc&) { return N4M_ERR_OUT_OF_MEMORY; }
      catch (...) { return N4M_ERR_INTERNAL; }
}
