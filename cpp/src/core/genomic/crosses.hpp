// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/mixed/reml.hpp"
#include "parents.hpp"
namespace n4m::core::genomic {
struct Pool {
    std::vector<int64_t> ids;
    Matrix kernel{};  // null for identity
};
struct Combining {
    std::vector<Cross> observed;
    Vector maternal, paternal, specific;
    mixed::Result fit;
};
// Distinct ordered pools (shared parents and reciprocals belong to C1).
// Plots index unique observed pairs. Three g*g kernels plus mixed workspace.
// Predictions use the same pools, O(h*g+g^2) scratch. Terms in GCA, GCA,
// SCA order. PEV is for the total latent value including fixed effects.
n4m_status_t crosses(const Pool&,
                     const Pool&,
                     const std::vector<Cross>& observed,
                     const mixed::Data&,
                     const mixed::Options&,
                     Combining&,
                     const Vector& variance = {}) noexcept;
n4m_status_t predict_crosses(const Pool&,
                             const Pool&,
                             const Combining&,
                             const std::vector<Cross>& query,
                             const Vector& fixed,
                             std::vector<mixed::Prediction>&) noexcept;
}  // namespace n4m::core::genomic
