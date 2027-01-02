// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/mixed/design.hpp"
#include "core/mixed/inference.hpp"
namespace n4m::core::genomic {
using mixed::Keys;
struct Trial {
    Keys ids;
    // Rows of basis are estimable functions of the declared genotype
    // means. Empty means identity. Covariance is in absolute units.
    mixed::Vector basis, means, covariance;
};
// Rows of grid are fixed design contrasts for the keys of one trial.
// O(g*g + g*p) extra words, g requested genotypes, p fixed columns.
n4m_status_t stage_means(
    const mixed::Data&, const mixed::Result&, const Keys&, mixed::Matrix grid, Trial&) noexcept;
struct Staged {
    mixed::Result fit;                     // whitened coordinates, likelihood includes Jacobian
    mixed::Vector blup;                    // original kernel key order
    std::vector<mixed::Vector> whitening;  // trial blocks, columns in ids order
};
// Independent trials. x is stacked in trial key order, kernel in keys
// order. Absolute residual scale fixed to 1. No extra residual term.
// O(r*r + sum(g_i^2) + r*p) words for r estimable rows, plus solver.
n4m_status_t stage_fit(const std::vector<Trial>&,
                       const Keys& keys,
                       mixed::Matrix kernel,
                       size_t columns,
                       mixed::Matrix x,
                       const mixed::Options&,
                       Staged&,
                       std::optional<double> variance = std::nullopt) noexcept;
}  // namespace n4m::core::genomic
