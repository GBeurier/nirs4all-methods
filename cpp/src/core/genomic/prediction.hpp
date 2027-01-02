// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/mixed/reml.hpp"
#include "relationship.hpp"
namespace n4m::core::genomic {
enum class Space { automatic, entity, marker };
struct FitOptions {
    mixed::Options solver;
    Space space = Space::automatic;
    Vector variance;  // optional known components in kernel order, residual last
};
struct Effects {
    Vector slope, mean;  // original column order, zero slopes for unused loci
    double offset = 0;   // add to raw (mean-filled) dot product
};
struct Model {
    Space space = Space::automatic;
    // In marker space the mixed solver works in rotated coordinates.
    // Use genetic for training BLUPs (term-major) on either route.
    mixed::Result fit;
    std::vector<Coding> terms;
    Effects effects;
    Vector genetic;
};
// Plots have fixed X, incidence in QC.rows order and no supplied kernels.
// GBLUP and marker ridge share one additive specification. RKHS takes
// one or more kernels. Empty variance estimates ML/REML via the lot 1 solver.
// Entity: O((terms+2)*g^2 + g*p*terms + 256*g + terms*m) words.
// Marker: O((m+p)^2 + g*(p+1)) words. Neither route retains calls.
n4m_status_t fit(const Calls&,
                 const QC&,
                 const mixed::Data&,
                 const std::vector<Spec>&,
                 const FitOptions&,
                 Model&) noexcept;
// O(h) output, plus one cross-block for nonlinear terms. Reference required
// only for terms without marker effects. Fixed rows match the plot design.
n4m_status_t predict(const Model&,
                     const Calls& query,
                     const Vector& fixed,
                     Vector& mean,
                     const Calls* reference = nullptr) noexcept;
}  // namespace n4m::core::genomic
