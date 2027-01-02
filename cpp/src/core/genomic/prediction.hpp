// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/mixed/approximate.hpp"
#include "relationship.hpp"
namespace n4m::core::genomic {
enum class Space { automatic, entity, marker };
enum class Method { exact, approximate };
enum class Refusal { none, exact_memory_limit_use_approximate };
struct ExactBytes {
    // Conservative peak of additional arrays, including output, excluding
    // borrowed input, allocator overhead and vendor thread pools. SIZE_MAX
    // denotes overflow or an unavailable route.
    size_t entity_spectral, entity_general, marker_spectral, marker_general;
};
ExactBytes exact_bytes(const QC&,
                       const mixed::Data&,
                       const std::vector<Spec>&,
                       size_t max_iterations = 100) noexcept;
struct FitOptions {
    mixed::Options solver;
    Space space = Space::automatic;
    Vector variance;  // optional known components in kernel order, residual last
    Method method = Method::exact;
    mixed::ApproximateOptions approximate{};
    size_t memory_limit = SIZE_MAX;  // bytes available for an exact fit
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
    Method method = Method::exact;
    size_t required_bytes = 0;
    Refusal refusal = Refusal::none;
    mixed::Approximation approximation;
    Vector marker_factor;  // rotated DM/sqrt(c) for exact marker-space PEV
};
// Plots have fixed X, incidence in QC.rows order and no supplied kernels.
// GBLUP and marker ridge share one additive specification. RKHS takes
// one or more kernels. Exact ML/REML is the default. Approximate REML
// accepts free additive, standardized and dominance components with optional
// segments. It stores coefficients and diagnostics in Model::approximation.
// The host memory budget covers the exact routes, with no automatic fallback.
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
// Intercept-only point state needs the BLUE, without the reduced design or QR.
n4m_status_t predict_intercept(const Model&, const Calls&, Vector&, const Calls*) noexcept;
struct Prediction {
    Vector mean, pev, genetic_pev, reliability;  // NaN reliability at zero genetic prior
};
// Exact latent prediction. Entity space needs the immutable training reference.
// Marker space needs only the stored factor. Includes fixed estimation error
// in pev. Reliability uses the random target alone.
// At dimension a (entities or retained markers), O((k+2)*a*a+h*k*a)
// words for k kernels and h queries, including mixed support validation.
n4m_status_t predict(const Model&,
                     const Calls& query,
                     const Vector& fixed,
                     Prediction&,
                     const Calls* reference = nullptr) noexcept;
}  // namespace n4m::core::genomic
