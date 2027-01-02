// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/genomic/relationship.hpp"
#include "reml.hpp"

namespace n4m::core::mixed {
struct ApproximateOptions {
    size_t n_probes = 32;
    double solver_tol = 1e-8;
    size_t max_iter = 500;  // per Krylov run, separate from Options::max_iterations
    uint64_t random_state = 375;
};
enum class Failure { none, lanczos_limit, cg_limit, cg_breakdown, uncertainty };
struct Approximation {
    Failure failure = Failure::none;
    size_t lanczos_steps = 0, cg_iterations = 0, marker_passes = 0;
    // Monte Carlo error in input units, conditional on the panel. Uses
    // observed curvature and probe-score covariance. Constrained components
    // have zero conditional SE on a stable face. Near a bound the local
    // linearisation may include the direction if curvature is positive.
    // These are neither sampling errors nor bounds on solver bias.
    Vector variance_se, score_se;
    double likelihood_se = 0;
    // True relative residuals for the orthonormal fixed basis followed by y.
    Vector residuals;
    // Per-term coefficients on Coding::code, in selected marker order.
    std::vector<Vector> effects;
};

// Internal continuation of genomic::fit after coding and training scope checks.
// REML with free components. No precision factor or exact inference state.
// g entities, m selected markers, p fixed columns, b probes, k components,
// l Lanczos steps. O(g*(256+p+b+k) + m + (b+p)*k^2 + b*(l+p) + l^2 + p^2)
// words plus dropped rows. l^2 is a small quadrature eigensolve.
// OpenMP adds O(g*(256+b+p)) per worker. Use single-threaded BLAS.
// Reproducibility assumes the same build and thread count.
n4m_status_t approximate(const genomic::Calls&,
                         const std::vector<genomic::Coding>&,
                         const Data&,
                         const Options&,
                         const ApproximateOptions&,
                         Result&,
                         Approximation&) noexcept;
}  // namespace n4m::core::mixed
