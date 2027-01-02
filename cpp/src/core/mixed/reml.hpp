// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <optional>
#include <string>

#include "constraints.hpp"
#include "core/common/sparse.hpp"

namespace n4m::core::mixed {
enum class Route { automatic, spectral, general };
struct Options {
    bool reml = true;
    Route route = Route::automatic;
    size_t max_iterations = 100;
    // Single kernel only. Fix genetic / residual variance in input units,
    // profile the residual scale. Its free information includes both terms.
    std::optional<double> ratio = std::nullopt;
    const Constraints* constraints = nullptr;
    // Limit for a dense covariance work square (including PSD validation).
    size_t square_bytes = SIZE_MAX;
};
enum class Reason {
    none,
    input,
    saturated,
    no_variation,
    kernel,
    confounded,
    factor,
    residual_boundary,
    line_search,
    budget,
    memory
};
struct Report {
    size_t required_bytes = 0;
    n4m_status_t status = N4M_ERR_NOT_FITTED;
    Reason reason = Reason::none;
    Route route = Route::automatic;
    size_t iterations = 0, cuts = 0, rank = 0, component = 0, pivot = 0, information_rank = 0;
    double projected_score = 0, relative_step = 0, rank_tolerance = 0, condition = 0;
    std::vector<size_t> aliases, dropped, active, confounded;
    // All indices are zero-based. history holds accepted log likelihoods.
    // Variance coordinates: one unit per component in original units.
    // start, last and the weakest right singular vector use scaled units.
    // Minimum eigenvalue is NaN when positive Cholesky certified the kernel.
    // For the spectral route it describes the scaled observed block.
    Vector units, kernel_scales, minimum_eigenvalue, weak_direction, start, last, history;
};

struct Structure {
    std::string kind, name;
    size_t first = 0, offset = 0, width = 1, rank = 0;
    // Raw intercept/slope = [1,-center/spread;0,1/spread] * fitted coefficients.
    double center = 0, spread = 1;
    Vector matrix;
};
struct StructuredState {
    std::vector<Structure> blocks;
    std::vector<size_t> panels;  // sizes of contiguous independent solves
    Vector rotation;             // eigenvectors on the common genotype axis, if used
    Vector start_likelihoods;    // NaN for starts that did not converge
    bool boundary = false;
};

// All outputs in input units. Variances and derivatives in kernel order,
// residual last. AI and its free submatrix are row-major. Aliased BLUE
// coefficients are set to zero. BLUP is term-major over ALL entities.
// Mixed model equations of a fit with sparse precisions, in the unknowns
// latent effects of system.hpp and the reduced fixed columns last.
struct Equations {
    sparse::Factor factor;
    // Blocks of terms that share a covariance matrix, one block per scalar term.
    std::vector<sparse::Factor> priors;  // of the precision of each block, empty for an identity
    std::vector<size_t> offset;          // first unknown of each block, one more at the end
    std::vector<size_t> components;      // latent effects of each block
    std::vector<size_t> block;           // of each term
    std::vector<Vector> loadings;        // of each term, groups by latent effects
    size_t fixed = 0;                    // first fixed column, after the cells without response
    Vector start_likelihoods;            // of several starts, NaN without convergence
    Vector residuals;                    // of each cell of the grids, NaN without response
};
struct Result {
    Report report;
    StructuredState structured;
    Equations equations;
    double likelihood = 0;
    Vector variance, score, ai, free_information, blue, blup;
    std::vector<size_t> free;
    // Inference state in scaled reduced coordinates. No borrowed pointers.
    // precision holds the inverse lower triangle in the general route or the
    // eigenbasis in the spectral route. diagonal holds square-root pivots.
    Reduction reduced;
    Vector precision, diagonal, projection, upper, dual, coefficients;
    // Diagonal plus grouped covariance. loading is the unit incidence
    // after dividing cell rows by diagonal.
    Vector loading;
    // Rows map free directions to input variance coordinates.
    Vector directions;
    bool reml = true;
    size_t parameters = 0;
};

// With a observed, g total entities, p fixed columns and k variances:
// general fits need one a*a work square, spectral fits one a*a eigenbasis
// (two squares during diagonalisation). External PSD validation uses one g*g
// square, two for singular fallback, released before iteration.
// Additional O((a+p)*p*k + g*(p+k) + k*k + iterations + dropped) words.
// A term with a sparse precision moves the whole fit to equations.hpp.
// Crossed terms use observed cells for a and one BLUP per declared term
// level (diag groups share the output block). If an independent effect is
// diagonal on cells, only b*b is factored for b remaining distinct tuples.
// Extra O(plots + a*terms + levels + a*(p+k)) words, no expanded kernels.
// An existing result is replaced, including on failure (report only).
n4m_status_t fit(const Data&, const Options&, Result&) noexcept;
n4m_status_t evaluate(const Data&, const Options&, const Vector& variance, Result&) noexcept;

// Shared with stage fitting. Throws status inside a guarded call.
void validate_kernel(Matrix, size_t levels, bool check_psd, size_t& pivot, double& minimum);

// Internal continuation after reduce and an orthogonal change of basis.
// The caller supplies matching transformed kernels and entity dimensions.
n4m_status_t
fit_reduced(const Data&, Reduction&&, const Options&, const Vector* variance, Result&) noexcept;
// For an already fitted model. Also checks estimability and returns the
// whitened contrast in scratch. Throws status inside prediction boundaries.
double fixed_mean(const Result&, const double* fixed, Vector& scratch);

struct Prediction {
    double mean = 0, pev = 0;
    Vector terms;
};
// Latent targets. Each contiguous row contains original fixed columns,
// term-major cross rows in reduced.observed order, and one prior per term.
// Data must be the same immutable panel. Support validation uses one observed
// square (two during diagonalisation) in addition to the fitted state.
n4m_status_t predict(const Data&,
                     const Result&,
                     size_t rows,
                     const Vector& fixed,
                     const Vector& cross,
                     const Vector& prior,
                     std::vector<Prediction>&) noexcept;
// Same prediction for internally constructed Gram rows and diagonals.
// No external covariance input. Their support follows from the feature map.
n4m_status_t predict_derived(const Result&,
                             size_t rows,
                             const Vector& fixed,
                             const Vector& cross,
                             const Vector& prior,
                             std::vector<Prediction>&) noexcept;
}  // namespace n4m::core::mixed
