// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

#include "core/common/dense.h"
#include "core/common/rank_qr.hpp"

namespace n4m::core::mixed {
using std::size_t;
using Vector = std::vector<double>;
using Matrix = n4m_strided_t;
enum class Covariance { idv, diag, vm, ide };
// Inverse of a relationship, the lower triangle by unique entries.
struct Precision {
    size_t levels = 0;
    std::vector<size_t> rows, columns;
    Vector values;
};
struct Grid;  // field.hpp
struct Term {
    Covariance type;
    size_t levels;
    const size_t* incidence;        // zero-based plot codes
    Matrix kernel{};                // vm only
    const size_t* group = nullptr;  // diag or grouped vm, SIZE_MAX masks a level
    size_t groups = 1;
    const double* slope = nullptr;  // multiplier for each incidence
    bool shared = false;            // another independent column with the preceding variance(s)
    const Precision* precision = nullptr;  // vm, instead of the kernel. Groups split it into blocks
};
// All views are borrowed. X is plots by columns (include an explicit constant
// for an intercept), kernels are entities by entities in incidence order.
// Vectors are contiguous. NaN responses are omitted, null weights mean ones.
struct Data {
    size_t plots, columns, entities;
    Matrix x;
    const double* y;
    const size_t* entity;
    const double* weight;
    std::vector<Matrix> kernels;
    // Alternative to entity/entities/kernels. ide must reuse a vm incidence.
    // Components in term order, diag expanded in group order.
    std::vector<Term> terms{};
    const size_t* residual = nullptr;  // optional stratum per plot
    size_t strata = 1;
    // Instead of strata: correlated residuals on grids, every plot at its own
    // place among the cells of all grids. Only for the sparse equations.
    const std::vector<Grid>* grids = nullptr;
    const size_t* place = nullptr;
    bool definite = false;  // kernels already known to be positive semidefinite
};

inline bool sparse(const Data& data) {
    return data.grids || std::any_of(data.terms.begin(), data.terms.end(), [](const Term& t) {
               return t.precision;
           });
}

struct Cells {
    std::vector<std::vector<size_t>> levels;  // term by observed cell
    std::vector<size_t> term, group, first;
    std::vector<Vector> weights;            // reduced incidence multiplier per term
    std::vector<size_t> residual, omitted;  // stratum per retained row, discarded df per stratum
    // If a term is diagonal on cells, the remaining terms use a smaller
    // common incidence. base maps cells to representative indices.
    std::vector<size_t> base, representative;
    size_t diagonal = SIZE_MAX;
};
struct Reduction {
    Cells cells;
    size_t n = 0, intercept = 0;
    std::vector<size_t> observed, dropped;
    Vector d, origin, scale, offset;
    RankQR design;
    // Observed means first, then independent within contrasts. Columns of x
    // are scaled and in pivot order. y is orthogonal to the fixed space.
    Vector x, y;
    double constant = 0, response_scale = 0, log_weight = 0, log_design = 0;
};
bool valid_view(Matrix a, size_t rows, size_t cols);
inline double at(Matrix a, size_t i, size_t j) {
    return a.data[i * static_cast<size_t>(a.down) + j * static_cast<size_t>(a.across)];
}
// O(entities * (columns+1) + columns^2) doubles, plus dropped indices.
// Called inside the fit/evaluate exception boundary.
n4m_status_t reduce(const Data& data, Reduction& out, bool known = false);
struct ResidualPattern {
    std::vector<size_t> traits;
    size_t omitted = 0;
};
struct PanelRows {
    std::vector<ResidualPattern> patterns;
    std::vector<size_t> plot, trait;
    size_t between = 0, workspace = 0;
    // Traits may have different units. Rows are divided by the spread of
    // their trait, like a weight, and the covariance keeps the user's units.
    Vector spread;
};
n4m_status_t reduce_panels(const Data&, size_t traits, Reduction&, PanelRows&, size_t limit);
double covariance(const Term&, size_t group, size_t i, size_t j);
}  // namespace n4m::core::mixed
