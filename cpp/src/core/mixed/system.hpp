// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// The mixed model equations at given variances, for the search over scalar
// variances in equations.cpp and over covariance matrices in structured.cpp.
#pragma once
#include "field.hpp"
#include "reml.hpp"

namespace n4m::core::mixed {
// A block of b terms with the same levels and relationship A has covariance
// T T' x A. Its effects are u = (T x I) v, T of b rows and c columns. The
// latent effects v have the precision I x A^-1, whatever T. A scalar term has
// T = s, one value per group of levels.
struct Latent {
    size_t first = 0, width = 1, components = 1;
    // Place of each entry of T in the roots, b by c, none for a zero.
    std::vector<size_t> place;
};

class System {
public:
    static constexpr size_t none = SIZE_MAX;
    // `roots` is the number of entries in all the T. Rows of the residual are
    // those of `result.reduced`, whose cells hold the weights of the terms.
    // Its design is x U^-1 for a given triangle U, x the one to report.
    System(const Data&, Result&, Residual, std::vector<Latent>, size_t roots, Vector basis = {});
    // Throws status with the reason in the report. `others` counts the words of
    // the caller.
    void prepare(size_t limit, size_t others = 0);

    struct Solution {
        // Square roots of the pivots, R^-1 e and residuals e of the rows,
        // fixed effects and all unknowns.
        Vector pivots, z, e, beta, effects;
        double likelihood = 0, quad = 0;
    };
    // For the entries of T and the present parameters of the residual. Throws
    // N4M_ERR_NUMERICAL_FAILURE without a positive definite system.
    Solution solve(const Vector& roots);
    // After solve(), derivatives of the log determinant of V (with that of the
    // fixed effects) for the entries of T and the parameters of the residual.
    void traces(const Vector& roots, Vector& random, Vector& own) const;
    // F'P F / 2, rows by k.
    Vector information(Vector f, size_t k, const Vector& roots) const;
    // z of the rows by the columns of a term, level by level, and A times it.
    Vector gathered(size_t term, const Vector& z) const;
    void relate(size_t term, Vector& x) const;
    // Fixed effects, residuals and the loadings of each term from the roots.
    void finish(const Solution&, const Vector& roots, Result&) const;

    struct Item {
        size_t unknown, root;  // the last root is one
        double weight;
    };
    const Item* begin(size_t row) const {
        return items.data() + start[row];
    }
    const Item* end(size_t row) const {
        return items.data() + start[row + 1];
    }
    // Level of a row in a term, none without an effect, and its weight.
    size_t level(size_t row, size_t term) const {
        return level_[row * terms + term];
    }
    double weight(size_t row, size_t term) const {
        return weight_[row * terms + term];
    }
    // Diagonal of the relationship of a block.
    Vector diagonal(size_t block) const;
    bool alone(size_t block) const;  // no two rows share an effect

    Residual residual;
    const std::vector<Latent> blocks;
    // `cells` rows come first among `rows`, r fixed columns.
    const size_t cells, rows, r, terms, last;
    size_t random = 0, size = 0;

private:
    void priors();
    void incidence();
    void assemble();
    void budget(double words, size_t limit);
    void relationships();
    Vector fitted(const Vector& x, const Vector& roots, size_t q) const;
    Vector collected(const Vector& z, const Vector& roots, size_t q) const;
    Vector penalty(const Vector& x, size_t q) const;
    void project(Vector& y, Vector& x, const Vector& roots, size_t q) const;

    const Data& data;
    Reduction& red;
    Report& report;
    Equations& state;
    std::vector<size_t> block_;  // of each term
    std::vector<size_t> level_, start;
    Vector weight_;
    std::vector<Item> items;              // of the cells, in the order of the rows
    std::vector<size_t> lower_, across_;  // places of the entries
    const Vector basis;
    Vector prior;  // entries of the precisions
    // Cross products with one basis matrix of the residual, for unit roots.
    struct Piece {
        size_t entry, basis, left, right;
        double value;
    };
    std::vector<Piece> pieces;
    double constant = 0;
};
}  // namespace n4m::core::mixed
