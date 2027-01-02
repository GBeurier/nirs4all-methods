// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// The residual of the mixed model equations: independent within strata,
// correlated between the traits of a plot, or a product of two lines on the
// grid of each trial. Its inverse is a sum of
// fixed sparse matrices whose weights depend on the parameters.
#pragma once
#include "reduce.hpp"

namespace n4m::core::mixed {
// One axis of a grid: coordinates in order, independent of each other or with
// correlation rho^d at the distance d.
struct Line {
    bool correlated = false;
    std::vector<size_t> coordinates;
    size_t size() const {
        return coordinates.size();
    }
};
// The cells of a trial in row-major order, `second` the fastest. Parameters
// of the residual: the correlations of the lines in order, with the variance
// before the one at `scale`.
struct Grid {
    Line first, second;
    size_t scale = 0;
    size_t size() const {
        return first.size() * second.size();
    }
    size_t parameters() const {
        return size_t{1} + (first.correlated ? 1 : 0) + (second.correlated ? 1 : 0);
    }
    // Places of the two correlations among the parameters, for correlated lines.
    size_t one() const {
        return scale ? 0 : 1;
    }
    size_t two() const {
        const size_t before = first.correlated ? 1 : 0;
        return before + (scale <= before ? 1 : 0);
    }
};

// Below this share of the variance of the response the inverse of a field next
// to plot errors loses too many digits.
constexpr double least_field = 1e-6;
// Correlations to start from: this size between the nearest positions of each
// axis, positive or with the sign of the products of neighbours in y. Parameter
// by parameter, NaN for the variances.
Vector correlations(const std::vector<Grid>& grids, const Vector& y, double rho, bool sign);

class Residual {
public:
    // Of the symmetric matrix `basis`, both halves when i and j differ.
    struct Link {
        size_t i, j, basis;
        double value;
    };
    // Independent rows, `stratum` of each, and degrees of freedom without rows.
    Residual(const std::vector<size_t>& stratum, const std::vector<size_t>& omitted);
    explicit Residual(const std::vector<Grid>& grids);
    // Plots of several traits, possibly incomplete. The parameters are the
    // lower triangle of the covariance of the traits, row by row, in the
    // units of the rows.
    Residual(const PanelRows& rows, size_t traits);

    size_t parameters() const {
        return count;
    }
    bool variance(size_t p) const {
        return !correlation[p];
    }
    const std::vector<Link>& structure() const {
        return links;
    }
    size_t bases() const {
        return bases_;
    }
    void set(const double* parameters);
    // Weight of each basis matrix in the inverse, and its derivatives, basis by parameter.
    Vector weight, slope;
    // Log determinant of the covariance and its derivatives. set() throws
    // N4M_ERR_NUMERICAL_FAILURE when the covariance of the traits is not
    // positive definite.
    long double logdet = 0;
    Vector trace;
    // y = R^-1 x, rows by q columns, and the derivative of R^-1 for parameter p.
    Vector solve(const Vector& x, size_t q) const;
    Vector derivative(const Vector& x, size_t p) const;  // one column
    Vector multiply(const Vector& x) const;              // R x, one column
    // Change of the log determinant between two sets of parameters.
    double change(const double* before, const double* after) const;

private:
    void invert_patterns();
    Vector apply(const Vector& x, size_t q, const Vector& weights) const;
    size_t rows = 0, count = 0, bases_ = 0;
    std::vector<bool> correlation;
    std::vector<size_t> strata;
    Vector totals;  // degrees of freedom of each stratum
    std::vector<Grid> grids;
    size_t traits = 0;
    std::vector<ResidualPattern> patterns;
    Vector plots;  // with rows, of each pattern
    std::vector<size_t> trait;
    std::vector<Link> links;
    Vector theta;
};
}  // namespace n4m::core::mixed
