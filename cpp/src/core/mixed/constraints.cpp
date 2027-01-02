// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "constraints.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "core/common/svd.h"

namespace n4m::core::mixed {
namespace {
constexpr double tol = 128 * std::numeric_limits<double>::epsilon();
void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
double dot(const double* x, const double* y, size_t n) {
    return std::inner_product(x, x + n, y, 0.);
}
// Twice-reorthogonalized row insertion. Apply identical operations to
// the right hand side to distinguish redundant and inconsistent ties.
void append(Vector& q, Vector& d, Vector v, double rhs) {
    size_t n = v.size();
    double norm = 0;
    for (double x : v)
        norm = std::hypot(norm, x);
    require(std::isfinite(norm) && std::isfinite(rhs));
    if (!norm) {
        require(!rhs);
        return;
    }
    for (double& x : v)
        x /= norm;
    rhs /= norm;
    double bound = std::abs(rhs);
    for (int pass = 0; pass < 2; ++pass)
        for (size_t j = 0; j < d.size(); ++j) {
            const auto* row = q.data() + j * n;
            double f = dot(row, v.data(), n);
            for (size_t i = 0; i < n; ++i)
                v[i] -= row[i] * f;
            rhs -= d[j] * f;
            bound += std::abs(d[j] * f);
        }
    norm = std::sqrt(dot(v.data(), v.data(), n));
    if (norm <= tol * static_cast<double>(n)) {
        require(std::abs(rhs) <= tol * bound);
        return;
    }
    for (double x : v)
        q.push_back(x / norm);
    d.push_back(rhs / norm);
}
Vector tangent(Vector q, size_t n, const std::vector<size_t>& active) {
    Vector zero(q.size() / n);
    for (auto i : active) {
        Vector v(n);
        v[i] = 1;
        append(q, zero, v, 0);
    }
    const size_t first = q.size();
    for (size_t i = 0; i < n && zero.size() < n; ++i) {
        Vector v(n);
        v[i] = 1;
        append(q, zero, v, 0);
    }
    return Vector(q.begin() + static_cast<ptrdiff_t>(first), q.end());
}
}  // namespace
void VarianceMap::prepare(const Constraints& c,
                          const Vector& units,
                          const std::vector<bool>& correlation) {
    size_t n = units.size();
    const auto variances = static_cast<double>(
        n - static_cast<size_t>(std::count(correlation.begin(), correlation.end(), true)));
    require((c.lower.empty() || c.lower.size() == n) && (c.upper.empty() || c.upper.size() == n)
            && (c.start.empty() || c.start.size() == n) && c.equations.size() % n == 0
            && c.equations.size() / n == c.rhs.size());
    Vector q, d;
    lower.resize(n);
    upper.resize(n);
    start.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const bool rho = !correlation.empty() && correlation[i];
        // Closer to one the equations lose too many digits.
        const double limit = rho ? 0.9999 : std::numeric_limits<double>::infinity();
        lower[i] = c.lower.empty() ? 0 : c.lower[i] / units[i];
        upper[i] = std::min(limit, c.upper.empty() ? limit : c.upper[i] / units[i]);
        if (rho)
            lower[i] = std::max(-limit, c.lower.empty() ? -limit : c.lower[i]);
        require((rho || lower[i] >= 0) && std::isfinite(lower[i]) && upper[i] >= lower[i]);
        if (lower[i] == upper[i]) {
            Vector v(n);
            v[i] = 1;
            append(q, d, v, lower[i]);
        }
        start[i] = !c.start.empty() && !std::isnan(c.start[i]) ? c.start[i] / units[i]
                   : rho                                       ? .1
                                                               : 1. / variances;
        require(std::isfinite(start[i]));
    }
    for (size_t j = 0; j < c.rhs.size(); ++j) {
        Vector v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = c.equations[j * n + i] * units[i];
        append(q, d, v, c.rhs[j]);
    }
    offset.assign(n, 0);
    for (size_t j = 0; j < d.size(); ++j)
        for (size_t i = 0; i < n; ++i)
            offset[i] += q[j * n + i] * d[j];
    basis = tangent(q, n, {});
    auto feasible = project(start);
    if (!c.start.empty())
        for (size_t i = 0; i < n; ++i)
            require(std::isnan(c.start[i])
                    || std::abs(feasible[i] - start[i]) <= tol * std::max(1., std::abs(start[i])));
    if (!correlation.empty()) {
        start = std::move(feasible);
        return;
    }
    if (feasible.back() <= 0 && c.start.empty()) {
        start.back() += 1;
        feasible = project(start);
    }
    require(feasible.back() > 0);
    start = std::move(feasible);
}

// Dykstra projection onto the intersection of an affine space and a box.
Vector VarianceMap::project(const Vector& target) const {
    size_t n = target.size();
    Vector x = target, correction(n), v(n), y(n);
    for (size_t iteration = 0; iteration < 4096; ++iteration) {
        for (size_t i = 0; i < n; ++i)
            v[i] = x[i] + correction[i] - offset[i];
        y = offset;
        for (size_t j = 0; j < basis.size(); j += n) {
            double f = dot(v.data(), basis.data() + j, n);
            for (size_t i = 0; i < n; ++i)
                y[i] += basis[j + i] * f;
        }
        double error = 0;
        for (size_t i = 0; i < n; ++i) {
            correction[i] = v[i] + offset[i] - y[i];
            double next = std::clamp(target[i] - correction[i], lower[i], upper[i]);
            require(std::isfinite(next));
            error = std::max(error, std::abs(next - y[i]) / std::max(1., std::abs(next)));
            x[i] = next;
        }
        if (error <= tol)
            return x;
    }
    throw N4M_ERR_INVALID_ARGUMENT;
}

Vector VarianceMap::free_basis(const std::vector<size_t>& active) const {
    if (active.empty())
        return basis;
    return tangent(tangent(basis, lower.size(), {}), lower.size(), active);
}

Vector VarianceMap::step(const Vector& point,
                         const Vector& score,
                         const Vector& ai,
                         size_t df,
                         std::vector<size_t>& active,
                         size_t& rank,
                         double& projected,
                         double& relative) const {
    const size_t n = point.size();
    Vector target(n), gradient(n);
    double scale = static_cast<double>(df);
    for (double g : score)
        scale = std::max(scale, std::abs(g));
    for (size_t i = 0; i < n; ++i)
        target[i] = point[i] + score[i] / scale;
    auto trial = project(target);
    active.clear();
    projected = 0;
    for (size_t i = 0; i < n; ++i) {
        gradient[i] = trial[i] - point[i];
        double unit = std::max(1., point[i]);
        projected =
            std::max(projected, std::abs(gradient[i]) * scale * unit / static_cast<double>(df));
        if (lower[i] != upper[i] && (point[i] == lower[i] || point[i] == upper[i])
            && std::abs(gradient[i]) <= tol * unit)
            active.push_back(i);
    }
    // Remove blocked directions from the free row space.
    auto q = free_basis(active);
    size_t f = q.size() / n;
    rank = 0;
    relative = 0;
    if (!f)
        return Vector(n);
    Vector b(f * f), u(f * f), s(f), vt(f * f), g(f), delta(n);
    for (size_t i = 0; i < f; ++i) {
        g[i] = dot(q.data() + i * n, score.data(), n);
        for (size_t j = 0; j < n; ++j) {
            double a = dot(ai.data() + j * n, q.data() + i * n, n);
            for (size_t l = 0; l < f; ++l)
                b[i * f + l] += a * q[l * n + j];
        }
    }
    auto st = n4m_svd_compact(
        b.data(), static_cast<int64_t>(f), static_cast<int64_t>(f), u.data(), s.data(), vt.data());
    if (st != N4M_OK)
        throw st;
    for (size_t i = 0; i < f; ++i) {
        if (s[i] <= tol * s.front())
            continue;
        ++rank;
        double a = dot(vt.data() + i * f, g.data(), f) / s[i];
        for (size_t j = 0; j < f; ++j)
            for (size_t l = 0; l < n; ++l)
                delta[l] += a * vt[i * f + j] * q[j * n + l];
    }
    for (size_t i = 0; i < n; ++i)
        target[i] = point[i] + delta[i];
    auto next = project(target);
    for (size_t i = 0; i < n; ++i)
        delta[i] = next[i] - point[i];
    if (rank < f || dot(score.data(), delta.data(), n) <= 0)
        delta = gradient;
    for (size_t i = 0; i < n; ++i)
        relative = std::max(relative, std::abs(delta[i]) / std::max(1., point[i]));
    return delta;
}
}  // namespace n4m::core::mixed
