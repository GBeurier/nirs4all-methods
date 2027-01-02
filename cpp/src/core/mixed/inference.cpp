// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "inference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

#include "core/common/spd.hpp"
#include "equations.hpp"
#include "structured.hpp"

namespace n4m::core::mixed {
namespace {
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr double eps = std::numeric_limits<double>::epsilon();
template<class F>
n4m_status_t guard(F fn) noexcept {
    try {
        fn();
        return N4M_OK;
    } catch (n4m_status_t status) {
        return status;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}
void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
double dot(const Vector& x, const Vector& y) {
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
}
struct Row {
    Vector h, precision_h, v;
    bool random_only = false;
};
Vector multiply(const Vector& matrix, const Vector& x) {
    size_t n = x.size();
    Vector y(n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            y[i] += matrix[i * n + j] * x[j];
            if (i != j)
                y[j] += matrix[i * n + j] * x[i];
        }
    return y;
}
void apply(const Result& fit, Row& row) {
    auto& cells = fit.reduced.cells;
    size_t n = row.h.size();
    if (fit.report.route == Route::spectral) {
        Vector rotated(n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                rotated[j] += fit.precision[i * n + j] * row.h[i];
        row.h.swap(rotated);
    }
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < row.v.size(); ++j)
            row.v[j] -= fit.projection[i * row.v.size() + j] * row.h[i];
    if (!fit.structured.blocks.empty()) {
        row.precision_h = block_multiply(fit, row.h);
        return;
    }
    if (fit.report.route == Route::general && cells.diagonal == SIZE_MAX) {
        row.precision_h = multiply(fit.precision, row.h);
        return;
    }
    Vector sums(cells.representative.size());
    row.precision_h.resize(n);
    for (size_t i = 0; i < n; ++i) {
        row.precision_h[i] = row.h[i] / fit.diagonal[i];
        if (!sums.empty())
            sums[cells.base[i]] += fit.loading[i] * row.precision_h[i];
    }
    Vector solved = multiply(fit.precision, sums);
    for (size_t i = 0; i < n; ++i) {
        if (!sums.empty()) {
            size_t j = cells.base[i];
            row.precision_h[i] += fit.loading[i] * (solved[j] - sums[j]);
        }
        row.precision_h[i] /= fit.diagonal[i];
    }
}
void init(Estimates& e, size_t n) {
    require(!n || n <= PTRDIFF_MAX / sizeof(double) / n);
    e.value.assign(n, missing);
    e.covariance.assign(n * n, missing);
    e.se.assign(n, missing);
    e.reliability.assign(n, missing);
    e.estimable.resize(n);
}
void error(Estimates& e, size_t i, double bound) {
    double& v = e.covariance[i * e.value.size() + i];
    if (!std::isfinite(v) || v < -bound)
        throw N4M_ERR_NUMERICAL_FAILURE;
    v = std::max(0., v);
    e.se[i] = std::sqrt(v);
}
}  // namespace
Contrast minus(Contrast a, const Contrast& b) {
    for (size_t j = 0; j < a.fixed.size(); ++j)
        a.fixed[j] -= b.fixed.at(j);
    std::map<std::pair<size_t, size_t>, double> weights;
    for (const auto& u : a.random)
        weights[{u.term, u.level}] += u.weight;
    for (const auto& u : b.random)
        weights[{u.term, u.level}] -= u.weight;
    a.random.clear();
    for (const auto& [effect, weight] : weights)
        if (weight != 0)
            a.random.push_back({effect.first, effect.second, weight});
    return a;
}
n4m_status_t contrast(const Data& data,
                      const Result& fit,
                      const std::vector<Contrast>& targets,
                      const Pairs& pairs,
                      Inference& out) noexcept {
    return guard([&] {
        if (fit.report.status != N4M_OK)
            throw N4M_ERR_NOT_FITTED;
        const size_t n = targets.size(), d = pairs.size();
        // A difference can be estimable when neither mean is. Form its
        // coefficients before solving, also avoiding subtraction of two
        // estimates containing the same large response offset.
        auto differences = [&](Inference& result) {
            if (!d)
                return;
            std::vector<Contrast> contrasts;
            contrasts.reserve(d);
            for (auto [l, r] : pairs) {
                require(l < n && r < n);
                contrasts.push_back(minus(targets[l], targets[r]));
            }
            Inference inner;
            auto status = contrast(data, fit, contrasts, {}, inner);
            if (status != N4M_OK)
                throw status;
            result.differences = std::move(inner.means);
        };
        if (!fit.equations.offset.empty()) {
            require(n);
            Inference result;
            init(result.means, n);
            equation_contrasts(data, fit, targets, result.means);
            differences(result);
            out = std::move(result);
            return;
        }
        auto& red = fit.reduced;
        auto& cells = red.cells;
        const size_t a = red.d.size();
        bool crossed = !data.terms.empty();
        require(n && data.columns + 1 == red.origin.size()
                && data.terms.size() == cells.levels.size());
        bool structured = !fit.structured.blocks.empty();
        if (structured) {
            require(!fit.structured.panels.empty() && cells.first.size() == data.terms.size());
        } else if (crossed) {
            size_t k = 0;
            for (size_t h = 0; h < data.terms.size(); ++h) {
                auto& term = data.terms[h];
                if (term.shared) {
                    require(h && k >= term.groups);
                    k -= term.groups;
                }
                require(term.levels && term.groups && cells.first[h] == k
                        && term.groups <= fit.variance.size() - k);
                k += term.groups;
                if (term.type == Covariance::vm)
                    require(valid_view(term.kernel, term.levels, term.levels));
                if (term.type == Covariance::diag)
                    require(term.group);
                for (size_t code : cells.levels[h])
                    require(code < term.levels);
            }
            require(k + data.strata == fit.variance.size());
        } else {
            require(data.kernels.size() + data.strata == fit.variance.size() && data.entities >= a);
            for (auto K : data.kernels)
                require(valid_view(K, data.entities, data.entities));
            for (auto i : red.observed)
                require(i < data.entities);
        }
        auto cov = [&](const Effect& u, size_t j) {
            if (!crossed)
                return fit.variance[u.term] * at(data.kernels[u.term], u.level, j);
            auto& term = data.terms[u.term];
            size_t group = term.group ? term.group[u.level] : 0;
            require(group < term.groups);
            return fit.variance[cells.first[u.term] + group] * covariance(term, group, u.level, j);
        };
        double s2 = red.response_scale * red.response_scale;
        Inference result;
        auto& e = result.means;
        init(e, n);
        std::vector<Row> rows(n);
        for (size_t i = 0; i < n; ++i) {
            auto& target = targets[i];
            auto& row = rows[i];
            require(target.fixed.size() == data.columns);
            for (double x : target.fixed)
                require(std::isfinite(x));
            for (auto& u : target.random) {
                require(std::isfinite(u.weight)
                        && u.term < (crossed ? data.terms.size() : data.kernels.size()));
                require(u.level < (crossed ? data.terms[u.term].levels : data.entities));
            }
            try {
                e.value[i] = fixed_mean(fit, target.fixed.data(), row.v);
            } catch (n4m_status_t status) {
                if (status == N4M_ERR_INVALID_ARGUMENT)
                    continue;
                throw;
            }
            e.estimable[i] = true;
            if (target.random.empty())
                continue;
            row.random_only = std::all_of(target.fixed.begin(), target.fixed.end(), [](double x) {
                return x == 0;
            });
            row.h.assign(a, 0);
            for (auto& u : target.random)
                for (size_t j = 0; j < a; ++j) {
                    if (structured) {
                        auto& b = fit.structured.blocks[cells.first[u.term]];
                        double sum = 0;
                        for (size_t t = b.first; t < b.first + b.width; ++t)
                            sum += cells.weights[t][j]
                                   * effect_covariance(
                                       data, fit, u.term, u.level, t, cells.levels[t][j]);
                        e.value[i] += u.weight * sum * fit.dual[j];
                        row.h[j] += u.weight * sum / s2;
                        continue;
                    }
                    double x =
                        u.weight * cov(u, crossed ? cells.levels[u.term][j] : red.observed[j]);
                    if (!cells.weights.empty())
                        x *= cells.weights[u.term][j];
                    e.value[i] += x * fit.dual[j];
                    row.h[j] += x * red.d[j] / s2;
                }
            apply(fit, row);
        }
        for (size_t i = 0; i < n; ++i)
            if (e.estimable[i])
                for (size_t j = 0; j <= i; ++j)
                    if (e.estimable[j]) {
                        double prior = 0, size = 0;
                        auto add = [&](double x) {
                            prior += x;
                            size += std::abs(x);
                        };
                        for (auto& u : targets[i].random)
                            for (auto& v : targets[j].random)
                                if (structured)
                                    add(u.weight * v.weight
                                        * effect_covariance(
                                            data, fit, u.term, u.level, v.term, v.level));
                                else if (u.term == v.term)
                                    add(u.weight * v.weight * cov(u, v.level));
                        double gain = rows[i].h.empty() || rows[j].h.empty()
                                          ? 0
                                          : dot(rows[i].h, rows[j].precision_h);
                        e.covariance[i * n + j] = e.covariance[j * n + i] =
                            prior + s2 * (dot(rows[i].v, rows[j].v) - gain);
                        if (i == j) {
                            error(e, i, 128 * eps * static_cast<double>(a) * size);
                            if (rows[i].random_only && prior > 0)
                                e.reliability[i] = 1 - e.covariance[i * n + i] / prior;
                        }
                    }
        differences(result);
        out = std::move(result);
    });
}

n4m_status_t
margin(const std::vector<Contrast>& grid, const Vector& weights, Contrast& out) noexcept {
    return guard([&] {
        require(!grid.empty() && (weights.empty() || weights.size() == grid.size()));
        double sum = weights.empty() ? static_cast<double>(grid.size())
                                     : std::accumulate(weights.begin(), weights.end(), 0.);
        require(sum > 0 && std::isfinite(sum));
        Contrast result;
        result.fixed.resize(grid.front().fixed.size());
        for (size_t i = 0; i < grid.size(); ++i) {
            double w = (weights.empty() ? 1 : weights[i]) / sum;
            require(w >= 0 && grid[i].fixed.size() == result.fixed.size());
            for (size_t j = 0; j < result.fixed.size(); ++j)
                result.fixed[j] += w * grid[i].fixed[j];
            for (auto u : grid[i].random) {
                require(std::isfinite(u.weight));
                u.weight *= w;
                result.random.push_back(u);
            }
        }
        for (double x : result.fixed)
            require(std::isfinite(x));
        out = std::move(result);
    });
}

n4m_status_t
variance_function(const Result& fit, const Expression& expression, Delta& out) noexcept {
    return guard([&] {
        if (fit.report.status != N4M_OK)
            throw N4M_ERR_NOT_FITTED;
        require(static_cast<bool>(expression));
        Delta result;
        result.value = expression(fit.variance, result.gradient);
        size_t k = fit.variance.size(), f = fit.free.size();
        require(std::isfinite(result.value) && result.gradient.size() == k);
        for (double x : result.gradient)
            require(std::isfinite(x));
        bool supported = fit.report.active.empty();
        if (!fit.structured.blocks.empty()) {
            supported = true;
            for (auto i : fit.report.active)
                if (result.gradient[i] != 0)
                    supported = false;
        }
        if (f && supported) {
            Vector info = fit.free_information, g(f), scale(f);
            bool valid = true;
            for (size_t i = 0; i < f; ++i) {
                scale[i] = std::sqrt(info[i * f + i]);
                valid = valid && scale[i] > 0;
                for (size_t j = 0; j < k; ++j)
                    g[i] += fit.directions[i * k + j] * result.gradient[j];
            }
            if (valid) {
                for (size_t i = 0; i < f; ++i) {
                    g[i] /= scale[i];
                    for (size_t j = 0; j < f; ++j)
                        info[i * f + j] /= scale[i] * scale[j];
                }
                valid = spd::factor(info.data(), f, f) == f;
                for (size_t i = 0; i < f; ++i)
                    valid = valid && info[i * f + i] > std::sqrt(eps * static_cast<double>(f));
                if (valid) {
                    spd::solve(info.data(), f, f, g.data(), 1, 1, false);
                    double se = std::sqrt(dot(g, g));
                    if (std::isfinite(se))
                        result.se = se;
                }
            }
        }
        out = std::move(result);
    });
}
n4m_status_t criteria(const Result& fit, Criteria& out) noexcept {
    if (fit.report.status != N4M_OK)
        return N4M_ERR_NOT_FITTED;
    size_t df = fit.reduced.n - (fit.reml ? fit.report.rank : 0);
    if (!df)
        return N4M_ERR_INVALID_ARGUMENT;
    double k = static_cast<double>(fit.parameters + (fit.reml ? 0 : fit.report.rank));
    out = {-2 * fit.likelihood + 2 * k,
           -2 * fit.likelihood + std::log(static_cast<double>(df)) * k};
    return N4M_OK;
}
}  // namespace n4m::core::mixed
