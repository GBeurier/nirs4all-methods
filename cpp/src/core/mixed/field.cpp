// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "field.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "core/common/spd.hpp"

namespace n4m::core::mixed {
namespace {
double real(size_t n) {
    return static_cast<double>(n);
}
// The inverse correlation of a line is
//   I + sum over gaps d of  q^2/(1-q^2) D_d - q/(1-q^2) T_d,  q = rho^d,
// with the two ends of each gap in D_d and the pair itself in T_d.
struct Part {
    size_t i, j;
    double value;
};
std::vector<size_t> gaps(const Line& line) {
    std::vector<size_t> result;
    for (size_t i = 1; line.correlated && i < line.size(); ++i)
        result.push_back(line.coordinates[i] - line.coordinates[i - 1]);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}
std::vector<std::vector<Part>> matrices(const Line& line) {
    std::vector<std::vector<Part>> result(1);
    for (size_t i = 0; i < line.size(); ++i)
        result[0].push_back({i, i, 1});
    for (size_t d : gaps(line)) {
        std::vector<Part> ends, pairs;
        for (size_t i = 1; i < line.size(); ++i)
            if (line.coordinates[i] - line.coordinates[i - 1] == d) {
                ends.push_back({i - 1, i - 1, 1});
                ends.push_back({i, i, 1});
                pairs.push_back({i, i - 1, 1});
            }
        result.push_back(std::move(ends));
        result.push_back(std::move(pairs));
    }
    return result;
}
struct Coefficients {
    Vector value, slope;
    double logdet = 0, trace = 0;
};
Coefficients coefficients(const Line& line, double rho) {
    Coefficients c{{1}, {0}};
    for (size_t d : gaps(line)) {
        const double q = std::pow(rho, real(d)), dq = real(d) * std::pow(rho, real(d) - 1);
        const double rest = (1 - q) * (1 + q);
        c.value.push_back(q * q / rest);
        c.value.push_back(-q / rest);
        c.slope.push_back(2 * q * dq / (rest * rest));
        c.slope.push_back(-dq * (1 + q * q) / (rest * rest));
    }
    for (size_t i = 1; line.correlated && i < line.size(); ++i) {
        const size_t d = line.coordinates[i] - line.coordinates[i - 1];
        const double q = std::pow(rho, real(d)), dq = real(d) * std::pow(rho, real(d) - 1);
        c.logdet += std::log1p(-q) + std::log1p(q);
        c.trace -= 2 * q * dq / ((1 - q) * (1 + q));
    }
    return c;
}
// y = C x along one line, by the two recursions of the process.
void smooth(const Line& line, double rho, const double* x, double* y, size_t stride) {
    const size_t n = line.size();
    double carry = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i)
            carry *= std::pow(rho, real(line.coordinates[i] - line.coordinates[i - 1]));
        y[i * stride] = carry += x[i * stride];
    }
    carry = 0;
    for (size_t i = n; i-- > 1;) {
        carry = (carry + x[i * stride])
                * std::pow(rho, real(line.coordinates[i] - line.coordinates[i - 1]));
        y[(i - 1) * stride] += carry;
    }
}
}  // namespace

Residual::Residual(const std::vector<size_t>& stratum, const std::vector<size_t>& left)
    : rows(stratum.size()),
      count(left.size()),
      bases_(left.size()),
      correlation(left.size(), false),
      strata(stratum) {
    for (size_t omitted : left)
        totals.push_back(real(omitted));
    for (size_t i = 0; i < rows; ++i) {
        links.push_back({i, i, stratum[i], 1});
        ++totals[stratum[i]];
    }
}

Residual::Residual(const std::vector<Grid>& all) : grids(all) {
    for (const auto& grid : grids) {
        for (size_t p = 0; p < grid.parameters(); ++p)
            correlation.push_back(p != grid.scale);
        const auto a = matrices(grid.first), b = matrices(grid.second);
        const size_t width = grid.second.size();
        for (const auto& first : a)
            for (const auto& second : b) {
                for (const auto& u : first)
                    for (const auto& v : second) {
                        const double value = u.value * v.value;
                        links.push_back(
                            {rows + u.i * width + v.i, rows + u.j * width + v.j, bases_, value});
                        // Both halves of a product of two halves.
                        if (u.i != u.j && v.i != v.j)
                            links.push_back({rows + u.i * width + v.j,
                                             rows + u.j * width + v.i,
                                             bases_,
                                             value});
                    }
                ++bases_;
            }
        rows += grid.size();
    }
    count = correlation.size();
}

Residual::Residual(const PanelRows& panel, size_t width)
    : rows(panel.plot.size()),
      count(width * (width + 1) / 2),
      correlation(count),
      traits(width),
      patterns(panel.patterns),
      plots(panel.patterns.size()),
      trait(panel.trait) {
    std::map<std::vector<size_t>, size_t> index;
    std::vector<size_t> basis;
    for (const auto& pattern : patterns) {
        index.emplace(pattern.traits, basis.size());
        basis.push_back(bases_);
        bases_ += pattern.traits.size() * (pattern.traits.size() + 1) / 2;
    }
    for (size_t first = 0, next; first < rows; first = next) {
        for (next = first; next < rows && panel.plot[next] == panel.plot[first]; ++next) {
        }
        const size_t g = index.at({trait.begin() + static_cast<std::ptrdiff_t>(first),
                                   trait.begin() + static_cast<std::ptrdiff_t>(next)});
        ++plots[g];
        size_t b = basis[g];
        for (size_t i = first; i < next; ++i)
            for (size_t j = first; j <= i; ++j, ++b)
                links.push_back({i, j, b, 1});
    }
}

// The inverse for each pattern of observed traits.
void Residual::invert_patterns() {
    size_t basis = 0;
    auto entry = [](size_t i, size_t j) {
        return i < j ? j * (j + 1) / 2 + i : i * (i + 1) / 2 + j;
    };
    for (size_t g = 0; g < patterns.size(); ++g) {
        const auto& own = patterns[g].traits;
        const size_t n = own.size();
        const double times = plots[g] + real(patterns[g].omitted);
        Vector V(n * n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j)
                V[i * n + j] = theta[entry(own[i], own[j])];
        if (spd::factor(V.data(), n, n) != n)
            throw N4M_ERR_NUMERICAL_FAILURE;
        logdet += times * spd::logdet(V.data(), n, n);
        if (const auto status = spd::inverse(V.data(), n, n); status != N4M_OK)
            throw status;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < i; ++j)
                V[j * n + i] = V[i * n + j];
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j, ++basis) {
                weight[basis] = V[i * n + j];
                trace[entry(own[i], own[j])] += (i == j ? 1 : 2) * times * V[i * n + j];
                // -V^-1 (e_k e_l' + e_l e_k') V^-1 for the entry k, l.
                for (size_t k = 0; k < n; ++k)
                    for (size_t l = 0; l <= k; ++l)
                        slope[basis * count + entry(own[k], own[l])] =
                            -V[i * n + k] * V[j * n + l]
                            - (k == l ? 0 : V[i * n + l] * V[j * n + k]);
            }
    }
}

void Residual::set(const double* parameters) {
    theta.assign(parameters, parameters + count);
    weight.assign(bases_, 0);
    slope.assign(bases_ * count, 0);
    trace.assign(count, 0);
    logdet = 0;
    if (traits)
        return invert_patterns();
    if (grids.empty()) {
        for (size_t g = 0; g < count; ++g) {
            weight[g] = 1 / theta[g];
            slope[g * count + g] = -weight[g] * weight[g];
            logdet += totals[g] * std::log(theta[g]);
            trace[g] = totals[g] * weight[g];
        }
        return;
    }
    size_t basis = 0, p = 0;
    for (const auto& grid : grids) {
        const size_t scale = p + grid.scale, one = p + grid.one(), two = p + grid.two();
        p += grid.parameters();
        const auto a = coefficients(grid.first, grid.first.correlated ? theta[one] : 0);
        const auto b = coefficients(grid.second, grid.second.correlated ? theta[two] : 0);
        const double inverse = 1 / theta[scale];
        const double m = real(grid.first.size()), n = real(grid.second.size());
        logdet += m * n * std::log(theta[scale]) + n * a.logdet + m * b.logdet;
        trace[scale] = m * n * inverse;
        if (grid.first.correlated)
            trace[one] = n * a.trace;
        if (grid.second.correlated)
            trace[two] = m * b.trace;
        for (size_t i = 0; i < a.value.size(); ++i)
            for (size_t j = 0; j < b.value.size(); ++j, ++basis) {
                weight[basis] = inverse * a.value[i] * b.value[j];
                slope[basis * count + scale] = -inverse * weight[basis];
                if (grid.first.correlated)
                    slope[basis * count + one] = inverse * a.slope[i] * b.value[j];
                if (grid.second.correlated)
                    slope[basis * count + two] = inverse * a.value[i] * b.slope[j];
            }
    }
}

double Residual::change(const double* before, const double* after) const {
    auto ratio = [](double old, double next) {
        return next < old * .5 ? std::log(next / old) : std::log1p((next - old) / old);
    };
    double sum = 0;
    if (grids.empty()) {
        for (size_t g = 0; g < count; ++g)
            sum += totals[g] * ratio(before[g], after[g]);
        return sum;
    }
    size_t p = 0;
    for (const auto& grid : grids) {
        const double m = real(grid.first.size()), n = real(grid.second.size());
        sum += m * n * ratio(before[p + grid.scale], after[p + grid.scale]);
        for (const Line* line : {&grid.first, &grid.second}) {
            if (!line->correlated)
                continue;
            const size_t at = p + (line == &grid.first ? grid.one() : grid.two());
            for (size_t i = 1; i < line->size(); ++i) {
                const double d = real(line->coordinates[i] - line->coordinates[i - 1]);
                auto rest = [d](double rho) {
                    const double q = std::pow(rho, d);
                    return (1 - q) * (1 + q);
                };
                sum += (line == &grid.first ? n : m) * ratio(rest(before[at]), rest(after[at]));
            }
        }
        p += grid.parameters();
    }
    return sum;
}

Vector Residual::apply(const Vector& x, size_t q, const Vector& weights) const {
    Vector y(rows * q);
    for (const auto& link : links) {
        const double w = weights[link.basis] * link.value;
        if (w == 0)
            continue;
        for (size_t c = 0; c < q; ++c)
            y[link.i * q + c] += w * x[link.j * q + c];
        if (link.i != link.j)
            for (size_t c = 0; c < q; ++c)
                y[link.j * q + c] += w * x[link.i * q + c];
    }
    return y;
}

Vector Residual::solve(const Vector& x, size_t q) const {
    return apply(x, q, weight);
}

Vector Residual::derivative(const Vector& x, size_t p) const {
    Vector weights(bases_);
    for (size_t b = 0; b < bases_; ++b)
        weights[b] = slope[b * count + p];
    return apply(x, 1, weights);
}

Vector Residual::multiply(const Vector& x) const {
    Vector y(rows);
    if (traits) {
        for (const auto& link : links) {
            const size_t i = std::max(trait[link.i], trait[link.j]);
            const size_t j = std::min(trait[link.i], trait[link.j]);
            const double v = theta[i * (i + 1) / 2 + j];
            y[link.i] += v * x[link.j];
            if (link.i != link.j)
                y[link.j] += v * x[link.i];
        }
        return y;
    }
    if (grids.empty()) {
        for (size_t i = 0; i < rows; ++i)
            y[i] = theta[strata[i]] * x[i];
        return y;
    }
    size_t start = 0, p = 0;
    for (const auto& grid : grids) {
        const double scale = theta[p + grid.scale];
        const double one = grid.first.correlated ? theta[p + grid.one()] : 0;
        const double two = grid.second.correlated ? theta[p + grid.two()] : 0;
        p += grid.parameters();
        const size_t m = grid.first.size(), n = grid.second.size();
        Vector half(x.begin() + static_cast<std::ptrdiff_t>(start),
                    x.begin() + static_cast<std::ptrdiff_t>(start + m * n));
        Vector out(half.size());
        if (grid.first.correlated) {
            for (size_t j = 0; j < n; ++j)
                smooth(grid.first, one, half.data() + j, out.data() + j, n);
            half.swap(out);
        }
        if (grid.second.correlated) {
            for (size_t i = 0; i < m; ++i)
                smooth(grid.second, two, half.data() + i * n, out.data() + i * n, 1);
            half.swap(out);
        }
        for (size_t i = 0; i < m * n; ++i)
            y[start + i] = scale * half[i];
        start += m * n;
    }
    return y;
}

Vector correlations(const std::vector<Grid>& grids, const Vector& y, double rho, bool sign) {
    Vector out;
    size_t first = 0;
    for (const Grid& grid : grids) {
        const size_t h = out.size(), n = grid.second.size();
        out.resize(h + grid.parameters(), std::numeric_limits<double>::quiet_NaN());
        for (const Line* line : {&grid.first, &grid.second}) {
            if (!line->correlated)
                continue;
            const bool one = line == &grid.first;
            const auto& at = line->coordinates;
            size_t gap = SIZE_MAX;
            for (size_t i = 1; i < at.size(); ++i)
                gap = std::min(gap, at[i] - at[i - 1]);
            double sum = 0;
            for (size_t i = 0; i < grid.size(); ++i) {
                const size_t place = one ? i / n : i % n;
                if (place + 1 < at.size() && at[place + 1] - at[place] == gap)
                    sum += y[first + i] * y[first + i + (one ? n : 1)];
            }
            out[h + (one ? grid.one() : grid.two())] =
                std::pow(rho, 1 / static_cast<double>(gap)) * (sign && sum < 0 && gap % 2 ? -1 : 1);
        }
        first += grid.size();
    }
    return out;
}
}  // namespace n4m::core::mixed
