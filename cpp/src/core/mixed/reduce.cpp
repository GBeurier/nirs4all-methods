// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "reduce.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

#include "core/common/linalg.h"
#include "field.hpp"

namespace n4m::core::mixed {
bool valid_view(Matrix a, size_t rows, size_t cols) {
    if (!rows || !cols)
        return true;
    if (!a.data || a.down <= 0 || a.across <= 0)
        return false;
    constexpr auto limit = PTRDIFF_MAX / sizeof(double);
    return static_cast<uint64_t>(a.down) <= limit / rows
           && static_cast<uint64_t>(a.across)
                  <= (limit - (rows - 1) * static_cast<size_t>(a.down)) / cols;
}

double covariance(const Term& t, size_t group, size_t i, size_t j) {
    if (t.type == Covariance::vm)
        return !t.group || (t.group[i] == group && t.group[j] == group) ? at(t.kernel, i, j) : 0.;
    return i == j && (t.type != Covariance::diag || t.group[i] == group) ? 1. : 0.;
}
namespace {
using Codes = std::vector<size_t>;
n4m_status_t initialize(const Data& data, Reduction& out) {
    const size_t n = data.plots, p = data.columns, c = p + 1;
    Vector low(c, INFINITY), high(c, -INFINITY);
    long double logw = 0;
    for (size_t i = 0; i < n; ++i) {
        double w = data.weight ? data.weight[i] : 1.;
        if (data.entity[i] >= data.entities || !(w > 0) || !std::isfinite(w)
            || std::isinf(data.y[i]))
            return N4M_ERR_INVALID_ARGUMENT;
        for (size_t j = 0; j < c; ++j) {
            double v = j < p ? at(data.x, i, j) : data.y[i];
            if (j < p && !std::isfinite(v))
                return N4M_ERR_INVALID_ARGUMENT;
            if (!std::isnan(data.y[i])) {
                low[j] = std::min(low[j], v);
                high[j] = std::max(high[j], v);
            }
        }
        if (std::isnan(data.y[i]))
            out.dropped.push_back(i);
        else {
            ++out.n;
            logw += std::log(w);
        }
    }
    out.log_weight = static_cast<double>(logw);
    if (!out.n)
        return N4M_ERR_INVALID_ARGUMENT;
    out.intercept = p;
    for (size_t j = 0; j < p; ++j)
        if (low[j] == high[j] && low[j] != 0) {
            out.intercept = j;
            out.constant = low[j];
            break;
        }
    out.origin.resize(c);
    out.scale.resize(c);
    for (size_t j = 0; j < c; ++j) {
        if (out.intercept < p && j != out.intercept)
            out.origin[j] = low[j] * .5 + high[j] * .5;
        double s = std::max(std::abs(low[j] - out.origin[j]), std::abs(high[j] - out.origin[j]));
        out.scale[j] = s > 0 ? s : 1;
    }
    return N4M_OK;
}

n4m_status_t finish(Reduction& out, size_t p, const Vector& x, Vector& y, bool known) {
    const size_t m = y.size(), a = out.d.size();
    size_t used = m - a;
    Vector tau(p + 1);
    if (p) {
        Vector work = x;
        auto st = rank_qr(work.data(), m, p, out.n, nullptr, out.design);
        if (st != N4M_OK)
            return st;
    }
    const size_t r = out.design.rank;
    if (out.n <= r && !known)
        return N4M_ERR_INVALID_ARGUMENT;
    out.x.resize(m * r);
    out.offset.resize(r);
    for (size_t j = 0; j < r; ++j) {
        size_t h = out.design.order[j];
        out.scale[h] *= out.design.scales[h];
        out.log_design += std::log(out.scale[h]);
        for (size_t i = 0; i < m; ++i)
            out.x[i * r + j] = x[i * p + h] / out.design.scales[h];
    }
    double initial = 0;
    for (double v : y)
        initial = std::hypot(initial, v);
    if (r) {
        Vector qr = out.x;
        auto rows = static_cast<int64_t>(m), cols = static_cast<int64_t>(r);
        auto st = n4m_householder_qr(qr.data(), rows, cols, tau.data());
        if (st != N4M_OK)
            return st;
        n4m_apply_qt(qr.data(), rows, cols, tau.data(), y.data());
        st = n4m_back_solve_R(qr.data(), rows, cols, y.data(), out.offset.data());
        if (st != N4M_OK)
            return st;
        std::fill_n(y.data(), r, 0.);
        n4m_apply_q(qr.data(), rows, cols, tau.data(), y.data());
    }
    double norm = 0;
    for (double v : y)
        norm = std::hypot(norm, v);
    const double noise =
        initial * std::numeric_limits<double>::epsilon() * static_cast<double>(out.n);
    if (known && (out.n == r || norm <= noise)) {
        for (double& v : out.offset)
            v *= out.scale[p];
        out.response_scale = 1;
        out.y.assign(m, 0);
        return N4M_OK;
    }
    if (!(norm > noise))
        return N4M_ERR_NUMERICAL_FAILURE;
    out.response_scale = out.scale[p] * norm / std::sqrt(static_cast<double>(out.n - r));
    if (!(out.response_scale > 0) || !std::isfinite(out.response_scale))
        return N4M_ERR_NUMERICAL_FAILURE;
    for (double& v : out.offset)
        v *= out.scale[p];
    for (double& v : y)
        v /= norm;
    if (used) {
        Vector within(used * (r + 1));
        Vector norms(r + 1, 1);
        for (size_t i = 0; i < used; ++i) {
            for (size_t j = 0; j < r; ++j)
                within[i * (r + 1) + j] = out.x[(a + i) * r + j];
            within[i * (r + 1) + r] = y[a + i];
        }
        RankQR local;
        auto st = rank_qr(within.data(), used, r + 1, out.n, norms.data(), local);
        if (st != N4M_OK)
            return st;
        used = local.rank;
        for (size_t i = 0; i < used; ++i) {
            for (size_t j = 0; j < r; ++j)
                out.x[(a + i) * r + j] = local.rows[i * (r + 1) + j];
            y[a + i] = local.rows[i * (r + 1) + r];
        }
    }
    out.x.resize((a + used) * r);
    y.resize(a + used);
    for (double& v : y)
        v *= std::sqrt(static_cast<double>(out.n - r));
    out.y = std::move(y);
    return N4M_OK;
}

// Insert a row into an upper triangle by Givens rotations. A nonzero
// tail past the random columns goes into the stratum's within-plot QR.
void insert(Vector& triangle, Vector& row, size_t start, size_t stop) {
    size_t width = row.size() - start;
    for (size_t j = start; j < stop; ++j) {
        if (row[j] == 0)
            continue;
        auto* pivot = triangle.data() + (j - start) * width;
        double a = pivot[j - start], b = row[j], r = std::hypot(a, b);
        pivot[j - start] = r;
        for (size_t l = j + 1; l < row.size(); ++l) {
            double u = pivot[l - start], v = row[l];
            pivot[l - start] = (a / r) * u + (b / r) * v;
            row[l] = (a / r) * v - (b / r) * u;
        }
        row[j] = 0;
        if (!a)
            return;
    }
}

// One local orthogonal change of basis per incidence tuple and residual
// stratum. Only the random span and up to p+1 within rows per stratum
// reach the dense solver, even for a different abscissa on every plot.
n4m_status_t
regression(const Data& data, Reduction& out, bool known, Cells& cells, const Codes& id) {
    const size_t n = data.plots, p = data.columns, c = p + 1, t = data.terms.size(), w = t + c;
    if (p >= INT_MAX || !valid_view(data.x, n, p) || !data.strata || data.strata > n
        || (data.strata > 1 && !data.residual) || w > SIZE_MAX / sizeof(double) / w)
        return N4M_ERR_INVALID_ARGUMENT;
    Data common{n, p, n, data.x, data.y, id.data(), data.weight, {}};
    auto st = initialize(common, out);
    if (st != N4M_OK)
        return st;
    Codes order;
    order.reserve(n);
    for (size_t i = 0; i < n; ++i)
        if (!std::isnan(data.y[i]))
            order.push_back(i);
    auto stratum = [&](size_t i) {
        return data.residual ? data.residual[i] : 0;
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        return stratum(i) == stratum(j) ? id[i] < id[j] : stratum(i) < stratum(j);
    });
    cells.levels.assign(t, {});
    cells.weights.resize(t);
    cells.omitted.resize(data.strata);
    Vector triangle(t * w), within(c * c), row(w), x, y;
    auto keep = [&](size_t group, size_t plot, const double* z, const double* fixed) {
        for (size_t j = 0; j < t; ++j) {
            cells.levels[j].push_back(data.terms[j].incidence[plot]);
            cells.weights[j].push_back(z ? z[j] : 0.);
        }
        cells.residual.push_back(group);
        out.d.push_back(1);
        x.insert(x.end(), fixed, fixed + p);
        y.push_back(fixed[p]);
    };
    for (size_t start = 0; start < order.size();) {
        size_t g = stratum(order[start]), first = y.size(), count = 0;
        if (g >= data.strata)
            return N4M_ERR_INVALID_ARGUMENT;
        std::fill(within.begin(), within.end(), 0);
        auto representative = order[start];
        while (start < order.size() && stratum(order[start]) == g) {
            size_t plot = order[start];
            std::fill(triangle.begin(), triangle.end(), 0);
            do {
                auto i = order[start++];
                ++count;
                double root = std::sqrt(data.weight ? data.weight[i] : 1.);
                for (size_t j = 0; j < t; ++j) {
                    auto slope = data.terms[j].slope;
                    row[j] = root * (slope ? slope[i] : 1.);
                    if (!std::isfinite(row[j]))
                        return N4M_ERR_INVALID_ARGUMENT;
                }
                for (size_t j = 0; j < c; ++j)
                    row[t + j] =
                        root
                        * (((j < p ? at(data.x, i, j) : data.y[i]) - out.origin[j]) / out.scale[j]);
                insert(triangle, row, 0, t);
                insert(within, row, t, w);
            } while (start < order.size() && stratum(order[start]) == g
                     && id[order[start]] == id[plot]);
            for (size_t j = 0; j < t; ++j)
                if (triangle[j * w + j] != 0)
                    keep(g, plot, triangle.data() + j * w, triangle.data() + j * w + t);
        }
        for (size_t j = 0; j < c; ++j)
            if (within[j * c + j] != 0)
                keep(g, representative, nullptr, within.data() + j * c);
        cells.omitted[g] = count - (y.size() - first);
    }
    out.cells = std::move(cells);
    return finish(out, p, x, y, known);
}
// One row per cell of the grids, zero without a response. Plots stay apart.
n4m_status_t gridded(const Data& data, Reduction& out, bool known, Cells& cells) {
    const size_t n = data.plots, p = data.columns, t = data.terms.size();
    if (data.weight || !data.place || !valid_view(data.x, n, p))
        return N4M_ERR_INVALID_ARGUMENT;
    auto st = initialize(data, out);
    if (st != N4M_OK)
        return st;
    Vector x, y;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data.y[i]))
            continue;
        out.observed.push_back(data.place[i]);
        for (size_t j = 0; j < p; ++j)
            x.push_back((at(data.x, i, j) - out.origin[j]) / out.scale[j]);
        y.push_back((data.y[i] - out.origin[p]) / out.scale[p]);
    }
    out.d.assign(out.n, 1);
    st = finish(out, p, x, y, known);
    if (st != N4M_OK)
        return st;
    size_t size = 0;
    for (const Grid& grid : *data.grids)
        size += grid.size();
    const size_t r = out.design.rank;
    Vector rows(size * r), response(size);
    out.d.assign(size, 0);
    for (size_t i = 0; i < out.n; ++i) {
        const size_t to = out.observed[i];
        if (to >= size || out.d[to] != 0)
            return N4M_ERR_INVALID_ARGUMENT;
        out.d[to] = 1;
        response[to] = out.y[i];
        std::copy_n(out.x.data() + i * r, r, rows.data() + to * r);
    }
    out.x.swap(rows);
    out.y.swap(response);
    cells.levels.assign(t, Codes(size));
    cells.weights.assign(t, Vector(size));
    for (size_t j = 0; j < t; ++j)
        for (size_t i = 0; i < n; ++i) {
            const auto& term = data.terms[j];
            const double weight = term.slope ? term.slope[i] : 1;
            if (term.incidence[i] >= term.levels || !std::isfinite(weight))
                return N4M_ERR_INVALID_ARGUMENT;
            if (std::isnan(data.y[i]))
                continue;
            cells.levels[j][data.place[i]] = term.incidence[i];
            cells.weights[j][data.place[i]] = weight;
        }
    out.cells = std::move(cells);
    return N4M_OK;
}
n4m_status_t crossed(const Data& data, Reduction& out, bool known) {
    if (!data.kernels.empty() || !data.plots || data.plots > INT_MAX || !data.y)
        return N4M_ERR_INVALID_ARGUMENT;
    Cells cells;
    size_t count = data.terms.size();
    cells.levels.resize(count);
    for (size_t h = 0; h < count; ++h) {
        auto& t = data.terms[h];
        if (!t.incidence || !t.levels || t.levels > INT_MAX / 3 || !t.groups || t.groups > t.levels
            || (t.type != Covariance::diag && !(t.type == Covariance::vm && t.group)
                && t.groups != 1)
            || cells.term.size() >= INT_MAX - t.groups)
            return N4M_ERR_INVALID_ARGUMENT;
        if (t.type == Covariance::vm) {
            if (t.precision ? t.precision->levels != t.levels
                            : !valid_view(t.kernel, t.levels, t.levels))
                return N4M_ERR_INVALID_ARGUMENT;
        }
        if (t.type == Covariance::diag || (t.type == Covariance::vm && t.group)) {
            if (!t.group)
                return N4M_ERR_INVALID_ARGUMENT;
            for (size_t i = 0; i < t.levels; ++i)
                if (t.group[i] != SIZE_MAX && t.group[i] >= t.groups)
                    return N4M_ERR_INVALID_ARGUMENT;
        } else if (t.type == Covariance::ide) {
            bool match = false;
            for (auto& u : data.terms)
                if (u.type == Covariance::vm && u.incidence && t.levels == u.levels
                    && std::equal(t.incidence, t.incidence + data.plots, u.incidence))
                    match = true;
            if (!match)
                return N4M_ERR_INVALID_ARGUMENT;
        } else if (t.type != Covariance::idv && t.type != Covariance::vm)
            return N4M_ERR_INVALID_ARGUMENT;
        if (t.shared) {
            if (!h || data.terms[h - 1].groups != t.groups || !t.slope)
                return N4M_ERR_INVALID_ARGUMENT;
            cells.first.push_back(cells.first.back());
            continue;
        }
        cells.first.push_back(cells.term.size());
        for (size_t j = 0; j < t.groups; ++j) {
            cells.term.push_back(h);
            cells.group.push_back(j);
        }
    }
    if (data.grids)
        return gridded(data, out, known, cells);
    Codes id(data.plots), key(count);
    std::map<Codes, size_t> index;
    for (size_t i = 0; i < data.plots; ++i) {
        for (size_t j = 0; j < count; ++j) {
            key[j] = data.terms[j].incidence[i];
            if (key[j] >= data.terms[j].levels)
                return N4M_ERR_INVALID_ARGUMENT;
        }
        if (std::isnan(data.y[i]))
            continue;
        auto pair = index.emplace(key, index.size());
        id[i] = pair.first->second;
        if (pair.second)
            for (size_t j = 0; j < count; ++j)
                cells.levels[j].push_back(key[j]);
    }
    size_t a = index.size();
    if (!a)
        return N4M_ERR_INVALID_ARGUMENT;
    index.clear();
    if (data.residual || std::any_of(data.terms.begin(), data.terms.end(), [](const Term& t) {
            return t.slope;
        }))
        return regression(data, out, known, cells, id);
    for (size_t h = 0; h < count && !sparse(data); ++h) {
        auto& t = data.terms[h];
        if (t.type == Covariance::vm || t.levels < a)
            continue;
        std::vector<bool> used(t.levels);
        bool unique = true;
        for (auto i : cells.levels[h]) {
            if (used[i]) {
                unique = false;
                break;
            }
            used[i] = true;
        }
        if (!unique)
            continue;
        cells.diagonal = h;
        cells.base.resize(a);
        if (count > 1) {
            for (size_t i = 0; i < a; ++i) {
                for (size_t j = 0; j < count; ++j)
                    key[j] = j == h ? 0 : cells.levels[j][i];
                auto pair = index.emplace(key, index.size());
                cells.base[i] = pair.first->second;
                if (pair.second)
                    cells.representative.push_back(i);
            }
        }
        if (cells.representative.size() < a)
            break;
        cells.diagonal = SIZE_MAX;
        cells.base.clear();
        cells.representative.clear();
        index.clear();
    }
    Data common{data.plots, data.columns, a, data.x, data.y, id.data(), data.weight, {}};
    auto st = reduce(common, out, known);
    out.cells = std::move(cells);
    return st;
}
}  // namespace
n4m_status_t reduce(const Data& data, Reduction& out, bool known) {
    out = {};
    if (!data.strata || (data.strata > 1 && !data.residual))
        return N4M_ERR_INVALID_ARGUMENT;
    if (!data.terms.empty() || data.residual || data.grids)
        return crossed(data, out, known);
    const size_t n = data.plots, p = data.columns, g = data.entities, c = p + 1;
    if (!n || !g || !data.y || !data.entity || p >= INT_MAX || g > INT_MAX / 3 || n > INT_MAX
        || data.kernels.size() >= INT_MAX || !valid_view(data.x, n, p))
        return N4M_ERR_INVALID_ARGUMENT;
    auto status = initialize(data, out);
    if (status != N4M_OK)
        return status;
    Vector sums(g), mean(g * c), within(2 * c * c), tau(c);
    size_t used = 0;
    // Weighted Helmert contrasts arrive one at a time. Fold each full panel
    // into the preceding R. There is no need to group or retain the plots.
    auto compress = [&]() {
        auto st = n4m_householder_qr(
            within.data(), static_cast<int64_t>(used), static_cast<int64_t>(c), tau.data());
        used = c;
        for (size_t i = 0; i < c; ++i)
            std::fill_n(within.data() + i * c, i, 0.);
        return st;
    };
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data.y[i]))
            continue;
        size_t id = data.entity[i];
        double w = data.weight ? data.weight[i] : 1., old = sums[id];
        sums[id] += w;
        if (!std::isfinite(sums[id]))
            return N4M_ERR_NUMERICAL_FAILURE;
        double f = std::sqrt(old / sums[id]) * std::sqrt(w);
        for (size_t j = 0; j < c; ++j) {
            double v = ((j < p ? at(data.x, i, j) : data.y[i]) - out.origin[j]) / out.scale[j];
            double& m = mean[id * c + j];
            if (old > 0)
                within[used * c + j] = f * (v - m);
            m += (w / sums[id]) * (v - m);
        }
        if (old > 0 && ++used == 2 * c) {
            auto st = compress();
            if (st != N4M_OK)
                return st;
        }
    }
    if (used > c) {
        auto st = compress();
        if (st != N4M_OK)
            return st;
    }
    for (size_t i = 0; i < g; ++i)
        if (sums[i] > 0) {
            out.observed.push_back(i);
            out.d.push_back(std::sqrt(sums[i]));
        }
    const size_t a = out.d.size(), m = a + used;
    Vector x(m * p), y(m);
    for (size_t i = 0; i < m; ++i) {
        const double* row = i < a ? mean.data() + out.observed[i] * c : within.data() + (i - a) * c;
        double d = i < a ? out.d[i] : 1;
        for (size_t j = 0; j < p; ++j)
            x[i * p + j] = d * row[j];
        y[i] = d * row[p];
    }
    return finish(out, p, x, y, known);
}

// Apply the same orthogonal transformation to every observed trait of a
// plot. Group by missingness first: deleting a trait selects a principal
// submatrix of R, so the discarded contrasts still have a known pattern.
n4m_status_t
reduce_panels(const Data& data, size_t traits, Reduction& out, PanelRows& rows, size_t limit) {
    const size_t p = data.columns, t = data.terms.size();
    if (!traits || !data.plots || data.plots % traits || !data.y || !data.entity
        || !valid_view(data.x, data.plots, p))
        return N4M_ERR_INVALID_ARGUMENT;
    auto status = initialize(data, out);
    if (status != N4M_OK)
        return status;
    if (traits > 1) {
        // A common origin would cost the digits of the trait with small units.
        out.origin[p] = 0;
        out.scale[p] = 1;
    }
    rows.spread.assign(traits, 1.);
    for (size_t h = 0; traits > 1 && h < traits; ++h) {
        double mean = 0, sum = 0, count = 0;
        for (size_t i = h; i < data.plots; i += traits)
            if (!std::isnan(data.y[i])) {
                const double d = data.y[i] - mean;
                mean += d / ++count;
                sum += d * (data.y[i] - mean);
            }
        const double sd = std::sqrt(sum / count);
        if (sd > 0 && std::isfinite(sd)) {
            rows.spread[h] = sd;
            out.log_weight -= 2 * count * std::log(sd);
        }
    }
    auto& cells = out.cells;
    cells.levels.resize(t);
    cells.weights.resize(t);
    std::map<Codes, size_t> pattern_index;
    std::map<Codes, Codes> groups;
    for (size_t i = 0; i < data.plots; i += traits) {
        Codes observed;
        for (size_t j = 0; j < traits; ++j)
            if (!std::isnan(data.y[i + j]))
                observed.push_back(data.residual ? data.residual[i + j] : j);
        if (observed.empty())
            continue;
        auto found = pattern_index.emplace(observed, pattern_index.size());
        if (found.second)
            rows.patterns.push_back({observed, 0});
        Codes key;
        for (auto& term : data.terms)
            key.push_back(term.incidence[i]);
        key.push_back(found.first->second);
        groups[key].push_back(i);
        ++rows.patterns[key.back()].omitted;
    }
    Vector x, y;
    // Each pattern retains one fixed-design triangle. The random
    // triangle is reused across incidence groups, one group at a time.
    // Count in wide arithmetic before allocating either square.
    long double tails = 0, peak = 0;
    for (auto& pattern : rows.patterns) {
        long double h = static_cast<long double>(pattern.traits.size());
        long double c = h * static_cast<long double>(p + 1);
        long double r = h * static_cast<long double>(t);
        tails += c * c;
        peak = std::max(peak, (r + 1) * (r + c));
    }
    const long double bytes = (tails + peak) * sizeof(double);
    rows.workspace =
        bytes >= static_cast<long double>(SIZE_MAX) ? SIZE_MAX : static_cast<size_t>(bytes);
    if (rows.workspace == SIZE_MAX || rows.workspace > limit)
        return N4M_ERR_OUT_OF_MEMORY;
    std::vector<Vector> within(rows.patterns.size());
    auto keep = [&](size_t pattern, const Codes* key, const double* z, const double* fixed) {
        const auto& obs = rows.patterns[pattern].traits;
        --rows.patterns[pattern].omitted;
        size_t first = y.size();
        for (size_t h = 0; h < obs.size(); ++h) {
            for (size_t j = 0; j < t; ++j) {
                cells.levels[j].push_back(key ? (*key)[j] : 0);
                cells.weights[j].push_back(z ? z[h * t + j] : 0.);
            }
            rows.plot.push_back(first);
            rows.trait.push_back(obs[h]);
            out.d.push_back(1);
            x.insert(x.end(), fixed, fixed + p);
            y.push_back(fixed[p]);
            fixed += p + 1;
        }
    };
    for (auto& item : groups) {
        auto& key = item.first;
        const size_t g = key.back();
        const auto& obs = rows.patterns[g].traits;
        const size_t r = t * obs.size(), c = (p + 1) * obs.size(), w = r + c;
        auto& tail = within[g];
        if (tail.empty())
            tail.resize(c * c);
        Vector triangle(r * w), row(w);
        for (auto first : item.second) {
            double root = std::sqrt(data.weight ? data.weight[first] : 1.);
            for (size_t h = 0; h < obs.size(); ++h) {
                size_t i = first + (traits > 1 ? obs[h] : 0);
                const double f = traits > 1 ? root / rows.spread[obs[h]] : root;
                for (size_t j = 0; j < t; ++j) {
                    auto slope = data.terms[j].slope;
                    row[h * t + j] = f * (slope ? slope[i] : 1.);
                }
                for (size_t j = 0; j <= p; ++j)
                    row[r + h * (p + 1) + j] =
                        f
                        * (((j < p ? at(data.x, i, j) : data.y[i]) - out.origin[j]) / out.scale[j]);
            }
            insert(triangle, row, 0, r);
            insert(tail, row, r, w);
        }
        for (size_t j = 0; j < r; ++j)
            if (triangle[j * w + j] != 0)
                keep(g, &key, triangle.data() + j * w, triangle.data() + j * w + r);
    }
    rows.between = y.size();
    for (size_t g = 0; g < within.size(); ++g) {
        size_t c = (p + 1) * rows.patterns[g].traits.size();
        for (size_t j = 0; j < c; ++j)
            if (within[g][j * c + j] != 0)
                keep(g, nullptr, nullptr, within[g].data() + j * c);
    }
    return finish(out, p, x, y, false);
}
}  // namespace n4m::core::mixed
