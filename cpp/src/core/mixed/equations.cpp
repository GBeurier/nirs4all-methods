// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "equations.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <tuple>

#include "core/common/linalg.h"
#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "core/common/svd.h"
#include "inference.hpp"
#include "search.hpp"

namespace n4m::core::mixed {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr size_t none = SIZE_MAX;
// Stands for a variance of zero, relative to the least residual variance.
// Every quantity then differs from its limit by about this much.
constexpr double tiny = 1e-24;
// A pivot of a relationship below this share of its diagonal lost its digits.
constexpr double singular = 1e-12;
double count(size_t i) {
    return static_cast<double>(i);
}
int64_t dim(size_t i) {
    return static_cast<int64_t>(i);
}
void check(n4m_status_t status) {
    if (status != N4M_OK)
        throw status;
}
void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
void numerical(bool ok) {
    if (!ok)
        throw N4M_ERR_NUMERICAL_FAILURE;
}
double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

struct Point {
    Vector t, score, ai, pivots, z, f, beta, effects, tail;
    double likelihood = 0, quad = 0;
};

// The inverse of a positive definite kernel as a precision.
Precision invert(const Term& term) {
    const size_t n = term.levels;
    Vector K(n * n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j)
            K[i * n + j] = at(term.kernel, i, j);
    numerical(spd::factor(K.data(), n, n) == n);
    for (size_t i = 0; i < n; ++i)
        numerical(K[i * n + i] * K[i * n + i] > count(n) * eps * at(term.kernel, i, i));
    check(spd::inverse(K.data(), n, n));
    Precision result{n, {}, {}, {}};
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            result.rows.push_back(i);
            result.columns.push_back(j);
            result.values.push_back(K[i * n + j]);
        }
    return result;
}

class Solver {
    const Data& data;
    const Options& options;
    Reduction& red;
    Report& report;
    Equations& state;
    const Cells& cells;
    // a rows with random effects among m, r fixed columns last of `size`
    // unknowns, k variances of which the last `strata` are residual.
    const size_t a, m, r, k, strata, terms;
    size_t random = 0, size = 0;
    VarianceMap map;
    Vector scale, totals;
    std::vector<size_t> component;  // of each random unknown, none when masked
    std::vector<size_t> unknown;    // row by term
    Vector loading;                 // row by term
    std::vector<size_t> rows, columns;
    Vector prior;  // entries of the precisions
    // Cross products of one residual stratum, for unit variances.
    struct Piece {
        size_t entry, stratum;
        double value;
    };
    std::vector<Piece> pieces;
    double constant = 0;

    size_t stratum(size_t i) const {
        return strata > 1 ? cells.residual[i] : 0;
    }
    void priors();
    void relationships();
    void assemble();
    void scales();
    void independence();
    Vector fitted(const Vector& x, const Vector& spread, size_t q) const;
    Vector gathered(const Vector& z, const Vector& spread, size_t q) const;
    Vector penalty(const Vector& x, size_t q) const;
    void project(Vector& y, Vector& x, const Vector& spread, const Vector& weight, size_t q) const;

public:
    Solver(const Data& in, const Options& opt, Result& result)
        : data(in),
          options(opt),
          red(result.reduced),
          report(result.report),
          state(result.equations),
          cells(red.cells),
          a(red.d.size()),
          m(red.y.size()),
          r(red.design.rank),
          k(red.cells.term.size() + in.strata),
          strata(in.strata),
          terms(in.terms.size()) {
    }
    void prepare(bool known);
    Point compute(const Vector& t, bool derivatives = true);
    Point climb(const Vector& start);
    Point optimize();
    double gain(const Point&, const Point&) const;
    void finish(Point&, Result&);
};

void Solver::priors() {
    state.offset = {0};
    for (const auto& term : data.terms)
        state.offset.push_back(state.offset.back() + term.levels);
    random = state.offset.back();
    size = random + r;
    component.resize(random);
    state.priors.resize(terms);
    report.reason = Reason::kernel;
    for (size_t h = 0; h < terms; ++h) {
        const auto& term = data.terms[h];
        const size_t start = state.offset[h];
        report.component = cells.first[h];
        for (size_t l = 0; l < term.levels; ++l) {
            const size_t g = term.group ? term.group[l] : 0;
            component[start + l] = g == none ? none : cells.first[h] + g;
        }
        if (term.type != Covariance::vm) {
            for (size_t l = 0; l < term.levels; ++l) {
                rows.push_back(start + l);
                columns.push_back(start + l);
                prior.push_back(1);
            }
            continue;
        }
        const Precision own = term.precision ? Precision{} : invert(term);
        const Precision& P = term.precision ? *term.precision : own;
        require(P.rows.size() == P.columns.size() && P.rows.size() == P.values.size());
        for (double v : P.values)
            require(std::isfinite(v));
        state.priors[h].analyse(P.levels, P.rows, P.columns);
        for (size_t e = 0; e < P.values.size(); ++e) {
            rows.push_back(start + P.rows[e]);
            columns.push_back(start + P.columns[e]);
            prior.push_back(P.values[e]);
        }
    }
}

void Solver::relationships() {
    report.reason = Reason::kernel;
    size_t e = 0;
    for (size_t h = 0; h < terms; ++h) {
        report.component = cells.first[h];
        const size_t start = e;
        while (e < prior.size() && rows[e] < state.offset[h + 1])
            ++e;
        auto& factor = state.priors[h];
        if (!factor.size())
            continue;
        require(factor.factor({prior.begin() + dim(start), prior.begin() + dim(e)})
                && factor.remains() >= singular);
        for (double d : factor.pivots())
            constant -= 2 * std::log(d);
    }
}

// Mean variance of an observation for a unit of each component.
void Solver::scales() {
    Vector diagonal(random, 1.);
    for (size_t h = 0; h < terms; ++h) {
        if (!state.priors[h].size())
            continue;
        const auto inverse = state.priors[h].inverse();
        std::fill_n(diagonal.begin() + dim(state.offset[h]), data.terms[h].levels, 0.);
        size_t e = 0;
        while (rows[e] < state.offset[h] || rows[e] >= state.offset[h + 1])
            ++e;
        for (double v : inverse) {
            if (rows[e] == columns[e])
                diagonal[rows[e]] = v;
            ++e;
        }
    }
    scale.assign(k, 0);
    for (size_t i = 0; i < a; ++i)
        for (size_t h = 0; h < terms; ++h) {
            const size_t u = unknown[i * terms + h];
            if (u != none)
                scale[component[u]] +=
                    loading[i * terms + h] * loading[i * terms + h] * diagonal[u];
        }
    for (size_t h = 0; h < k; ++h) {
        scale[h] = h + strata < k ? scale[h] / count(red.n) : 1;
        if (!scale[h])
            scale[h] = 1;  // unobserved group
        const double unit = red.response_scale * red.response_scale / scale[h];
        numerical(scale[h] > 0 && unit > 0 && std::isfinite(unit));
        report.units.push_back(unit);
    }
    report.kernel_scales.assign(scale.begin(), scale.end() - 1);
}

void Solver::assemble() {
    unknown.assign(a * terms, none);
    loading.assign(a * terms, 0);
    totals.assign(strata, 0);
    for (size_t g = 0; g < strata; ++g)
        totals[g] = strata > 1 ? count(cells.omitted[g]) : count(red.n - m);
    for (size_t i = 0; i < m; ++i)
        ++totals[stratum(i)];
    struct Product {
        size_t row, column, stratum;
        double value;
    };
    std::vector<Product> products;
    products.reserve(a * terms * (terms + 1) / 2);
    for (size_t i = 0; i < a; ++i)
        for (size_t h = 0; h < terms; ++h) {
            const size_t u = state.offset[h] + cells.levels[h][i];
            const double w = red.d[i] * (cells.weights.empty() ? 1. : cells.weights[h][i]);
            if (component[u] == none || w == 0)
                continue;
            unknown[i * terms + h] = u;
            loading[i * terms + h] = w;
            for (size_t j = 0; j <= h; ++j) {
                const size_t v = unknown[i * terms + j];
                if (v != none)
                    products.push_back({u, v, stratum(i), w * loading[i * terms + j]});
            }
        }
    std::sort(products.begin(), products.end(), [](const Product& x, const Product& y) {
        return std::tie(x.row, x.column, x.stratum) < std::tie(y.row, y.column, y.stratum);
    });
    for (size_t e = 0; e < products.size(); ++e) {
        const auto& x = products[e];
        const bool same = e && products[e - 1].row == x.row && products[e - 1].column == x.column;
        if (!same) {
            rows.push_back(x.row);
            columns.push_back(x.column);
        }
        if (same && products[e - 1].stratum == x.stratum)
            pieces.back().value += x.value;
        else
            pieces.push_back({rows.size() - 1, x.stratum, x.value});
    }
    if (!r)
        return;
    // Random by fixed, then fixed by fixed, one stratum at a time.
    std::vector<size_t> first(random, none);
    for (size_t u : unknown)
        if (u != none && first[u] == none) {
            first[u] = rows.size();
            for (size_t j = 0; j < r; ++j) {
                rows.push_back(random + j);
                columns.push_back(u);
            }
        }
    const size_t corner = rows.size();
    for (size_t i = 0; i < r; ++i)
        for (size_t j = 0; j <= i; ++j) {
            rows.push_back(random + i);
            columns.push_back(random + j);
        }
    std::vector<std::vector<size_t>> members(strata);
    for (size_t i = 0; i < m; ++i)
        members[stratum(i)].push_back(i);
    Vector sums, part, square(r * r);
    std::vector<size_t> touched, place(random, none);
    for (size_t g = 0; g < strata; ++g) {
        touched.clear();
        sums.clear();
        part.clear();
        for (size_t i : members[g]) {
            const double* x = red.x.data() + i * r;
            part.insert(part.end(), x, x + r);
            for (size_t h = 0; i < a && h < terms; ++h) {
                const size_t u = unknown[i * terms + h];
                if (u == none)
                    continue;
                if (place[u] == none) {
                    place[u] = touched.size();
                    touched.push_back(u);
                    sums.resize(sums.size() + r);
                }
                double* own = sums.data() + place[u] * r;
                for (size_t j = 0; j < r; ++j)
                    own[j] += loading[i * terms + h] * x[j];
            }
        }
        for (size_t u : touched) {
            for (size_t j = 0; j < r; ++j)
                pieces.push_back({first[u] + j, g, sums[place[u] * r + j]});
            place[u] = none;
        }
        linalg::gemm(linalg::Trans_Yes,
                     linalg::Trans_No,
                     r,
                     r,
                     members[g].size(),
                     1,
                     part.data(),
                     r,
                     part.data(),
                     r,
                     0,
                     square.data(),
                     r);
        for (size_t i = 0, e = corner; i < r; ++i)
            for (size_t j = 0; j <= i; ++j, ++e)
                pieces.push_back({e, g, square[i * r + j]});
    }
}

// W x, x by unknowns and q columns, random unknowns times their spread.
Vector Solver::fitted(const Vector& x, const Vector& spread, size_t q) const {
    Vector y(m * q);
    if (r)
        linalg::gemm(linalg::Trans_No,
                     linalg::Trans_No,
                     m,
                     q,
                     r,
                     1,
                     red.x.data(),
                     r,
                     x.data() + random * q,
                     q,
                     0,
                     y.data(),
                     q);
    for (size_t i = 0; i < a; ++i)
        for (size_t h = 0; h < terms; ++h) {
            const size_t u = unknown[i * terms + h];
            if (u == none)
                continue;
            const double w = loading[i * terms + h] * spread[component[u]];
            for (size_t j = 0; j < q; ++j)
                y[i * q + j] += w * x[u * q + j];
        }
    return y;
}

Vector Solver::gathered(const Vector& z, const Vector& spread, size_t q) const {
    Vector x(size * q);
    for (size_t i = 0; i < a; ++i)
        for (size_t h = 0; h < terms; ++h) {
            const size_t u = unknown[i * terms + h];
            if (u == none)
                continue;
            const double w = loading[i * terms + h] * spread[component[u]];
            for (size_t j = 0; j < q; ++j)
                x[u * q + j] += w * z[i * q + j];
        }
    if (r)
        linalg::gemm(linalg::Trans_Yes,
                     linalg::Trans_No,
                     r,
                     q,
                     m,
                     1,
                     red.x.data(),
                     r,
                     z.data(),
                     q,
                     0,
                     x.data() + random * q,
                     q);
    return x;
}

Vector Solver::penalty(const Vector& x, size_t q) const {
    Vector y(size * q);
    for (size_t e = 0; e < prior.size(); ++e) {
        const size_t i = rows[e], j = columns[e];
        for (size_t c = 0; c < q; ++c) {
            y[i * q + c] += prior[e] * x[j * q + c];
            if (i != j)
                y[j * q + c] += prior[e] * x[i * q + c];
        }
    }
    return y;
}

// Solve the equations for each column of y, leaving y - W x. One step of
// refinement with residuals of the rows removes the error of forming products.
void Solver::project(
    Vector& y, Vector& x, const Vector& spread, const Vector& weight, size_t q) const {
    x.assign(size * q, 0);
    Vector z(m * q);
    for (int step = 0; step < 2; ++step) {
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < q; ++j)
                z[i * q + j] = y[i * q + j] * weight[stratum(i)];
        Vector change = gathered(z, spread, q);
        if (step) {
            const auto shrink = penalty(x, q);
            for (size_t i = 0; i < change.size(); ++i)
                change[i] -= shrink[i];
        }
        state.factor.solve(change.data(), q);
        const auto moved = fitted(change, spread, q);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] -= moved[i];
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += change[i];
    }
}

Point Solver::compute(const Vector& t, bool derivatives) {
    Point pt;
    pt.t = t;
    const size_t free = k - strata;
    Vector spread(k), variance(k), weight(strata);
    const double least = *std::min_element(t.begin() + dim(free), t.end());
    for (size_t h = 0; h < free; ++h) {
        variance[h] = std::max(t[h], tiny * least);
        spread[h] = std::sqrt(variance[h] / scale[h]);
    }
    long double logdet = constant - red.log_weight + 2 * red.log_design;
    for (size_t g = 0; g < strata; ++g) {
        numerical(t[free + g] > 0 && std::isfinite(t[free + g]));
        weight[g] = 1 / t[free + g];
        logdet += totals[g] * std::log(t[free + g]);
    }
    auto scaled = [&](size_t i) {
        return i < random ? spread[component[i]] : 1.;
    };
    Vector values(rows.size());
    std::copy(prior.begin(), prior.end(), values.begin());
    for (const auto& x : pieces)
        values[x.entry] +=
            x.value * weight[x.stratum] * scaled(rows[x.entry]) * scaled(columns[x.entry]);
    numerical(state.factor.factor(values));
    pt.pivots = state.factor.pivots();
    for (double d : pt.pivots)
        logdet += 2 * std::log(d);

    Vector e = red.y;
    project(e, pt.effects, spread, weight, 1);
    pt.beta.assign(pt.effects.begin() + dim(random), pt.effects.end());
    pt.z = e;
    for (size_t i = 0; i < m; ++i)
        pt.z[i] *= weight[stratum(i)];
    pt.quad = dot(e, pt.z) + dot(pt.effects, penalty(pt.effects, 1));
    const double df = count(red.n - r);
    pt.likelihood =
        -.5
        * static_cast<double>(df * (std::log(2 * std::acos(-1.)) + 2 * std::log(red.response_scale))
                              + logdet + pt.quad);
    numerical(std::isfinite(pt.likelihood));
    if (!derivatives)
        return pt;

    // Derivatives of V times P y, one column per variance.
    pt.f.assign(m * k, 0);
    for (size_t i = 0; i < m; ++i)
        pt.f[i * k + free + stratum(i)] = pt.z[i];
    for (size_t i = 0; i < a; ++i)
        for (size_t h = 0; h < terms; ++h) {
            const size_t u = unknown[i * terms + h];
            if (u != none) {
                const size_t c = component[u];
                pt.f[i * k + c] += loading[i * terms + h] * spread[c] / variance[c] * pt.effects[u];
            }
        }
    Vector working = pt.f, solution;
    project(working, solution, spread, weight, k);
    const auto shrink = penalty(solution, k);
    pt.ai.assign(k * k, 0);
    for (size_t i = 0; i < m; ++i)
        for (size_t h = 0; h < k; ++h)
            for (size_t j = 0; j <= h; ++j)
                pt.ai[h * k + j] += working[i * k + h] * weight[stratum(i)] * working[i * k + j];
    for (size_t i = 0; i < size; ++i)
        for (size_t h = 0; h < k; ++h)
            for (size_t j = 0; j <= h; ++j)
                pt.ai[h * k + j] += solution[i * k + h] * shrink[i * k + j];
    for (size_t h = 0; h < k; ++h)
        for (size_t j = 0; j <= h; ++j)
            pt.ai[j * k + h] = pt.ai[h * k + j] *= .5;

    Vector trace(k);
    for (size_t g = 0; g < strata; ++g)
        trace[free + g] = totals[g] * weight[g];
    const auto inverse = state.factor.inverse();
    for (const auto& x : pieces) {
        const size_t i = rows[x.entry], j = columns[x.entry];
        const double part = (i == j ? 1 : 2) * inverse[x.entry] * x.value * weight[x.stratum]
                            * scaled(i) * scaled(j);
        trace[free + x.stratum] -= part * weight[x.stratum];
        for (size_t u : {i, j})
            if (u < random)
                trace[component[u]] += part / (2 * variance[component[u]]);
    }
    pt.score.resize(k);
    for (size_t h = 0; h < k; ++h) {
        long double sum = 0;
        for (size_t i = 0; i < m; ++i)
            sum += pt.z[i] * pt.f[i * k + h];
        pt.score[h] = .5 * (static_cast<double>(sum) - trace[h]);
        numerical(std::isfinite(pt.score[h]) && std::isfinite(pt.ai[h * k + h]));
    }
    return pt;
}

double Solver::gain(const Point& from, const Point& to) const {
    // As for the covariance solver: z_old'(V_new - V_old) z_new is the exact
    // change of the quadratic form, ratios of pivots that of the determinants.
    long double delta = 0;
    for (size_t h = 0; h < k; ++h) {
        long double v = 0;
        for (size_t i = 0; i < m; ++i)
            v += from.f[i * k + h] * to.z[i];
        delta += v * (to.t[h] - from.t[h]);
    }
    for (size_t i = 0; i < size; ++i)
        delta -= 2 * log_ratio(from.pivots[i], to.pivots[i]);
    for (size_t g = 0; g < strata; ++g)
        delta -= totals[g] * log_ratio(from.t[k - strata + g], to.t[k - strata + g]);
    return .5 * static_cast<double>(delta);
}

// Dependent derivatives of the projected covariance give the same vector for
// every vector they multiply, independent ones differ on almost all. A few
// normal vectors therefore stand for the whole matrices, and the unit vectors
// for those of a small sample.
void Solver::independence() {
    const bool exact = m <= 100;
    const size_t f = map.basis.size() / k, probes = exact ? m : 3, free = k - strata;
    Vector qr = red.x, tau(r);
    if (r)
        check(n4m_householder_qr(qr.data(), dim(m), dim(r), tau.data()));
    const Vector q = orthonormal(qr, tau, m, r);
    auto center = [&](Vector& b, size_t c) {
        Vector small(r * c);
        if (!r)
            return;
        linalg::gemm(linalg::Trans_Yes,
                     linalg::Trans_No,
                     r,
                     c,
                     m,
                     1,
                     q.data(),
                     r,
                     b.data(),
                     c,
                     0,
                     small.data(),
                     c);
        linalg::gemm(linalg::Trans_No,
                     linalg::Trans_No,
                     m,
                     c,
                     r,
                     -1,
                     q.data(),
                     r,
                     small.data(),
                     c,
                     1,
                     b.data(),
                     c);
    };
    Vector table;
    std::mt19937_64 generator(1);
    std::normal_distribution<double> normal;
    for (size_t p = 0; p < probes; ++p) {
        Vector w(m), b(m * k), sums(random);
        if (exact)
            w[p] = 1;
        else
            for (double& v : w)
                v = normal(generator);
        center(w, 1);
        for (size_t i = 0; i < m; ++i)
            b[i * k + free + stratum(i)] = w[i];
        for (size_t h = 0; h < terms; ++h) {
            // Groups of one term share levels only within a group.
            const size_t start = state.offset[h], levels = data.terms[h].levels;
            std::fill(sums.begin(), sums.end(), 0.);
            for (size_t i = 0; i < a; ++i)
                if (unknown[i * terms + h] != none)
                    sums[unknown[i * terms + h]] += loading[i * terms + h] * w[i];
            if (state.priors[h].size()) {
                Vector own(sums.begin() + dim(start), sums.begin() + dim(start + levels));
                state.priors[h].solve(own.data(), 1);
                std::copy(own.begin(), own.end(), sums.begin() + dim(start));
            }
            for (size_t i = 0; i < a; ++i) {
                const size_t u = unknown[i * terms + h];
                if (u != none)
                    b[i * k + component[u]] +=
                        loading[i * terms + h] * sums[u] / scale[component[u]];
            }
        }
        center(b, k);
        table.insert(table.end(), b.begin(), b.end());
    }
    for (size_t g = 0; g < strata; ++g) {
        table.resize(table.size() + k);
        table[table.size() - strata + g] =
            std::sqrt(count(exact ? 1 : probes) * count(strata > 1 ? cells.omitted[g] : red.n - m));
    }
    table.resize(std::max(table.size(), k * k));
    Vector tables(k);
    check(n4m_householder_qr(table.data(), dim(table.size() / k), dim(k), tables.data()));
    for (size_t i = 0; i < k; ++i)
        std::fill_n(table.data() + i * k, i, 0.);
    Vector matrix(k * f), u(k * f), s(f), vt(f * f);
    linalg::gemm(linalg::Trans_No,
                 linalg::Trans_Yes,
                 k,
                 f,
                 k,
                 1,
                 table.data(),
                 k,
                 map.basis.data(),
                 k,
                 0,
                 matrix.data(),
                 f);
    check(n4m_svd_compact(matrix.data(), dim(k), dim(f), u.data(), s.data(), vt.data()));
    report.condition =
        s.back() > 0 ? s.front() / s.back() : std::numeric_limits<double>::infinity();
    report.weak_direction.assign(vt.end() - dim(f), vt.end());
    // Each scaled covariance has the norm of an identity before the fixed
    // effects are removed. What roundoff leaves of it carries no information.
    const double threshold =
        1e-10 * std::max(s.front(), std::sqrt(count(m) * (exact ? 1. : count(probes))));
    if (s.back() > threshold)
        return;
    for (size_t h = 0; h < k; ++h) {
        double weight = 0;
        for (size_t j = 0; j < f; ++j)
            if (s[j] <= threshold) {
                double w = 0;
                for (size_t l = 0; l < f; ++l)
                    w += vt[j * f + l] * map.basis[l * k + h];
                weight += w * w;
            }
        if (weight > eps * count(k))
            report.confounded.push_back(h);
    }
    report.reason = Reason::confounded;
    throw N4M_ERR_INVALID_ARGUMENT;
}

void Solver::prepare(bool known) {
    report.reason = Reason::input;
    report.route = Route::general;
    require(options.reml && !options.ratio && options.route != Route::spectral);
    priors();
    assemble();
    // A masked level and its prior stay apart from the data.
    for (size_t& c : component)
        if (c == none)
            c = 0;
    state.factor.analyse(size, rows, columns, r);
    // The factors, then the working vectors and derivatives of the rows and
    // of the unknowns.
    size_t words = state.factor.workspace() + state.factor.stored() + rows.size()
                   + 3 * pieces.size() + (m + size) * (4 * k + r + 6);
    for (const auto& factor : state.priors) {
        words += factor.stored();
        if (factor.size())
            words = std::max(words, factor.stored() + factor.workspace());
    }
    report.required_bytes = words * sizeof(double);
    if (report.required_bytes > options.square_bytes) {
        report.reason = Reason::memory;
        throw N4M_ERR_OUT_OF_MEMORY;
    }
    relationships();
    scales();
    report.reason = Reason::input;
    map.prepare(options.constraints ? *options.constraints : Constraints{}, report.units);
    if (!known && !map.basis.empty())
        independence();
    report.reason = Reason::factor;
}

Point Solver::climb(const Vector& start) {
    report.start = start;
    return ascend(
        compute(start),
        strata,
        red.n,
        options,
        report,
        [&](const Point& pt) {
            return map.step(pt.t,
                            pt.score,
                            pt.ai,
                            red.n - r,
                            report.active,
                            report.information_rank,
                            report.projected_score,
                            report.relative_step);
        },
        [&](const Vector& next) {
            return compute(next);
        },
        [&](const Point& from, const Point& to) {
            return gain(from, to);
        });
}

Point Solver::optimize() {
    Point best = climb(map.start);
    if (options.constraints && !options.constraints->start.empty())
        return best;
    const Vector found = best.t;
    best = challenge(
        std::move(best),
        k - strata,
        count(red.n - r),
        map,
        report,
        [&](const Vector& t) {
            return compute(t, false);
        },
        [&](const Vector& t) {
            return climb(t);
        });
    // The factor must be that of the result.
    return best.t == found ? compute(found) : best;
}

void Solver::finish(Point& pt, Result& result) {
    // Variances so unequal that the factor kept no digit.
    numerical(state.factor.remains() > 1e-14);
    result.likelihood = pt.likelihood;
    report_variances(pt.t, pt.score, pt.ai, options, map, result);
    const auto tail = state.factor.tail(r);
    Vector upper(r * r);
    for (size_t i = 0; i < r; ++i)
        for (size_t j = 0; j <= i; ++j)
            upper[j * r + i] = tail[i * r + j];
    report_fixed(pt.beta, std::move(upper), data.columns, result);
    result.blup.resize(random);
    for (size_t u = 0; u < random; ++u) {
        const size_t c = component[u];
        if (pt.t[c] > 0)
            result.blup[u] = red.response_scale * std::sqrt(pt.t[c] / scale[c]) * pt.effects[u];
    }
    for (const Vector* values :
         {&result.variance, &result.score, &result.ai, &result.blue, &result.blup})
        for (double v : *values)
            numerical(std::isfinite(v));
    // Predictions use the factor, no longer the rows.
    red.x = red.y = red.d = {};
    red.cells.levels.clear();
    red.cells.weights.clear();
    red.cells.residual.clear();
}
}  // namespace

void solve_equations(const Data& data,
                     const Options& options,
                     const Vector* variance,
                     Result& result) {
    auto& report = result.report;
    Solver solver(data, options, result);
    solver.prepare(variance != nullptr);
    Point pt;
    if (variance) {
        report.reason = Reason::input;
        require(variance->size() == report.units.size());
        Vector t = *variance;
        for (size_t h = 0; h < t.size(); ++h) {
            require(std::isfinite(t[h]) && t[h] >= 0);
            t[h] /= report.units[h];
            if (t[h] == 0)
                report.active.push_back(h);
        }
        report.reason = Reason::factor;
        pt = solver.compute(t);
        report.history.push_back(pt.likelihood);
        report.last = t;
    } else
        pt = solver.optimize();
    solver.finish(pt, result);
    if (variance)
        result.parameters = 0;
}

namespace {
using Entry = sparse::Factor::Entry;
// A target in the unknowns of the equations. New levels are apart.
struct Target {
    std::vector<Entry> fixed, random;
    std::map<size_t, std::vector<Entry>> prior;         // by term
    std::map<std::pair<size_t, size_t>, double> fresh;  // term and level, weight
    double value = std::numeric_limits<double>::quiet_NaN();
    bool estimable = true;
};
Target locate(const Data& data, const Result& fit, const Contrast& target, Vector& v) {
    const auto& state = fit.equations;
    const size_t terms = data.terms.size(), r = fit.reduced.design.rank;
    Target out;
    require(target.fixed.size() == data.columns);
    double value = 0;
    try {
        value = fixed_mean(fit, target.fixed.data(), v);
        for (size_t j = 0; j < r; ++j) {
            double c = 0;
            for (size_t l = 0; l <= j; ++l)
                c += v[l] * fit.upper[l * r + j];
            if (c != 0)
                out.fixed.push_back({state.offset.back() + j, fit.reduced.response_scale * c});
        }
    } catch (n4m_status_t status) {
        if (status != N4M_ERR_INVALID_ARGUMENT)
            throw;
        out.estimable = false;
    }
    for (const auto& u : target.random) {
        require(std::isfinite(u.weight) && u.term < terms);
        const auto& term = data.terms[u.term];
        require(u.level < term.levels);
        const size_t group = term.group ? term.group[u.level] : 0;
        require(group < term.groups);
        const double weight =
            u.weight * std::sqrt(fit.variance[fit.reduced.cells.first[u.term] + group]);
        const size_t unknown = state.offset[u.term] + u.level;
        if (unknown >= state.offset[u.term + 1]) {
            require(!state.priors[u.term].size());
            out.fresh[{u.term, u.level}] += weight;
            continue;
        }
        value += u.weight * fit.blup[unknown];
        out.random.push_back({unknown, weight});
        out.prior[u.term].push_back({u.level, weight});
    }
    if (out.estimable)
        out.value = value;
    return out;
}
void check_state(const Data& data, const Result& fit) {
    const auto& state = fit.equations;
    const size_t terms = data.terms.size();
    require(state.priors.size() == terms && state.offset.size() == terms + 1
            && fit.reduced.cells.first.size() == terms
            && state.factor.size() == state.offset.back() + fit.reduced.design.rank);
}
std::vector<Entry> merged(const std::vector<Entry>& list) {
    std::map<size_t, double> sums;
    for (const auto& x : list)
        sums[x.index] += x.value;
    std::vector<Entry> out;
    for (const auto& [index, value] : sums)
        out.push_back({index, value});
    return out;
}
double squares(const std::vector<Entry>& x) {
    double sum = 0;
    for (const auto& e : x)
        sum += e.value * e.value;
    return sum;
}
double squares(const std::map<std::pair<size_t, size_t>, double>& x) {
    double sum = 0;
    for (const auto& [key, w] : x)
        sum += w * w;
    return sum;
}
// x'A^-1 x, from the stored entries when they have every pair.
double form(const sparse::Factor& factor,
            const Vector& selected,
            const std::vector<Entry>& x,
            Vector& work) {
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i)
        for (size_t j = 0; j <= i; ++j) {
            const double* entry = factor.find(selected, x[i].index, x[j].index);
            if (!entry)
                return squares(factor.half(x, work));
            sum += (i == j ? 1 : 2) * x[i].value * x[j].value * *entry;
        }
    return sum;
}
}  // namespace

void equation_contrasts(const Data& data,
                        const Result& fit,
                        const std::vector<Contrast>& targets,
                        Estimates& out) {
    check_state(data, fit);
    const auto& state = fit.equations;
    const size_t n = targets.size(), terms = data.terms.size();
    std::vector<Target> rows(n);
    std::vector<std::vector<Entry>> columns(state.factor.size());  // row and value
    Vector work(state.factor.size()), v;
    std::vector<Vector> scratch(terms);
    for (size_t h = 0; h < terms; ++h)
        scratch[h].resize(state.priors[h].size());
    for (size_t i = 0; i < n; ++i) {
        auto& row = rows[i] = locate(data, fit, targets[i], v);
        out.value[i] = row.value;
        out.estimable[i] = row.estimable;
        if (!row.estimable)
            continue;
        auto b = row.random;
        b.insert(b.end(), row.fixed.begin(), row.fixed.end());
        for (const auto& x : state.factor.half(b, work))
            columns[x.index].push_back({i, x.value});
    }
    // Products of the whitened rows: the columns most rows share together,
    // the others one by one.
    size_t shared = 0;
    for (const auto& column : columns)
        shared += column.size() > n / 8;
    Vector dense(n * shared), covariance(n * n);
    size_t at = 0;
    for (const auto& column : columns) {
        if (column.size() > n / 8) {
            for (const auto& x : column)
                dense[x.index * shared + at] = x.value;
            ++at;
            continue;
        }
        for (size_t a = 0; a < column.size(); ++a)
            for (size_t b = 0; b <= a; ++b)
                covariance[column[a].index * n + column[b].index] +=
                    column[a].value * column[b].value;
    }
    if (shared)
        spd::syrk(n, shared, 1, dense.data(), shared, 1, covariance.data(), n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i && rows[i].estimable; ++j) {
            if (!rows[j].estimable)
                continue;
            double fresh = 0;
            for (const auto& [key, w] : rows[i].fresh) {
                const auto other = rows[j].fresh.find(key);
                if (other != rows[j].fresh.end())
                    fresh += w * other->second;
            }
            out.covariance[i * n + j] = out.covariance[j * n + i] = covariance[i * n + j] + fresh;
        }
        if (!rows[i].estimable)
            continue;
        const double error = out.covariance[i * n + i];
        out.se[i] = std::sqrt(error);
        const auto& fixed = targets[i].fixed;
        if (std::any_of(fixed.begin(), fixed.end(), [](double x) {
                return x != 0;
            }))
            continue;
        double prior = squares(rows[i].fresh);
        for (const auto& [h, x] : rows[i].prior)
            prior +=
                squares(state.priors[h].size() ? state.priors[h].half(x, scratch[h]) : merged(x));
        if (prior > 0)
            out.reliability[i] = 1 - error / prior;
    }
}

RowEstimates
equation_rows(const Data& data, const Result& fit, const std::vector<Contrast>& targets) {
    check_state(data, fit);
    const auto& state = fit.equations;
    const size_t terms = data.terms.size(), r = fit.reduced.design.rank;
    const size_t size = state.factor.size(), random = state.offset.back();
    const auto inverse = state.factor.selected();
    std::vector<Vector> priors(terms), scratch(terms);
    for (size_t h = 0; h < terms; ++h)
        if (state.priors[h].size()) {
            priors[h] = state.priors[h].selected();
            scratch[h].resize(state.priors[h].size());
        }
    Vector fixed(size * r), work(size), v;
    for (size_t j = 0; j < r; ++j)
        fixed[(random + j) * r + j] = 1;
    state.factor.solve(fixed.data(), r);
    RowEstimates out;
    for (const auto& target : targets) {
        const auto row = locate(data, fit, target, v);
        const double fresh = squares(row.fresh);
        const double own = form(state.factor, inverse, row.random, work) + fresh;
        double error = own, prior = fresh;
        double largest = own;
        auto add = [&](double x) {
            error += x;
            largest = std::max(largest, std::abs(x));
        };
        for (const auto& f : row.fixed) {
            for (const auto& g : row.fixed)
                add(f.value * g.value * fixed[f.index * r + g.index - random]);
            for (const auto& u : row.random)
                add(2 * f.value * u.value * fixed[u.index * r + f.index - random]);
        }
        // Large terms of opposite signs lose digits that a solve keeps.
        if (row.estimable && error < 1e-6 * largest) {
            auto all = row.random;
            all.insert(all.end(), row.fixed.begin(), row.fixed.end());
            error = squares(state.factor.half(all, work)) + fresh;
        }
        for (const auto& [h, x] : row.prior)
            prior += state.priors[h].size() ? form(state.priors[h], priors[h], x, scratch[h])
                                            : squares(merged(x));
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        out.value.push_back(row.value);
        out.estimable.push_back(row.estimable);
        out.error.push_back(row.estimable ? std::max(0., error) : nan);
        out.reliability.push_back(prior > 0 ? 1 - own / prior : nan);
    }
    return out;
}
}  // namespace n4m::core::mixed
