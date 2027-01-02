// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "equations.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <tuple>

#include "core/common/linalg.h"
#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "core/common/svd.h"
#include "field.hpp"
#include "inference.hpp"
#include "search.hpp"
#include "system.hpp"

namespace n4m::core::mixed {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr size_t none = SIZE_MAX;
// Stands for a variance of zero, relative to the least residual variance.
// Every quantity then differs from its limit by about this much.
constexpr double tiny = 1e-24;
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
struct Point {
    Vector t, score, ai, f;
    System::Solution at;
    double likelihood = 0, quad = 0;
};

// One variance per term or group of levels.
std::vector<Latent> scalars(const Data& data, const Cells& cells) {
    std::vector<Latent> out;
    for (size_t h = 0; h < data.terms.size(); ++h)
        out.push_back({h, 1, 1, {cells.first[h]}});
    return out;
}
Residual independent(const Data& data, const Reduction& red) {
    const size_t m = red.y.size();
    if (data.strata > 1)
        return {red.cells.residual, red.cells.omitted};
    return {std::vector<size_t>(m), {red.n - m}};
}

class Solver {
    const Data& data;
    const Options& options;
    Reduction& red;
    Report& report;
    Equations& state;
    System system;
    Residual& residual;
    // Of the k parameters the first `free` are variances of terms.
    const size_t a, m, r, free, k;
    std::vector<size_t> scales_;  // residual variances
    VarianceMap map;
    Vector scale;

    void scales();
    void independence();
    Vector roots(const Vector& variance) const;

public:
    Solver(const Data& in, const Options& opt, Result& result)
        : data(in),
          options(opt),
          red(result.reduced),
          report(result.report),
          state(result.equations),
          system(in,
                 result,
                 in.grids ? Residual(*in.grids) : independent(in, result.reduced),
                 scalars(in, result.reduced.cells),
                 result.reduced.cells.term.size()),
          residual(system.residual),
          a(system.cells),
          m(system.rows),
          r(system.r),
          free(red.cells.term.size()),
          k(free + residual.parameters()) {
    }
    bool correlation(size_t h) const {
        return h >= free && !residual.variance(h - free);
    }
    void prepare(bool known);
    Point compute(const Vector& t, bool derivatives = true);
    bool nugget() const;
    Point follow(class Ridge& ridge, Point pt);
    bool leave(Point& pt);
    Vector correlated_start(double rho, bool sign) const;
    Point starts();
    Point climb(const Vector& start);
    Point optimize();
    double gain(const Point&, const Point&);
    void finish(Point&, Result&);
};

// Mean variance of an observation for a unit of each component.
void Solver::scales() {
    scale.assign(k, 0);
    for (size_t h = 0; h < system.terms; ++h) {
        const auto diagonal = system.diagonal(h);
        for (size_t i = 0; i < a; ++i)
            if (const size_t l = system.level(i, h); l != none) {
                const double w = system.weight(i, h);
                scale[red.cells.first[h] + (data.terms[h].group ? data.terms[h].group[l] : 0)] +=
                    w * w * diagonal[l];
            }
    }
    for (size_t h = 0; h < k; ++h) {
        scale[h] = h < free ? scale[h] / count(red.n) : 1;
        if (!scale[h])
            scale[h] = 1;  // unobserved group
        const double unit = correlation(h) ? 1 : red.response_scale * red.response_scale / scale[h];
        numerical(scale[h] > 0 && unit > 0 && std::isfinite(unit));
        report.units.push_back(unit);
    }
    report.kernel_scales.assign(scale.begin(), scale.end() - 1);
}

Vector Solver::roots(const Vector& variance) const {
    Vector out(free + 1, 1.);
    for (size_t h = 0; h < free; ++h)
        out[h] = std::sqrt(variance[h] / scale[h]);
    return out;
}

Point Solver::compute(const Vector& t, bool derivatives) {
    Point pt;
    pt.t = t;
    Vector variance = t;
    double least = std::numeric_limits<double>::infinity();
    for (size_t h : scales_) {
        numerical(t[h] > 0 && std::isfinite(t[h]));
        least = std::min(least, t[h]);
    }
    for (size_t h = 0; h < free; ++h)
        variance[h] = std::max(t[h], tiny * least);
    const Vector spread = roots(variance);
    residual.set(t.data() + free);
    pt.at = system.solve(spread);
    pt.likelihood = pt.at.likelihood;
    pt.quad = pt.at.quad;
    if (!derivatives)
        return pt;

    // Derivatives of V times P y, one column per parameter.
    pt.f.assign(m * k, 0);
    for (size_t p = 0; p < residual.parameters(); ++p) {
        const Vector own = residual.multiply(residual.derivative(pt.at.e, p));
        for (size_t i = 0; i < m; ++i)
            pt.f[i * k + free + p] = -own[i];
    }
    for (size_t i = 0; i < a; ++i)
        for (const auto* x = system.begin(i); x != system.end(i); ++x)
            if (x->root < free)
                pt.f[i * k + x->root] +=
                    x->weight * spread[x->root] / variance[x->root] * pt.at.effects[x->unknown];
    pt.ai = system.information(pt.f, k, spread);

    Vector trace, own;
    system.traces(spread, trace, own);
    for (size_t h = 0; h < free; ++h)
        trace[h] *= spread[h] / (2 * variance[h]);
    trace.resize(free);
    trace.insert(trace.end(), own.begin(), own.end());
    pt.score.resize(k);
    for (size_t h = 0; h < k; ++h) {
        long double sum = 0;
        for (size_t i = 0; i < m; ++i)
            sum += pt.at.z[i] * pt.f[i * k + h];
        pt.score[h] = .5 * (static_cast<double>(sum) - trace[h]);
        numerical(std::isfinite(pt.score[h]) && std::isfinite(pt.ai[h * k + h]));
    }
    return pt;
}

double Solver::gain(const Point& from, const Point& to) {
    // As for the covariance solver: z_old'(V_new - V_old) z_new is the exact
    // change of the quadratic form, ratios of pivots that of the determinants.
    long double delta = 0;
    const size_t linear = data.grids ? free : k;
    for (size_t h = 0; h < linear; ++h) {
        long double v = 0;
        for (size_t i = 0; i < m; ++i)
            v += from.f[i * k + h] * to.at.z[i];
        delta += v * (to.t[h] - from.t[h]);
    }
    if (data.grids) {
        residual.set(from.t.data() + free);
        const Vector before = residual.multiply(to.at.z);
        residual.set(to.t.data() + free);
        const Vector after = residual.multiply(to.at.z);
        for (size_t i = 0; i < m; ++i)
            delta += from.at.z[i] * (after[i] - before[i]);
    }
    for (size_t i = 0; i < system.size; ++i)
        delta -= 2 * log_ratio(from.at.pivots[i], to.at.pivots[i]);
    delta -= residual.change(from.t.data() + free, to.t.data() + free);
    return .5 * static_cast<double>(delta);
}

// Dependent derivatives of the projected covariance give the same vector for
// every vector they multiply, independent ones differ on almost all. A few
// normal vectors therefore stand for the whole matrices, and the unit vectors
// for those of a small sample.
void Solver::independence() {
    const Cells& cells = red.cells;
    const bool exact = m <= 100;
    const size_t f = map.basis.size() / k, probes = exact ? m : 3;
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
        Vector w(m), b(m * k);
        if (exact)
            w[p] = 1;
        else
            for (double& v : w)
                v = normal(generator);
        for (size_t i = 0; data.grids && i < m; ++i)
            w[i] *= red.d[i];
        center(w, 1);
        const Vector part = residual.multiply(w);
        for (size_t c = 0; c < residual.parameters(); ++c) {
            const Vector own = residual.multiply(residual.derivative(part, c));
            for (size_t i = 0; i < m; ++i)
                b[i * k + free + c] = data.grids && red.d[i] == 0 ? 0 : -own[i];
        }
        for (size_t h = 0; h < system.terms; ++h) {
            // Groups of one term share levels only within a group.
            Vector sums = system.gathered(h, w);
            system.relate(h, sums);
            for (size_t i = 0; i < a; ++i)
                if (const size_t l = system.level(i, h); l != none) {
                    const size_t c =
                        cells.first[h] + (data.terms[h].group ? data.terms[h].group[l] : 0);
                    b[i * k + c] += system.weight(i, h) * sums[l] / scale[c];
                }
        }
        center(b, k);
        table.insert(table.end(), b.begin(), b.end());
    }
    for (size_t g = 0; !data.grids && g < data.strata; ++g) {
        table.resize(table.size() + k);
        table[table.size() - data.strata + g] = std::sqrt(
            count(exact ? 1 : probes) * count(data.strata > 1 ? cells.omitted[g] : red.n - m));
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
    system.prepare(options.square_bytes);
    scales();
    report.reason = Reason::input;
    std::vector<bool> correlated;
    for (size_t h = 0; h < k; ++h) {
        correlated.push_back(correlation(h));
        if (h >= free && !correlated.back())
            scales_.push_back(h);
    }
    if (!data.grids)
        correlated.clear();
    map.prepare(
        options.constraints ? *options.constraints : Constraints{}, report.units, correlated);
    if (data.grids && !known) {
        // Below this share of the variance of the response the inverse of a
        // field next to plot errors loses too many digits.
        for (size_t h : scales_) {
            require(map.upper[h] >= least_field);
            map.lower[h] = std::max(map.lower[h], least_field);
        }
        map.start = correlated_start(.1, false);
    }
    for (size_t h : scales_)
        require(known || map.start[h] > 0);
    residual.set(map.start.data() + free);
    if (!known && !map.basis.empty())
        independence();
    report.reason = Reason::factor;
}

// Independent errors beside a correlated residual give a likelihood with
// several maxima.
bool Solver::nugget() const {
    for (size_t b = 0; b < system.blocks.size(); ++b)
        if (system.alone(b))
            return true;
    return false;
}

// Coordinates for the climb of a field, whose likelihood can follow a curved
// ridge: the variance grows while a correlation comes close to one. Logarithms
// of the residual variances and atanh of the correlations straighten it. BFGS
// updates make the average information agree with the score changes of the last
// steps. The random variances stay as they are, since they can be zero.
class Ridge {
public:
    Ridge(const VarianceMap& map_, size_t free_, std::vector<bool> correlation_, double df_)
        : map(map_),
          free(free_),
          correlation(std::move(correlation_)),
          k(map.lower.size()),
          df(df_) {
    }
    // No equation between parameters.
    bool usable() const {
        size_t held = 0;
        for (size_t h = 0; h < k; ++h)
            held += map.lower[h] == map.upper[h];
        return map.basis.size() == k * (k - held);
    }
    void place(const Point& pt) {
        const Vector from = at, before = score;
        at.resize(k);
        score.resize(k);
        Vector slope(k);
        for (size_t h = 0; h < k; ++h) {
            const double t = pt.t[h];
            at[h] = forward(h, t);
            slope[h] = h < free ? 1 : correlation[h] ? (1 - t) * (1 + t) : t;
            score[h] = pt.score[h] * slope[h];
        }
        if (!from.empty()) {
            Vector moved(k), fall(k);
            for (size_t h = 0; h < k; ++h) {
                moved[h] = at[h] - from[h];
                fall[h] = before[h] - score[h];
            }
            if (secants.size() > k)
                secants.erase(secants.begin());
            secants.emplace_back(std::move(moved), std::move(fall));
        }
        information.assign(k * k, 0);
        for (size_t i = 0; i < k; ++i)
            for (size_t j = 0; j < k; ++j)
                information[i * k + j] = pt.ai[i * k + j] * slope[i] * slope[j];
        for (const auto& [moved, fall] : secants)
            update(moved, fall);
    }
    // The best point within the bounds for a damped quadratic model, and the
    // gain in likelihood that the model promises.
    Vector propose(const Vector& t, double damping, double& promise) const {
        Vector low(k), high(k);
        for (size_t h = 0; h < k; ++h) {
            low[h] = forward(h, map.lower[h]) - at[h];
            high[h] = forward(h, map.upper[h]) - at[h];
            if (h >= free) {
                low[h] = std::max(low[h], -2.);
                high[h] = std::min(high[h], 2.);
            }
        }
        Vector damped = information;
        for (size_t h = 0; h < k; ++h)
            damped[h * k + h] += damping * size(h);
        const Vector best = bounded(damped, low, high);
        Vector next = t;
        promise = 0;
        for (size_t h = 0; h < k; ++h) {
            double fall = 0;
            for (size_t j = 0; j < k; ++j)
                fall += damped[h * k + j] * best[j];
            promise += best[h] * (score[h] - fall / 2);
            if (best[h] == 0)
                continue;
            const double x = at[h] + best[h];
            next[h] = h < free ? x : correlation[h] ? std::tanh(x) : std::exp(x);
            if (x <= forward(h, map.lower[h]))
                next[h] = map.lower[h];
            if (x >= forward(h, map.upper[h]))
                next[h] = map.upper[h];
        }
        return next;
    }

private:
    // Information of a parameter, or a small share of that of a well known one.
    double size(size_t h) const {
        return std::max(information[h * k + h], 1e-3 * df);
    }
    double forward(size_t h, double t) const {
        return h < free ? t : correlation[h] ? std::atanh(t) : std::log(t);
    }
    void update(const Vector& moved, const Vector& fall) {
        Vector image(k);
        double curvature = 0, old = 0;
        for (size_t i = 0; i < k; ++i) {
            for (size_t j = 0; j < k; ++j)
                image[i] += information[i * k + j] * moved[j];
            curvature += moved[i] * fall[i];
            old += moved[i] * image[i];
        }
        if (!(old > 0 && curvature > 1e-6 * old))
            return;
        for (size_t i = 0; i < k; ++i)
            for (size_t j = 0; j < k; ++j)
                information[i * k + j] += fall[i] * fall[j] / curvature - image[i] * image[j] / old;
    }
    // Maximum of score'd - d'information d/2 for d within the bounds, which
    // contain zero. Active set method: one bound joins or leaves at a time.
    Vector bounded(const Vector& damped, const Vector& low, const Vector& high) const {
        Vector d(k);
        std::vector<int> side(k);
        for (size_t h = 0; h < k; ++h)
            side[h] = low[h] >= 0 && high[h] <= 0     ? 2
                      : low[h] >= 0 && score[h] <= 0  ? -1
                      : high[h] <= 0 && score[h] >= 0 ? 1
                                                      : 0;
        for (size_t round = 0; round < 20 * k + 20; ++round) {
            std::vector<size_t> open;
            for (size_t h = 0; h < k; ++h)
                if (!side[h])
                    open.push_back(h);
            Vector slack = score;
            for (size_t i = 0; i < k; ++i)
                for (size_t j = 0; j < k; ++j)
                    slack[i] -= damped[i * k + j] * d[j];
            const Vector move = solved(damped, slack, open);
            double reach = 1;
            size_t stop = none;
            for (size_t i = 0; i < open.size(); ++i) {
                const size_t h = open[i];
                const double room = move[i] > 0 ? high[h] - d[h] : low[h] - d[h];
                if (move[i] != 0 && room / move[i] < reach) {
                    reach = std::max(0., room / move[i]);
                    stop = h;
                }
            }
            for (size_t i = 0; i < open.size(); ++i)
                d[open[i]] += reach * move[i];
            if (stop != none) {
                side[stop] = d[stop] - low[stop] < high[stop] - d[stop] ? -1 : 1;
                d[stop] = side[stop] < 0 ? low[stop] : high[stop];
                continue;
            }
            size_t leave = none;
            double worst = 0;
            for (size_t h = 0; h < k; ++h) {
                if (side[h] != 1 && side[h] != -1)
                    continue;
                double slope = score[h];
                for (size_t j = 0; j < k; ++j)
                    slope -= damped[h * k + j] * d[j];
                if (slope * side[h] < worst) {
                    worst = slope * side[h];
                    leave = h;
                }
            }
            if (leave == none)
                break;
            side[leave] = 0;
        }
        return d;
    }
    // Cholesky solution for some parameters, with a ridge when it needs one.
    Vector
    solved(const Vector& damped, const Vector& right, const std::vector<size_t>& open) const {
        const size_t f = open.size();
        for (double ridge = 0; ridge < 1e6; ridge = ridge > 0 ? 100 * ridge : 1e-10) {
            Vector a(f * f), b(f);
            bool definite = true;
            for (size_t i = 0; i < f && definite; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    double v = damped[open[i] * k + open[j]];
                    if (i == j)
                        v += ridge * size(open[i]);
                    const double whole = v;
                    for (size_t l = 0; l < j; ++l)
                        v -= a[i * f + l] * a[j * f + l];
                    if (i == j)
                        definite = v > 1e-12 * std::max(whole, size(open[i]));
                    a[i * f + j] = i == j ? std::sqrt(v) : v / a[j * f + j];
                }
                b[i] = right[open[i]];
                for (size_t l = 0; l < i; ++l)
                    b[i] -= a[i * f + l] * b[l];
                b[i] /= a[i * f + i];
            }
            if (!definite)
                continue;
            for (size_t i = f; i-- > 0;) {
                for (size_t l = i + 1; l < f; ++l)
                    b[i] -= a[l * f + i] * b[l];
                b[i] /= a[i * f + i];
            }
            return b;
        }
        return Vector(f);
    }
    const VarianceMap& map;
    size_t free;
    std::vector<bool> correlation;
    size_t k;
    double df;
    Vector at, score, information;
    std::vector<std::pair<Vector, Vector>> secants;
};

bool Solver::leave(Point& pt) {
    const double least = pt.likelihood + 1e-10 * std::max(1., std::abs(pt.likelihood));
    std::optional<Point> best;
    for (size_t h = free; h < k; ++h)
        for (double shift : {-.1, .1}) {
            if (!correlation(h) || map.lower[h] == map.upper[h])
                continue;
            Vector t = pt.t;
            t[h] = std::clamp(t[h] + shift, map.lower[h], map.upper[h]);
            Point trial = compute(t);
            if (trial.likelihood > (best ? best->likelihood : least))
                best = std::move(trial);
        }
    if (!best) {
        pt = compute(pt.t);
        return false;
    }
    pt = std::move(*best);
    return true;
}

Point Solver::follow(Ridge& ridge, Point pt) {
    double damping = 0;
    for (;; ++report.iterations) {
        report.history.push_back(pt.likelihood);
        report.last = pt.t;
        map.step(pt.t,
                 pt.score,
                 pt.ai,
                 red.n - r,
                 report.active,
                 report.information_rank,
                 report.projected_score,
                 report.relative_step);
        ridge.place(pt);
        double promise;
        ridge.propose(pt.t, 0, promise);
        if (promise < 1e-13) {
            // The start itself can be a minimum or a saddle point.
            if (report.iterations || !leave(pt))
                return pt;
            continue;
        }
        const double settled = promise;
        // A flat curved ridge, like a correlation near zero beside plot errors:
        // the data tell its points apart by less than this.
        const auto& history = report.history;
        if (history.size() > 10 && settled < 1e-3
            && pt.likelihood - history[history.size() - 11] < 1e-5)
            return pt;
        if (report.iterations >= options.max_iterations) {
            report.reason = Reason::budget;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        bool accepted = false;
        for (int attempt = 0; attempt < 40 && !accepted; ++attempt) {
            const Vector next = ridge.propose(pt.t, damping, promise);
            double increase = -1;
            Point trial;
            try {
                trial = compute(next);
                increase = gain(pt, trial);
                if (std::abs(increase) <= 1e-8)
                    increase = integral(pt, trial);
            } catch (n4m_status_t status) {
                // Too close to a singular covariance.
                if (status != N4M_ERR_NUMERICAL_FAILURE)
                    throw;
            }
            accepted = increase > 0;
            if (accepted)
                pt = std::move(trial);
            else
                ++report.cuts;
            if (!accepted || increase < promise / 4)
                damping = std::max(4 * damping, 1e-3);
            else if (increase > .75 * promise)
                damping = damping > 1e-4 ? damping / 10 : 0;
        }
        if (!accepted) {
            // No shorter step gains anything. With correlations of 0.9999 the
            // score keeps few digits and can still promise a little. The
            // factor must be that of the result.
            if (settled < 1e-4)
                return compute(pt.t);
            report.reason = Reason::line_search;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
    }
}

Point Solver::climb(const Vector& start) {
    std::vector<bool> correlated(k);
    for (size_t h = 0; h < k; ++h)
        correlated[h] = correlation(h);
    Ridge ridge(map, free, correlated, count(red.n - r));
    if (data.grids && ridge.usable())
        return follow(ridge, compute(start));
    report.start = start;
    return ascend(
        compute(start),
        scales_,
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

// The start with other correlations, except those that are given.
Vector Solver::correlated_start(double rho, bool sign) const {
    Vector t = map.start;
    if (!data.grids)
        return t;
    const auto* given = options.constraints ? &options.constraints->start : nullptr;
    const Vector other = correlations(*data.grids, red.y, rho, sign);
    for (size_t h = 0; h < other.size(); ++h)
        if (correlation(free + h) && (!given || given->empty() || std::isnan((*given)[free + h])))
            t[free + h] = other[h];
    return map.project(t);
}

Point Solver::starts() {
    std::vector<Vector> places{map.start};
    for (bool sign : {false, true})
        for (double rho : {.6, .9})
            if (Vector other = correlated_start(rho, sign);
                std::find(places.begin(), places.end(), other) == places.end())
                places.push_back(std::move(other));
    if (places.size() == 1 || !nugget())
        return climb(map.start);
    const Report blank = report;
    Report kept = report;
    std::optional<Point> best;
    n4m_status_t failure = N4M_OK;
    bool last = false;
    for (const auto& place : places) {
        report = blank;
        last = false;
        try {
            Point pt = climb(place);
            state.start_likelihoods.push_back(pt.likelihood);
            if (!best || pt.likelihood > best->likelihood) {
                best = std::move(pt);
                kept = report;
                last = true;
            }
        } catch (n4m_status_t status) {
            state.start_likelihoods.push_back(std::numeric_limits<double>::quiet_NaN());
            if (!best) {
                failure = status;
                kept = report;
            }
        }
    }
    report = kept;
    if (!best)
        throw failure;
    // The factor must be that of the result.
    return last ? std::move(*best) : compute(best->t);
}

Point Solver::optimize() {
    Point best = starts();
    if (options.constraints && !options.constraints->start.empty())
        return best;
    const Vector found = best.t;
    best = challenge(
        std::move(best),
        free,
        scales_,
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
    result.likelihood = pt.likelihood;
    report_variances(pt.t, pt.score, pt.ai, options, map, result);
    const Vector spread = roots(pt.t);
    if (data.grids)
        residual.set(pt.t.data() + free);
    system.finish(pt.at, spread, result);
    for (size_t h = 0; h < system.terms; ++h)
        for (size_t l = 0; l < data.terms[h].levels; ++l) {
            const size_t g = data.terms[h].group ? data.terms[h].group[l] : 0;
            result.blup.push_back(
                g == none ? 0 : state.loadings[h][g] * pt.at.effects[state.offset[h] + l]);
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
            require(std::isfinite(t[h])
                    && (solver.correlation(h) ? std::abs(t[h]) < 1 : t[h] >= 0));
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
    // By block and latent effect, entries by level.
    std::map<std::pair<size_t, size_t>, std::vector<Entry>> prior;
    std::map<std::pair<size_t, size_t>, double> fresh;  // latent effect and level, weight
    double value = std::numeric_limits<double>::quiet_NaN();
    bool estimable = true;
};
// `tail` is the factor of the fixed unknowns, which can have a basis of their own.
Target
locate(const Data& data, const Result& fit, const Vector& tail, const Contrast& target, Vector& v) {
    const auto& state = fit.equations;
    const size_t terms = data.terms.size(), r = fit.reduced.design.rank;
    Target out;
    require(target.fixed.size() == data.columns);
    // First effect of each term. New levels may have been added since.
    std::vector<size_t> start{0};
    for (size_t h = 0; h < terms; ++h) {
        const size_t b = state.block[h];
        start.push_back(start.back()
                        + (state.offset[b + 1] - state.offset[b]) / state.components[b]);
    }
    double value = 0;
    try {
        value = fixed_mean(fit, target.fixed.data(), v);
        for (size_t j = 0; j < r; ++j) {
            double c = 0;
            for (size_t l = 0; l <= j; ++l)
                c += v[l] * tail[j * r + l];
            if (c != 0)
                out.fixed.push_back({state.fixed + j, fit.reduced.response_scale * c});
        }
    } catch (n4m_status_t status) {
        if (status != N4M_ERR_INVALID_ARGUMENT)
            throw;
        out.estimable = false;
    }
    // The weights of an intercept and slope are those of the centered slope, the
    // reported effects those of the original one.
    const auto effect = [&](size_t h, size_t level) {
        const double own = fit.blup[start[h] + level];
        for (const auto& b : fit.structured.blocks)
            if (h >= b.first && h < b.first + b.width && (b.center != 0 || b.spread != 1))
                return h > b.first ? b.spread * own
                                   : own + b.center * fit.blup[start[h + 1] + level];
        return own;
    };
    for (const auto& u : target.random) {
        require(std::isfinite(u.weight) && u.term < terms);
        const auto& term = data.terms[u.term];
        require(u.level < term.levels);
        const size_t group = term.group ? term.group[u.level] : 0;
        require(group < term.groups);
        const size_t block = state.block[u.term], count = state.components[block];
        const size_t first = state.offset[block];
        const size_t levels = (state.offset[block + 1] - first) / count;
        const double* loading = state.loadings[u.term].data() + group * count;
        const bool fitted = u.level < levels;
        require(fitted || !state.priors[block].size());
        if (fitted)
            value += u.weight * effect(u.term, u.level);
        for (size_t c = 0; c < count; ++c) {
            const double weight = u.weight * loading[c];
            if (weight == 0 && count > 1)
                continue;
            // Every latent effect has an independent copy of the relationship.
            if (!fitted) {
                out.fresh[{first + c, u.level}] += weight;
                continue;
            }
            out.random.push_back({first + c * levels + u.level, weight});
            out.prior[{block, c}].push_back({u.level, weight});
        }
    }
    if (out.estimable)
        out.value = value;
    return out;
}
void check_state(const Data& data, const Result& fit) {
    const auto& state = fit.equations;
    const size_t terms = data.terms.size();
    require(state.block.size() == terms && state.loadings.size() == terms
            && state.offset.size() == state.components.size() + 1
            && state.priors.size() == state.components.size()
            && state.factor.size() == state.fixed + fit.reduced.design.rank);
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
    const size_t n = targets.size(), blocks = state.priors.size();
    const Vector tail = state.factor.tail(fit.reduced.design.rank);
    std::vector<Target> rows(n);
    std::vector<std::vector<Entry>> columns(state.factor.size());  // row and value
    Vector work(state.factor.size()), v;
    std::vector<Vector> scratch(blocks);
    for (size_t h = 0; h < blocks; ++h)
        scratch[h].resize(state.priors[h].size());
    for (size_t i = 0; i < n; ++i) {
        auto& row = rows[i] = locate(data, fit, tail, targets[i], v);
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
            prior += squares(state.priors[h.first].size()
                                 ? state.priors[h.first].half(x, scratch[h.first])
                                 : merged(x));
        if (prior > 0)
            out.reliability[i] = 1 - error / prior;
    }
}

RowEstimates
equation_rows(const Data& data, const Result& fit, const std::vector<Contrast>& targets) {
    check_state(data, fit);
    const auto& state = fit.equations;
    const size_t blocks = state.priors.size(), r = fit.reduced.design.rank;
    const size_t size = state.factor.size(), random = state.fixed;
    const auto inverse = state.factor.selected();
    std::vector<Vector> priors(blocks), scratch(blocks);
    for (size_t h = 0; h < blocks; ++h)
        if (state.priors[h].size()) {
            priors[h] = state.priors[h].selected();
            scratch[h].resize(state.priors[h].size());
        }
    Vector fixed(size * r), work(size), v;
    for (size_t j = 0; j < r; ++j)
        fixed[(random + j) * r + j] = 1;
    state.factor.solve(fixed.data(), r);
    const Vector tail = state.factor.tail(r);
    RowEstimates out;
    for (const auto& target : targets) {
        const auto row = locate(data, fit, tail, target, v);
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
            prior += state.priors[h.first].size()
                         ? form(state.priors[h.first], priors[h.first], x, scratch[h.first])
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
