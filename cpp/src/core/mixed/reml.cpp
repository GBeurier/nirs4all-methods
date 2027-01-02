// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "reml.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "core/common/linalg.h"
#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "core/common/svd.h"

namespace n4m::core::mixed {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
double count(size_t i) {
    return static_cast<double>(i);
}
int64_t dim(size_t i) {
    return static_cast<int64_t>(i);
}
double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
void check(n4m_status_t st) {
    if (st != N4M_OK)
        throw st;
}
void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
void numerical(bool ok) {
    if (!ok)
        throw N4M_ERR_NUMERICAL_FAILURE;
}

Vector basis(const Vector& qr, const Vector& tau, size_t m, size_t p) {
    Vector q(m * p);
    if (p) {
        for (size_t j = 0; j < p; ++j)
            q[j * p + j] = 1;
        check(n4m_apply_q_block(qr.data(), dim(m), dim(p), tau.data(), q.data(), dim(p)));
    }
    return q;
}

// Validate a PSD block, optionally including one new row. Try a positive
// factor first. For singular blocks check both support and the Schur bound
// in the eigenbasis without regularising any null direction.
void validate(Matrix kernel,
              size_t n,
              const size_t* ids,
              double scale,
              size_t& pivot,
              double& minimum,
              const double* cross = nullptr,
              const double* prior = nullptr,
              size_t rows = 0,
              size_t terms = 0) {
    Vector a(n * n);
    auto fill = [&]() {
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                a[i * n + j] = at(kernel, ids ? ids[i] : i, ids ? ids[j] : j) / scale;
    };
    fill();
    pivot = spd::factor(a.data(), n, n);
    double tol = count(n) * eps;
    Vector d;
    if (pivot != n) {
        fill();
        d.resize(n);
        check(spd::eigen(a.data(), n, d.data()));
        auto range = std::minmax_element(d.begin(), d.end());
        tol *= *range.second;
        minimum = *range.first * scale;
        require(*range.first >= -tol);
    }
    Vector v(n);
    for (size_t r = 0; r < rows; ++r) {
        double variance = prior[r * terms] / scale;
        require(std::isfinite(variance) && variance >= 0);
        const double* row = cross + r * terms * n;
        double used = 0;
        if (d.empty()) {
            for (size_t i = 0; i < n; ++i)
                v[i] = row[i] / scale;
            spd::solve(a.data(), n, n, v.data(), 1, 1, false);
            used = dot(v, v);
        } else {
            for (size_t j = 0; j < n; ++j) {
                double entry = 0;
                for (size_t i = 0; i < n; ++i)
                    entry += a[i * n + j] * (row[i] / scale);
                if (d[j] > tol)
                    used += entry * entry / d[j];
                else
                    require(std::abs(entry) <= 32 * tol * std::max(1., std::sqrt(variance)));
            }
        }
        require(used <= variance + 32 * tol * std::max(1., variance));
    }
}

struct Point {
    Vector t, root, r, beta, z, f, score, ai, projection, whitened;
    double likelihood = 0, quad = 0;
};

class Solver {
    const Data& data;
    const Options& options;
    Reduction& red;
    Report& report;
    const size_t a, m, p, k, df;
    Vector scale, work, eig, x, y;
    bool spectral() const {
        return report.route == Route::spectral;
    }
    double kernel(size_t h, size_t i, size_t j) const {
        return (at(data.kernels[h], red.observed[i], red.observed[j]) / scale[h]) * red.d[i]
               * red.d[j];
    }
    void independence();
    void whiten(const Point&, Vector&, size_t, bool) const;
    void rotate(Vector&, size_t, bool) const;
    void derivatives(Point&, const Vector&);
    Vector direction(const Point&);
    double gain(const Point&, const Point&) const;
    Vector scan();

public:
    Solver(const Data& in, const Options& opt, Result& result)
        : data(in),
          options(opt),
          red(result.reduced),
          report(result.report),
          a(red.d.size()),
          m(red.y.size()),
          p(red.design.rank),
          k(data.kernels.size() + 1),
          df(red.n - (options.reml ? p : 0)),
          scale(k, 1),
          x(red.x),
          y(red.y) {
    }
    void prepare();
    Point compute(const Vector& t, bool information);
    Point profile(double ratio);
    Point optimize();
    void finish(Point&, Result&);
};

// Compress the vectorised projected covariance derivatives by streamed QR.
// A Gram test loses the distinction between equal and nearly equal kernels.
void Solver::independence() {
    if (k == 1) {
        report.condition = 1;
        return;
    }
    Vector qr = x, tau(p);
    if (p)
        check(n4m_householder_qr(qr.data(), dim(m), dim(p), tau.data()));
    Vector q = basis(qr, tau, m, p), adjust((k - 1) * m * p);
    for (size_t h = 0; h + 1 < k && p; ++h) {
        // A = KQ - Q(Q'KQ)/2, so (I-QQ')K(I-QQ') = K-AQ'-QA'.
        double* b = adjust.data() + h * m * p;
        for (size_t i = 0; i < a; ++i)
            for (size_t j = 0; j < a; ++j) {
                double s = kernel(h, i, j);
                for (size_t l = 0; l < p; ++l)
                    b[i * p + l] += s * q[j * p + l];
            }
        Vector small(p * p);
        linalg::gemm(
            linalg::Trans_Yes, linalg::Trans_No, p, p, m, 1, q.data(), p, b, p, 0, small.data(), p);
        linalg::gemm(linalg::Trans_No,
                     linalg::Trans_No,
                     m,
                     p,
                     p,
                     -.5,
                     q.data(),
                     p,
                     small.data(),
                     p,
                     1,
                     b,
                     p);
    }
    const size_t panel = std::max(k, static_cast<size_t>(256));
    Vector block((panel + k) * k), t(k);
    size_t rows = k;
    auto fold = [&]() {
        check(n4m_householder_qr(block.data(), dim(rows), dim(k), t.data()));
        for (size_t j = 0; j < k; ++j)
            std::fill_n(block.data() + j * k, j, 0.);
        rows = k;
    };
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double* row = block.data() + rows * k;
            for (size_t h = 0; h < k; ++h) {
                double v = h == k - 1 ? (i == j ? 1. : 0.) : (i < a ? kernel(h, i, j) : 0.);
                for (size_t l = 0; l < p; ++l) {
                    if (h == k - 1)
                        v -= q[i * p + l] * q[j * p + l];
                    else
                        v -= adjust[(h * m + i) * p + l] * q[j * p + l]
                             + q[i * p + l] * adjust[(h * m + j) * p + l];
                }
                row[h] = i == j ? v : v * std::sqrt(2.);
            }
            if (++rows == panel + k)
                fold();
        }
    if (red.n > m) {
        std::fill_n(block.data() + rows * k, k, 0.);
        block[rows * k + k - 1] = std::sqrt(count(red.n - m));
        ++rows;
    }
    fold();
    Vector u(k * k), s(k), v(k * k);
    check(n4m_svd_compact(block.data(), dim(k), dim(k), u.data(), s.data(), v.data()));
    report.condition =
        s.back() > 0 ? s.front() / s.back() : std::numeric_limits<double>::infinity();
    report.weak_direction.assign(v.end() - dim(k), v.end());
    const double threshold = eps * count(red.n) * std::max(s.front(), std::sqrt(count(red.n)));
    if (s.back() <= threshold) {
        for (size_t h = 0; h < k; ++h) {
            double weight = 0;
            for (size_t j = 0; j < k; ++j)
                if (s[j] <= threshold)
                    weight += v[j * k + h] * v[j * k + h];
            if (weight > eps * count(k))
                report.confounded.push_back(h);
        }
        report.reason = Reason::confounded;
        throw N4M_ERR_INVALID_ARGUMENT;
    }
}

void Solver::rotate(Vector& b, size_t cols, bool transpose) const {
    if (!cols)
        return;
    Vector result(a * cols);
    linalg::gemm(transpose ? linalg::Trans_Yes : linalg::Trans_No,
                 linalg::Trans_No,
                 a,
                 cols,
                 a,
                 1,
                 work.data(),
                 a,
                 b.data(),
                 cols,
                 0,
                 result.data(),
                 cols);
    std::copy(result.begin(), result.end(), b.begin());
}

void Solver::prepare() {
    report.route = options.route == Route::automatic ? (k == 2 ? Route::spectral : Route::general)
                                                     : options.route;
    require(report.route == Route::general || (spectral() && k == 2));
    report.reason = Reason::kernel;
    const size_t g = data.entities;
    report.minimum_eigenvalue.resize(k - 1, std::numeric_limits<double>::quiet_NaN());
    for (size_t h = 0; h + 1 < k; ++h) {
        report.component = h;
        auto K = data.kernels[h];
        require(valid_view(K, g, g));
        double maxdiag = 0;
        for (size_t i = 0; i < g; ++i)
            maxdiag = std::max(maxdiag, at(K, i, i));
        require(maxdiag > 0);
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j <= i; ++j) {
                require(std::isfinite(at(K, i, j))
                        && std::abs(at(K, i, j) - at(K, j, i)) <= eps * count(g) * maxdiag);
            }
        long double trace = 0;
        for (size_t i = 0; i < a; ++i)
            trace += static_cast<long double>(at(K, red.observed[i], red.observed[i])) * red.d[i]
                     * red.d[i];
        scale[h] = static_cast<double>(trace / red.n);
        require(scale[h] > 0 && std::isfinite(scale[h]));
        if (!spectral() || a != g) {
            validate(K, g, nullptr, maxdiag, report.pivot, report.minimum_eigenvalue[h]);
        }
    }
    report.kernel_scales.assign(scale.begin(), scale.end() - 1);
    for (double d : scale) {
        double unit = red.response_scale * red.response_scale / d;
        numerical(unit > 0 && std::isfinite(unit));
        report.units.push_back(unit);
    }
    if (!options.ratio)
        independence();
    if (spectral()) {
        work.resize(a * a);
        for (size_t i = 0; i < a; ++i)
            for (size_t j = 0; j < a; ++j)
                work[i * a + j] = kernel(0, i, j);
        eig.resize(a);
        check(spd::eigen(work.data(), a, eig.data()));
        auto range = std::minmax_element(eig.begin(), eig.end());
        report.pivot = static_cast<size_t>(range.first - eig.begin());
        report.minimum_eigenvalue[0] = *range.first;
        double tol = eps * count(a) * (*range.second);
        require(*range.first >= -tol);
        for (double& d : eig)
            if (d <= tol)
                d = 0;
        rotate(x, p, true);
        rotate(y, 1, true);
    }
    report.reason = Reason::factor;
}

void Solver::whiten(const Point& pt, Vector& b, size_t cols, bool transpose) const {
    if (!cols)
        return;
    if (!spectral() && k > 1)
        spd::solve(work.data(), a, a, b.data(), cols, cols, transpose);
    for (size_t i = (spectral() || k == 1) ? 0 : a; i < m; ++i)
        for (size_t j = 0; j < cols; ++j)
            b[i * cols + j] /= pt.root[i < a ? i : a];
}

Point Solver::compute(const Vector& t, bool information) {
    Point pt;
    pt.t = t;
    double e = t.back();
    numerical(e > 0 && std::isfinite(e));
    pt.root.resize(a + 1, std::sqrt(e));
    if (spectral()) {
        for (size_t i = 0; i < a; ++i)
            pt.root[i] = std::sqrt(e + t[0] * eig[i]);
    } else if (k > 1) {
        work.resize(a * a);
        for (size_t i = 0; i < a; ++i)
            for (size_t j = 0; j <= i; ++j) {
                double s = i == j ? e : 0.;
                for (size_t h = 0; h + 1 < k; ++h)
                    s += t[h] * kernel(h, i, j);
                work[i * a + j] = s;
            }
        report.pivot = spd::factor(work.data(), a, a);
        numerical(report.pivot == a);
        for (size_t i = 0; i < a; ++i)
            pt.root[i] = work[i * a + i];
    }
    pt.r = x;
    pt.z = y;
    whiten(pt, pt.r, p, false);
    whiten(pt, pt.z, 1, false);
    Vector tau(p);
    if (p) {
        check(n4m_householder_qr(pt.r.data(), dim(m), dim(p), tau.data()));
        check(n4m_apply_qt(pt.r.data(), dim(m), dim(p), tau.data(), pt.z.data()));
        pt.beta.resize(p);
        check(n4m_back_solve_R(pt.r.data(), dim(m), dim(p), pt.z.data(), pt.beta.data()));
        std::fill_n(pt.z.data(), p, 0.);
    }
    pt.quad = dot(pt.z, pt.z);
    long double logdet = count(red.n - a) * std::log(e) - red.log_weight;
    for (size_t i = 0; i < a; ++i)
        logdet += 2 * std::log(pt.root[i]);
    if (options.reml) {
        logdet += 2 * red.log_design;
        for (size_t j = 0; j < p; ++j)
            logdet += 2 * std::log(std::abs(pt.r[j * p + j]));
    }
    pt.likelihood =
        -.5
        * static_cast<double>(
            count(df) * (std::log(2 * std::acos(-1.)) + 2 * std::log(red.response_scale)) + logdet
            + pt.quad);
    numerical(std::isfinite(pt.likelihood));
    if (p)
        check(n4m_apply_q(pt.r.data(), dim(m), dim(p), tau.data(), pt.z.data()));
    whiten(pt, pt.z, 1, true);
    if (information) {
        pt.projection = basis(pt.r, tau, m, p);
        whiten(pt, pt.projection, p, true);
        derivatives(pt, tau);
    }
    return pt;
}

void Solver::derivatives(Point& pt, const Vector& tau) {
    pt.f.resize(m * k);
    for (size_t i = 0; i < m; ++i) {
        pt.f[i * k + k - 1] = pt.z[i];
        if (i >= a)
            continue;
        if (spectral())
            pt.f[i * k] = eig[i] * pt.z[i];
        else
            for (size_t j = 0; j < a; ++j)
                for (size_t h = 0; h + 1 < k; ++h)
                    pt.f[i * k + h] += kernel(h, i, j) * pt.z[j];
    }
    // Project the whitened derivative columns orthogonally to the fixed
    // space. Keep them for the rank-revealing free step.
    pt.whitened = pt.f;
    whiten(pt, pt.whitened, k, false);
    Vector v(m);
    for (size_t h = 0; h < k; ++h) {
        for (size_t i = 0; i < m; ++i)
            v[i] = pt.whitened[i * k + h];
        if (p) {
            check(n4m_apply_qt(pt.r.data(), dim(m), dim(p), tau.data(), v.data()));
        }
        for (size_t i = 0; i < m; ++i)
            pt.whitened[i * k + h] = i < p ? 0 : v[i];
    }
    pt.ai.resize(k * k);
    linalg::gemm(linalg::Trans_Yes,
                 linalg::Trans_No,
                 k,
                 k,
                 m,
                 .5,
                 pt.whitened.data(),
                 k,
                 pt.whitened.data(),
                 k,
                 0,
                 pt.ai.data(),
                 k);
    if (!spectral() && k > 1)
        check(spd::inverse(work.data(), a, a));
    Vector trace(k - 1);
    trace.push_back(count(red.n - m) / pt.t.back());
    for (size_t i = 0; i < m; ++i) {
        const size_t start = (spectral() || i >= a || k == 1) ? i : 0;
        for (size_t j = start; j <= i; ++j) {
            double s = (spectral() || i >= a || k == 1) ? 1 / std::pow(pt.root[i < a ? i : a], 2)
                                                        : work[i * a + j];
            if (options.reml)
                for (size_t h = 0; h < p; ++h)
                    s -= pt.projection[i * p + h] * pt.projection[j * p + h];
            if (i == j)
                trace.back() += s;
            if (i < a) {
                if (spectral())
                    trace[0] += s * eig[i];
                else
                    for (size_t h = 0; h + 1 < k; ++h)
                        trace[h] += (i == j ? s : 2 * s) * kernel(h, i, j);
            }
        }
    }
    pt.score.resize(k);
    for (size_t h = 0; h < k; ++h) {
        long double s = 0;
        for (size_t i = 0; i < m; ++i)
            s += pt.z[i] * pt.f[i * k + h];
        pt.score[h] = .5 * (static_cast<double>(s) - trace[h]);
        numerical(std::isfinite(pt.score[h]) && std::isfinite(pt.ai[h * k + h]));
    }
}

Vector Solver::direction(const Point& pt) {
    std::vector<size_t> free;
    report.active.clear();
    report.projected_score = 0;
    for (size_t h = 0; h < k; ++h) {
        if (pt.t[h] == 0 && pt.score[h] <= 0) {
            report.active.push_back(h);
            continue;
        }
        free.push_back(h);
        report.projected_score =
            std::max(report.projected_score,
                     std::abs(pt.score[h]) * std::max(1., pt.t[h]) / count(red.n - p));
    }
    const size_t f = free.size(), r = std::min(f, m);
    Vector b(m * f), u(m * r), s(r), vt(r * f), step(k);
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < f; ++j)
            b[i * f + j] = pt.whitened[i * k + free[j]];
    check(n4m_svd_compact(b.data(), dim(m), dim(f), u.data(), s.data(), vt.data()));
    report.information_rank = 0;
    for (size_t i = 0; i < r; ++i) {
        double v = 0;
        for (size_t j = 0; j < f; ++j)
            v += vt[i * f + j] * pt.score[free[j]];
        if (s[i] > std::sqrt(eps * count(f)) * s[0]) {
            ++report.information_rank;
            v *= 2 / (s[i] * s[i]);
        } else
            v /= count(df);
        for (size_t j = 0; j < f; ++j)
            step[free[j]] += vt[i * f + j] * v;
    }
    // A constrained Newton direction can point outside the orthant even
    // when the one-sided score invites release. Use scaled ascent there.
    bool fallback = r < f;
    for (size_t j : free) {
        if (pt.t[j] == 0 && step[j] < 0)
            fallback = true;
        if (pt.ai[j * k + j] == 0 && pt.score[j] < 0)
            step[j] = -pt.t[j];
    }
    for (size_t j : free)
        if (j + 1 < k)
            step[j] = std::max(step[j], -pt.t[j]);
    if (fallback || dot(step, pt.score) <= 0) {
        for (size_t j : free)
            step[j] = pt.score[j] / std::max(pt.ai[j * k + j], count(df) * eps);
    }
    report.relative_step = 0;
    for (size_t j : free) {
        if (j + 1 < k)
            step[j] = std::max(step[j], -pt.t[j]);
        report.relative_step =
            std::max(report.relative_step, std::abs(step[j]) / std::max(1., pt.t[j]));
    }
    return step;
}

double Solver::gain(const Point& from, const Point& to) const {
    // Exact change of the profiled quadratic: z_old' (V_new-V_old) z_new.
    // Ratios of the factor diagonals remove all constant determinant terms.
    long double delta = 0;
    for (size_t h = 0; h < k; ++h) {
        long double v = 0;
        for (size_t i = 0; i < m; ++i)
            v += from.f[i * k + h] * to.z[i];
        delta += v * (to.t[h] - from.t[h]);
    }
    auto ratio = [](double old, double next) {
        return next < old * .5 ? std::log(next / old) : std::log1p((next - old) / old);
    };
    for (size_t i = 0; i < a; ++i)
        delta -= 2 * ratio(from.root[i], to.root[i]);
    delta -= count(red.n - a) * ratio(from.t.back(), to.t.back());
    if (options.reml)
        for (size_t j = 0; j < p; ++j)
            delta -= 2 * ratio(std::abs(from.r[j * p + j]), std::abs(to.r[j * p + j]));
    return .5 * static_cast<double>(delta);
}

Point Solver::profile(double ratio) {
    Point unit = compute({ratio, 1}, false);
    double e = unit.quad / count(df);
    numerical(e > 0 && std::isfinite(e));
    return compute({ratio * e, e}, true);
}

Vector Solver::scan() {
    // Profile the scale at fixed variance ratios. Include the exact null
    // model and bracket interior maxima before the joint AI polish.
    Point best;
    auto sample = [&](double ratio) {
        Point pt = profile(ratio);
        double slope = pt.score[0];
        if (best.t.empty() || gain(best, pt) > 0)
            best = std::move(pt);
        return slope;
    };
    double left = 0, slope = sample(0);
    for (int exponent = -24; exponent <= 44; exponent += 2) {
        double right = std::ldexp(1., exponent);
        double next = sample(right);
        if (slope > 0 && next <= 0) {
            double lo = left, hi = right;
            for (int j = 0; j < 16; ++j) {
                double mid = (lo + hi) * .5;
                if (sample(mid) > 0)
                    lo = mid;
                else
                    hi = mid;
            }
        }
        left = right;
        slope = next;
    }
    return best.t;
}

Point Solver::optimize() {
    Vector t = spectral() ? scan() : Vector(k, 1 / count(k));
    report.start = t;
    Point pt = compute(t, true);
    for (;;) {
        report.history.push_back(pt.likelihood);
        report.last = pt.t;
        Vector step = direction(pt);
        if (pt.t.back() <= eps * count(red.n) && pt.score.back() < 0) {
            report.reason = Reason::residual_boundary;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        if (report.projected_score < 1e-8 && report.relative_step < 1e-6)
            return pt;
        if (report.iterations >= options.max_iterations) {
            report.reason = Reason::budget;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        bool accepted = false;
        for (int cut = 0; cut < 40; ++cut) {
            Vector next = pt.t;
            for (size_t j = 0; j < k; ++j)
                next[j] += std::ldexp(step[j], -cut);
            if (next.back() > 0) {
                Point trial = compute(next, true);
                double increase = gain(pt, trial);
                if (std::abs(increase) <= 64 * eps * count(red.n)) {
                    // At roundoff use the local integral of the directional
                    // score. It has no subtraction of rounded log likelihoods.
                    increase = 0;
                    for (size_t j = 0; j < k; ++j)
                        increase += (next[j] - pt.t[j]) * (pt.score[j] + trial.score[j]) * .5;
                }
                if (increase > 0) {
                    pt = std::move(trial);
                    accepted = true;
                    break;
                }
            }
            ++report.cuts;
        }
        if (!accepted) {
            report.reason =
                step.back() <= -pt.t.back() ? Reason::residual_boundary : Reason::line_search;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        ++report.iterations;
    }
}

void Solver::finish(Point& pt, Result& result) {
    result.likelihood = pt.likelihood;
    result.score.resize(k);
    result.variance.resize(k);
    result.ai.resize(k * k);
    for (size_t h = 0; h < k; ++h) {
        result.variance[h] = pt.t[h] * report.units[h];
        result.score[h] = pt.score[h] / report.units[h];
        if (pt.t[h] > 0)
            result.free.push_back(h);
        for (size_t j = 0; j < k; ++j)
            result.ai[h * k + j] = pt.ai[h * k + j] / report.units[h] / report.units[j];
    }
    for (size_t h : result.free)
        for (size_t j : result.free)
            result.free_information.push_back(result.ai[h * k + j]);
    result.upper.assign(p * p, 0.);
    result.coefficients.resize(p);
    result.blue.resize(data.columns);
    long double shift = red.origin.back();
    for (size_t j = 0; j < p; ++j) {
        std::copy(
            pt.r.data() + j * p + j, pt.r.data() + (j + 1) * p, result.upper.data() + j * p + j);
        size_t h = red.design.order[j];
        result.coefficients[j] = red.offset[j] + red.response_scale * pt.beta[j];
        result.blue[h] = result.coefficients[j] / red.scale[h];
        shift -= static_cast<long double>(result.blue[h]) * red.origin[h];
    }
    if (red.intercept < data.columns) {
        auto h = red.intercept;
        result.blue[h] += static_cast<double>(shift) / red.constant;
    }
    if (spectral())
        rotate(pt.z, 1, false);
    result.dual.resize(a);
    for (size_t i = 0; i < a; ++i)
        result.dual[i] = pt.z[i] * red.d[i] / red.response_scale;
    result.blup.resize((k - 1) * data.entities);
    for (size_t h = 0; h + 1 < k; ++h)
        for (size_t i = 0; i < data.entities; ++i) {
            double sum = 0;
            for (size_t j = 0; j < a; ++j)
                sum += at(data.kernels[h], i, red.observed[j]) * result.dual[j];
            result.blup[h * data.entities + i] = result.variance[h] * sum;
        }
    for (const Vector* values :
         {&result.variance, &result.score, &result.ai, &result.blue, &result.blup, &result.dual})
        for (double v : *values)
            numerical(std::isfinite(v));
    result.precision = std::move(work);
    result.diagonal = std::move(pt.root);
    result.projection = std::move(pt.projection);
}

n4m_status_t run(const Data& data,
                 const Options& options,
                 const Vector* variance,
                 Result& out,
                 Reduction* prepared = nullptr) noexcept {
    Result result;
    auto& report = result.report;
    try {
        report.reason = Reason::input;
        auto& red = result.reduced;
        if (prepared)
            red = std::move(*prepared);
        auto st = prepared ? N4M_OK : reduce(data, red);
        report.rank = red.design.rank;
        report.rank_tolerance = red.design.tolerance;
        report.dropped = std::move(red.dropped);
        report.aliases.assign(red.design.order.begin() + dim(report.rank), red.design.order.end());
        if (st != N4M_OK) {
            if (red.n && red.n == report.rank)
                report.reason = Reason::saturated;
            if (st == N4M_ERR_NUMERICAL_FAILURE)
                report.reason = Reason::no_variation;
            throw st;
        }
        if (options.ratio)
            require(!variance && data.kernels.size() == 1 && *options.ratio >= 0
                    && std::isfinite(*options.ratio));
        Solver solver(data, options, result);
        solver.prepare();
        Point pt;
        if (options.ratio) {
            double ratio = *options.ratio * report.kernel_scales[0];
            numerical(std::isfinite(ratio));
            pt = solver.profile(ratio);
            report.history.push_back(pt.likelihood);
            report.start = report.last = pt.t;
            report.information_rank = 1;
            report.condition = 1;
            if (ratio == 0)
                report.active.push_back(0);
        } else if (variance) {
            report.reason = Reason::input;
            require(variance->size() == report.units.size() && variance->back() > 0);
            Vector t = *variance;
            for (size_t h = 0; h < t.size(); ++h) {
                require(std::isfinite(t[h]) && t[h] >= 0);
                t[h] /= report.units[h];
                if (t[h] == 0)
                    report.active.push_back(h);
            }
            report.reason = Reason::factor;
            pt = solver.compute(t, true);
            report.history.push_back(pt.likelihood);
            report.last = t;
        } else
            pt = solver.optimize();
        solver.finish(pt, result);
        if (options.ratio) {
            double r = *options.ratio;
            const auto& ai = result.ai;
            result.free = {1};
            result.free_information = {r * (ai[0] * r + ai[1]) + ai[2] * r + ai[3]};
            numerical(std::isfinite(result.free_information[0]));
        }
        report.reason = Reason::none;
        report.status = N4M_OK;
        out = std::move(result);
        return N4M_OK;
    } catch (n4m_status_t st) {
        report.status = st;
    } catch (const std::bad_alloc&) {
        report.reason = Reason::memory;
        report.status = N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        report.status = N4M_ERR_INTERNAL;
    }
    out = {};
    out.report = std::move(report);
    return out.report.status;
}
}  // namespace

n4m_status_t fit(const Data& data, const Options& options, Result& out) noexcept {
    return run(data, options, nullptr, out);
}
n4m_status_t
evaluate(const Data& data, const Options& options, const Vector& variance, Result& out) noexcept {
    return run(data, options, &variance, out);
}

n4m_status_t fit_reduced(const Data& data,
                         Reduction&& reduced,
                         const Options& options,
                         const Vector* variance,
                         Result& out) noexcept {
    return run(data, options, variance, out, &reduced);
}

double fixed_mean(const Result& model, const double* fixed, Vector& v) {
    const auto& red = model.reduced;
    size_t p = red.design.rank, c = red.origin.size() - 1;
    v.assign(p, 0.);
    double mean = 0;
    double intercept = red.intercept < c ? fixed[red.intercept] / red.constant : 0;
    mean = intercept * red.origin[c];
    Vector l(c), estimable(p);
    for (size_t j = 0; j < c; ++j) {
        require(std::isfinite(fixed[j]));
        l[j] = (fixed[j] - intercept * red.origin[j]) / red.scale[j];
    }
    // Test the discarded columns against the training row space, then
    // transform the estimable row by the fitted triangular solve.
    for (size_t j = 0; j < p; ++j) {
        size_t h = red.design.order[j];
        mean += l[h] * model.coefficients[j];
        double s = l[h] * red.design.scales[h], t = l[h];
        for (size_t i = 0; i < j; ++i) {
            s -= estimable[i] * red.design.rows[i * c + h];
            t -= v[i] * model.upper[i * p + j];
        }
        estimable[j] = s / red.design.rows[j * c + h];
        v[j] = t / model.upper[j * p + j];
    }
    for (size_t h : model.report.aliases) {
        double s = l[h], bound = std::abs(s);
        for (size_t i = 0; i < p; ++i) {
            double t = estimable[i] * red.design.rows[i * c + h];
            s -= t;
            bound += std::abs(t);
        }
        require(std::abs(s) <= 32 * eps * count(red.n) * std::max(1., bound));
    }
    return mean;
}

namespace {
Prediction
predict_row(const Result& model, const double* fixed, const double* cross, const double* prior) {
    const auto& red = model.reduced;
    size_t a = red.d.size(), p = red.design.rank, k = model.variance.size() - 1;
    Prediction pred;
    Vector v;
    pred.mean = fixed_mean(model, fixed, v);
    Vector h(a);
    double total = 0;
    for (size_t j = 0; j < k; ++j) {
        const double* row = cross + j * a;
        double contribution = 0;
        for (size_t i = 0; i < a; ++i) {
            double cov = model.variance[j] * row[i];
            contribution += cov * model.dual[i];
            h[i] += cov * red.d[i] / red.response_scale / red.response_scale;
        }
        total += model.variance[j] * prior[j];
        pred.terms.push_back(contribution);
        pred.mean += contribution;
    }
    double explained = 0;
    if (model.report.route == Route::spectral) {
        Vector rotated(a);
        linalg::gemm(linalg::Trans_Yes,
                     linalg::Trans_No,
                     a,
                     1,
                     a,
                     1,
                     model.precision.data(),
                     a,
                     h.data(),
                     1,
                     0,
                     rotated.data(),
                     1);
        h.swap(rotated);
        for (size_t i = 0; i < a; ++i)
            explained += std::pow(h[i] / model.diagonal[i], 2);
    } else if (k) {
        for (size_t i = 0; i < a; ++i)
            for (size_t j = 0; j <= i; ++j)
                explained += (i == j ? 1 : 2) * h[i] * h[j] * model.precision[i * a + j];
    }
    for (size_t j = 0; j < p; ++j)
        for (size_t i = 0; i < a; ++i)
            v[j] -= model.projection[i * p + j] * h[i];
    pred.pev = total + red.response_scale * red.response_scale * (dot(v, v) - explained);
    numerical(std::isfinite(pred.mean) && std::isfinite(pred.pev)
              && pred.pev >= -64 * eps * count(a) * total);
    pred.pev = std::max(0., pred.pev);
    return pred;
}
}  // namespace

n4m_status_t predict(const Data& data,
                     const Result& model,
                     size_t rows,
                     const Vector& fixed,
                     const Vector& cross,
                     const Vector& prior,
                     std::vector<Prediction>& out) noexcept {
    try {
        if (model.report.status != N4M_OK)
            return N4M_ERR_NOT_FITTED;
        const auto& red = model.reduced;
        size_t a = red.d.size(), c = red.origin.size() - 1, k = model.variance.size() - 1;
        require(rows > 0 && k == data.kernels.size() && data.entities >= a
                && red.observed.back() < data.entities);
        require(rows <= SIZE_MAX / std::max({size_t(1), c, k * a}) && fixed.size() == rows * c
                && prior.size() == rows * k && cross.size() == rows * k * a);
        // Certify each block once per batch, even for thousands of targets.
        for (size_t j = 0; j < k; ++j) {
            require(valid_view(data.kernels[j], data.entities, data.entities));
            double scale = 0, minimum = 0;
            for (size_t i = 0; i < a; ++i)
                scale = std::max(scale, at(data.kernels[j], red.observed[i], red.observed[i]));
            size_t pivot = 0;
            validate(data.kernels[j],
                     a,
                     red.observed.data(),
                     scale,
                     pivot,
                     minimum,
                     cross.data() + j * a,
                     prior.data() + j,
                     rows,
                     k);
        }
        std::vector<Prediction> batch;
        batch.reserve(rows);
        for (size_t i = 0; i < rows; ++i)
            batch.push_back(predict_row(model,
                                        c ? fixed.data() + i * c : nullptr,
                                        k ? cross.data() + i * k * a : nullptr,
                                        k ? prior.data() + i * k : nullptr));
        out = std::move(batch);
        return N4M_OK;
    } catch (n4m_status_t st) {
        return st;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}
}  // namespace n4m::core::mixed
