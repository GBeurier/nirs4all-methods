// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "approximate.hpp"

#include <limits>
#include <numeric>
#include <random>
#ifdef N4M_USE_OPENMP
#    include <omp.h>
#endif

#include "core/common/linalg.h"
#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "core/genomic/internal.hpp"

namespace n4m::core::mixed {
namespace {
using genomic::area;
using genomic::check;
using genomic::number;
using genomic::require;
using linalg::gemm;
using linalg::Trans_No;
using linalg::Trans_Yes;
constexpr double eps = std::numeric_limits<double>::epsilon();
int64_t dim(size_t i) {
    return static_cast<int64_t>(i);
}
void numerical(bool ok) {
    if (!ok)
        throw N4M_ERR_NUMERICAL_FAILURE;
}
double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

// Rows of a tile follow marker order, so a packed column is read once,
// contiguously. The fast path uses exactly the same four coded values.
class Panel {
    const genomic::Calls& calls;
    const std::vector<genomic::Coding>& terms;
    const Reduction& red;
    Approximation& info;
    size_t g;
    bool contiguous;
    void decode(const genomic::Coding& c, size_t j, double* dest) const {
        if (contiguous && calls.packed) {
            double code[] = {c.code(0, j), c.code(1, j), c.code(2, j), 0};
            const auto* src = calls.packed + c.markers[j] * ((calls.samples + 3) / 4);
            size_t i = 0;
            for (; i + 4 <= g; i += 4) {
                unsigned b = src[i / 4];
                dest[i] = code[b & 3];
                dest[i + 1] = code[(b >> 2) & 3];
                dest[i + 2] = code[(b >> 4) & 3];
                dest[i + 3] = code[b >> 6];
            }
            for (; i < g; ++i)
                dest[i] = code[(src[i / 4] >> (2 * (i % 4))) & 3];
        } else {
            for (size_t i = 0; i < g; ++i)
                dest[i] = c.code(calls(c.rows[i], c.markers[j]), j);
        }
    }

public:
    std::vector<Vector> diagonal;
    Panel(const genomic::Calls& ref,
          const std::vector<genomic::Coding>& codes,
          const Reduction& r,
          Approximation& a)
        : calls(ref),
          terms(codes),
          red(r),
          info(a),
          g(r.d.size()),
          contiguous(true),
          diagonal(terms.size()) {
        for (size_t i = 0; i < g; ++i)
            contiguous &= terms[0].rows[i] == i;
    }

    // DMM'D/c times the first g rows of v, with zero within-plot block.
    // The final multiply can export the marker coefficients at no extra pass.
    Vector product(size_t h, const Vector& v, size_t b, Vector* effects = nullptr) {
        ++info.marker_passes;
        const auto& c = terms[h];
        const size_t m = c.markers.size();
        bool first = diagonal[h].empty();
        if (first)
            diagonal[h].resize(g);
        Vector rhs(area(g, b)), out(v.size());
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j < b; ++j)
                rhs[i * b + j] = red.d[i] * v[i * b + j];
        if (effects)
            effects->resize(m);
        // Reuse the decoded tile in both multiplications while it is hot.
        const size_t width =
            std::min({genomic::block_size, m, std::max(size_t(8), size_t(131072) / g)});
        size_t jobs = 1;
#ifdef N4M_USE_OPENMP
        if (m > 1000000 / g && !omp_in_parallel())
            jobs = std::min(m / width, static_cast<size_t>(omp_get_max_threads()));
#endif
        std::vector<Vector> sums(jobs - 1), norms(jobs - 1);
        std::vector<n4m_status_t> status(jobs);
        // Each job owns a disjoint range of markers. Sum in range order.
#ifdef N4M_USE_OPENMP
#    pragma omp parallel for schedule(static) if (jobs > 1) num_threads(jobs)
#endif
        for (int task = 0; task < static_cast<int>(jobs); ++task) {
            size_t job = static_cast<size_t>(task);
            status[job] = genomic::guarded([&] {
                Vector& sum = job ? sums[job - 1] : out;
                Vector& norm = job ? norms[job - 1] : diagonal[h];
                if (job) {
                    sum.resize(v.size());
                    if (first)
                        norm.resize(g);
                }
                Vector tile(area(width, g)), tmp(area(width, b));
                const size_t end = m * (job + 1) / jobs;
                for (size_t start = m * job / jobs; start < end; start += width) {
                    size_t w = std::min(end - start, width);
                    for (size_t j = 0; j < w; ++j) {
                        double* row = tile.data() + j * g;
                        decode(c, start + j, row);
                        if (first)
                            for (size_t i = 0; i < g; ++i)
                                norm[i] += row[i] * row[i];
                    }
                    gemm(Trans_No,
                         Trans_No,
                         w,
                         b,
                         g,
                         1 / c.denominator,
                         tile.data(),
                         g,
                         rhs.data(),
                         b,
                         0,
                         tmp.data(),
                         b);
                    gemm(Trans_Yes,
                         Trans_No,
                         g,
                         b,
                         w,
                         1,
                         tile.data(),
                         g,
                         tmp.data(),
                         b,
                         1,
                         sum.data(),
                         b);
                    if (effects)
                        std::copy_n(tmp.data(), w, effects->data() + start);
                }
            });
        }
        for (auto st : status)
            check(st);
        for (size_t j = 0; j < sums.size(); ++j) {
            if (first)
                for (size_t i = 0; i < g; ++i)
                    diagonal[h][i] += norms[j][i];
            for (size_t i = 0; i < v.size(); ++i)
                out[i] += sums[j][i];
        }
        for (size_t i = 0; i < g; ++i) {
            if (first)
                diagonal[h][i] *= red.d[i] * red.d[i] / c.denominator;
            for (size_t j = 0; j < b; ++j)
                out[i * b + j] *= red.d[i];
        }
        return out;
    }
    Vector apply(const Vector& t, const Vector& v, size_t b) {
        Vector out(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            out[i] = t.back() * v[i];
        for (size_t h = 0; h < terms.size(); ++h) {
            if (!t[h])
                continue;
            auto col = product(h, v, b);
            for (size_t i = 0; i < v.size(); ++i)
                out[i] += t[h] * col[i];
        }
        return out;
    }
};

// X = QR. Projecting on the orthogonal complement of Q leaves the
// restricted determinant plus 2 log |R|. No complement matrix is stored.
struct Design {
    size_t n, p;
    Vector qr, tau, q;
    double constant;
    explicit Design(const Reduction& r)
        : n(r.y.size()),
          p(r.design.rank),
          qr(r.x),
          tau(p),
          q(qr.size()),
          constant(2 * r.log_design - r.log_weight
                   + number(r.n - p)
                         * (std::log(2 * std::acos(-1.)) + 2 * std::log(r.response_scale))) {
        if (!p)
            return;
        check(n4m_householder_qr(qr.data(), dim(n), dim(p), tau.data()));
        for (size_t i = 0; i < p; ++i) {
            q[i * p + i] = 1;
            constant += 2 * std::log(std::abs(qr[i * p + i]));
        }
        expand(q, p);
    }
    void expand(Vector& v, size_t b) const {
        if (p)
            check(n4m_apply_q_block(qr.data(), dim(n), dim(p), tau.data(), v.data(), dim(b)));
    }
    void project(Vector& v, size_t b) const {
        if (!p)
            return;
        Vector tmp(area(p, b));
        gemm(Trans_Yes, Trans_No, p, b, n, 1, q.data(), p, v.data(), b, 0, tmp.data(), b);
        gemm(Trans_No, Trans_No, n, b, p, -1, q.data(), p, tmp.data(), b, 1, v.data(), b);
    }
};

// Block CG in A-conjugate directions. Drop dependent directions, never
// perturb a Gram pivot. Whitened block increments are folded into a QR
// for GLS instead of forming normal equations from the original design.
void fold(Vector& upper, Vector& rows, size_t b) {
    for (size_t r = 0; r < rows.size(); r += b)
        for (size_t j = 0; j < b; ++j) {
            double x = upper[j * b + j], y = rows[r + j];
            if (!y)
                continue;
            double norm = std::hypot(x, y), c = x / norm, s = y / norm;
            for (size_t h = j; h < b; ++h) {
                double a = upper[j * b + h], v = rows[r + h];
                upper[j * b + h] = c * a + s * v;
                rows[r + h] = c * v - s * a;
            }
        }
}
size_t orthogonalize(Vector& w, size_t n, size_t b) {
    size_t k = 0;
    for (size_t j = 0; j < b; ++j) {
        double norm = 0;
        for (size_t i = 0; i < n; ++i)
            norm += w[i * b + j] * w[i * b + j];
        for (int pass = 0; pass < 2; ++pass)
            for (size_t h = 0; h < k; ++h) {
                double a = 0;
                for (size_t i = 0; i < n; ++i)
                    a += w[i * b + h] * w[i * b + j];
                for (size_t i = 0; i < n; ++i)
                    w[i * b + j] -= a * w[i * b + h];
            }
        double s = 0;
        for (size_t i = 0; i < n; ++i)
            s += w[i * b + j] * w[i * b + j];
        if (std::sqrt(s) <= eps * number(n) * std::sqrt(norm))
            continue;
        double scale = 1 / std::sqrt(s);
        for (size_t i = 0; i < n; ++i)
            w[i * b + k] = w[i * b + j] * scale;
        ++k;
    }
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < k; ++j)
            w[i * k + j] = w[i * b + j];
    w.resize(n * k);
    return k;
}

void solve(Panel& panel,
           const Vector& t,
           const Design& x,
           const ApproximateOptions& opt,
           Result& result,
           Approximation& info) {
    auto& r = result.reduced;
    const size_t n = x.n, p = x.p, b = p + 1, g = r.d.size();
    Vector rhs(area(n, b)), diag(n, t.back()), upper(area(b, b));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j)
            rhs[i * b + j] = x.q[i * p + j];
        rhs[i * b + p] = r.y[i];
    }
    for (size_t h = 0; h + 1 < t.size(); ++h)
        for (size_t i = 0; i < g; ++i)
            diag[i] += t[h] * panel.diagonal[h][i];
    Vector u(rhs.size()), rem = rhs, prev, aprev, gram;
    auto errors = [&](const Vector& v) {
        Vector norms(b);
        for (size_t i = 0; i < v.size(); ++i)
            norms[i % b] += v[i] * v[i];
        norms.back() /= number(r.n - p);
        for (double& d : norms) {
            d = std::sqrt(d);
            numerical(std::isfinite(d));
        }
        return norms;
    };
    auto measure = [&] {
        rem = panel.apply(t, u, b);
        for (size_t i = 0; i < rem.size(); ++i)
            rem[i] = rhs[i] - rem[i];
        info.residuals = errors(rem);
    };
    size_t k = 0;
    info.failure = Failure::cg_breakdown;
    for (;;) {
        auto estimated = errors(rem);
        bool budget = info.cg_iterations == opt.max_iter;
        if (budget || *std::max_element(estimated.begin(), estimated.end()) <= opt.solver_tol) {
            measure();
            if (*std::max_element(info.residuals.begin(), info.residuals.end()) <= opt.solver_tol)
                break;
            if (budget) {
                info.failure = Failure::cg_limit;
                throw N4M_ERR_CONVERGENCE_FAILED;
            }
            k = 0;  // restart from the measured residual after loss of conjugacy
        }
        Vector w = rem;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < b; ++j)
                w[i * b + j] /= diag[i];
        if (k) {
            Vector c(k * b);
            gemm(Trans_Yes, Trans_No, k, b, n, 1, aprev.data(), k, w.data(), b, 0, c.data(), b);
            spd::solve(gram.data(), k, k, c.data(), b, b, false);
            spd::solve(gram.data(), k, k, c.data(), b, b, true);
            gemm(Trans_No, Trans_No, n, b, k, -1, prev.data(), k, c.data(), b, 1, w.data(), b);
        }
        k = orthogonalize(w, n, b);
        if (!k) {
            measure();
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        prev = std::move(w);
        aprev = panel.apply(t, prev, k);
        gram.resize(k * k);
        gemm(Trans_Yes, Trans_No, k, k, n, 1, prev.data(), k, aprev.data(), k, 0, gram.data(), k);
        if (spd::factor(gram.data(), k, k) != k) {
            measure();
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        Vector c(k * b);
        gemm(Trans_Yes, Trans_No, k, b, n, 1, prev.data(), k, rem.data(), b, 0, c.data(), b);
        spd::solve(gram.data(), k, k, c.data(), b, b, false);
        auto rows = c;
        fold(upper, rows, b);
        spd::solve(gram.data(), k, k, c.data(), b, b, true);
        gemm(Trans_No, Trans_No, n, b, k, 1, prev.data(), k, c.data(), b, 1, u.data(), b);
        gemm(Trans_No, Trans_No, n, b, k, -1, aprev.data(), k, c.data(), b, 1, rem.data(), b);
        ++info.cg_iterations;
    }
    info.failure = Failure::none;
    Vector beta(p), work(p);
    for (size_t j = p; j-- > 0;) {
        double v = upper[j * b + p];
        for (size_t l = j + 1; l < p; ++l)
            v -= upper[j * b + l] * work[l];
        work[j] = v / upper[j * b + j];
    }
    if (p)
        check(n4m_back_solve_R(x.qr.data(), dim(n), dim(p), work.data(), beta.data()));
    result.upper.assign(p * p, 0);
    result.coefficients.resize(p);
    result.blue.resize(r.origin.size() - 1);
    long double shift = r.origin.back();
    for (size_t j = 0; j < p; ++j) {
        // Compose the whitened QR of Q with the original QR of X.
        for (size_t l = j; l < p; ++l)
            for (size_t col = l; col < p; ++col)
                result.upper[j * p + col] += upper[j * b + l] * x.qr[l * p + col];
        size_t h = r.design.order[j];
        result.coefficients[j] = r.offset[j] + r.response_scale * beta[j];
        result.blue[h] = result.coefficients[j] / r.scale[h];
        shift -= static_cast<long double>(result.blue[h]) * r.origin[h];
    }
    if (r.intercept < result.blue.size())
        result.blue[r.intercept] += static_cast<double>(shift) / r.constant;
    result.dual.resize(g);
    Vector z(g);
    for (size_t i = 0; i < g; ++i) {
        double v = u[i * b + p];
        for (size_t j = 0; j < p; ++j)
            v -= u[i * b + j] * work[j];
        z[i] = v / r.response_scale;
        result.dual[i] = z[i] * r.d[i];
    }
    info.effects.resize(t.size() - 1);
    for (size_t h = 0; h + 1 < t.size(); ++h) {
        auto v = panel.product(h, z, 1, &info.effects[h]);
        for (double& a : info.effects[h]) {
            a *= result.variance[h];
            numerical(std::isfinite(a));
        }
        for (size_t i = 0; i < g; ++i)
            result.blup.push_back(result.variance[h] * v[i] / r.d[i]);
    }
    for (const auto* v : {&result.blue, &result.dual, &result.blup})
        for (double a : *v)
            numerical(std::isfinite(a));
}

// Stochastic Lanczos quadrature (Ubaru, Chen & Saad 2017). Each column
// has its own tridiagonal. The zeroth column integrates the response
// quadratic. Shifts and scales reuse the same nodes (Border & Becker 2019).
struct Rule {
    Vector alpha, beta, nodes, weights;
    double residual(double shift) const {
        double pivot = 0, rho = 1;
        for (size_t j = 0; j < alpha.size(); ++j) {
            pivot = alpha[j] + shift - (j ? beta[j - 1] * beta[j - 1] / pivot : 0);
            numerical(pivot > 0);
            rho *= beta[j] / pivot;
        }
        return rho;
    }
    void diagonalize() {
        size_t n = alpha.size();
        Vector tri(area(n, n));
        for (size_t i = 0; i < n; ++i) {
            tri[i * n + i] = alpha[i];
            if (i)
                tri[i * n + i - 1] = tri[(i - 1) * n + i] = beta[i - 1];
        }
        nodes.resize(n);
        check(spd::eigen(tri.data(), n, nodes.data()));
        double scale = *std::max_element(alpha.begin(), alpha.end());
        weights.resize(n);
        for (size_t i = 0; i < n; ++i) {
            weights[i] = tri[i] * tri[i];
            // The marker operator is a sum of Gram products. Only null
            // directions displaced by roundoff can have negative nodes.
            numerical(nodes[i] >= -128 * eps * number(n) * scale);
            nodes[i] = std::max(0., nodes[i]);
        }
    }
};
using Rules = std::vector<Rule>;
struct Point {
    Vector t, samples, score, curvature, per_probe;
    double loss = 0;
};
double standard_error(const Vector& v, size_t offset = 0, size_t stride = 1) {
    double sum = 0, squares = 0;
    for (size_t j = offset; j < v.size(); j += stride)
        sum += v[j];
    double n = number(v.size() / stride);
    for (size_t j = offset; j < v.size(); j += stride) {
        double d = v[j] - sum / n;
        squares += d * d;
    }
    return std::sqrt(squares / (n * (n - 1)));
}

class Criterion {
    Panel& panel;
    const Design& x;
    Report& report;
    const ApproximateOptions& opt;
    Approximation& info;
    size_t b, k;
    double df, retained, omitted;
    Vector start;
    Rules cached;
    // The error in an inverse quadratic is bounded by the squared
    // residual divided by the shift. Tighten this for score differences.
    double tolerance() const {
        return std::min(k == 2 ? 1e-5 : 1e-7, std::sqrt(opt.solver_tol) * .05);
    }
    Vector physical(const Vector& t) const {
        Vector weights = t;
        for (size_t j = 0; j + 1 < k; ++j)
            weights[j] /= report.kernel_scales[j];
        return weights;
    }

    Rules lanczos(const Vector& t, Vector first = {}) {
        Rules rules(b);
        Vector weights = physical(t);
        const double shift = weights.back();
        weights.back() = 0;
        Vector v = start, previous(v.size());
        for (size_t step = 0;; ++step) {
            if (step == opt.max_iter) {
                info.failure = Failure::lanczos_limit;
                throw N4M_ERR_CONVERGENCE_FAILED;
            }
            info.lanczos_steps = std::max(info.lanczos_steps, step + 1);
            Vector w;
            if (!step && !first.empty())
                w = std::move(first);
            else {
                w = panel.apply(weights, v, b);
                x.project(w, b);
            }
            bool done = true;
            for (size_t j = 0; j < b; ++j) {
                auto& rule = rules[j];
                if (!rule.nodes.empty())
                    continue;
                double alpha = 0, beta = 0;
                for (size_t i = j; i < v.size(); i += b) {
                    if (step)
                        w[i] -= rule.beta.back() * previous[i];
                    alpha += v[i] * w[i];
                }
                for (size_t i = j; i < v.size(); i += b) {
                    w[i] -= alpha * v[i];
                    beta += w[i] * w[i];
                }
                beta = std::sqrt(beta);
                numerical(std::isfinite(alpha) && std::isfinite(beta));
                rule.alpha.push_back(alpha);
                rule.beta.push_back(beta);
                if (rule.residual(shift) <= tolerance() * std::sqrt(std::min(1., shift))) {
                    rule.diagonalize();
                    for (size_t i = j; i < v.size(); i += b)
                        w[i] = 0;
                } else {
                    done = false;
                    for (size_t i = j; i < v.size(); i += b)
                        w[i] /= beta;
                }
            }
            if (done)
                return rules;
            previous.swap(v);
            v.swap(w);
        }
    }

    // Negative restricted log likelihood, excluding the fixed constant.
    // Use the same Hutchinson signs at every point, including differencing
    // stencils. The omitted within contrasts have known eigenvalue e.
    Point evaluate(const Vector& t, bool derivatives) {
        Rules local;
        if (k > 2)
            local = lanczos(t);
        const auto& rules = k == 2 ? cached : local;
        Point pt;
        pt.t = t;
        pt.samples.resize(b - 1);
        pt.score.resize(k);
        pt.curvature.resize(k * k);
        pt.per_probe.resize((b - 1) * k);
        const size_t last = k - 1;
        const double e = t.back();
        double quad = 0;
        for (size_t j = 0; j < b; ++j) {
            auto& rule = rules[j];
            double val = 0;
            for (size_t h = 0; h < rule.nodes.size(); ++h) {
                double d = rule.nodes[h], a = (k == 2 ? t[0] * d : d) + e;
                double weight = .5 * rule.weights[h] * (j ? retained : df);
                val += weight * (j ? std::log(a) : 1 / a);
                if (!derivatives)
                    continue;
                double slope = weight * (j ? 1 / a : -1 / (a * a));
                double second = slope * (j ? -1 : -2) / a;
                for (size_t l = k == 2 ? 0 : last; l < k; ++l) {
                    double dl = l == last ? 1 : d;
                    if (j)
                        pt.per_probe[(j - 1) * k + l] += slope * dl;
                    else
                        pt.score[l] += slope * dl;
                    for (size_t f = k == 2 ? 0 : last; f < k; ++f)
                        pt.curvature[l * k + f] +=
                            second * dl * (f == last ? 1 : d) / (j ? number(b - 1) : 1.);
                }
            }
            if (j)
                pt.samples[j - 1] = val + quad;
            else
                quad = val + .5 * omitted * std::log(e);
        }
        pt.loss = std::accumulate(pt.samples.begin(), pt.samples.end(), 0.) / number(b - 1);
        numerical(std::isfinite(pt.loss));
        if (derivatives) {
            pt.score.back() += .5 * omitted / e;
            pt.curvature.back() -= .5 * omitted / (e * e);
            for (size_t j = 0; j < pt.per_probe.size(); ++j)
                pt.score[j % k] += pt.per_probe[j] / number(b - 1);
        }
        return pt;
    }

public:
    Criterion(Panel& a,
              const Design& design,
              Result& fit,
              const ApproximateOptions& options,
              Approximation& stats,
              size_t count)
        : panel(a),
          x(design),
          report(fit.report),
          opt(options),
          info(stats),
          b(opt.n_probes + 1),
          k(count + 1),
          df(number(fit.reduced.n - x.p)),
          retained(number(x.n - x.p)),
          omitted(df - retained),
          start(area(x.n, b)) {
        auto& r = fit.reduced;
        std::mt19937_64 rng(opt.random_state);
        for (size_t i = x.p; i < x.n; ++i)
            for (size_t j = 1; j < b; ++j)
                start[i * b + j] = (rng() & 1 ? 1. : -1.) / std::sqrt(retained);
        x.expand(start, b);
        for (size_t i = 0; i < x.n; ++i)
            start[i * b] = r.y[i] / std::sqrt(df);

        // A projected random sketch identifies linear dependencies without
        // vectorising any covariance. Include the omitted residual block.
        const size_t samples = std::min(b, size_t(5)), rows = x.n * samples + 1;
        Vector sketch(area(rows, k)), first;
        for (size_t j = 0; j < k; ++j) {
            Vector col;
            double scale = 1;
            if (j + 1 < k) {
                col = panel.product(j, start, b);
                x.project(col, b);
                auto& diag = panel.diagonal[j];
                scale = std::accumulate(diag.begin(), diag.end(), 0.) / number(r.n);
                numerical(scale > 0 && std::isfinite(scale));
                report.kernel_scales.push_back(scale);
                for (double& v : col)
                    v /= scale;
            } else {
                col = start;
                sketch.back() = std::sqrt(omitted * number(samples) / retained);
            }
            report.units.push_back(r.response_scale * r.response_scale / scale);
            numerical(report.units.back() > 0 && std::isfinite(report.units.back()));
            for (size_t i = 0; i < x.n; ++i)
                for (size_t l = 0; l < samples; ++l)
                    sketch[(i * samples + l) * k + j] = col[i * b + l];
            if (k == 2 && !j)
                first = std::move(col);
        }
        RankQR qr;
        Vector norms(k, std::sqrt(number(samples)));
        check(rank_qr(sketch.data(), rows, k, r.n, norms.data(), qr));
        if (qr.rank < k) {
            report.reason = Reason::confounded;
            report.confounded.assign(qr.order.begin() + dim(qr.rank), qr.order.end());
            throw N4M_ERR_INVALID_ARGUMENT;
        }
        if (k == 2)
            cached = lanczos({1., 1.}, std::move(first));
    }

    bool refine(const Vector& t) {
        if (k != 2 || !t[0])
            return false;
        double shift = t[1] / t[0];
        for (const auto& rule : cached)
            if (rule.residual(shift) > tolerance() * std::sqrt(std::min(1., shift))) {
                cached = lanczos({1., shift * .2});
                return true;
            }
        return false;
    }

    Point operator()(const Vector& t, bool derivatives = true) {
        Point pt = evaluate(t, derivatives);
        if (!derivatives || k == 2)
            return pt;
        // For noncommuting kernels z' A^-1 K z is not the derivative
        // of z' log(A) z. Differentiate the common-probe objective itself.
        // Shift derivatives remain analytic. Use inward stencils at zero.
        const size_t m = k - 1;
        Vector steps(m);
        Vector forward(m);
        for (size_t j = 0; j < m; ++j) {
            double h = 2e-4 * (t[j] + t.back() / std::sqrt(df));
            steps[j] = h;
            auto next = t;
            next[j] += h;
            const auto a = evaluate(next, true);
            forward[j] = a.loss;
            bool edge = t[j] < h;
            next[j] = t[j] + (edge ? 2 : -1) * h;
            const auto c = evaluate(next, true);
            auto diff = [&](double v, double upper, double other) {
                return (edge ? 4 * (upper - v) - (other - v) : upper - other) / (2 * h);
            };
            pt.score[j] = diff(pt.loss, a.loss, c.loss);
            pt.curvature[j * k + j] =
                ((c.loss - pt.loss) + (edge ? -2 : 1) * (a.loss - pt.loss)) / (h * h);
            pt.curvature[j * k + m] = pt.curvature[m * k + j] =
                diff(pt.score[m], a.score[m], c.score[m]);
            for (size_t z = 0; z < b - 1; ++z)
                pt.per_probe[z * k + j] = diff(pt.samples[z], a.samples[z], c.samples[z]);
            for (size_t l = 0; l < j; ++l) {
                next = t;
                next[j] += h;
                next[l] += steps[l];
                double cross = (evaluate(next, false).loss - a.loss) - (forward[l] - pt.loss);
                pt.curvature[j * k + l] = pt.curvature[l * k + j] = cross / (h * steps[l]);
            }
        }
        return pt;
    }
};

Vector direction(const Point& pt, const std::vector<size_t>& free, Vector& lower) {
    size_t n = free.size(), k = pt.t.size();
    lower.resize(n * n);
    Vector v(n), step(k);
    for (size_t i = 0; i < n; ++i) {
        v[i] = -pt.score[free[i]];
        for (size_t j = 0; j < n; ++j)
            lower[i * n + j] = pt.curvature[free[i] * k + free[j]];
    }
    if (spd::factor(lower.data(), n, n) == n) {
        spd::solve(lower.data(), n, n, v.data(), 1, 1, false);
        spd::solve(lower.data(), n, n, v.data(), 1, 1, true);
    } else {
        lower.clear();
        // Nonconvex likelihood. Fall back to a scaled descent direction.
        double scale = 0;
        for (size_t j : free)
            scale = std::max(scale, std::abs(pt.curvature[j * k + j]));
        for (double& d : v)
            d /= std::max(1., scale);
    }
    for (size_t i = 0; i < n; ++i)
        step[free[i]] = v[i];
    return step;
}

// Influence of each probe through the observed curvature. A clearly
// active bound has zero conditional movement. Keep near-active directions
// in the linearisation to avoid claiming precision across a change of face.
void uncertainty(const Point& pt, Result& fit, Approximation& info) {
    size_t k = pt.t.size(), b = pt.samples.size();
    auto& report = fit.report;
    info.likelihood_se = standard_error(pt.samples);
    std::vector<size_t> relevant;
    for (size_t j = 0; j < k; ++j) {
        if (pt.t[j] > 0 || pt.score[j] < 3 * info.score_se[j])
            relevant.push_back(j);
        if (!pt.t[j])
            report.active.push_back(j);
        else
            fit.free.push_back(j);
        double unit = report.units[j];
        fit.variance.push_back(pt.t[j] * unit);
        fit.score.push_back(-pt.score[j] / unit);
        info.score_se[j] /= unit;
    }
    Vector lower;
    direction(pt, relevant, lower);
    if (lower.empty() && relevant != fit.free) {
        relevant = fit.free;
        direction(pt, relevant, lower);
    }
    if (lower.empty()) {
        info.failure = Failure::uncertainty;
        throw N4M_ERR_NUMERICAL_FAILURE;
    }
    size_t n = relevant.size();
    Vector influence(n * b);
    for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < b; ++i)
            influence[j * b + i] = pt.per_probe[i * k + relevant[j]];
    spd::solve(lower.data(), n, n, influence.data(), b, b, false);
    spd::solve(lower.data(), n, n, influence.data(), b, b, true);
    // Second-order delta term for re-optimisation. The first-order
    // log determinant variance vanishes at the zero genetic boundary.
    Vector transfer(n * n);
    for (size_t j = 0; j < n; ++j) {
        double mean = std::accumulate(
                          influence.begin() + dim(j * b), influence.begin() + dim((j + 1) * b), 0.)
                      / number(b);
        for (size_t l = 0; l < n; ++l)
            for (size_t i = 0; i < b; ++i)
                transfer[j * n + l] += (influence[j * b + i] - mean)
                                       * pt.per_probe[i * k + relevant[l]]
                                       / (number(b) * number(b - 1));
    }
    double extra = 0;
    for (size_t j = 0; j < n; ++j)
        for (size_t l = 0; l < n; ++l)
            extra += transfer[j * n + l] * transfer[l * n + j];
    info.likelihood_se = std::hypot(info.likelihood_se, std::sqrt(.5 * std::max(0., extra)));
    numerical(std::isfinite(info.likelihood_se));
    info.variance_se.resize(k);
    for (size_t j = 0; j < n; ++j) {
        Vector values(influence.begin() + dim(j * b), influence.begin() + dim((j + 1) * b));
        size_t h = relevant[j];
        info.variance_se[h] = standard_error(values) * report.units[h];
        numerical(std::isfinite(info.variance_se[h]));
    }
    report.information_rank = fit.free.size();
}

Point optimize(
    Criterion& f, const Design& design, const Options& opts, Result& fit, Approximation& info) {
    auto& report = fit.report;
    const size_t k = report.units.size();
    const double df = number(fit.reduced.n - design.p);
    auto profile = [&](double h) {
        Vector t = {h, 1 - h};
        auto pt = f(t);
        const double scale = 1 - 2 * dot(t, pt.score) / df;
        numerical(scale > 0);
        return f({h * scale, (1 - h) * scale});
    };
    double low = 0, high = 1;
    Point pt;
    if (k == 2) {
        pt = profile(0);
        for (double h : {.1, .25, .5, .75}) {
            auto candidate = profile(h);
            if (candidate.loss < pt.loss)
                pt = std::move(candidate);
        }
    } else
        pt = f(Vector(k, 1 / number(k)));
    report.start = pt.t;
    for (;;) {
        if (f.refine(pt.t))
            pt = profile(pt.t[0] / (pt.t[0] + pt.t[1]));
        report.last = pt.t;
        report.history.push_back(-pt.loss - .5 * design.constant);
        std::vector<size_t> free;
        for (size_t j = 0; j < k; ++j)
            if (pt.t[j] || pt.score[j] < 0)
                free.push_back(j);
        Vector lower;
        auto step = direction(pt, free, lower);
        for (size_t j : free)
            step[j] = std::max(-pt.t[j], step[j]);
        if (dot(step, pt.score) >= 0)
            for (size_t j : free)
                step[j] = std::max(-pt.t[j], -pt.score[j] / df);
        report.projected_score = report.relative_step = 0;
        info.score_se.resize(k);
        bool done = true;
        for (size_t j = 0; j < k; ++j) {
            double unit = std::max(1., pt.t[j]);
            double score = pt.t[j] ? std::abs(pt.score[j]) : std::max(0., -pt.score[j]);
            double se = standard_error(pt.per_probe, j, k);
            info.score_se[j] = se;
            report.projected_score = std::max(report.projected_score, score * unit / df);
            report.relative_step = std::max(report.relative_step, std::abs(step[j]) / unit);
            // Resolve the sampled score well inside one Monte Carlo SE.
            done &= score <= 1e-8 * df / unit + .001 * se && std::abs(step[j]) <= 1e-6 * unit;
        }
        if (pt.t.back() <= eps * df && pt.score.back() > 0) {
            report.reason = Reason::residual_boundary;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        if (done)
            return pt;
        if (report.iterations >= opts.max_iterations) {
            report.reason = Reason::budget;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        if (k == 2) {
            // Profile-scale score has the sign of the ratio derivative.
            // Bracket it, including the zero genetic boundary. Newton
            // curvature in both variance coordinates can be indefinite.
            double h = pt.t[0] / (pt.t[0] + pt.t[1]);
            if (pt.score[0] < pt.score[1])
                low = h;
            else
                high = h;
            double next = .5 * (low + high);
            double sum = pt.t[0] + pt.t[1] + step[0] + step[1];
            if (sum > 0 && !lower.empty()) {
                double candidate = (pt.t[0] + step[0]) / sum;
                if (candidate > low && candidate < high && 1 - candidate >= .25 * (1 - h))
                    next = candidate;
            }
            if (1 - next <= eps * df) {
                report.reason = Reason::residual_boundary;
                throw N4M_ERR_CONVERGENCE_FAILED;
            }
            if (!low && high > 0) {
                auto boundary = profile(0);
                if (boundary.score[0] >= 0 && boundary.loss <= pt.loss)
                    next = 0;
            }
            pt = profile(next);
            ++report.iterations;
            continue;
        }
        bool accepted = false;
        for (int cut = 0; cut < 40; ++cut) {
            auto next = pt.t;
            for (size_t j = 0; j < k; ++j)
                next[j] += std::ldexp(step[j], -cut);
            if (next.back() >= .2 * pt.t.back()) {
                Point trial = f(next, false);
                double gain = pt.loss - trial.loss;
                if (std::abs(gain) <= 128 * eps * df) {
                    trial = f(next);
                    gain = 0;
                    for (size_t j = 0; j < k; ++j)
                        gain -= (next[j] - pt.t[j]) * (pt.score[j] + trial.score[j]) * .5;
                }
                if (gain > 0) {
                    pt = f(next);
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
}  // namespace

n4m_status_t approximate(const genomic::Calls& calls,
                         const std::vector<genomic::Coding>& terms,
                         const Data& data,
                         const Options& options,
                         const ApproximateOptions& opt,
                         Result& out,
                         Approximation& stats) noexcept {
    Result fit;
    Approximation info;
    auto& report = fit.report;
    auto status = genomic::guarded([&] {
        report.reason = Reason::input;
        require(!terms.empty() && calls.valid() && options.reml && !options.ratio
                && options.route == Route::automatic && !options.constraints && data.terms.empty()
                && data.kernels.empty() && opt.n_probes >= 2 && opt.n_probes < INT_MAX
                && opt.solver_tol > 0 && opt.solver_tol < 1 && opt.max_iter);
        for (const auto& c : terms) {
            require(c.kind == genomic::Kernel::additive || c.kind == genomic::Kernel::standardized
                    || c.kind == genomic::Kernel::dominance);
            require(c.width == calls.markers && c.rows.size() == data.entities
                    && c.rows == terms.front().rows && !c.markers.empty()
                    && c.frequency.size() == c.markers.size()
                    && c.multiplier.size() == c.markers.size() && c.denominator > 0
                    && std::isfinite(c.denominator));
            for (size_t j : c.markers)
                require(j < calls.markers);
        }
        for (size_t i : terms.front().rows)
            require(i < calls.samples);
        auto& r = fit.reduced;
        auto st = reduce(data, r);
        report.rank = r.design.rank;
        report.rank_tolerance = r.design.tolerance;
        report.dropped = std::move(r.dropped);
        report.aliases.assign(r.design.order.begin() + dim(report.rank), r.design.order.end());
        if (st == N4M_ERR_NUMERICAL_FAILURE)
            report.reason = Reason::no_variation;
        if (r.n && r.n == report.rank)
            report.reason = Reason::saturated;
        check(st);
        require(r.d.size() == data.entities && r.y.size() > report.rank);
        report.reason = Reason::factor;
        Design design(r);
        Panel panel(calls, terms, r, info);
        Criterion f(panel, design, fit, opt, info, terms.size());
        Point pt = optimize(f, design, options, fit, info);
        fit.likelihood = report.history.back();
        uncertainty(pt, fit, info);
        Vector weights = pt.t;
        for (size_t j = 0; j < terms.size(); ++j)
            weights[j] /= report.kernel_scales[j];
        solve(panel, weights, design, opt, fit, info);
        report.reason = Reason::none;
    });
    report.status = status;
    if (status == N4M_OK)
        out = std::move(fit);
    else {
        if (status == N4M_ERR_OUT_OF_MEMORY)
            report.reason = Reason::memory;
        out = {};
        out.report = std::move(report);
        info.effects.clear();
        info.variance_se.clear();
    }
    stats = std::move(info);
    return status;
}
}  // namespace n4m::core::mixed
