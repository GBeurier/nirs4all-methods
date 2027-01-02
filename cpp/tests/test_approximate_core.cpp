// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <numeric>
#include <random>
#include <string>

#include "core/genomic/prediction.hpp"

namespace {
using namespace n4m::core::genomic;
namespace mixed = n4m::core::mixed;
#define CHECK_TEST(expr)                                        \
    do {                                                        \
        if (!(expr)) {                                          \
            std::printf("FAIL line %d: %s\n", __LINE__, #expr); \
            return 1;                                           \
        }                                                       \
    } while (false)

double num(size_t i) {
    return static_cast<double>(i);
}
Indices sequence(size_t n) {
    Indices v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}
bool close(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol * std::max(1., std::abs(b));
}
bool close(const Vector& a, const Vector& b, double tol = 1e-9) {
    if (a.size() != b.size())
        return false;
    for (size_t j = 0; j < a.size(); ++j)
        if (!close(a[j], b[j], tol)) {
            std::printf("index %zu: %.12g vs %.12g\n", j, a[j], b[j]);
            return false;
        }
    return true;
}
void diagnostics(const Model& model) {
    const auto& a = model.approximation;
    const auto& r = model.fit.report;
    std::printf(
        "status %d reason %d failure %d passes %zu lanczos %zu cg %zu iter %zu score %.4g step %.4g\n",
        int(r.status),
        int(r.reason),
        int(a.failure),
        a.marker_passes,
        a.lanczos_steps,
        a.cg_iterations,
        r.iterations,
        r.projected_score,
        r.relative_step);
    for (size_t i = 0; i < model.fit.variance.size(); ++i)
        std::printf("variance %.10g se %.8g\n", model.fit.variance[i], a.variance_se[i]);
    std::printf("ll %.12g se %.8g\n", model.fit.likelihood, a.likelihood_se);
    for (double v : a.residuals)
        std::printf("residual %.6g\n", v);
}

// One draw of two independent alleles per cell. Compute frequencies
// while packing to avoid including an unrelated QC benchmark in fit time.
int scale(size_t n, size_t probes) {
    constexpr size_t m = 50000;
    CHECK_TEST(n % 4 == 0);
    std::mt19937 rng(375);
    std::vector<uint8_t> bits(n * m / 4);
    Calls calls{n, m, bits.data(), nullptr, bits.size()};
    QC q;
    q.rows = sequence(n);
    q.kept = sequence(m);
    q.reason.resize(m);
    for (size_t j = 0; j < m; ++j) {
        size_t sum = 0;
        for (size_t i = 0; i < n / 4; ++i) {
            unsigned byte = static_cast<unsigned>(rng() & 255);
            unsigned packed = (byte & 85) + ((byte >> 1) & 85);
            bits[j * n / 4 + i] = static_cast<uint8_t>(packed);
            sum += (packed & 3) + ((packed >> 2) & 3) + ((packed >> 4) & 3) + (packed >> 6);
        }
        q.frequency.push_back(num(sum) / (2 * num(n)));
    }
    Vector ones(n, 1), y(n);
    std::normal_distribution<double> normal;
    for (size_t i = 0; i < n; ++i)
        y[i] = normal(rng) + .8 * (calls(i, 0) - 1);
    mixed::Data d{n, 1, n, {ones.data(), 1, 1}, y.data(), q.rows.data(), nullptr, {}};
    FitOptions o;
    o.method = probes ? Method::approximate : Method::exact;
    o.approximate.n_probes = probes;
    o.approximate.solver_tol = 1e-5;
    Model model;
    auto start = std::clock();
    auto status = fit(calls, q, d, {{}}, o, model);
    std::printf("n %zu probes %zu exact %zu fit CPU %.6f\n",
                n,
                probes,
                exact_bytes(q, d, {{}}).entity_spectral,
                static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC);
    if (probes)
        diagnostics(model);
    else if (!status)
        std::printf("exact ll %.10g v %.10g e %.10g\n",
                    model.fit.likelihood,
                    model.fit.variance[0],
                    model.fit.variance[1]);
    CHECK_TEST(status == N4M_OK);
    return 0;
}

struct Panel {
    size_t n, m;
    std::vector<int8_t> data;
    Vector x, y, weight;
    Indices id;
    QC q;
    Calls calls() const {
        return {n, m, nullptr, data.data(), data.size()};
    }
    mixed::Data plots() const {
        return {y.size(), 2, n, {x.data(), 2, 1}, y.data(), id.data(), weight.data(), {}};
    }
    Panel(size_t rows,
          size_t width,
          unsigned seed,
          double h2,
          bool structure = false,
          bool correlated = false)
        : n(rows), m(width), data(n * m), x(4 * n), y(2 * n), weight(2 * n), id(2 * n) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> normal;
        std::uniform_real_distribution<double> uniform;
        Vector genetic(n);
        for (size_t j = 0; j < m; ++j) {
            double p = .2 + .6 * uniform(rng);
            double slope = normal(rng) * std::sqrt(h2 / (num(m) * 2 * p * (1 - p)));
            for (size_t i = 0; i < n; ++i) {
                double prob = p + (structure ? (i < n / 2 ? -.15 : .15) : 0);
                int a = (uniform(rng) < prob) + (uniform(rng) < prob);
                if (correlated && j % 4 && uniform(rng) < .8)
                    a = data[(j - 1) * n + i];
                data[j * n + i] = static_cast<int8_t>(a);
                genetic[i] += slope * (num(static_cast<size_t>(a)) - 2 * p);
            }
        }
        for (size_t i = 0; i < 2 * n; ++i) {
            id[i] = i % n;
            x[2 * i] = 1;
            x[2 * i + 1] = normal(rng);
            weight[i] = .6 + .8 * uniform(rng);
            y[i] = .7 + .3 * x[2 * i + 1] + genetic[id[i]]
                   + std::sqrt((1 - h2) / weight[i]) * normal(rng);
        }
        if (qc(calls(), sequence(n), {}, q) != N4M_OK)
            std::abort();
    }
};

int coverage(size_t runs) {
    size_t count = 0, within = 0, likelihood = 0, completed = 0;
    size_t hits[4]{}, total[4]{}, ll[4]{}, cases[4]{};
    size_t genetic = 0, residual = 0;
    for (size_t i = 0; i < runs; ++i) {
        const double h[] = {.02, .15, .45, .75, .95};
        Panel panel(28 + 8 * (i % 3),
                    i % 2 ? 53 : 19,
                    static_cast<unsigned>(1300 + i),
                    h[i % 5],
                    i % 4 == 1,
                    i % 4 == 2);
        std::vector<Spec> specs(1);
        if (i % 4 == 3) {
            specs[0].markers = sequence(23);
            Indices rest = sequence(30);
            for (auto& j : rest)
                j += 23;
            specs.push_back({Kernel::standardized, 1, rest});
        }
        FitOptions opt;
        opt.space = Space::entity;
        Model exact, approx;
        auto ret = fit(panel.calls(), panel.q, panel.plots(), specs, opt, exact);
        if (ret != N4M_OK) {
            std::printf("exact fail %zu reason %d\n", i, int(exact.fit.report.reason));
            continue;
        }
        opt.method = Method::approximate;
        opt.approximate.random_state = 375 + i;
        opt.approximate.n_probes = 48;
        if (fit(panel.calls(), panel.q, panel.plots(), specs, opt, approx) != N4M_OK) {
            std::printf("approximate fail %zu ", i);
            diagnostics(approx);
            continue;
        }
        ++completed;
        for (size_t j = 0; j < exact.fit.variance.size(); ++j) {
            double d = std::abs(exact.fit.variance[j] - approx.fit.variance[j]),
                   se = approx.approximation.variance_se[j];
            ++count;
            bool covered = d <= 1.96 * se + 1e-6;
            within += covered;
            if (j == specs.size())
                residual += covered;
            else
                genetic += covered;
            hits[i % 4] += covered;
            ++total[i % 4];
        }
        bool inside = std::abs(exact.fit.likelihood - approx.fit.likelihood)
                      <= 1.96 * approx.approximation.likelihood_se + 1e-6;
        likelihood += inside;
        ll[i % 4] += inside;
        ++cases[i % 4];
    }
    std::printf("completed %zu/%zu variance coverage %zu/%zu likelihood %zu/%zu\n",
                completed,
                runs,
                within,
                count,
                likelihood,
                completed);
    CHECK_TEST(completed == runs);
    if (runs >= 100) {
        for (size_t j = 0; j < 4; ++j)
            std::printf("group %zu variance %zu/%zu likelihood %zu/%zu\n",
                        j,
                        hits[j],
                        total[j],
                        ll[j],
                        cases[j]);
        std::printf(
            "genetic %zu/%zu residual %zu/%zu\n", genetic, count - completed, residual, completed);
        CHECK_TEST(num(within) >= .88 * num(count) && num(likelihood) >= .88 * num(completed));
    }
    return 0;
}

// Independent plot-space Cholesky and GLS for the two-column design.
// Test the actual marker-space cross row without relying on mixed::predict.
Vector dense(const Panel& panel, const Vector& variance, const Calls& query, double covariate) {
    size_t n = panel.y.size();
    Vector l(n * n), cross(n), x(n), one(n, 1), y = panel.y;
    auto train = panel.calls();
    double den = 0, prior = 0;
    for (auto k : panel.q.kept) {
        double f = panel.q.frequency[k];
        double u = query(0, k) - 2 * f;
        den += 2 * f * (1 - f);
        prior += u * u;
        for (size_t i = 0; i < n; ++i) {
            double v = train(panel.id[i], k) - 2 * f;
            cross[i] += u * v;
            for (size_t j = 0; j <= i; ++j)
                l[i * n + j] += v * (train(panel.id[j], k) - 2 * f);
        }
    }
    prior *= variance[0] / den;
    double ld = 0;
    for (size_t i = 0; i < n; ++i) {
        x[i] = panel.x[2 * i + 1];
        cross[i] *= variance[0] / den;
        for (size_t j = 0; j <= i; ++j) {
            double s = l[i * n + j] * variance[0] / den;
            if (i == j)
                s += variance[1] / panel.weight[i];
            for (size_t k = 0; k < j; ++k)
                s -= l[i * n + k] * l[j * n + k];
            l[i * n + j] = i == j ? std::sqrt(s) : s / l[j * n + j];
        }
        ld += 2 * std::log(l[i * n + i]);
        for (auto v : {&x, &one, &y, &cross}) {
            for (size_t j = 0; j < i; ++j)
                (*v)[i] -= l[i * n + j] * (*v)[j];
            (*v)[i] /= l[i * n + i];
        }
    }
    auto dot = [](const Vector& a, const Vector& b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
    };
    double a = dot(one, one), b = dot(one, x), c = dot(x, x), det = a * c - b * b;
    double u = dot(one, y), v = dot(x, y);
    double b0 = (c * u - b * v) / det, b1 = (a * v - b * u) / det;
    double f0 = dot(one, cross), f1 = dot(x, cross);
    double value = b0 + covariate * b1 + dot(y, cross) - f0 * b0 - f1 * b1;
    auto pev = [&](double s, double t) {
        s -= f0;
        t -= f1;
        return prior - dot(cross, cross) + (c * s * s - 2 * b * s * t + a * t * t) / det;
    };
    double ll = -.5
                * (num(n - 2) * std::log(2 * std::acos(-1.)) + ld + std::log(det) + dot(y, y)
                   - u * b0 - v * b1);
    return {value, pev(1, covariate), pev(0, 0), 1 - pev(0, 0) / prior, ll, b0, b1};
}

int prediction() {
    Panel p(21, 8, 83, .6);
    auto train = p.calls();
    Vector future(p.m);
    for (size_t j = 0; j < p.m; ++j)
        future[j] = .5 * num(j % 5);
    Calls query{1, p.m, nullptr, nullptr, 0, {future.data(), 1, 1}};
    const Vector fixed = {1, -1.2};
    FitOptions opt;
    opt.variance = {1.7, .4};
    auto ref = dense(p, opt.variance, query, fixed[1]);
    auto bytes = exact_bytes(p.q, p.plots(), {{}});
    for (auto space : {Space::entity, Space::marker}) {
        for (auto route : {mixed::Route::general, mixed::Route::spectral}) {
            opt.space = space;
            opt.solver.route = route;
            bool spectral = route == mixed::Route::spectral;
            size_t need = space == Space::entity
                              ? (spectral ? bytes.entity_spectral : bytes.entity_general)
                              : (spectral ? bytes.marker_spectral : bytes.marker_general);
            Model model;
            opt.memory_limit = need - 1;
            CHECK_TEST(fit(train, p.q, p.plots(), {{}}, opt, model) == N4M_ERR_OUT_OF_MEMORY);
            CHECK_TEST(model.refusal == Refusal::exact_memory_limit_use_approximate
                       && model.fit.report.reason == mixed::Reason::memory
                       && model.required_bytes == need && model.terms.empty()
                       && model.fit.variance.empty());
            opt.memory_limit = need;
            CHECK_TEST(fit(train, p.q, p.plots(), {{}}, opt, model) == N4M_OK);
            CHECK_TEST(model.method == Method::exact && model.required_bytes == need);
            Prediction pred;
            if (space == Space::entity)
                CHECK_TEST(predict(model, query, fixed, pred) != N4M_OK);
            CHECK_TEST(predict(model, query, fixed, pred, space == Space::entity ? &train : nullptr)
                       == N4M_OK);
            CHECK_TEST(close({pred.mean[0],
                              pred.pev[0],
                              pred.genetic_pev[0],
                              pred.reliability[0],
                              model.fit.likelihood,
                              model.fit.blue[0],
                              model.fit.blue[1]},
                             ref));
            for (size_t j = 0; j < 2; ++j) {
                auto above = opt.variance, below = opt.variance;
                above[j] += 1e-5;
                below[j] -= 1e-5;
                double diff =
                    (dense(p, above, query, fixed[1])[4] - dense(p, below, query, fixed[1])[4])
                    / 2e-5;
                CHECK_TEST(close(model.fit.score[j], diff, 1e-7));
            }
        }
    }
    // Duplicate marker, singular training factor, all-missing query.
    std::copy_n(p.data.data(), p.n, p.data.data() + p.n);
    CHECK_TEST(qc(train, sequence(p.n), {}, p.q) == N4M_OK);
    opt.memory_limit = SIZE_MAX;
    Model marker, entity;
    Prediction a, b;
    CHECK_TEST(fit(train, p.q, p.plots(), {{}}, opt, marker) == N4M_OK);
    opt.space = Space::entity;
    CHECK_TEST(fit(train, p.q, p.plots(), {{}}, opt, entity) == N4M_OK);
    CHECK_TEST(predict(marker, query, fixed, a) == N4M_OK);
    CHECK_TEST(predict(entity, query, fixed, b, &train) == N4M_OK);
    CHECK_TEST(close(a.pev, b.pev) && close(a.reliability, b.reliability));
    std::fill(future.begin(), future.end(), std::numeric_limits<double>::quiet_NaN());
    CHECK_TEST(predict(marker, query, fixed, a) == N4M_OK);
    CHECK_TEST(a.genetic_pev[0] == 0 && std::isnan(a.reliability[0]));
    return 0;
}

int references() {
    // rrBLUP 4.6.3, parity/genomic/approximate_core.R.
    Vector values(60), y, ones(36, 1);
    Indices id;
    for (size_t i = 0; i < 12; ++i)
        for (size_t j = 0; j < 5; ++j)
            values[i * 5 + j] = num((i * (j + 1) + i / (j + 2)) % 3);
    Calls calls{12, 5, nullptr, nullptr, 0, {values.data(), 5, 1}};
    QC q;
    CHECK_TEST(qc(calls, sequence(12), {}, q) == N4M_OK);
    for (size_t i = 0; i < 12; ++i)
        for (double err : {-.7, .1, .6}) {
            id.push_back(i);
            auto z = [&](size_t j) {
                return calls(i, j) - 2 * q.frequency[j];
            };
            y.push_back(2 + z(0) + .5 * z(1) - z(4) + err);
        }
    mixed::Data d{36, 1, 12, {ones.data(), 1, 1}, y.data(), id.data(), nullptr, {}};
    for (bool standardized : {false, true}) {
        std::vector<Spec> specs(1);
        if (standardized)
            specs[0].kind = Kernel::standardized;
        Vector ref = standardized
                         ? Vector{.9560919054756823, .3438794382832881, -40.567658293315205}
                         : Vector{.9955455976802083, .3442307272848243, -40.66991401356411};
        Model model;
        FitOptions opt;
        CHECK_TEST(fit(calls, q, d, specs, opt, model) == N4M_OK);
        CHECK_TEST(
            close({model.fit.variance[0], model.fit.variance[1], model.fit.likelihood}, ref, 1e-5));
        opt.method = Method::approximate;
        opt.approximate.n_probes = 256;
        CHECK_TEST(fit(calls, q, d, specs, opt, model) == N4M_OK);
        CHECK_TEST(close(model.fit.blue[0], 2.));
        for (size_t j = 0; j < 2; ++j)
            CHECK_TEST(std::abs(model.fit.variance[j] - ref[j])
                       <= 3 * model.approximation.variance_se[j]);
        CHECK_TEST(std::abs(model.fit.likelihood - ref[2])
                   <= 3 * model.approximation.likelihood_se);
    }
    return 0;
}

int checks() {
    Panel p(36, 25, 382, .5);
    Model m, exact, again;
    FitOptions opt;
    opt.method = Method::approximate;
    opt.approximate.solver_tol = 1e-10;
    opt.memory_limit = 1;
    auto status = fit(p.calls(), p.q, p.plots(), {{}}, opt, m);
    if (status != N4M_OK)
        diagnostics(m);
    CHECK_TEST(status == N4M_OK && m.method == Method::approximate);
    CHECK_TEST(m.fit.precision.empty() && m.fit.report.iterations <= opt.solver.max_iterations);
    CHECK_TEST(m.approximation.residuals.size() == 3);
    for (double v : m.approximation.residuals)
        CHECK_TEST(v <= opt.approximate.solver_tol);
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, opt, again) == N4M_OK);
    CHECK_TEST(m.fit.variance == again.fit.variance && m.genetic == again.genetic
               && m.effects.slope == again.effects.slope && m.fit.likelihood == again.fit.likelihood
               && m.approximation.variance_se == again.approximation.variance_se);
    FitOptions known;
    known.space = Space::entity;
    known.variance = m.fit.variance;
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, known, exact) == N4M_OK);
    for (size_t i = 0; i < 2; ++i)
        CHECK_TEST(std::abs(m.fit.score[i] - exact.fit.score[i])
                   <= 3 * m.approximation.score_se[i]);
    CHECK_TEST(close(m.genetic, exact.genetic, 1e-9));
    CHECK_TEST(close(m.fit.blue, exact.fit.blue, 1e-9));
    CHECK_TEST(close(m.effects.slope, exact.effects.slope, 1e-9));
    Prediction pred;
    CHECK_TEST(predict(m, p.calls(), Vector(2 * p.n, 1), pred) != N4M_OK);
    for (double& v : p.y)
        v = 1e6 + 4 * v;
    for (size_t i = 0; i < p.y.size(); ++i)
        p.x[2 * i + 1] = 1e4 + 5 * p.x[2 * i + 1];
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, opt, again) == N4M_OK);
    for (size_t i = 0; i < 2; ++i) {
        CHECK_TEST(close(again.fit.variance[i], 16 * m.fit.variance[i], 1e-6));
        CHECK_TEST(
            close(again.approximation.variance_se[i], 16 * m.approximation.variance_se[i], 1e-6));
    }
    CHECK_TEST(close(again.fit.likelihood,
                     m.fit.likelihood - num(2 * p.n - 2) * std::log(4.) - std::log(5.),
                     1e-9));
    CHECK_TEST(close(again.fit.blue[1], .8 * m.fit.blue[1], 1e-7));
    CHECK_TEST(close(again.fit.blue[0] + 1e4 * again.fit.blue[1] - 1e6, 4 * m.fit.blue[0], 1e-6));
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}, {}}, opt, again) == N4M_ERR_INVALID_ARGUMENT);
    CHECK_TEST(again.fit.report.reason == mixed::Reason::confounded
               && !again.fit.report.confounded.empty());
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{Kernel::gaussian, 1, {}}}, opt, again)
               == N4M_ERR_INVALID_ARGUMENT);
    opt.approximate.max_iter = 1;
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, opt, again) == N4M_ERR_CONVERGENCE_FAILED);
    CHECK_TEST(again.approximation.failure == mixed::Failure::lanczos_limit
               && again.genetic.empty());
    opt.approximate.max_iter = 64;
    opt.approximate.solver_tol = 1e-19;
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, opt, again) == N4M_ERR_CONVERGENCE_FAILED);
    CHECK_TEST(again.approximation.failure == mixed::Failure::cg_limit
               && again.approximation.residuals.size() == 3 && again.fit.variance.empty());
    opt.approximate.max_iter = 500;
    opt.approximate.solver_tol = 1e-8;
    opt.approximate.n_probes = 1;
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, opt, again) == N4M_ERR_INVALID_ARGUMENT);
    opt.approximate.n_probes = 32;
    for (size_t i = 0; i < 2 * p.n; ++i) {
        p.weight[i] = 1;
        p.x[2 * i + 1] = num(i % p.n);
        p.y[i] = 1e6 + (i < p.n ? 1 : -1);
    }
    CHECK_TEST(fit(p.calls(), p.q, p.plots(), {{}}, opt, again) == N4M_OK);
    CHECK_TEST(again.fit.variance[0] == 0 && again.fit.report.active == Indices{0});
    CHECK_TEST(again.genetic == Vector(p.n) && again.effects.slope == Vector(p.m));
    return 0;
}

int multiple() {
    Panel p(40, 38, 777, .72, true);
    auto ref = p.calls();
    Indices second = sequence(19);
    for (auto& i : second)
        i += 19;
    std::vector<Spec> specs = {{Kernel::standardized, 1, sequence(19)},
                               {Kernel::dominance, 1, second}};
    for (size_t i = 0; i < p.y.size(); ++i)
        p.y[i] += 2 * (ref(p.id[i], 22) == 1);
    p.y[3] = std::numeric_limits<double>::quiet_NaN();
    FitOptions opt;
    opt.method = Method::approximate;
    Model approx, exact;
    auto st = fit(ref, p.q, p.plots(), specs, opt, approx);
    if (st != N4M_OK)
        diagnostics(approx);
    CHECK_TEST(st == N4M_OK && approx.fit.report.dropped == Indices{3});
    opt.method = Method::exact;
    opt.variance = approx.fit.variance;
    CHECK_TEST(fit(ref, p.q, p.plots(), specs, opt, exact) == N4M_OK);
    CHECK_TEST(close(approx.genetic, exact.genetic, 1e-7));
    Vector fixed(p.x.begin(), p.x.begin() + static_cast<ptrdiff_t>(2 * p.n)), mean;
    Prediction pred;
    CHECK_TEST(predict(approx, ref, fixed, mean) == N4M_OK);
    CHECK_TEST(predict(exact, ref, fixed, pred, &ref) == N4M_OK);
    CHECK_TEST(close(mean, pred.mean, 1e-7));
    return 0;
}

int packed_panel() {
    // Cross both a marker tile and a partial byte. The last sample is
    // outside the training IDs and shares its byte with a training row.
    Panel p(33, 263, 851, .55);
    auto plain = p.calls();
    const size_t stride = (p.n + 4) / 4;
    std::vector<uint8_t> bits(stride * p.m);
    for (size_t j = 0; j < p.m; ++j) {
        p.data[j * p.n + j % p.n] = 3;
        for (size_t i = 0; i < p.n; ++i)
            bits[j * stride + i / 4] |= static_cast<uint8_t>(p.data[j * p.n + i] << (2 * (i % 4)));
    }
    Calls packed{p.n + 1, p.m, bits.data(), nullptr, bits.size()};
    CHECK_TEST(qc(plain, sequence(p.n), {}, p.q) == N4M_OK);
    auto d = p.plots();
    Vector x(d.plots * 3);
    for (size_t i = 0; i < d.plots; ++i) {
        x[i] = 1;
        x[d.plots + i] = x[2 * d.plots + i] = p.x[2 * i + 1];
    }
    d.x = {x.data(), 1, static_cast<int64_t>(d.plots)};
    d.columns = 3;
    FitOptions options;
    options.method = Method::approximate;
    Model a, b;
    CHECK_TEST(fit(plain, p.q, d, {{}}, options, a) == N4M_OK);
    CHECK_TEST(a.fit.report.aliases.size() == 1 && a.fit.report.rank == 2);
    for (unsigned change : {0u, 2u}) {
        for (size_t j = 0; j < p.m; ++j)
            bits[(j + 1) * stride - 1] |= static_cast<uint8_t>(change << 2);
        CHECK_TEST(fit(packed, p.q, d, {{}}, options, b) == N4M_OK);
        CHECK_TEST(a.fit.variance == b.fit.variance && a.genetic == b.genetic);
    }
    Vector mean;
    CHECK_TEST(predict(a, plain, Vector(p.n * 3, 1), mean) == N4M_OK);
    Vector invalid(p.n * 3, 1);
    invalid[1] = 0;
    CHECK_TEST(predict(a, plain, invalid, mean) == N4M_ERR_INVALID_ARGUMENT);
    return 0;
}

int preconditioner() {
    for (bool weighted : {false, true}) {
        Panel p(144, 230, 775, .8);
        for (size_t i = 0; i < p.y.size(); ++i)
            p.weight[i] = weighted ? std::pow(10., 3 * num(i % p.n) / num(p.n)) : 1.;
        FitOptions opt;
        opt.method = Method::approximate;
        opt.approximate.n_probes = 8;
        Model model;
        auto st = fit(p.calls(), p.q, p.plots(), {{}}, opt, model);
        diagnostics(model);
        CHECK_TEST(st == N4M_OK);
    }
    return 0;
}
}  // namespace
int main(int argc, char** argv) {
    if (argc == 3)
        return scale(std::strtoul(argv[1], nullptr, 10), std::strtoul(argv[2], nullptr, 10));
    if (argc == 2 && std::string(argv[1]) == "pcg")
        return preconditioner();
    if (argc == 2)
        return coverage(std::strtoul(argv[1], nullptr, 10));
    return checks() || prediction() || references() || multiple() || packed_panel() || coverage(8);
}
