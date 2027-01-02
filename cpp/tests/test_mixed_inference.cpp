// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

#include "core/genomic/rank.hpp"
#include "core/genomic/stability.hpp"
#include "core/genomic/stages.hpp"
#include "core/mixed/design.hpp"
#include "core/mixed/formula.hpp"
#include "core/mixed/inference.hpp"
#include "core/mixed/structured.hpp"
#include "n4m/estimator.h"

namespace {
using namespace n4m::core::mixed;
namespace gen = n4m::core::genomic;
#define CHECK(expr)                                                         \
    do {                                                                    \
        if (!(expr))                                                        \
            throw std::runtime_error(std::to_string(__LINE__) + " " #expr); \
    } while (false)
double num(size_t n) {
    return static_cast<double>(n);
}
void near(double value, double expected, double tol = 1e-9) {
    if (!(std::abs(value - expected) <= tol * std::max(1., std::abs(expected)))) {
        std::printf("actual %.16g expected %.16g\n", value, expected);
        throw std::runtime_error("tolerance");
    }
}
void compare(const Vector& a, const Vector& b, double tol = 1e-9) {
    CHECK(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i)
        near(a[i], b[i], tol);
}
Matrix view(const Vector& x, size_t p) {
    return {x.data(), static_cast<int64_t>(p), 1};
}
Result solve(const Data& d, Options opt = {}) {
    Result r;
    if (fit(d, opt, r) != N4M_OK) {
        std::printf("reason %d iter %zu score %g step %g\n",
                    static_cast<int>(r.report.reason),
                    r.report.iterations,
                    r.report.projected_score,
                    r.report.relative_step);
        throw std::runtime_error("fit");
    }
    return r;
}
// Exercise the C interface on the same row-major designs used by the R
// reference driver. The public fit must reach the same reduced system.
void public_fit(const Data& d, const Result& expected) {
    n4m_context_t* ctx = nullptr;
    CHECK(n4m_context_create(&ctx) == N4M_OK);
    n4m_params_t* params = nullptr;
    int32_t index = 0;
    const char* method = "models.mixed.mixed_model";
    CHECK(n4m_method_find(method, &index) == N4M_OK);
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    CHECK(n4m_params_set_string(params, "fixed", "~0+grp(x)") == N4M_OK);
    CHECK(n4m_params_set_string(params, "random", "~a+b") == N4M_OK);
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, method, params, &est) == N4M_OK);
    n4m_params_destroy(params);
    n4m_fit_inputs_v1_t in{};
    n4m_named_input_v1_t names[3]{};
    n4m_matrix_view_t x{}, y{}, views[2]{};
    const auto n = static_cast<int64_t>(d.plots);
    CHECK(n4m_matrix_view_init_rowmajor(
              &x, const_cast<double*>(d.x.data), n, static_cast<int64_t>(d.columns), N4M_DTYPE_F64)
          == N4M_OK);
    CHECK(n4m_matrix_view_init_rowmajor(&y, const_cast<double*>(d.y), n, 1, N4M_DTYPE_F64)
          == N4M_OK);
    in.struct_size = sizeof(in);
    in.Y = &y;
    in.named = names;
    in.n_named = 3;
    names[0] = {sizeof(names[0]), N4M_NAMED_COVARIATE, "x", &x, nullptr, 0, nullptr, 0};
    std::vector<std::string> labels[2];
    std::vector<const char*> ptrs[2];
    std::vector<int64_t> codes[2];
    for (size_t j = 0; j < 2; ++j) {
        auto& term = d.terms[j];
        for (size_t i = 0; i < term.levels; ++i)
            labels[j].push_back(std::to_string(i));
        for (const auto& label : labels[j])
            ptrs[j].push_back(label.c_str());
        codes[j].assign(term.incidence, term.incidence + d.plots);
        CHECK(n4m_matrix_view_init_rowmajor(&views[j], codes[j].data(), n, 1, N4M_DTYPE_I64)
              == N4M_OK);
        names[j + 1] = {sizeof(names[0]),
                        N4M_NAMED_FACTOR,
                        j ? "b" : "a",
                        &views[j],
                        ptrs[j].data(),
                        static_cast<int64_t>(term.levels),
                        nullptr,
                        0};
    }
    CHECK(n4m_estimator_fit(ctx, est, &in) == N4M_OK);
    const n4m_method_result_t* r = nullptr;
    CHECK(n4m_estimator_fit_result(est, &r) == N4M_OK);
    auto check_column = [&](const char* key, const Vector& v) {
        const double* z = nullptr;
        int64_t rows, cols;
        CHECK(n4m_method_result_get_double_matrix(r, key, &z, &rows, &cols) == N4M_OK);
        CHECK(cols == 1 && Vector(z, z + rows) == v);
    };
    check_column("variance", expected.variance);
    check_column("blue", expected.blue);
    check_column("blup", expected.blup);
    double ll;
    CHECK(n4m_method_result_get_scalar(r, "likelihood", &ll) == N4M_OK);
    CHECK(ll == expected.likelihood);
    n4m_estimator_destroy(est);
    n4m_context_destroy(ctx);
}
void reference() {
    size_t n, p, g, h;
    CHECK(std::cin >> n >> p >> g >> h);
    Indices a(n), b(n);
    Vector x(n * p), y(n), v(3), beta(p), cov(p * p);
    double likelihood;
    for (auto& row : a)
        std::cin >> row;
    for (auto& row : b)
        std::cin >> row;
    for (auto& z : x)
        std::cin >> z;
    for (auto& z : y)
        std::cin >> z;
    std::cin >> likelihood;
    for (auto& z : v)
        std::cin >> z;
    for (auto& z : beta)
        std::cin >> z;
    for (auto& z : cov)
        std::cin >> z;
    Vector pred(2), pev(4);
    for (auto& z : pred)
        std::cin >> z;
    for (auto& z : pev)
        std::cin >> z;
    CHECK(std::cin);
    Data d{n,
           p,
           0,
           view(x, p),
           y.data(),
           nullptr,
           nullptr,
           {},
           {{Covariance::idv, g, a.data()}, {Covariance::idv, h, b.data()}}};
    auto r = solve(d);
    public_fit(d, r);
    near((r.likelihood - likelihood) / num(n - p), 0, 1e-7);
    compare(r.variance, v, 1e-5);
    compare(r.blue, beta, 1e-5);
    std::vector<Contrast> targets(p);
    for (size_t i = 0; i < p; ++i) {
        targets[i].fixed.resize(p);
        targets[i].fixed[i] = 1;
    }
    Inference result;
    CHECK(contrast(d, r, targets, {}, result) == N4M_OK);
    compare(result.means.covariance, cov, 1e-5);
    std::vector<Contrast> grid(n);
    for (size_t i = 0; i < n; ++i)
        grid[i].fixed.assign(x.data() + i * p, x.data() + (i + 1) * p);
    Contrast first, second;
    CHECK(margin(grid, {}, first) == N4M_OK);
    second = first;
    first.random = {{0, 0}};
    second.random = {{0, 1}};
    CHECK(contrast(d, r, {first, second}, {{0, 1}}, result) == N4M_OK);
    compare(result.means.value, pred, 1e-5);
    compare(result.means.covariance, pev, 1e-5);
    near(result.differences.se[0], std::sqrt(pev[0] + pev[3] - 2 * pev[1]), 1e-5);
    std::printf(
        "native logLik %.12g, max projected score %.3g\n", r.likelihood, r.report.projected_score);
}
void benchmark() {
    constexpr size_t n = 200000, g = 3000, p = 50;
    std::mt19937 rng(375);
    std::normal_distribution<double> normal;
    Vector K(g * g), x(n * p), y(n), u(g), v(g * p);
    Indices a(n), cell(n);
    for (size_t i = 0; i < g; ++i) {
        K[i * g + i] = 1;
        if (i)
            K[i * g + i - 1] = K[(i - 1) * g + i] = .24;
        u[i] = normal(rng);
    }
    for (size_t i = g - 1; i > 0; --i)
        u[i] = (.4 * u[i] + .1 * u[i - 1]) / std::sqrt(.17);
    for (auto& t : v)
        t = normal(rng);
    for (size_t i = 0; i < n; ++i) {
        cell[i] = i % (g * p);
        a[i] = cell[i] % g;
        size_t trial = cell[i] / g;
        x[i * p] = 1;
        if (trial)
            x[i * p + trial] = 1;
        y[i] = 1e6 + num(trial) + u[a[i]] + v[cell[i]] + normal(rng);
    }
    Data d{n,
           p,
           0,
           view(x, p),
           y.data(),
           nullptr,
           nullptr,
           {},
           {{Covariance::vm, g, a.data(), view(K, g)}, {Covariance::idv, g * p, cell.data()}}};
    auto result = solve(d);
    CHECK(result.precision.size() == g * g);
    std::printf("iterations %zu score %.4g logLik %.12g variances %.9g %.9g %.9g\n",
                result.report.iterations,
                result.report.projected_score,
                result.likelihood,
                result.variance[0],
                result.variance[1],
                result.variance[2]);
}

// Independent small plot-space oracle. Gauss-Jordan and explicit
// projectors here are for well-conditioned test matrices only.
Vector inverse(Vector a, size_t n, double& logdet) {
    Vector b(n * n);
    for (size_t i = 0; i < n; ++i)
        b[i * n + i] = 1;
    for (size_t j = 0; j < n; ++j) {
        double pivot = a[j * n + j];
        logdet += std::log(pivot);
        for (size_t h = 0; h < n; ++h) {
            a[j * n + h] /= pivot;
            b[j * n + h] /= pivot;
        }
        for (size_t i = 0; i < n; ++i)
            if (i != j) {
                double t = a[i * n + j];
                for (size_t h = 0; h < n; ++h) {
                    a[i * n + h] -= t * a[j * n + h];
                    b[i * n + h] -= t * b[j * n + h];
                }
            }
    }
    return b;
}
Vector mul(const Vector& a, const Vector& b, size_t inner) {
    size_t n = a.size() / inner, p = b.size() / inner;
    Vector result(n * p);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j)
            for (size_t k = 0; k < inner; ++k)
                result[i * p + j] += a[i * inner + k] * b[k * p + j];
    return result;
}
Vector transpose(const Vector& a, size_t n) {
    Vector r(a.size());
    size_t p = a.size() / n;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j)
            r[j * n + i] = a[i * p + j];
    return r;
}
void dense(bool split, bool reml) {
    const size_t n = 17, k = 4, p = 2;
    Vector K{1, .2, .3, .2, 1, -.1, .3, -.1, 1}, x(n * p), y(n), w(n), theta{.7, .3, .9, .42};
    Indices a(n), b(n), group{0, 1, 1, 0, 0, 1};
    for (size_t i = 0; i < n; ++i) {
        a[i] = i % 3;
        b[i] = split ? i % 6 : (i / 3) % 4;
        x[2 * i] = 1;
        x[2 * i + 1] = std::sin(num(i));
        y[i] = 1e6 + std::cos(.7 * num(i));
        w[i] = .6 + .1 * num(i);
    }
    Data d{n,
           p,
           0,
           view(x, p),
           y.data(),
           nullptr,
           w.data(),
           {},
           {{Covariance::vm, 3, a.data(), view(K, 3)},
            {Covariance::diag, 6, b.data(), {}, group.data(), 2}}};
    std::vector<Vector> D(k, Vector(n * n));
    Vector V(n * n), yc(n);
    for (size_t i = 0; i < n; ++i) {
        yc[i] = y[i] - 1e6;
        for (size_t j = 0; j < n; ++j) {
            size_t l = i * n + j;
            D[0][l] = K[a[i] * 3 + a[j]];
            if (b[i] == b[j])
                D[group[b[i]] + 1][l] = 1;
            if (i == j)
                D[3][l] = 1 / w[i];
            for (size_t h = 0; h < k; ++h)
                V[l] += theta[h] * D[h][l];
        }
    }
    Options opt;
    opt.reml = reml;
    Result r;
    CHECK(evaluate(d, opt, theta, r) == N4M_OK);
    double ld = 0, fixed = 0;
    auto J = inverse(V, n, ld), JX = mul(J, x, n),
         C = inverse(mul(transpose(x, n), JX, n), p, fixed);
    auto P = mul(mul(JX, C, p), transpose(JX, n), p);
    for (size_t i = 0; i < n * n; ++i)
        P[i] = J[i] - P[i];
    auto z = mul(P, yc, n), beta = mul(C, mul(transpose(JX, n), yc, n), p);
    near(r.blue[0] - 1e6, beta[0]);
    near(r.blue[1], beta[1]);
    near(r.likelihood,
         -.5
             * (ld + (reml ? fixed : 0) + num(n - (reml ? p : 0)) * std::log(2 * std::acos(-1.))
                + mul(yc, z, n)[0]));
    for (size_t i = 0; i < k; ++i) {
        auto f = mul(D[i], z, n);
        double trace = std::inner_product(D[i].begin(), D[i].end(), (reml ? P : J).begin(), 0.);
        near(r.score[i], .5 * (mul(z, f, n)[0] - trace));
        for (size_t j = 0; j < k; ++j)
            near(r.ai[i * k + j], .5 * mul(mul(f, P, n), mul(D[j], z, n), n)[0]);
        Result hi, lo;
        auto t = theta;
        t[i] += 1e-5;
        CHECK(evaluate(d, opt, t, hi) == N4M_OK);
        t[i] -= 2e-5;
        CHECK(evaluate(d, opt, t, lo) == N4M_OK);
        near(r.score[i], (hi.likelihood - lo.likelihood) / 2e-5, 1e-7);
    }
    Vector H(3 * n), L{1, .25, 0, 0, 1, 0}, prior{.7, .14, 0, .14, .7, 0, 0, 0, .9};
    for (size_t i = 0; i < n; ++i) {
        H[i] = .7 * K[a[i]];
        H[n + i] = .7 * K[3 + a[i]];
        H[2 * n + i] = b[i] == 1 ? .9 : 0.;
    }
    auto random = mul(H, z, n), adjust = mul(H, JX, n);
    for (size_t i = 0; i < L.size(); ++i)
        adjust[i] = L[i] - adjust[i];
    auto pred = mul(L, beta, p), A = mul(mul(adjust, C, p), transpose(adjust, 3), p),
         B = mul(mul(H, J, n), transpose(H, 3), n);
    for (size_t i = 0; i < 9; ++i)
        prior[i] += A[i] - B[i];
    Inference inf;
    std::vector<Contrast> targets{{{1, .25}, {{0, 0}}}, {{0, 0}, {{0, 1}}}, {{1, 0}, {{1, 1}}}};
    CHECK(contrast(d, r, targets, {{0, 2}, {1, 2}}, inf) == N4M_OK);
    compare(inf.means.covariance, prior);
    for (size_t i = 0; i < 3; ++i)
        near(inf.means.value[i] - (i == 1 ? 0 : 1e6), pred[i] + random[i]);
    near(inf.means.reliability[1], 1 - prior[4] / .7);
    near(inf.differences.se[0], std::sqrt(prior[0] + prior[8] - 2 * prior[2]));
    near(inf.differences.covariance[1], prior[1] - prior[2] - prior[7] + prior[8]);
    near(r.blup[0], random[0]);
    near(r.blup[4], random[2]);
    Criteria info;
    CHECK(criteria(r, info) == N4M_OK);
    near(info.aic, -2 * r.likelihood + (reml ? 0 : 4));
    near(info.bic, -2 * r.likelihood + (reml ? 0 : 2 * std::log(num(n))));
    Delta delta;
    CHECK(variance_function(
              r,
              [](auto& v, Vector& grad) {
                  double den = v[0] + v[3] / 3;
                  grad = {v[3] / (3 * den * den), 0, 0, -v[0] / (3 * den * den)};
                  return v[0] / den;
              },
              delta)
          == N4M_OK);
    CHECK(delta.se);
    near(*delta.se,
         std::sqrt(mul(mul(delta.gradient, inverse(r.ai, k, ld), k), delta.gradient, k)[0]));
    opt.square_bytes = 4;
    CHECK(evaluate(d, opt, theta, r) == N4M_ERR_OUT_OF_MEMORY && r.report.required_bytes > 4);
}
void design() {
    Keys key{10, 20, 10, 20}, lookup{1, 1, 2, 2};
    Vector z{2, 4, 0, 1}, table{3, 5};
    Design spec{{{Kind::factor, {10, 20}, 1},
                 {Kind::numeric},
                 {Kind::lookup, {2, 1}, 0, 1, view(table, 1)}},
                {{0}, {1}, {0, 1}, {2}}};
    Encoded e;
    std::vector<Column> values{{key.data()}, {nullptr, view(z, 1)}, {lookup.data()}};
    CHECK(encode(spec, 4, values, e) == N4M_OK);
    compare(e.x, {1, 1, 2, 2, 5, 1, 0, 4, 0, 5, 1, 1, 0, 0, 3, 1, 0, 1, 0, 3});
    CHECK(e.rank.rank == 4 && estimable(e.rank, {1, 1, 2, 2, 5})
          && !estimable(e.rank, {0, 0, 0, 0, 1}));
    key[0] = 42;
    CHECK(encode(spec, 4, values, e) == N4M_ERR_INVALID_ARGUMENT);
    key[0] = 10;
    lookup[2] = 9;
    CHECK(encode(spec, 4, values, e) == N4M_ERR_INVALID_ARGUMENT);
    spec.variables[2].keys = {1, 1};
    CHECK(encode(spec, 4, values, e) == N4M_ERR_INVALID_ARGUMENT);
    Contrast m;
    CHECK(margin({{{1, 0}}, {{1, 1}}}, {}, m) == N4M_OK);
    compare(m.fixed, {1, .5});
}
void constrained() {
    size_t n = 48, g = 12;
    Vector y(n), x(n, 1), K(g * g);
    Indices id(n);
    for (size_t i = 0; i < g; ++i)
        K[i * g + i] = 1;
    for (size_t i = 0; i < n; ++i) {
        id[i] = i % g;
        y[i] = 3 + std::sin(2 * num(i % g)) + .5 * std::cos(1.7 * num(i));
    }
    Data d{n,
           1,
           0,
           view(x, 1),
           y.data(),
           nullptr,
           nullptr,
           {},
           {{Covariance::vm, g, id.data(), view(K, g)}, {Covariance::ide, g, id.data()}}};
    Result r;
    CHECK(fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT && r.report.reason == Reason::confounded);
    Constraints c{{0, 0, .2}, {INFINITY, INFINITY, .2}, {1, -2, 0}, {0}};
    Options opt;
    opt.constraints = &c;
    r = solve(d, opt);
    near(r.variance[0], 2 * r.variance[1]);
    near(r.variance[2], .2);
    near(2 * r.score[0] + r.score[1], 0, 2e-6);
    CHECK(r.parameters == 1 && r.free_information.size() == 1);
    auto expression = [](const Vector& v, Vector& grad) {
        grad = {1, 1, 0};
        return v[0] + v[1];
    };
    Delta se;
    CHECK(variance_function(r, expression, se) == N4M_OK && se.se);
    near(*se.se, 1 / std::sqrt(r.ai[0]));
    Criteria info;
    CHECK(criteria(r, info) == N4M_OK);
    near(info.aic, 2 - 2 * r.likelihood);
    c.upper[0] = .1;
    r = solve(d, opt);
    near(r.variance[0], .1);
    CHECK(variance_function(r, expression, se) == N4M_OK && !se.se);
    c.lower[1] = .2;
    CHECK(fit(d, opt, r) == N4M_ERR_INVALID_ARGUMENT);
    c = {{.2, .3, .4}, {.2, .3, .4}};
    r = solve(d, opt);
    compare(r.variance, c.lower);
    CHECK(r.free.empty());
    d.terms.erase(d.terms.begin());
    CHECK(fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT);
    d.terms.front().type = Covariance::idv;
    d.plots = g;
    CHECK(fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT && r.report.reason == Reason::confounded);
    CHECK(evaluate(d, {}, {.4, .5}, r) == N4M_OK);
    c = {{0, .2}, {INFINITY, .2}};
    r = solve(d, opt);
    near(r.variance.back(), .2);
    d.plots = n;
    auto old = solve(d);
    // A held-out response must not affect its level BLUP.
    y[0] = NAN;
    auto missing = solve(d);
    CHECK(missing.report.dropped == Indices{0});
    y[0] = 3.5;
    d.terms.clear();
    d.entities = g;
    d.entity = id.data();
    d.kernels = {view(K, g)};
    auto spectral = solve(d);
    compare(old.variance, spectral.variance, 1e-6);
    auto bound = solve(d, opt);
    near(bound.variance[1], .2);
    c.lower[0] = 2;
    auto limited = solve(d, opt);
    near(limited.variance[0], 2);
    CHECK(limited.report.active == Indices{0} && limited.free_information.empty());
    c.start = {1, .2};
    CHECK(fit(d, opt, r) == N4M_ERR_INVALID_ARGUMENT);
    Inference inf;
    CHECK(contrast(d, spectral, {{{1}, {{0, 0}}}}, {}, inf) == N4M_OK);
    std::vector<Prediction> pred;
    CHECK(predict(d, spectral, 1, {1}, Vector(K.begin(), K.begin() + 12), {1}, pred) == N4M_OK);
    near(pred[0].pev, inf.means.covariance.front());
}
void stages() {
    Indices id{0, 0, 1, 2, 3, 1, 2, 2, 3, 0, 1}, block;
    Vector y{3, 1, 6, 2, 8, 7, 3, 2, 9, 1, 5},
        K{1, .2, 0, 0, .2, 1, .1, 0, 0, .1, 1, .4, 0, 0, .4, 1};
    size_t n = y.size();
    Vector x(n * 4), one(n, 1), grid(16);
    for (size_t i = 0; i < n; ++i) {
        block.push_back(i % 3);
        x[4 * i + id[i]] = 1;
    }
    for (size_t i = 0; i < 4; ++i)
        grid[5 * i] = 1;
    Data d{
        n, 4, 0, view(x, 4), y.data(), nullptr, nullptr, {}, {{Covariance::idv, 3, block.data()}}};
    Result r;
    CHECK(evaluate(d, {}, {.7, 1}, r) == N4M_OK);
    Keys keys{1, 3, 5, 7};
    gen::Trial trial;
    CHECK(gen::stage_means(d, r, keys, view(grid, 4), trial) == N4M_OK);
    d.columns = 1;
    d.x = view(one, 1);
    d.terms.push_back({Covariance::vm, 4, id.data(), view(K, 4)});
    CHECK(evaluate(d, {}, {.7, 1.3, 1}, r) == N4M_OK);
    gen::Staged fit;
    CHECK(gen::stage_fit({trial}, keys, view(K, 4), 1, view(one, 1), {}, fit, 1.3) == N4M_OK);
    compare(fit.fit.blue, r.blue);
    compare(fit.blup, Vector(r.blup.begin() + 3, r.blup.end()));
    auto full = fit.blup;
    // Two independent fields, permuted genotype keys and separate trial
    // intercepts. Stage two must retain the determinant of both blocks.
    gen::Trial second = trial;
    std::reverse(second.ids.begin(), second.ids.end());
    for (double& z : second.means)
        z += 4;
    Vector fixed(16), joint_x(4 * n), joint_y = y;
    Indices joint_id = id, joint_block = block;
    for (size_t i = 0; i < 8; ++i) {
        fixed[2 * i] = 1;
        fixed[2 * i + 1] = i >= 4 ? 1 : 0;
    }
    for (size_t i = 0; i < n; ++i) {
        joint_x[2 * i] = joint_x[2 * (n + i)] = joint_x[2 * (n + i) + 1] = 1;
        joint_y.push_back(y[i] + 4);
        joint_id.push_back(3 - id[i]);
        joint_block.push_back(block[i] + 3);
    }
    Data joint{2 * n,
               2,
               0,
               view(joint_x, 2),
               joint_y.data(),
               nullptr,
               nullptr,
               {},
               {{Covariance::idv, 6, joint_block.data()},
                {Covariance::vm, 4, joint_id.data(), view(K, 4)}}};
    Result both;
    CHECK(evaluate(joint, {}, {.7, 1.3, 1}, both) == N4M_OK);
    CHECK(gen::stage_fit({trial, second}, keys, view(K, 4), 2, view(fixed, 2), {}, fit, 1.3)
          == N4M_OK);
    compare(fit.fit.blue, both.blue);
    compare(fit.blup, Vector(both.blup.begin() + 6, both.blup.end()));
    near(fit.fit.score.front(), both.score[1]);
    Vector V(64), means = trial.means;
    means.insert(means.end(), second.means.begin(), second.means.end());
    for (size_t i = 0; i < 8; ++i)
        for (size_t j = 0; j < 8; ++j) {
            size_t l = i < 4 ? i : 7 - i, u = j < 4 ? j : 7 - j;
            V[i * 8 + j] =
                1.3 * K[l * 4 + u] + (i / 4 == j / 4 ? trial.covariance[(i % 4) * 4 + j % 4] : 0.);
        }
    double ld = 0;
    auto J = inverse(V, 8, ld), JX = mul(J, fixed, 8),
         C = inverse(mul(transpose(fixed, 8), JX, 8), 2, ld);
    auto P = mul(mul(JX, C, 2), transpose(JX, 8), 2);
    for (size_t i = 0; i < 64; ++i)
        P[i] = J[i] - P[i];
    near(fit.fit.likelihood,
         -.5 * (ld + 6 * std::log(2 * std::acos(-1.)) + mul(mul(means, P, 8), means, 8)[0]));
    CHECK(gen::stage_fit({trial}, keys, view(K, 4), 1, view(one, 1), {}, fit) == N4M_OK);
    near(fit.fit.variance[1], 1);
    for (size_t i = 0; i < 16; ++i)
        if (i % 5)
            trial.covariance[i] = 0;
    CHECK(gen::stage_fit({trial}, keys, view(K, 4), 1, view(one, 1), {}, fit, 1.3) == N4M_OK);
    CHECK(std::abs(fit.blup[0] - full[0]) > 1e-3);
    trial.ids[0] = 9;
    CHECK(gen::stage_fit({trial}, keys, view(K, 4), 1, view(one, 1), {}, fit, 1.3)
          == N4M_ERR_INVALID_ARGUMENT);
    // Two disconnected sets of fixed genotype and site effects.
    Vector alias{1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1};
    Indices entity(6);
    d = {6, 2, 1, view(alias, 2), y.data(), entity.data(), nullptr, {}};
    CHECK(evaluate(d, {}, {1}, r) == N4M_OK && r.report.rank == 1);
    Inference inf;
    CHECK(contrast(d, r, {{{1, 0}}, {{1, 1}}}, {}, inf) == N4M_OK);
    CHECK(!inf.means.estimable[0] && inf.means.estimable[1]);
    Vector diagonal{1, 0, 0, 1};
    CHECK(gen::stage_means(d, r, {1, 2}, view(diagonal, 2), trial) == N4M_OK);
    CHECK(trial.means.size() == 1);
    CHECK(contrast(d, r, {{{1, 0}}, {{0, -1}}}, {{0, 1}}, inf) == N4M_OK);
    CHECK(!inf.means.estimable[0] && !inf.means.estimable[1] && inf.differences.estimable[0]);
    near(trial.basis[0], trial.basis[1]);
    d.plots = 2;
    d.x = view(diagonal, 2);
    CHECK(n4m::core::mixed::fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(evaluate(d, {}, {1}, r) == N4M_OK);
    CHECK(gen::stage_means(d, r, {1, 2}, view(diagonal, 2), trial) == N4M_OK);
    compare(trial.means, {3, 1});
    compare(trial.covariance, diagonal);
    Vector same{1, 0, 1, 0};
    CHECK(gen::stage_means(d, r, {1, 2}, view(same, 2), trial) == N4M_OK);
    CHECK(trial.means.size() == 1 && trial.basis.size() == 2);
    near(trial.covariance[0], 2);
}
void panels() {
    gen::Ranking rank;
    CHECK(gen::candidate_rank({4, 2, 1, 3}, {2, 1, 2, 3}, rank, {}, 2) == N4M_OK);
    CHECK(rank.rank == Indices({2, 4, 2, 1}) && rank.order == Indices({3, 2, 0}));
    CHECK(gen::candidate_rank({1, 3, 2, 4}, {2, 3, 1, 2}, rank, {1, 1, 0, 0}, 1) == N4M_OK);
    CHECK(rank.order == Indices({3, 1}) && rank.rank == Indices({2, 1, 2, 1}));
    CHECK(gen::candidate_rank({1, 1}, {1, 2}, rank) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(gen::candidate_rank({1, 2}, {1, NAN}, rank) == N4M_ERR_INVALID_ARGUMENT);
    gen::Panels obs{{0, 2}, {0, 3}};
    Keys chr{1, 1, 1, 1, 1};
    Indices bins{0, 0, 1, 1, 1};
    std::vector<gen::Panels> draws;
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 2; j < 5; ++j)
            for (size_t l = 0; l < 2; ++l)
                for (size_t h = 2; h < 5; ++h)
                    draws.push_back({{i, j}, {l, h}});
    gen::Stability a, b;
    CHECK(gen::panel_stability(obs, chr, bins, a, {0, 375, &draws, true}) == N4M_OK);
    near(a.mean, 1. / 3);
    near(a.excess, 0);
    near(a.upper_tail, 2. / 3);
    compare(a.inclusion, {1, 0, .5, .5, 0});
    CHECK(gen::panel_stability(obs, chr, bins, a) == N4M_OK);
    CHECK(gen::panel_stability(obs, chr, bins, b) == N4M_OK && a.null_means == b.null_means);
    near(a.upper_tail,
         (1
          + num(static_cast<size_t>(std::count_if(a.null_means.begin(),
                                                  a.null_means.end(),
                                                  [](double x) {
                                                      return x >= 1. / 3;
                                                  }))))
             / 1000);
    draws[0][0] = {0, 1};
    CHECK(gen::panel_stability(obs, chr, bins, a, {0, 375, &draws, true})
          == N4M_ERR_INVALID_ARGUMENT);
    CHECK(gen::panel_stability({{}, {}}, chr, bins, a) == N4M_ERR_INVALID_ARGUMENT);
    // The same panels in another order are a tie.
    gen::Panels replicates{{0, 1, 2}, {0, 1, 3}, {0, 3, 4}, {1, 2, 4}};
    std::sort(replicates.begin(), replicates.end());
    std::vector<gen::Panels> orders;
    do
        orders.push_back(replicates);
    while (std::next_permutation(replicates.begin(), replicates.end()));
    for (auto& order : orders) {
        CHECK(gen::panel_stability(order, chr, {}, a, {0, 375, &orders, true}) == N4M_OK);
        near(a.upper_tail, 1);
    }
}
void correlated_trials() {
    // Orthogonal genotype contrasts give an exact interior REML optimum.
    // Subtract the sampling variance of a two-plot mean from each diagonal.
    Vector x, y, a, b;
    std::vector<size_t> id;
    for (size_t g = 0; g < 4; ++g) {
        double u = g < 2 ? -2. : 2.;
        double v = .5 * u + (g % 2 ? 2. : -2.);
        for (size_t t = 0; t < 2; ++t)
            for (double error : {-.5, .5}) {
                id.push_back(g);
                a.push_back(1. - num(t));
                b.push_back(num(t));
                x.insert(x.end(), {1., num(t)});
                y.push_back((t ? v : u) + error);
            }
    }
    Data data{y.size(), 2, 4, view(x, 2), y.data(), id.data(), nullptr, {}};
    data.terms = {{Covariance::idv, 4, id.data(), {}, nullptr, 1, a.data()},
                  {Covariance::idv, 4, id.data(), {}, nullptr, 1, b.data()}};
    Result r;
    Structure trial, error;
    trial.kind = "us";
    trial.width = 2;
    error.kind = "idv";
    error.first = 2;
    error.offset = 3;
    r.structured.blocks = {trial, error};
    try {
        fit_structured(data, {}, {}, r);
    } catch (n4m_status_t status) {
        throw std::runtime_error("structured fit status " + std::to_string(status));
    }
    CHECK(r.report.status == N4M_OK && r.report.projected_score < 1e-8);
    CHECK(!r.structured.boundary && r.structured.panels.size() >= 4);
    compare(r.variance, {16. / 3 - .25, 8. / 3, 20. / 3 - .25, .5}, 1e-6);
    auto& g = r.structured.blocks.front().matrix;
    near(g[1], g[2]);
    near(g[1], 8. / 3, 1e-6);
}

void random_regression() {
    const size_t n = 20000;
    Vector x(n), y(n), fixed(n, 1);
    std::vector<size_t> entity(n), trial(n);
    for (size_t i = 0; i < n; ++i) {
        entity[i] = i % 8;
        trial[i] = i / 8 % 2;
        x[i] = num(i) / num(n);
        y[i] = 1e6 + num(i % 8) * x[i] + std::cos(num(i));
    }
    Data d{n, 1, 0, view(fixed, 1), y.data(), nullptr, nullptr, {}};
    d.terms = {{Covariance::idv, 8, entity.data()},
               {Covariance::idv, 8, entity.data(), {}, nullptr, 1, x.data()}};
    d.residual = trial.data();
    d.strata = 2;
    Options opt;
    opt.square_bytes = 36 * 36 * sizeof(double);
    Result model;
    Vector theta{2, 1, 1, 2};
    CHECK(evaluate(d, opt, theta, model) == N4M_OK);
    CHECK(model.reduced.d.size() <= 36);
    for (size_t h = 0; h < theta.size(); ++h) {
        Result plus, minus;
        double step = 1e-5;
        theta[h] += step;
        CHECK(evaluate(d, opt, theta, plus) == N4M_OK);
        theta[h] -= 2 * step;
        CHECK(evaluate(d, opt, theta, minus) == N4M_OK);
        theta[h] += step;
        near(model.score[h], (plus.likelihood - minus.likelihood) / (2 * step), 1e-6);
    }
}
}  // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "terms") == 0) {
            for (std::string line; std::getline(std::cin, line);) {
                try {
                    const auto form = parse_formula(line);
                    std::cout << form.intercept;
                    for (auto& product : form.terms) {
                        char sep = ' ';
                        for (auto& atom : product) {
                            std::cout << sep << atom.label;
                            sep = ':';
                        }
                    }
                } catch (const std::invalid_argument& error) {
                    std::cout << error.what();
                }
                std::cout << '\n';
            }
        } else if (argc == 2 && std::strcmp(argv[1], "scale") == 0)
            benchmark();
        else if (argc == 2 && std::strcmp(argv[1], "reference") == 0)
            reference();
        else {
            // The four vpredict expressions in section 4 of the manual.
            Result v;
            v.report.status = N4M_OK;
            v.variance = {1, 2, 4, 1, 3, 2, 5};
            std::string name;
            auto estimate = [&](const char* text) {
                return vpredict(v, Strings(7), text, name, false).value;
            };
            near(estimate("heritA ~ 4*V1/(V1 + V5)"), 1);
            near(estimate("heritB ~ 4*V3/(V3 + V7)"), 16. / 9.);
            near(estimate("gc ~ V2/sqrt((V1*V3))"), 1);
            near(estimate("pc ~ (V2+V6)/sqrt(((V1 + V5)*(V3 + V7)))"), 2. / 3.);
            correlated_trials();
            random_regression();
            design();
            for (bool split : {true, false})
                for (bool reml : {true, false})
                    dense(split, reml);
            constrained();
            stages();
            panels();
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
