// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

#include "core/common/linalg.h"
#include "core/common/spd.hpp"
#include "core/common/svd.h"
#include "core/mixed/reml.hpp"

namespace {
using namespace n4m::core::mixed;
namespace spd = n4m::core::spd;
int failures = 0;
#define CHECK_TEST(expr)                                        \
    do {                                                        \
        if (!(expr)) {                                          \
            std::printf("FAIL line %d: %s\n", __LINE__, #expr); \
            ++failures;                                         \
        }                                                       \
    } while (false)
#define REQUIRE_TEST(expr)                                      \
    do {                                                        \
        if (!(expr)) {                                          \
            std::printf("FAIL line %d: %s\n", __LINE__, #expr); \
            ++failures;                                         \
            return;                                             \
        }                                                       \
    } while (false)
void near(double actual, double expected, double tol = 1e-9) {
    if (!(std::abs(actual - expected) <= tol * std::max(1., std::abs(expected)))) {
        ++failures;
        std::printf("FAIL %.16g expected %.16g tolerance %g\n", actual, expected, tol);
    }
}
void compare(const Vector& a, const Vector& b, double tol = 1e-9) {
    REQUIRE_TEST(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i)
        near(a[i], b[i], tol);
}
double num(size_t i) {
    return static_cast<double>(i);
}
Matrix view(const Vector& v, size_t stride) {
    return {v.data(), static_cast<int64_t>(stride), 1};
}
bool fitted(const Data& d, Options opt, Result& result) {
    if (fit(d, opt, result) == N4M_OK)
        return true;
    auto& r = result.report;
    std::printf("status %d reason %d iter %zu cuts %zu score %g step %g\n",
                static_cast<int>(r.status),
                static_cast<int>(r.reason),
                r.iterations,
                r.cuts,
                r.projected_score,
                r.relative_step);
    return false;
}

// Independent tiny plot-space oracle. Gauss-Jordan on SPD matrices, explicit
// projectors and normal equations are confined to this well-conditioned test.
Vector invert(Vector a, size_t n, double& logdet) {
    Vector b(n * n);
    for (size_t i = 0; i < n; ++i)
        b[i * n + i] = 1;
    for (size_t i = 0; i < n; ++i) {
        double pivot = a[i * n + i];
        logdet += std::log(pivot);
        for (size_t j = 0; j < n; ++j) {
            a[i * n + j] /= pivot;
            b[i * n + j] /= pivot;
        }
        for (size_t j = 0; j < n; ++j)
            if (i != j) {
                double f = a[j * n + i];
                for (size_t h = 0; h < n; ++h) {
                    a[j * n + h] -= f * a[i * n + h];
                    b[j * n + h] -= f * b[i * n + h];
                }
            }
    }
    return b;
}

Vector multiply(const Vector& a, const Vector& b, size_t n, size_t inner, size_t cols) {
    Vector c(n * cols);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < cols; ++j)
            for (size_t h = 0; h < inner; ++h)
                c[i * cols + j] += a[i * inner + h] * b[h * cols + j];
    return c;
}

void dense(const Data& data, bool reml, Route route, const Vector& t) {
    const size_t n = data.plots, g = data.entities, k = t.size();
    Vector x(n * 2), xt(n * 2), y(data.y, data.y + n), cov(n * n);
    std::vector<Vector> derivative(k, Vector(n * n));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < 2; ++j)
            xt[j * n + i] = x[2 * i + j] = data.x.data[3 * i + j];
        for (size_t j = 0; j < n; ++j) {
            for (size_t h = 0; h < k; ++h) {
                double d = h == k - 1 ? (i == j ? 1 / data.weight[i] : 0)
                                      : data.kernels[h].data[data.entity[i] * g + data.entity[j]];
                derivative[h][i * n + j] = d;
                cov[i * n + j] += t[h] * d;
            }
        }
    }
    double ld = 0, fixed = 0;
    auto J = invert(cov, n, ld);
    auto JX = multiply(J, x, n, n, 2);
    auto C = invert(multiply(xt, JX, 2, n, 2), 2, fixed);
    auto fit_map = multiply(C, multiply(xt, J, 2, n, n), 2, 2, n);
    auto beta = multiply(fit_map, y, 2, n, 1);
    auto proj = multiply(JX, fit_map, n, 2, n);
    for (size_t i = 0; i < n * n; ++i)
        proj[i] = J[i] - proj[i];
    auto z = multiply(proj, y, n, n, 1);
    double ll = -.5
                * (num(n - (reml ? 2 : 0)) * std::log(2 * std::acos(-1.)) + ld + (reml ? fixed : 0)
                   + multiply(z, y, 1, n, 1)[0]);
    Options opt{reml, route};
    Result r;
    REQUIRE_TEST(evaluate(data, opt, t, r) == N4M_OK);
    compare(r.blue, beta);
    near(r.likelihood, ll);
    for (size_t h = 0; h < k; ++h) {
        auto f = multiply(derivative[h], z, n, n, 1);
        double trace = 0;
        for (size_t i = 0; i < n * n; ++i)
            trace += (reml ? proj : J)[i] * derivative[h][i];
        near(r.score[h], .5 * (multiply(f, z, 1, n, 1)[0] - trace));
        for (size_t j = 0; j < k; ++j) {
            auto v = multiply(derivative[j], z, n, n, 1);
            near(r.ai[h * k + j], .5 * multiply(f, multiply(proj, v, n, n, 1), 1, n, 1)[0]);
        }
        Result plus, minus;
        Vector shifted = t;
        shifted[h] += 1e-5;
        REQUIRE_TEST(evaluate(data, opt, shifted, plus) == N4M_OK);
        shifted[h] -= 2e-5;
        REQUIRE_TEST(evaluate(data, opt, shifted, minus) == N4M_OK);
        near(r.score[h], (plus.likelihood - minus.likelihood) / 2e-5, 1e-7);
    }
    compare(r.ai, r.free_information);
    Vector row, diag, H(n), target{1, -.7};
    double prior = 0;
    for (size_t h = 0; h + 1 < k; ++h) {
        const auto* kernel = data.kernels[h].data;
        for (size_t i = 0; i < g; ++i) {
            double blup = 0;
            for (size_t j = 0; j < n; ++j) {
                double u = t[h] * kernel[i * g + data.entity[j]];
                blup += u * z[j];
                if (i == g - 1)
                    H[j] += u;
            }
            near(r.blup[h * g + i], blup);
        }
        for (size_t i = 0; i < g - 1; ++i)
            row.push_back(kernel[(g - 1) * g + i]);
        diag.push_back(kernel[g * g - 1]);
        prior += diag.back() * t[h];
    }
    std::vector<Prediction> pred;
    REQUIRE_TEST(predict(data, r, 1, target, row, diag, pred) == N4M_OK);
    near(pred[0].mean, multiply(target, beta, 1, 2, 1)[0] + multiply(H, z, 1, n, 1)[0]);
    auto adj = multiply(H, JX, 1, n, 2);
    for (size_t i = 0; i < 2; ++i)
        adj[i] -= target[i];
    near(pred[0].pev,
         prior - multiply(H, multiply(J, H, n, n, 1), 1, n, 1)[0]
             + multiply(adj, multiply(C, adj, 2, 2, 1), 1, 2, 1)[0]);
    Vector rows = row, priors = diag;
    rows.insert(rows.end(), row.begin(), row.end());
    priors.insert(priors.end(), diag.begin(), diag.end());
    REQUIRE_TEST(predict(data, r, 2, {1, -.7, 1, .3}, rows, priors, pred) == N4M_OK);
    near(pred[1].mean - pred[0].mean, beta[1]);
    row[0] += 1;
    CHECK_TEST(predict(data, r, 1, target, row, diag, pred) == N4M_ERR_INVALID_ARGUMENT);
}

void kernels() {
    constexpr size_t g = 10, n = 45;
    Vector K(g * g), H(g * g), x(3 * n), y(n), w(n);
    std::vector<size_t> id(n);
    for (size_t i = 0; i < g; ++i)
        for (size_t j = 0; j < g; ++j) {
            // Two identical rows in the observed block. Last entity is held out.
            K[i * g + j] = std::pow(.6, std::abs(num(i == 1 ? 0 : i) - num(j == 1 ? 0 : j)));
            H[i * g + j] = std::pow(-.5, std::abs(num(i) - num(j)));
        }
    for (size_t i = 0; i < n; ++i) {
        id[i] = i % (g - 1);
        w[i] = .5 + num(i % 4) / 3;
        x[i * 3] = 1;
        x[i * 3 + 1] = std::cos(num(i));
        y[i] = .25 + x[i * 3 + 1] + std::cos(.7 * num(id[i])) + std::sin(2.4 * num(id[i]))
               + std::sin(.4 * num(i));
    }
    Data d{n, 2, g, view(x, 3), y.data(), id.data(), w.data(), {view(K, g)}};
    for (bool reml : {true, false}) {
        dense(d, reml, Route::spectral, {.9, .7});
        dense(d, reml, Route::general, {.9, .7});
        d.kernels.push_back(view(H, g));
        dense(d, reml, Route::general, {.9, .3, .7});
        d.kernels.pop_back();
    }
    Result a, b;
    d.kernels.push_back(view(H, g));
    REQUIRE_TEST(fitted(d, {}, a));
    CHECK_TEST(a.report.projected_score < 1e-8 && a.report.relative_step < 1e-6);
    CHECK_TEST(fit(d, {true, Route::spectral}, b) == N4M_ERR_INVALID_ARGUMENT);
    for (size_t i = 0; i < g * g; ++i)
        H[i] = K[i] + 1e-9 * H[i];
    REQUIRE_TEST(evaluate(d, {}, {.4, .5, .7}, b) == N4M_OK);
    CHECK_TEST(b.report.condition > 1e8 && b.report.weak_direction.size() == 3);
    REQUIRE_TEST(fitted(d, {}, b));
    CHECK_TEST(b.report.condition > 1e8);
    std::copy(K.begin(), K.end(), H.begin());
    CHECK_TEST(fit(d, {}, b) == N4M_ERR_INVALID_ARGUMENT);
    CHECK_TEST(b.report.reason == Reason::confounded);
    CHECK_TEST(b.report.confounded == std::vector<size_t>({0, 1}));
    d.kernels.pop_back();
    K[1] = K[g] = 2;
    CHECK_TEST(fit(d, {}, b) == N4M_ERR_INVALID_ARGUMENT);
    CHECK_TEST(b.report.reason == Reason::kernel);
    d.kernels.clear();
    REQUIRE_TEST(fitted(d, {}, b));
    std::fill(y.begin(), y.end(), 1.);
    CHECK_TEST(fit(d, {}, b) != N4M_OK);
    CHECK_TEST(b.report.reason == Reason::no_variation);
}

void primitives() {
    constexpr size_t n = 83, ld = n + 3, q = 3;
    Vector L(n * ld, 0), A(n * ld, NAN), B(n * 5, -1);
    double expected = 0;
    for (size_t i = 0; i < n; ++i) {
        L[i * ld + i] = 1 + num(i) / 100.;
        expected += 2 * std::log(L[i * ld + i]);
        for (size_t j = 0; j < i; ++j)
            L[i * ld + j] = .03 * std::sin(num(i + 3 * j));
    }
    spd::syrk(n, n, .5, L.data(), ld, 0, A.data(), ld);
    spd::syrk(n, n, .25, L.data(), ld, 1.5, A.data(), ld);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = 0;
            for (size_t h = 0; h < n; ++h)
                s += L[i * ld + h] * L[j * ld + h];
            near(A[i * ld + j], s);
        }
        CHECK_TEST(std::isnan(A[i * ld + i + 1]));
        for (size_t j = 0; j < q; ++j)
            B[i * 5 + j] = std::sin(num(i + j));
    }
    Vector original = A, rhs = B;
    REQUIRE_TEST(spd::factor(A.data(), n, ld) == n);
    near(spd::logdet(A.data(), n, ld), expected);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j)
            near(A[i * ld + j], L[i * ld + j]);
    spd::solve(A.data(), n, ld, B.data(), q, 5, false);
    spd::solve(A.data(), n, ld, B.data(), q, 5, true);
    REQUIRE_TEST(spd::inverse(A.data(), n, ld) == N4M_OK);
    auto sym = [](const Vector& v, size_t i, size_t j) {
        return v[std::max(i, j) * ld + std::min(i, j)];
    };
    for (size_t i = 0; i < n; ++i) {
        CHECK_TEST(B[i * 5 + 4] == -1 && std::isnan(A[i * ld + i + 1]));
        for (size_t j = 0; j < n + q; ++j) {
            double s = 0;
            for (size_t h = 0; h < n; ++h)
                s += sym(original, i, h) * (j < n ? sym(A, h, j) : B[h * 5 + j - n]);
            near(s, j < n ? (i == j ? 1. : 0.) : rhs[i * 5 + j - n]);
        }
    }
    Vector bad{1, 2, 2, 1};
    CHECK_TEST(spd::factor(bad.data(), 2, 2) == 1);
    Vector repeated{2, 1, 0, 1, 2, 0, 0, 0, 3}, eig(3), orig = repeated;
    REQUIRE_TEST(spd::eigen(repeated.data(), 3, eig.data()) == N4M_OK);
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 3; ++j) {
            double s = 0;
            for (size_t h = 0; h < 3; ++h)
                s += repeated[3 * i + h] * eig[h] * repeated[3 * j + h];
            near(s, orig[3 * i + j]);
        }
}

// Equal columns leave residuals around 1e-170, whose squares underflow.
// A reflector at both ends of the range of a double.
void extreme_columns() {
    for (int exponent : {-1000, -600, -460, 0, 511, 1000}) {
        const double x = std::ldexp(1., exponent);
        std::vector<double> a{x, x}, b{0, 0};
        double tau = 0;
        CHECK_TEST(n4m_householder_qr(a.data(), 2, 1, &tau) == N4M_OK);
        b[0] = a[0];
        CHECK_TEST(n4m_apply_q(a.data(), 2, 1, &tau, b.data()) == N4M_OK);
        for (double v : b)
            CHECK_TEST(std::abs(v / x - 1) < 1e-15);
    }
}
void equal_columns() {
    for (auto [rows, cols] : {std::pair<size_t, size_t>{24, 24}, {163, 33}}) {
        Vector a(rows * cols, 1), u(rows * cols), v(cols * cols), d(cols);
        n4m::core::RankQR qr;
        REQUIRE_TEST(n4m::core::rank_qr(a.data(), rows, cols, rows, nullptr, qr) == N4M_OK);
        CHECK_TEST(qr.rank == 1);
        for (double x : qr.rows)
            near(std::abs(x), std::sqrt(static_cast<double>(rows)));
        a.assign(rows * cols, 1);
        REQUIRE_TEST(n4m_svd_compact(a.data(),
                                     static_cast<int64_t>(rows),
                                     static_cast<int64_t>(cols),
                                     u.data(),
                                     d.data(),
                                     v.data())
                     == N4M_OK);
        near(d[0], std::sqrt(static_cast<double>(rows * cols)));
        for (size_t j = 1; j < cols; ++j)
            CHECK_TEST(std::abs(d[j]) < 1e-12);
    }
}

// Rows copied from a few groups leave a large null space, which used to
// reach subnormal values in the iteration and lose orthogonality.
void null_space() {
    std::mt19937 draw(0);
    const size_t n = 200, groups = 5, width = 40;
    Vector table(groups * width), copies(n * width), gram(n * n), values(n);
    for (auto& v : table)
        v = draw() % 2 ? 1. : -1.;
    for (size_t i = 0; i < n; ++i)
        std::copy_n(table.begin() + static_cast<std::ptrdiff_t>(draw() % groups * width),
                    width,
                    copies.begin() + static_cast<std::ptrdiff_t>(i * width));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            gram[i * n + j] =
                std::inner_product(
                    &copies[i * width], &copies[i * width] + width, &copies[j * width], 0.)
                / width;
    Vector vectors = gram;
    REQUIRE_TEST(spd::eigen(vectors.data(), n, values.data()) == N4M_OK);
    for (size_t i = 0; i < n; i += 3)
        for (size_t j = 0; j < n; j += 7) {
            double unit = 0, s = 0;
            for (size_t h = 0; h < n; ++h) {
                double product = vectors[i * n + h] * vectors[j * n + h];
                unit += product;
                s += product * values[h];
            }
            CHECK_TEST(std::abs(unit - (i == j ? 1. : 0.)) < 1e-12);
            CHECK_TEST(std::abs(s - gram[i * n + j]) < 1e-12);
        }
}

void refusals() {
    Vector x(12, 1), y{2, 1, 3, 4, 0, 5}, K(36);
    std::vector<size_t> id{0, 1, 2, 3, 4, 5};
    for (size_t i = 0; i < 6; ++i)
        K[7 * i] = 1;
    Data d{6, 1, 6, view(x, 1), y.data(), id.data(), nullptr, {view(K, 6)}};
    Result r;
    CHECK_TEST(fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT);
    CHECK_TEST(r.report.reason == Reason::confounded);
    // Not proportional in the raw space, identical after fixed projection.
    for (double& v : K)
        v += 3;
    CHECK_TEST(fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT);
    CHECK_TEST(r.report.reason == Reason::confounded);
    d.kernels.clear();
    d.columns = 0;
    REQUIRE_TEST(fitted(d, {}, r));
    near(r.variance.back(), 55. / 6);
    d.columns = 1;
    d.plots = 1;
    CHECK_TEST(fit(d, {}, r) == N4M_ERR_INVALID_ARGUMENT);
    CHECK_TEST(r.report.reason == Reason::saturated);
    d.plots = 6;
    d.columns = 2;
    d.x = view(x, 2);
    for (size_t i = 0; i < 6; ++i)
        x[i * 2 + 1] = 1e-12 * num(i);
    REQUIRE_TEST(fitted(d, {}, r));
    CHECK_TEST(r.report.rank == 2);
}

void reference() {
    constexpr size_t n = 48, g = 12;
    Vector K(g * g), x(2 * n), w(n), y(n);
    std::vector<size_t> id(n);
    for (size_t i = 0; i < n; ++i) {
        id[i] = i % g;
        K[id[i] * (g + 1)] = 1;
        x[i] = 1;
        x[n + i] = num(i % 7) - 3;
        w[i] = (2 + num(i % 5)) / 4;
        y[i] = 3 + x[n + i] / 4 + std::sin(2 * num(id[i])) + std::cos(1.7 * num(i)) / 2;
    }
    Data d{n, 2, g, {x.data(), 1, n}, y.data(), id.data(), w.data(), {view(K, g)}};
    // lme4 2.0-1. Regenerate with parity/genomic/mixed_core.R.
    for (bool reml : {true, false}) {
        Vector ref = reml ? Vector{-44.0743374466997864,
                                   .4771654383587649,
                                   .1637537366677805,
                                   3.0517847577792927,
                                   .2521973753603663,
                                   -.1720131606466581}
                          : Vector{-40.850925437790707,
                                   .4348698458199091,
                                   .1592257028613877,
                                   3.0517647254918336,
                                   .2523045517141717,
                                   -.1710091497537588};
        Result a, b;
        REQUIRE_TEST(fitted(d, {reml}, a));
        REQUIRE_TEST(fitted(d, {reml, Route::general}, b));
        for (auto* r : {&a, &b}) {
            near((r->likelihood - ref[0]) / 46, 0, 1e-7);
            compare({r->variance[0], r->variance[1], r->blue[0], r->blue[1], r->blup[0]},
                    Vector(ref.begin() + 1, ref.end()),
                    1e-5);
            CHECK_TEST(r->report.projected_score < 1e-8 && r->report.relative_step < 1e-6);
        }
        compare(a.variance, b.variance, 1e-6);
        compare(a.blup, b.blup, 1e-6);
    }
    Result a, b;
    REQUIRE_TEST(fitted(d, {}, a));
    // A common covariance offset is annihilated by the REML intercept.
    for (double& v : K)
        v += 5;
    REQUIRE_TEST(fitted(d, {}, b));
    compare(b.variance, a.variance, 1e-6);
    compare(b.blup, a.blup, 1e-6);
    for (double& v : K)
        v -= 5;
    Vector unbalanced = y;
    for (size_t i = 0; i < n; ++i)
        if (i % 5 == 0 || i == 17)
            unbalanced[i] = NAN;
    d.y = unbalanced.data();
    REQUIRE_TEST(fitted(d, {}, b));
    near((b.likelihood + 35.1577343474670414) / 35, 0, 1e-7);
    compare({b.variance[0], b.variance[1], b.blue[0], b.blue[1], b.blup[0]},
            {.4684583328463978,
             .1801423480214454,
             3.0659607301108633,
             .2680792896224218,
             -.2711475503614751},
            1e-5);
    d.y = y.data();
    for (double& v : y)
        v = 1e6 + 4 * v;
    for (size_t i = 0; i < n; ++i)
        x[n + i] = 1e8 + x[n + i] * 8;
    for (double& v : K)
        v *= 1e-15;
    REQUIRE_TEST(fitted(d, {}, b));
    near(b.variance[0] * 1e-15 / 16, a.variance[0], 1e-7);
    near(b.variance[1] / 16, a.variance[1], 1e-7);
    near(b.blue[1] * 2, a.blue[1], 1e-7);
    for (size_t i = 0; i < g; ++i)
        near(b.blup[i] / 4, a.blup[i], 1e-7);
    CHECK_TEST(fit(d, {true, Route::general, 0}, b) == N4M_ERR_CONVERGENCE_FAILED);
    CHECK_TEST(b.report.reason == Reason::budget && b.blue.empty());
    for (size_t i = 0; i < n; ++i) {
        y[i] = num(i / g);
        w[i] = 1;
    }
    d.columns = 1;
    for (auto route : {Route::general, Route::spectral}) {
        REQUIRE_TEST(fitted(d, {true, route}, b));
        CHECK_TEST(b.variance[0] == 0 && b.score[0] < 0 && b.report.active.size() == 1);
        CHECK_TEST(b.free_information.size() == 1);
    }
    for (size_t i = 0; i < n; ++i)
        y[i] = num(id[i]);
    for (auto route : {Route::general, Route::spectral}) {
        CHECK_TEST(fit(d, {true, route}, b) == N4M_ERR_CONVERGENCE_FAILED);
        CHECK_TEST(b.report.reason == Reason::residual_boundary);
        CHECK_TEST(b.blup.empty() && b.blue.empty());
    }
    for (size_t i = 0; i < n; ++i)
        y[i] = num(i / g);
    y[0] = NAN;
    d.columns = 2;
    for (size_t i = 0; i < n; ++i)
        x[n + i] = 2;
    REQUIRE_TEST(fitted(d, {}, b));
    CHECK_TEST(b.report.rank == 1 && b.report.aliases.size() == 1
               && b.report.dropped == std::vector<size_t>{0});
    std::vector<Prediction> pred;
    CHECK_TEST(predict(d, b, 1, {1, 2}, Vector(g), {1}, pred) == N4M_OK);
    CHECK_TEST(predict(d, b, 1, {1, 3}, Vector(g), {1}, pred) != N4M_OK);
    w[1] = 0;
    CHECK_TEST(fit(d, {}, b) == N4M_ERR_INVALID_ARGUMENT);
}

void scale_case(size_t terms) {
    constexpr size_t n = 20000, g = 2000;
    Vector x(n * 2), y(n), K(g * g), H(terms == 2 ? g * g : 0), effects(g);
    std::vector<size_t> id(n);
    std::mt19937 engine(375);
    std::normal_distribution<double> normal;
    for (size_t i = 0; i < g; ++i) {
        effects[i] = normal(engine);
        for (size_t j = 0; j <= i; ++j) {
            double distance = num(i - j);
            K[i * g + j] = K[j * g + i] = std::pow(.55, distance);
            if (terms == 2)
                H[i * g + j] = H[j * g + i] = std::pow(-.55, distance);
        }
    }
    for (size_t i = 0; i < n; ++i) {
        id[i] = i % g;
        x[2 * i] = 1;
        x[2 * i + 1] = normal(engine);
        y[i] = 3 + x[2 * i + 1] + effects[id[i]] + .65 * normal(engine);
    }
    Data d{n, 2, g, view(x, 2), y.data(), id.data(), nullptr, {view(K, g)}};
    if (terms == 2)
        d.kernels.push_back(view(H, g));
    Result r;
    REQUIRE_TEST(fitted(d, {}, r));
    std::printf("%zu kernels, steps %zu cuts %zu, likelihood %.10g projected %.6g, variances",
                terms,
                r.report.iterations,
                r.report.cuts,
                r.likelihood,
                r.report.projected_score);
    for (double v : r.variance)
        std::printf(" %.9g", v);
    std::puts("");
}
}  // namespace
int main(int argc, char** argv) {
    if (argc == 2)
        scale_case(std::strcmp(argv[1], "one") == 0 ? 1 : 2);
    else {
        primitives();
        extreme_columns();
        equal_columns();
        null_space();
        refusals();
        reference();
        kernels();
    }
    return failures ? 1 : 0;
}
