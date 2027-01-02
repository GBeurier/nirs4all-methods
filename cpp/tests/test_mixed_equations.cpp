// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// The mixed model equations with a sparse precision against the covariance
// solver with the same relationship, which shares none of their algebra.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "core/common/spd.hpp"
#include "core/mixed/inference.hpp"

namespace {
using namespace n4m::core::mixed;
namespace spd = n4m::core::spd;
int failures = 0;
void near(double actual, double expected, double tol, const char* what) {
    if (std::isnan(actual) && std::isnan(expected))
        return;
    if (!(std::abs(actual - expected) <= tol * std::max(1., std::abs(expected)))) {
        ++failures;
        std::printf("FAIL %s %.16g expected %.16g\n", what, actual, expected);
    }
}
void compare(const Vector& a, const Vector& b, double tol, const char* what) {
    if (a.size() != b.size()) {
        ++failures;
        std::printf("FAIL %s has %zu numbers, expected %zu\n", what, a.size(), b.size());
        return;
    }
    for (size_t i = 0; i < a.size(); ++i)
        near(a[i], b[i], tol, what);
}
// Animals from two random older parents. Some have no record, some several.
struct Herd {
    size_t animals, plots;
    Precision precision;
    Vector A, x, y, weight, slope;
    std::vector<size_t> animal, pen, year;
};
Herd herd(size_t animals, size_t plots, unsigned seed) {
    std::mt19937 random(seed);
    std::normal_distribution<double> normal;
    Herd h{animals,
           plots,
           {animals, {}, {}, {}},
           Vector(animals * animals),
           {},
           {},
           {},
           {},
           {},
           {},
           {}};
    Vector P(animals * animals), u(animals);
    for (size_t i = 0; i < animals; ++i) {
        const bool founder = i < animals / 5;
        const size_t s = founder ? i : random() % (animals / 10 + i / 2),
                     d = founder ? i : random() % i;
        const double v = founder ? 1 : .5;
        const size_t who[] = {i, s, d};
        const double share[] = {1, -.5, -.5};
        for (size_t a = 0; a < (founder ? 1 : 3); ++a)
            for (size_t b = 0; b < (founder ? 1 : 3); ++b)
                P[who[a] * animals + who[b]] += share[a] * share[b] / v;
        u[i] = (founder ? 0 : .5 * (u[s] + u[d])) + std::sqrt(v) * normal(random);
    }
    for (size_t i = 0; i < animals; ++i)
        for (size_t j = 0; j <= i; ++j)
            if (P[i * animals + j] != 0) {
                h.precision.rows.push_back(i);
                h.precision.columns.push_back(j);
                h.precision.values.push_back(P[i * animals + j]);
            }
    spd::factor(P.data(), animals, animals);
    for (size_t i = 0; i < animals; ++i)
        h.A[i * animals + i] = 1;
    for (bool transpose : {false, true})
        spd::solve(P.data(), animals, animals, h.A.data(), animals, animals, transpose);
    Vector pens(7);
    for (double& v : pens)
        v = normal(random);
    for (size_t i = 0; i < plots; ++i) {
        const size_t a = animals / 4 + random() % (animals - animals / 4), g = random() % 7;
        const double t = normal(random);
        h.animal.push_back(a);
        h.pen.push_back(g);
        h.year.push_back(random() % 3);
        h.slope.push_back(t);
        h.x.insert(h.x.end(), {1, t, h.year.back() == 1 ? 1. : 0., h.year.back() == 2 ? 1. : 0.});
        h.weight.push_back(1 + static_cast<double>(random() % 4));
        h.y.push_back(100 + 3 * t + 8 * u[a] + 4 * pens[g]
                      + 6 * normal(random) / std::sqrt(h.weight.back()));
    }
    h.y[3] = std::nan("");
    return h;
}
Data view(const Herd& h, bool sparse) {
    Data d{h.plots,
           4,
           h.animals,
           {h.x.data(), 4, 1},
           h.y.data(),
           h.animal.data(),
           h.weight.data(),
           {}};
    Term animal{Covariance::vm,
                h.animals,
                h.animal.data(),
                {h.A.data(), static_cast<int64_t>(h.animals), 1}};
    animal.precision = sparse ? &h.precision : nullptr;
    d.terms = {animal};
    d.definite = true;
    return d;
}
void check(const Herd& h,
           const char* name,
           void (*change)(const Herd&, Data&),
           const Constraints* constraints = nullptr) {
    Data dense = view(h, false), sparse = view(h, true);
    change(h, dense);
    change(h, sparse);
    Options options;
    options.constraints = constraints;
    Result a, b;
    const int before = failures;
    if (fit(dense, options, a) != N4M_OK || fit(sparse, options, b) != N4M_OK) {
        ++failures;
        std::printf("FAIL %s did not fit: %d and %d\n",
                    name,
                    static_cast<int>(a.report.reason),
                    static_cast<int>(b.report.reason));
        return;
    }
    near(b.likelihood, a.likelihood, 1e-10, "likelihood");
    compare(b.variance, a.variance, 2e-6, "variance");
    compare(b.blue, a.blue, 1e-6, "fixed effect");
    compare(b.blup, a.blup, 1e-5, "random effect");
    near(static_cast<double>(b.parameters), static_cast<double>(a.parameters), 0, "parameters");
    // At the same variances everything agrees to rounding.
    Options plain;
    Vector at = a.variance;
    for (int round = 0; round < 2; ++round) {
        Result c, d;
        if (evaluate(dense, plain, at, c) != N4M_OK || evaluate(sparse, plain, at, d) != N4M_OK) {
            ++failures;
            std::printf("FAIL %s has no value\n", name);
            return;
        }
        near(d.likelihood, c.likelihood, 1e-12, "likelihood at given variances");
        compare(d.score, c.score, 1e-9, "score");
        compare(d.ai, c.ai, 1e-9, "average information");
        compare(d.blue, c.blue, 1e-10, "fixed effect at given variances");
        compare(d.blup, c.blup, 1e-9, "random effect at given variances");
        std::vector<Contrast> targets;
        for (size_t i : {size_t{0}, h.animals / 2, h.animals - 1}) {
            targets.push_back({{1, .5, 0, 1}, {{0, i, 1}}});
            targets.push_back({{0, 0, 0, 0}, {{0, i, 1}, {0, 1, -1}}});
        }
        if (dense.terms.size() > 1)
            targets.push_back({{0, 1, 0, 0}, {{1, 2, 1}, {0, 2, .5}}});
        Inference x, y;
        if (contrast(dense, c, targets, {{0, 2}, {1, 3}}, x) != N4M_OK
            || contrast(sparse, d, targets, {{0, 2}, {1, 3}}, y) != N4M_OK) {
            ++failures;
            std::printf("FAIL %s has no prediction\n", name);
            return;
        }
        for (auto [p, q] :
             {std::make_pair(&x.means, &y.means), std::make_pair(&x.differences, &y.differences)}) {
            compare(q->value, p->value, 1e-10, "prediction");
            compare(q->covariance, p->covariance, 1e-9, "prediction error");
            compare(q->reliability, p->reliability, 1e-9, "reliability");
        }
        // The second round puts the first variance exactly at zero.
        at.front() = 0;
    }
    if (failures == before)
        std::printf(
            "%s ok, %zu and %zu iterations\n", name, a.report.iterations, b.report.iterations);
}
}  // namespace

int main() {
    for (unsigned seed : {1u, 2u, 3u}) {
        const auto h = herd(60, 140, seed);
        check(h, "animal", [](const Herd&, Data&) {
        });
        check(h, "animal and pen", [](const Herd& x, Data& d) {
            d.terms.push_back({Covariance::idv, 7, x.pen.data()});
        });
        check(h, "animal and its environment", [](const Herd& x, Data& d) {
            d.terms.push_back({Covariance::ide, x.animals, x.animal.data()});
        });
        check(h, "residual by year", [](const Herd& x, Data& d) {
            d.terms.push_back({Covariance::idv, 7, x.pen.data()});
            d.residual = x.year.data();
            d.strata = 3;
        });
        check(h, "random slope", [](const Herd& x, Data& d) {
            Term t{Covariance::idv, 7, x.pen.data()};
            t.slope = x.slope.data();
            d.terms.push_back(t);
        });
        Constraints ratio;
        ratio.equations = {1, -.5};
        ratio.rhs = {0};
        ratio.start = {10, 20};
        check(
            h,
            "fixed ratio",
            [](const Herd&, Data&) {
            },
            &ratio);
    }
    // Two copies of one effect cannot be told apart.
    auto h = herd(40, 90, 5);
    Data d = view(h, true);
    d.terms.push_back({Covariance::idv, 7, h.pen.data()});
    d.terms.push_back({Covariance::idv, 7, h.pen.data()});
    Result r;
    if (fit(d, {}, r) == N4M_OK || r.report.reason != Reason::confounded) {
        ++failures;
        std::printf("FAIL confounded terms were accepted\n");
    }
    // Records of one animal that differ more than those of different animals:
    // the estimate stops at zero.
    Vector sign(h.animals, 1);
    for (size_t i = 0; i < h.plots; ++i) {
        h.y[i] = sign[h.animal[i]] * (1 + .01 * static_cast<double>(i % 11));
        sign[h.animal[i]] = -sign[h.animal[i]];
    }
    Result dense, sparse;
    if (fit(view(h, false), {}, dense) != N4M_OK || fit(view(h, true), {}, sparse) != N4M_OK
        || dense.variance[0] != 0 || sparse.variance[0] != 0) {
        ++failures;
        std::printf("FAIL the variance should be zero\n");
    }
    near(sparse.likelihood, dense.likelihood, 1e-11, "likelihood at the boundary");
    compare(sparse.score, dense.score, 1e-7, "score at the boundary");
    compare(sparse.blup, dense.blup, 0, "effects without variance");
    h.precision.values[0] = -1;
    if (fit(view(h, true), {}, r) == N4M_OK || r.report.reason != Reason::kernel) {
        ++failures;
        std::printf("FAIL an indefinite precision was accepted\n");
    }
    std::printf(failures ? "%d failures\n" : "mixed model equations ok\n", failures);
    return failures != 0;
}
