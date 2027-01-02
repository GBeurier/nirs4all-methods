// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Correlated residuals on incomplete grids against the covariance of the
// observed plots, written from its definition.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>

#include "core/common/spd.hpp"
#include "core/mixed/field.hpp"
#include "core/mixed/inference.hpp"

namespace {
using namespace n4m::core::mixed;
namespace spd = n4m::core::spd;
using Codes = std::vector<size_t>;
int failures = 0;
void near(double actual, double expected, double tol, const char* what) {
    if (!(std::abs(actual - expected) <= tol * std::max(1., std::abs(expected)))) {
        ++failures;
        std::printf("FAIL %s %.16g expected %.16g\n", what, actual, expected);
    }
}
struct Trial {
    std::vector<Grid> grids;
    Codes place, variety, block;
    Vector x, y;
    size_t columns = 3, varieties = 12;
    // Trial, row and column of each plot.
    Codes trial, first, second;
};
Trial design(const std::vector<Grid>& grids, unsigned seed, double lost) {
    std::mt19937 random(seed);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform;
    Trial t;
    t.grids = grids;
    size_t start = 0;
    for (size_t g = 0; g < grids.size(); ++g) {
        const auto& grid = grids[g];
        Vector field(grid.size());
        for (size_t i = 0; i < grid.first.size(); ++i)
            for (size_t j = 0; j < grid.second.size(); ++j) {
                auto at = [&](size_t u, size_t v) {
                    return field[u * grid.second.size() + v];
                };
                double v = normal(random);
                if (i && j)
                    v += .6 * at(i - 1, j) + .5 * at(i, j - 1) - .3 * at(i - 1, j - 1);
                field[i * grid.second.size() + j] = v;
                if (uniform(random) < lost)
                    continue;
                t.place.push_back(start + i * grid.second.size() + j);
                t.variety.push_back(random() % t.varieties);
                t.block.push_back(g * 3 + j % 3);
                t.trial.push_back(g);
                t.first.push_back(grid.first.coordinates[i]);
                t.second.push_back(grid.second.coordinates[j]);
                t.x.insert(t.x.end(), {1, normal(random), g ? 1. : normal(random)});
                t.y.push_back(40 + v + .3 * double(t.variety.back() % 5) + .5 * normal(random));
            }
        start += grid.size();
    }
    return t;
}
Data view(const Trial& t, const Codes& zero, const Codes& plots, bool nugget) {
    Data d{t.y.size(),
           t.columns,
           1,
           {t.x.data(), int64_t(t.columns), 1},
           t.y.data(),
           zero.data(),
           nullptr,
           {}};
    d.terms.push_back({Covariance::idv, t.varieties, t.variety.data()});
    if (nugget)
        d.terms.push_back({Covariance::idv, t.y.size(), plots.data()});
    d.grids = &t.grids;
    d.place = t.place.data();
    return d;
}
// Restricted likelihood from V, also giving P and P y.
double dense(const Trial& t, Vector V, Vector* P = nullptr, Vector* z = nullptr) {
    const size_t n = t.y.size(), p = t.columns;
    spd::factor(V.data(), n, n);
    double logdet = spd::logdet(V.data(), n, n);
    Vector w(n * (p + 1 + n));
    const size_t q = p + 1 + n;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j)
            w[i * q + j] = t.x[i * p + j];
        w[i * q + p] = t.y[i];
        w[i * q + p + 1 + i] = 1;
    }
    spd::solve(V.data(), n, n, w.data(), q, q, false);
    Vector XX(p * p), XB(p * (n + 1));
    auto dot = [&](size_t a, size_t b) {
        double s = 0;
        for (size_t i = 0; i < n; ++i)
            s += w[i * q + a] * w[i * q + b];
        return s;
    };
    for (size_t a = 0; a < p; ++a) {
        for (size_t b = 0; b < p; ++b)
            XX[a * p + b] = dot(a, b);
        for (size_t b = 0; b <= n; ++b)
            XB[a * (n + 1) + b] = dot(a, p + b);
    }
    spd::factor(XX.data(), p, p);
    logdet += spd::logdet(XX.data(), p, p);
    spd::solve(XX.data(), p, p, XB.data(), n + 1, n + 1, false);
    auto projected = [&](size_t a, size_t b) {
        double s = dot(p + a, p + b);
        for (size_t j = 0; j < p; ++j)
            s -= XB[j * (n + 1) + a] * XB[j * (n + 1) + b];
        return s;
    };
    if (P) {
        P->resize(n * n);
        z->resize(n);
        for (size_t i = 0; i < n; ++i) {
            (*z)[i] = projected(0, i + 1);
            for (size_t j = 0; j < n; ++j)
                (*P)[i * n + j] = projected(i + 1, j + 1);
        }
    }
    return -.5 * (double(n - p) * std::log(2 * std::acos(-1.)) + logdet + projected(0, 0));
}
Vector covariance(const Trial& t, const Vector& v, bool nugget) {
    const size_t n = t.y.size();
    Vector V(n * n);
    std::vector<size_t> start;
    size_t k = 1 + nugget;
    for (const auto& grid : t.grids) {
        start.push_back(k);
        k += grid.parameters();
    }
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            double c = t.variety[i] == t.variety[j] ? v[0] : 0;
            if (nugget && i == j)
                c += v[1];
            if (t.trial[i] == t.trial[j]) {
                size_t p = start[t.trial[i]];
                const auto& grid = t.grids[t.trial[i]];
                double r = v[p + grid.scale];
                auto along = [&](const Line& line, size_t a, size_t b) {
                    const double d = std::abs(double(a) - double(b));
                    if (line.correlated) {
                        p += p == start[t.trial[i]] + grid.scale;
                        r *= std::pow(v[p++], d);
                    } else if (a != b)
                        r = 0;
                };
                along(grid.first, t.first[i], t.first[j]);
                along(grid.second, t.second[i], t.second[j]);
                c += r;
            }
            V[i * n + j] = c;
        }
    return V;
}
void check(const std::vector<Grid>& grids,
           unsigned seed,
           double lost,
           bool nugget,
           const Vector& v,
           const char* name) {
    const Trial t = design(grids, seed, lost);
    const size_t n = t.y.size(), k = v.size();
    Codes zero(n), plots(n);
    for (size_t i = 0; i < n; ++i)
        plots[i] = i;
    const Data d = view(t, zero, plots, nugget);
    Result fit;
    if (evaluate(d, {}, v, fit) != N4M_OK) {
        ++failures;
        std::printf("FAIL %s evaluation, reason %d\n", name, int(fit.report.reason));
        return;
    }
    Vector P, z;
    near(fit.likelihood, dense(t, covariance(t, v, nugget), &P, &z), 1e-11, "likelihood");
    // Derivatives of V by differences, exact enough for smooth entries.
    std::vector<Vector> D;
    for (size_t h = 0; h < k; ++h) {
        const double e = 1e-4;
        Vector sum(n * n);
        for (auto [step, w] : {std::pair{e, 8.}, {-e, -8.}, {2 * e, -1.}, {-2 * e, 1.}}) {
            Vector u = v;
            u[h] += step;
            const auto V = covariance(t, u, nugget);
            for (size_t i = 0; i < n * n; ++i)
                sum[i] += w * V[i] / (12 * e);
        }
        D.push_back(std::move(sum));
    }
    std::vector<Vector> f;
    for (size_t h = 0; h < k; ++h) {
        Vector own(n);
        double trace = 0, quad = 0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
                own[i] += D[h][i * n + j] * z[j];
                trace += D[h][i * n + j] * P[i * n + j];
            }
        for (size_t i = 0; i < n; ++i)
            quad += own[i] * z[i];
        near(fit.score[h], .5 * (quad - trace), 1e-8, "score");
        f.push_back(own);
    }
    for (size_t h = 0; h < k; ++h)
        for (size_t l = 0; l < k; ++l) {
            double sum = 0;
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    sum += f[h][i] * P[i * n + j] * f[l][j];
            near(fit.ai[h * k + l], .5 * sum, 1e-8, "information");
        }
    Result best;
    if (n4m::core::mixed::fit(d, {}, best) != N4M_OK) {
        ++failures;
        std::printf("FAIL %s fit, reason %d\n", name, int(best.report.reason));
        return;
    }
    near(best.likelihood, dense(t, covariance(t, best.variance, nugget)), 1e-10, "optimum");
    for (size_t h = 0; h < k; ++h)
        for (double step : {-.02, .02}) {
            Vector u = best.variance;
            u[h] += step * (h < 1 + size_t(nugget) ? std::max(.1, u[h]) : 1);
            if (u[h] < 0)
                continue;
            if (dense(t, covariance(t, u, nugget)) > best.likelihood + 1e-9) {
                ++failures;
                std::printf("FAIL %s is not at a maximum for %zu\n", name, h);
            }
        }
    std::printf("%s ok, %zu plots, %zu iterations:", name, n, best.report.iterations);
    for (double x : best.variance)
        std::printf(" %.4f", x);
    std::printf("\n");
}
}  // namespace
int main() {
    auto line = [](bool correlated, Codes at) {
        return Line{correlated, std::move(at)};
    };
    const Codes eight{1, 2, 3, 4, 5, 6, 7, 8}, gaps{2, 3, 4, 7, 8, 11, 12};
    const Grid plain{line(true, eight), line(true, {1, 2, 3, 4, 5, 6, 7, 8, 9})};
    const Grid skips{line(true, gaps), line(true, eight)};
    const Grid rows{line(false, eight), line(true, gaps)};
    Grid middle = skips, last = plain;
    middle.scale = 1;
    last.scale = 2;
    check({plain}, 1, 0, false, {.4, 1.2, .5, .3}, "complete field");
    check({plain}, 2, .15, false, {.4, 1.2, -.4, .3}, "field with holes");
    check({skips}, 3, .1, true, {.4, .3, 1.2, .5, .6}, "skipped rows and units");
    check({rows}, 4, .1, false, {.4, 1.2, .5}, "independent columns");
    check({plain, skips, rows},
          5,
          .1,
          true,
          {.4, .3, 1.2, .5, .6, .7, 0, .2, .9, .4},
          "three trials");
    check({middle}, 6, .1, false, {.4, .5, 1.2, .3}, "variance between the correlations");
    check({last, middle}, 7, .1, false, {.4, .5, .3, 1.2, .2, .9, .6}, "variance after them");
    return failures != 0;
}
