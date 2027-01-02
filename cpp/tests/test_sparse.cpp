// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Sparse factor against the dense one, on random and structured graphs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "core/common/sparse.hpp"
#include "core/common/spd.hpp"

namespace {
using namespace n4m::core::sparse;
namespace spd = n4m::core::spd;
int failures = 0;
void near(double actual, double expected, double scale, const char* what) {
    if (!(std::abs(actual - expected) <= 1e-12 * scale)) {
        ++failures;
        std::printf("FAIL %s %.16g expected %.16g\n", what, actual, expected);
    }
}
struct Matrix {
    size_t n;
    Indices rows, columns;
    Vector values;
    void add(size_t i, size_t j, double v) {
        rows.push_back(std::max(i, j));
        columns.push_back(std::min(i, j));
        values.push_back(v);
    }
};
void compare(const Matrix& a, size_t last) {
    const size_t n = a.n;
    Vector dense(n * n), eye(n * n);
    for (size_t e = 0; e < a.values.size(); ++e)
        dense[a.rows[e] * n + a.columns[e]] += a.values[e];
    Factor f;
    f.analyse(n, a.rows, a.columns, last);
    if (spd::factor(dense.data(), n, n) != n || !f.factor(a.values)) {
        ++failures;
        std::printf("FAIL factor\n");
        return;
    }
    double logdet = 0;
    for (double d : f.pivots())
        logdet += 2 * std::log(d);
    const double expected = spd::logdet(dense.data(), n, n);
    near(logdet, expected, 1 + std::abs(expected), "determinant");
    for (size_t i = 0; i < n; ++i)
        eye[i * n + i] = 1;
    Vector inverse = eye, solved = eye;
    for (bool transpose : {false, true})
        spd::solve(dense.data(), n, n, inverse.data(), n, n, transpose);
    f.solve(solved.data(), n);
    double scale = 0;
    for (double v : inverse)
        scale = std::max(scale, std::abs(v));
    for (size_t i = 0; i < n * n; ++i)
        near(solved[i], inverse[i], scale, "solve");
    const auto entries = f.inverse();
    for (size_t e = 0; e < entries.size(); ++e)
        near(entries[e], inverse[a.rows[e] * n + a.columns[e]], scale, "inverse entry");
    Vector work(n);
    const auto x = f.half({{n / 3, 2.}, {n - 1, -1.}, {n / 3, .5}}, work);
    double square = 0;
    for (auto& v : x)
        square += v.value * v.value;
    const size_t r = n / 3, c = n - 1;
    near(square,
         6.25 * inverse[r * n + r] - 5 * inverse[r * n + c] + inverse[c * n + c],
         10 * scale,
         "quadratic form");
    for (double v : work)
        near(v, 0, 0, "work");
    // The trailing block is the factor of the inverse of the inverse block.
    Vector tail = f.tail(last), block(last * last);
    for (size_t i = 0; i < last; ++i)
        for (size_t j = 0; j < last; ++j)
            block[i * last + j] = inverse[(n - last + i) * n + n - last + j];
    if (last) {
        spd::inverse(tail.data(), last, last);
        for (size_t i = 0; i < last; ++i)
            for (size_t j = 0; j <= i; ++j)
                near(tail[i * last + j], block[i * last + j], scale, "tail");
    }
    Factor copy = f;
    if (!copy.restore()) {
        ++failures;
        std::printf("FAIL restore\n");
    }
}
Matrix graph(size_t n, size_t links, size_t last, std::mt19937& random) {
    Matrix a{n, {}, {}, {}};
    std::uniform_real_distribution<double> value(-1, 1);
    Vector diagonal(n, 1);
    auto link = [&](size_t i, size_t j) {
        const double v = value(random);
        a.add(i, j, v);
        diagonal[i] += std::abs(v);
        diagonal[j] += std::abs(v);
    };
    for (size_t k = 0; k < links; ++k) {
        const size_t i = random() % n, j = random() % n;
        if (i != j)
            link(i, j);
    }
    for (size_t i = n - last; i < n; ++i)
        for (size_t j = 0; j < i; j += 2)
            link(i, j);
    for (size_t i = 0; i < n; ++i)
        a.add(i, i, diagonal[i]);
    return a;
}
}  // namespace

int main() {
    std::mt19937 random(7);
    for (size_t n : Indices{1, 2, 5, 40, 150, 400})
        for (size_t degree : Indices{0, 1, 2, 6})
            for (size_t last : {size_t{0}, std::min<size_t>(n, 1), std::min<size_t>(n, 5)})
                compare(graph(n, n * degree / 2, last, random), last);
    // A grid and a star, two extremes for the elimination order.
    Matrix grid{400, {}, {}, {}}, star{200, {}, {}, {}};
    for (size_t i = 0; i < 400; ++i) {
        grid.add(i, i, 4.5);
        if (i % 20)
            grid.add(i, i - 1, -1);
        if (i >= 20)
            grid.add(i, i - 20, -1);
    }
    for (size_t i = 0; i < 200; ++i) {
        star.add(i, i, i ? 2 : 200);
        if (i)
            star.add(i, 0, 1);
    }
    compare(grid, 0);
    compare(star, 3);
    Factor f;
    f.analyse(200, star.rows, star.columns);
    if (f.stored() > 1200) {
        ++failures;
        std::printf("FAIL star keeps %zu numbers\n", f.stored());
    }
    f.analyse(400, grid.rows, grid.columns);
    std::printf("grid keeps %zu numbers\n", f.stored());
    f.analyse(2, {0, 1, 1}, {0, 0, 1});
    if (f.factor({1, 2, 1})) {
        ++failures;
        std::printf("FAIL an indefinite matrix was accepted\n");
    }
    // The second pivot keeps 1e-14 of its diagonal entry.
    if (!f.factor({1, 1, 1 + 1e-14}) || f.remains() > 2e-14) {
        ++failures;
        std::printf("FAIL lost digits are not reported\n");
    }
    std::printf(failures ? "%d failures\n" : "sparse factor ok\n", failures);
    return failures != 0;
}
