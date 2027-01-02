// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>

#include "core/genomic/crosses.hpp"
#include "core/genomic/prediction.hpp"
#include "core/genomic/prune.hpp"
#include "core/genomic/relationship.hpp"
#include "core/mixed/reml.hpp"

namespace {
using namespace n4m::core::genomic;
namespace mixed = n4m::core::mixed;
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
Indices sequence(size_t n) {
    Indices r(n);
    std::iota(r.begin(), r.end(), 0);
    return r;
}
Calls doses(const Vector& x, size_t m) {
    return {x.size() / m, m, nullptr, nullptr, 0, view(x, m)};
}
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void quality() {
    // Five samples force nonzero unused high bits. A constant heterozygote
    // has MAF 0.5 but cannot contribute variation.
    std::vector<int8_t> x = {0, 1, 2, 3, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 0, 0, 0, 0, 1};
    std::vector<uint8_t> bits = {0xe4, 0xfd, 0x55, 0xfd, 0xff, 0xff, 0, 0xfd};
    Calls packed{5, 4, bits.data(), nullptr, bits.size()}, bytes{5, 4, nullptr, x.data(), x.size()};
    QC q, other;
    REQUIRE_TEST(qc(packed, sequence(5), {}, q) == N4M_OK);
    REQUIRE_TEST(qc(bytes, sequence(5), {}, other) == N4M_OK);
    Coding invalid;
    CHECK_TEST(coding(q, {Kernel::additive, 1, {1}}, invalid) != N4M_OK);
    CHECK_TEST(q.kept == Indices({0, 3}) && q.reason[1] == constant && q.reason[2] == no_calls);
    CHECK_TEST(q.called == Indices({4, 5, 0, 5}) && q.called == other.called);
    compare(q.sample_rate, {.75, .75, .75, .5, .75});
    compare(q.sample_heterozygosity, {1. / 3, 2. / 3, 1. / 3, .5, 1});
    near(q.frequency[0], .5);
    near(q.frequency[3], .1);
    near(q.heterozygosity[0], .5);
    CHECK_TEST(std::isnan(q.frequency[2]));
    Vector tile;
    std::vector<uint8_t> mask;
    REQUIRE_TEST(impute(packed, {3, 4}, q.kept, q.frequency, tile, &mask) == N4M_OK);
    compare(tile, {1, 0, 1, 1});
    CHECK_TEST(mask == std::vector<uint8_t>({1, 0, 0, 0}));
    CHECK_TEST(impute(bytes, {0}, {2}, q.frequency, tile) != N4M_OK);
    CHECK_TEST(qc(bytes, sequence(5), {.6, .9, .2, 0}, other) == N4M_OK);
    CHECK_TEST(other.rows == Indices({0, 1, 2, 4}) && other.kept == Indices({0}));
    CHECK_TEST(other.reason[3] & rare);
    CHECK_TEST(qc(bytes, sequence(5), {0, .9, 0, 0}, other) == N4M_OK
               && (other.reason[0] & low_rate));
    packed.extent--;
    CHECK_TEST(qc(packed, sequence(5), {}, other) != N4M_OK);
    x[0] = -1;
    CHECK_TEST(qc(bytes, {0}, {}, other) != N4M_OK);
    // Compare the probability ordering with the conditional factorial law.
    for (size_t n = 1; n <= 12; ++n)
        for (size_t a = 0; a <= n; ++a)
            for (size_t h = 0; a + h <= n; ++h) {
                Vector v(n, 2);
                std::fill_n(v.begin(), a, 0.);
                std::fill_n(v.begin() + static_cast<ptrdiff_t>(a), h, 1.);
                size_t r = 2 * std::min(a, n - a - h) + h;
                auto weight = [&](size_t k) {
                    size_t t = (r - k) / 2;
                    return std::pow(2., num(k))
                           / (std::tgamma(num(k + 1)) * std::tgamma(num(t + 1))
                              * std::tgamma(num(n - t - k + 1)));
                };
                double sum = 0, tail = 0;
                for (size_t k = r % 2; k <= r; k += 2) {
                    sum += weight(k);
                    if (weight(k) <= weight(h) * (1 + 1e-12))
                        tail += weight(k);
                }
                REQUIRE_TEST(qc(doses(v, 1), sequence(n), {0, 0, 0, .1}, other) == N4M_OK);
                near(other.hwe[0], tail / sum);
                CHECK_TEST(bool(other.reason[0] & disequilibrium) == (tail / sum < .1));
            }
    Vector pad(20, missing);
    pad[0] = .25;
    pad[2] = 1;
    pad[4] = 1.75;
    pad[6] = .25;
    pad[8] = 2;
    pad[10] = 0;
    pad[12] = 1;
    pad[14] = 2;
    pad[16] = 0;
    Calls f{5, 2, nullptr, nullptr, 0, {pad.data(), 2, 10}};
    int64_t groups[] = {8, 3, 5, 8, 7};
    REQUIRE_TEST(qc(f, {0, 1, 2, 3}, {}, q, groups) == N4M_OK);
    CHECK_TEST(q.rows == Indices({0, 1, 2}));
    compare(q.frequency, {.5, .5});
    CHECK_TEST(std::isnan(q.hwe[0]) && std::isnan(q.heterozygosity[0]));
    REQUIRE_TEST(impute(f, {0, 2}, {0}, q.frequency, tile) == N4M_OK);
    compare(tile, {.25, 1.75});
    pad[6] = .5;
    CHECK_TEST(qc(f, {0, 3}, {}, other, groups) != N4M_OK);
    pad[8] = 3;
    CHECK_TEST(qc(f, {4}, {}, other) != N4M_OK);
    f.doses.down = INT64_MAX;
    CHECK_TEST(!f.valid());
}
void thinning() {
    Vector x = {0, 1, 2, missing, 1, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1};
    Calls c{4, 5, nullptr, nullptr, 0, {x.data(), 1, 4}};
    int64_t chr[] = {1, 1, 1, 1, 2};
    double pos[] = {1, 2, 2, 3, 1};
    QC q;
    REQUIRE_TEST(qc(c, sequence(4), {}, q) == N4M_OK);
    Indices kept;
    REQUIRE_TEST(prune(c, q, chr, pos, kept) == N4M_OK);
    CHECK_TEST(kept == Indices({0, 1, 4}));
    REQUIRE_TEST(prune(c, q, chr, pos, kept, 2) == N4M_OK);
    CHECK_TEST(kept == Indices({0, 1, 2, 4}));
    REQUIRE_TEST(prune(c, q, chr, pos, kept, 5, 1) == N4M_OK);
    CHECK_TEST(kept == sequence(5));
    pos[2] = 0;
    CHECK_TEST(prune(c, q, chr, pos, kept) != N4M_OK);
}
Vector panel() {
    return {0, 0, 1, 0, 0, 1, 2, missing, 1, 0, 1, 1, 1, 1, 0, 2, 2, 1, 0, 1,
            2, 2, 2, 0, 1, 0, 1, 2,       0, 2, 0, 1, 1, 1, 2, 1, 2, 2, 2, 0};
}
void relationships() {
    auto x = panel();
    x.insert(x.end(), {0, missing, 1, 0, 2, 1, 0, 2});
    Calls ref = doses(x, 4), query{2, 4, nullptr, nullptr, 0, {x.data() + 40, 4, 1}};
    QC q;
    REQUIRE_TEST(qc(ref, sequence(10), {}, q) == N4M_OK);
    // gaston 1.6 set.stats and LD, parity/genomic/marker_core.R.
    compare(q.rate, {1, 1, 1, .9});
    compare(q.frequency, {.5, .5, .55, 4. / 9});
    compare(q.heterozygosity, {.4, .4, .3, 4. / 9});
    compare(q.hwe, {.563532442789409, .563532442789409, .245534651107407, 1});
    int64_t chr[] = {1, 1, 1, 2};
    double pos[] = {1, 2, 3, 1};
    Indices kept;
    REQUIRE_TEST(prune(ref, q, chr, pos, kept, 50, .111111) == N4M_OK);
    CHECK_TEST(kept == Indices({0, 2, 3}));
    REQUIRE_TEST(prune(ref, q, chr, pos, kept, 50, .111112) == N4M_OK);
    CHECK_TEST(kept == sequence(4));
    for (auto kind : {Kernel::additive,
                      Kernel::standardized,
                      Kernel::dominance,
                      Kernel::epistasis,
                      Kernel::gaussian}) {
        for (const Indices& loci : {sequence(4), Indices{0, 1}, Indices{3}}) {
            Coding c;
            REQUIRE_TEST(coding(q, {kind, .7, loci}, c) == N4M_OK);
            Vector k, cross, diag;
            REQUIRE_TEST(relationship(ref, c, k) == N4M_OK);
            REQUIRE_TEST(cross_rows(ref, c, query, cross, diag) == N4M_OK);
            auto direct = [&](size_t i, size_t j) {
                double numerator = 0, den = 0;
                for (size_t l : loci) {
                    double s = 0, n = 0;
                    for (size_t r = 0; r < 10; ++r)
                        if (std::isfinite(x[4 * r + l])) {
                            s += x[4 * r + l];
                            ++n;
                        }
                    double p = s / (2 * n), v = 2 * p * (1 - p);
                    auto value = [&](double z) {
                        if (std::isnan(z))
                            return 0.;
                        if (kind == Kernel::dominance)
                            return (z == 1 ? 1. : 0.) - v - (1 - 2 * p) * (z - 2 * p);
                        return z - 2 * p;
                    };
                    double a = value(x[4 * i + l]), b = value(x[4 * j + l]);
                    numerator += kind == Kernel::gaussian
                                     ? (a - b) * (a - b)
                                     : a * b / (kind == Kernel::standardized ? v : 1);
                    den +=
                        kind == Kernel::dominance ? v * v : (kind == Kernel::standardized ? 1 : v);
                }
                double t = numerator / den;
                return kind == Kernel::gaussian ? std::exp(-.7 * t)
                                                : (kind == Kernel::epistasis ? t * t : t);
            };
            for (size_t i = 0; i < 12; ++i) {
                for (size_t j = 0; j < 10; ++j)
                    near(i < 10 ? k[i * 10 + j] : cross[(i - 10) * 10 + j], direct(i, j));
                if (i >= 10)
                    near(diag[i - 10], direct(i, i));
            }
            if (kind == Kernel::additive && loci.size() == 4)
                compare(Vector(k.begin(), k.begin() + 10),
                        {1.40792699959651,
                         .45755610043763,
                         .458176852167975,
                         -.441292405102579,
                         -.497160060833669,
                         -.653589496880722,
                         .011235606319253,
                         .005648840746144,
                         -.094912939569819,
                         -.653589496880722});
            if (kind == Kernel::additive && loci.size() == 2)
                compare(Vector(k.begin(), k.begin() + 10), {2, 1, 1, 0, -1, -2, 1, 0, 0, -2});
        }
    }
    x[40] = .375;
    x[46] = missing;
    QC again;
    REQUIRE_TEST(qc(ref, sequence(10), {}, again) == N4M_OK);
    CHECK_TEST(q.frequency == again.frequency && q.reason == again.reason && q.hwe == again.hwe
               && q.sample_rate == again.sample_rate);
    x[7] = 1;
    REQUIRE_TEST(qc(ref, sequence(10), {}, q) == N4M_OK);
    Coding c;
    REQUIRE_TEST(coding(q, {Kernel::dominance, 1, {}}, c) == N4M_OK);
    Vector k, d;
    REQUIRE_TEST(relationship(ref, c, k) == N4M_OK);
    // AGHmatrix 3.0.3 Gmatrix Vitezica, complete panel.
    compare(Vector(k.begin(), k.begin() + 10),
            {.918185950204535,
             -.404979546487551,
             .044997727387506,
             -.560022221099944,
             -.504974496237564,
             .468208676329478,
             .494975001262563,
             .000050502499874,
             -.910004545224988,
             .468208676329478});
    CHECK_TEST(cross_rows(ref, c, query, k, d) != N4M_OK);
}
// Independent tiny dense solve by elimination, including the determinant.
Vector solve(Vector a, Vector b, double& logdet) {
    size_t n = b.size();
    logdet = 0;
    for (size_t i = 0; i < n; ++i) {
        double pivot = a[i * n + i];
        logdet += std::log(pivot);
        for (size_t j = 0; j < n; ++j)
            a[i * n + j] /= pivot;
        b[i] /= pivot;
        for (size_t r = 0; r < n; ++r)
            if (r != i) {
                double v = a[r * n + i];
                for (size_t j = 0; j < n; ++j)
                    a[r * n + j] -= v * a[i * n + j];
                b[r] -= v * b[i];
            }
    }
    return b;
}
struct Trial {
    Vector x = panel(), y, ones = Vector(30, 1);
    Indices id;
    QC q;
    Trial() {
        for (double mean : {1, 2, 5, 1, 4, 6, 3, 0, 2, 5})
            for (double error : {-.7, .1, .6}) {
                id.push_back(y.size() / 3);
                y.push_back(mean + error);
            }
        CHECK_TEST(qc(doses(x, 4), sequence(10), {}, q) == N4M_OK);
    }
    mixed::Data data() const {
        return {30, 1, 10, view(ones, 1), y.data(), id.data(), nullptr, {}};
    }
};
// The public view repeats each genotype over weighted plots, in padded
// column-major storage. The internal fit receives unique rows and incidence.
void public_roles() {
    Trial t;
    Vector storage(4 * 61, -99), weights(30);
    std::vector<int64_t> ids;
    for (size_t i = 0; i < 30; ++i) {
        ids.push_back(90 - static_cast<int64_t>(t.id[i]));
        weights[i] = 1 + .25 * num(i % 5);
        for (size_t j = 0; j < 4; ++j)
            storage[j * 61 + 2 * i] = t.x[4 * t.id[i] + j];
    }
    auto d = t.data();
    d.weight = weights.data();
    n4m_context_t* ctx = nullptr;
    REQUIRE_TEST(n4m_context_create(&ctx) == N4M_OK);
    n4m_matrix_view_t x{}, y{}, pred{};
    REQUIRE_TEST(n4m_matrix_view_init_rowmajor(&x, storage.data(), 30, 4, N4M_DTYPE_F64) == N4M_OK);
    x.row_stride = 2;
    x.col_stride = 61;
    REQUIRE_TEST(n4m_matrix_view_init_rowmajor(&y, t.y.data(), 30, 1, N4M_DTYPE_F64) == N4M_OK);
    Vector out(60, -12);
    REQUIRE_TEST(n4m_matrix_view_init_rowmajor(&pred, out.data(), 30, 1, N4M_DTYPE_F64) == N4M_OK);
    pred.row_stride = 2;
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &x;
    in.Y = &y;
    in.groups = ids.data();
    in.n_groups = 30;
    in.sample_weight = weights.data();
    in.n_sample_weight = 30;
    for (auto k : {Kernel::additive,
                   Kernel::standardized,
                   Kernel::dominance,
                   Kernel::epistasis,
                   Kernel::gaussian}) {
        bool gaussian = k == Kernel::gaussian;
        const char* method = gaussian ? "models.genomic.rkhs" : "models.genomic.gblup";
        std::vector<Spec> specs{{k, 1, {}}};
        if (k == Kernel::dominance || k == Kernel::epistasis)
            specs.insert(specs.begin(), Spec{});
        Model model;
        REQUIRE_TEST(fit(doses(t.x, 4), t.q, d, specs, {}, model) == N4M_OK);
        int32_t index;
        n4m_params_t* params = nullptr;
        REQUIRE_TEST(n4m_method_find(method, &index) == N4M_OK);
        REQUIRE_TEST(n4m_params_create(ctx, index, &params) == N4M_OK);
        const char* relationships[] = {
            "additive", "standardized", "additive_dominance", "additive_epistasis"};
        if (!gaussian)
            REQUIRE_TEST(
                n4m_params_set_enum(params, "relationship", relationships[static_cast<int>(k)])
                == N4M_OK);
        n4m_estimator_t* est = nullptr;
        REQUIRE_TEST(n4m_estimator_create(ctx, method, params, &est) == N4M_OK);
        n4m_params_destroy(params);
        REQUIRE_TEST(n4m_estimator_fit(ctx, est, &in) == N4M_OK);
        const n4m_method_result_t* r = nullptr;
        REQUIRE_TEST(n4m_estimator_fit_result(est, &r) == N4M_OK);
        auto check = [&](const char* name, const Vector& v) {
            const double* values = nullptr;
            int64_t rows, cols;
            REQUIRE_TEST(n4m_method_result_get_double_matrix(r, name, &values, &rows, &cols)
                         == N4M_OK);
            CHECK_TEST(Vector(values, values + rows * cols) == v);
        };
        check("variance", model.fit.variance);
        check("blup", model.genetic);
        check("frequency", t.q.frequency);
        if (!gaussian)
            check("marker_effects", model.effects.slope);
        double ll;
        REQUIRE_TEST(n4m_method_result_get_scalar(r, "likelihood", &ll) == N4M_OK);
        CHECK_TEST(ll == model.fit.likelihood);
        auto ref = doses(t.x, 4);
        Vector expected;
        REQUIRE_TEST(predict(model, ref, Vector(10, 1), expected, &ref) == N4M_OK);
        REQUIRE_TEST(n4m_estimator_predict(ctx, est, &x, &pred) == N4M_OK);
        n4m_fit_inputs_v1_t query{};
        query.struct_size = sizeof(query);
        query.X = &x;
        n4m_method_result_t* response = nullptr;
        REQUIRE_TEST(n4m_estimator_query(ctx, est, "predict", &query, &response) == N4M_OK);
        Prediction truth;
        REQUIRE_TEST(predict(model, ref, Vector(10, 1), truth, &ref) == N4M_OK);
        auto compare = [&](const char* name, const Vector& v) {
            const double* z = nullptr;
            int64_t rows, cols;
            REQUIRE_TEST(n4m_method_result_get_double_matrix(response, name, &z, &rows, &cols)
                         == N4M_OK);
            REQUIRE_TEST(rows == 30 && cols == 1);
            for (size_t i = 0; i < 30; ++i)
                near(z[i], v[t.id[i]], 1e-12);
        };
        compare("mean", truth.mean);
        compare("pev", truth.pev);
        compare("genetic_pev", truth.genetic_pev);
        compare("reliability", truth.reliability);
        n4m_method_result_destroy(response);
        for (size_t i = 0; i < 30; ++i) {
            near(out[2 * i], expected[t.id[i]], 1e-13);
            CHECK_TEST(out[2 * i + 1] == -12);
        }
        n4m_estimator_destroy(est);
    }
    n4m_context_destroy(ctx);
}

void regression() {
    Trial t;
    auto d = t.data();
    auto ref = doses(t.x, 4);
    Vector candidate{1.5, missing, 0, 1, missing, missing, missing, missing};
    Calls query = doses(candidate, 4);
    Model m, dual;
    FitOptions opt;
    REQUIRE_TEST(fit(ref, t.q, d, {{}}, opt, m) == N4M_OK);
    CHECK_TEST(m.space == Space::marker && m.fit.dual.size() == 4);
    // rrBLUP 4.6.3 mixed.solve on centered marker counts.
    compare(m.effects.slope,
            {1.905017166006647, -.538415391129282, .584127597163095, -.504903949193336},
            1e-5);
    near(m.fit.variance[0] / m.terms[0].denominator, 1.21058488492227, 1e-5);
    near(m.fit.variance[1], 1.17015163148492, 1e-5);
    // rrBLUP mixed.solve with the same PSD kernel in factored form.
    compare(m.fit.variance, {2.40764256936059, 1.17015174122463}, 1e-5);
    compare(m.genetic,
            {-.976211020568153,
             -1.37930224772464,
             .423902140098693,
             -1.20354471000727,
             1.20637629329778,
             2.34112006670106,
             -.081001781220412,
             -3.1420732058373,
             .469614398559187,
             2.34112006670106},
            1e-5);
    near(m.fit.likelihood, -50.7911400167938, 1e-9);
    near(m.fit.blue[0], 2.9);
    opt.space = Space::entity;
    REQUIRE_TEST(fit(ref, t.q, d, {{}}, opt, dual) == N4M_OK);
    compare(m.fit.variance, dual.fit.variance);
    compare(m.effects.slope, dual.effects.slope);
    compare(m.genetic, dual.genetic);
    Vector predictions;
    REQUIRE_TEST(predict(m, query, {1, 1}, predictions) == N4M_OK);
    near(predictions[0],
         2.9 + m.effects.offset + 1.5 * m.effects.slope[0] + m.effects.slope[1]
             + m.effects.slope[3]);
    near(predictions[1], 2.9);
    opt.space = Space::marker;
    opt.variance = {1.7, .8};
    REQUIRE_TEST(fit(ref, t.q, d, {{}}, opt, m) == N4M_OK);
    // Direct ridge equations, with intercept removed by centering.
    Vector gram(16), rhs(4), cov(900);
    auto z = [&](size_t i, size_t j) {
        double x = t.x[4 * t.id[i] + j];
        return std::isnan(x) ? 0 : x - 2 * t.q.frequency[j];
    };
    double den = 0;
    for (double p : t.q.frequency)
        den += 2 * p * (1 - p);
    for (size_t j = 0; j < 4; ++j) {
        gram[5 * j] = den * .8 / 1.7;
        for (size_t r = 0; r < 30; ++r) {
            rhs[j] += z(r, j) * (t.y[r] - 2.9);
            for (size_t k = 0; k < 4; ++k)
                gram[j * 4 + k] += z(r, j) * z(r, k);
            for (size_t k = 0; k < 30; ++k)
                cov[r * 30 + k] += 1.7 * z(r, j) * z(k, j) / den;
        }
    }
    double ld = 0;
    compare(m.effects.slope, solve(gram, rhs, ld));
    Vector residual = t.y;
    for (size_t i = 0; i < 30; ++i) {
        cov[i * 31] += .8;
        residual[i] -= 2.9;
    }
    auto u = solve(cov, residual, ld);
    double quad = std::inner_product(u.begin(), u.end(), residual.begin(), 0.);
    near(m.fit.likelihood,
         -.5 * (29 * std::log(2 * std::acos(-1.)) + ld + std::log(30 / .8) + quad));
    for (size_t i = 0; i < 2; ++i) {
        auto score = [&](double delta) {
            auto conf = opt;
            conf.variance[i] += delta;
            Model tmp;
            CHECK_TEST(fit(ref, t.q, d, {{}}, conf, tmp) == N4M_OK);
            return tmp.fit.likelihood;
        };
        near(m.fit.score[i], (score(1e-5) - score(-1e-5)) / 2e-5, 1e-7);
    }
    FitOptions ratio;
    ratio.solver.ratio = 1.7 / .8;
    REQUIRE_TEST(fit(ref, t.q, d, {{}}, ratio, dual) == N4M_OK);
    compare(dual.effects.slope, m.effects.slope);
    near(dual.fit.variance[0] / dual.fit.variance[1], 1.7 / .8);
    near(dual.fit.variance[1], .8 * quad / 29);
    near(dual.fit.free_information.at(0), 14.5 / std::pow(dual.fit.variance[1], 2));
    opt.variance[0] = 0;
    REQUIRE_TEST(fit(ref, t.q, d, {{}}, opt, m) == N4M_OK);
    compare(m.effects.slope, Vector(4));
    opt = {};
    Spec gaussian{Kernel::gaussian, 1, {}};
    REQUIRE_TEST(fit(ref, t.q, d, {gaussian}, opt, m) == N4M_OK);
    near(m.fit.likelihood, -45.07739662079574);
    compare(m.fit.variance, {4.71100556613267, .48195233274329}, 1e-5);
    compare(m.genetic,
            {-1.36521136056479,
             -.496057141266262,
             2.36431267244618,
             -1.39866833849235,
             1.48389780852436,
             2.97834688553959,
             .577092475990264,
             -2.39102534911889,
             -.370600550114602,
             2.97834688553959},
            1e-5);
    near(m.fit.blue[0], 2.46395658270457, 1e-5);
    CHECK_TEST(predict(m, query, {1, 1}, predictions) != N4M_OK);
    REQUIRE_TEST(predict(m, ref, Vector(10, 1), predictions, &ref) == N4M_OK);
    for (size_t i = 0; i < 10; ++i)
        near(predictions[i], m.genetic[i] + m.fit.blue[0]);
    REQUIRE_TEST(fit(ref, t.q, d, {{}, gaussian}, opt, m) == N4M_OK);
    REQUIRE_TEST(predict(m, ref, Vector(10, 1), predictions, &ref) == N4M_OK);
    for (size_t i = 0; i < 10; ++i)
        near(predictions[i], m.genetic[i] + m.genetic[10 + i] + m.fit.blue[0]);
    // sommer 4.5.32 mmes, full REML constants from dense R.
    compare(m.fit.variance, {1.091761415273, 3.35569407133352, .484663645091157}, 1e-5);
    near(m.fit.blue[0], 2.59028802430544, 1e-5);
    near(m.fit.likelihood, -44.87910177855033);
    near(m.effects.slope[0], 1.14675668626727 / std::sqrt(den), 1e-5);
    CHECK_TEST(fit(ref, t.q, d, {{}, {}}, opt, m) != N4M_OK
               && m.fit.report.reason == mixed::Reason::confounded);
}
void routes() {
    Trial t;
    // Rank deficient marker block, multiple plots, covariate and large offsets.
    Vector fixed(60), weight(30);
    for (size_t i = 0; i < 30; ++i) {
        fixed[2 * i] = 1;
        fixed[2 * i + 1] = 1e6 + num(i % 5);
        weight[i] = 1 + .1 * num(i % 4);
        t.y[i] += 1e6;
    }
    t.y[11] = missing;
    for (size_t i = 0; i < 10; ++i)
        t.x[i * 4 + 1] = t.x[i * 4];
    auto d = t.data();
    d.x = view(fixed, 2);
    d.columns = 2;
    d.weight = weight.data();
    auto ref = doses(t.x, 4);
    REQUIRE_TEST(qc(ref, sequence(10), {}, t.q) == N4M_OK);
    for (bool reml : {true, false})
        for (const Spec& spec :
             {Spec{}, Spec{Kernel::standardized, 1, {}}, Spec{Kernel::additive, 1, {2}}}) {
            FitOptions opt;
            opt.solver.reml = reml;
            Model a, b;
            REQUIRE_TEST(fit(ref, t.q, d, {spec}, opt, a) == N4M_OK);
            opt.space = Space::entity;
            REQUIRE_TEST(fit(ref, t.q, d, {spec}, opt, b) == N4M_OK);
            near(a.fit.likelihood, b.fit.likelihood);
            compare(a.effects.slope, b.effects.slope);
            compare(a.fit.variance, b.fit.variance);
            compare(a.fit.ai, b.fit.ai);
            compare(a.genetic, b.genetic);
            CHECK_TEST(a.fit.report.dropped == Indices({11}));
        }
    // More markers than genotypes, crossing a tile boundary.
    Vector wide(10 * 259);
    for (size_t i = 0; i < 10; ++i)
        for (size_t j = 0; j < 259; ++j)
            wide[259 * i + j] = t.x[i * 4 + j % 4];
    auto w = doses(wide, 259);
    QC q;
    REQUIRE_TEST(qc(w, sequence(10), {}, q) == N4M_OK);
    Model m;
    REQUIRE_TEST(fit(w, q, d, {{}}, {}, m) == N4M_OK);
    CHECK_TEST(m.space == Space::entity);
    Vector y;
    REQUIRE_TEST(predict(m, w, Vector(20, 1), y) == N4M_OK);
    for (size_t i = 0; i < 10; ++i)
        near(y[i] - y[0], m.genetic[i] - m.genetic[0]);
    FitOptions bad;
    bad.space = Space::marker;
    CHECK_TEST(fit(w, q, d, {{}}, bad, m) != N4M_OK);
}
void isolation() {
    // Fractional calls, rank loss, a wide augmented QR and a second QR panel.
    std::mt19937 gen(711);
    for (size_t n : {size_t(7), size_t(271)}) {
        size_t m = 6;
        Vector x((n + 1) * m), y(n), fixed(2 * n);
        auto id = sequence(n);
        for (size_t i = 0; i < n; ++i) {
            fixed[2 * i] = 1;
            fixed[2 * i + 1] = num(i % 4);
            y[i] = num(gen() % 500) / 100;
            for (size_t j = 0; j < m; ++j)
                x[i * m + j] = num(gen() % 201) / 100;
            x[i * m + 1] = x[i * m];
        }
        auto calls = doses(x, m);
        mixed::Data data{n, 2, n, view(fixed, 2), y.data(), id.data(), nullptr, {}};
        QC q;
        REQUIRE_TEST(qc(calls, id, {}, q) == N4M_OK);
        FitOptions opt;
        opt.variance = {1.3, 1.7};
        Model a, b;
        REQUIRE_TEST(fit(calls, q, data, {{}}, opt, a) == N4M_OK);
        opt.space = Space::entity;
        REQUIRE_TEST(fit(calls, q, data, {{}}, opt, b) == N4M_OK);
        compare(a.fit.score, b.fit.score);
        near(a.fit.likelihood, b.fit.likelihood);
        compare(a.effects.slope, b.effects.slope);
        compare(a.genetic, b.genetic);
        // No training statistic or estimated parameter may depend on the last row.
        std::fill_n(x.data() + n * m, m, missing);
        QC changed;
        REQUIRE_TEST(qc(calls, id, {}, changed) == N4M_OK);
        CHECK_TEST(changed.rows == q.rows && changed.frequency == q.frequency
                   && changed.kept == q.kept);
        opt.space = Space::automatic;
        REQUIRE_TEST(fit(calls, changed, data, {{}}, opt, b) == N4M_OK);
        CHECK_TEST(a.fit.blue == b.fit.blue && a.effects.slope == b.effects.slope
                   && a.fit.likelihood == b.fit.likelihood && a.fit.score == b.fit.score);
        y[2] = missing;
        CHECK_TEST(fit(calls, q, data, {{}}, opt, b) != N4M_OK);
    }
}
void inheritance() {
    std::vector<Cross> edges{{0, 2}, {0, 3}, {1, 3}, {1, 2}};
    Vector x{1, 0, 0, 1, 1, 1, 1, 2, 2, missing, missing, 0};
    Parents p;
    REQUIRE_TEST(parents(doses(x, 3), edges, p) == N4M_OK);
    CHECK_TEST(p.ids == std::vector<int64_t>({0, 2, 3, 1}));
    for (size_t j = 0; j < 3; ++j) {
        std::vector<int> valid;
        for (int bits = 0; bits < 16; ++bits) {
            bool ok = true;
            for (size_t i = 0; i < edges.size(); ++i) {
                auto pair = edges[i];
                auto v = x[3 * i + j];
                if (std::isfinite(v))
                    ok &= ((bits >> pair.mother) & 1) + ((bits >> pair.father) & 1) == v;
            }
            if (ok)
                valid.push_back(bits);
        }
        for (size_t i = 0; i < 4; ++i) {
            size_t k = j * 4 + i;
            CHECK_TEST(p.ambiguous[k] == (valid.size() == 2) && p.inconsistent[k] == valid.empty());
            CHECK_TEST(p.dose[k] == (valid.size() == 1 ? 2 * ((valid[0] >> p.ids[i]) & 1) : 3));
        }
    }
    Vector odd{1, 1, 1, 2};
    REQUIRE_TEST(parents(doses(odd, 1), {{0, 1}, {1, 2}, {2, 0}, {3, 4}}, p) == N4M_OK);
    CHECK_TEST(p.inconsistent == std::vector<uint8_t>({1, 1, 1, 0, 0}) && p.dose[3] == 2);
    odd[0] = .5;
    CHECK_TEST(parents(doses(odd, 1), edges, p) != N4M_OK);
}
void hybrids() {
    Pool a{{0, 1, 2, 3}}, b{{4, 5, 6, 7}};
    std::vector<Cross> obs;
    Indices id;
    Vector y, ones(45, 1);
    for (int i = 0; i < 15; ++i) {
        int u = i / 4, v = i % 4;
        obs.push_back({u, v + 4});
        for (double e : {-.7, .1, .6}) {
            y.push_back(2 * u - 1.5 * v + ((u + v) % 2 ? -1 : 1) + e);
            id.push_back(static_cast<size_t>(i));
        }
    }
    mixed::Data d{45, 1, 15, view(ones, 1), y.data(), id.data(), nullptr, {}};
    Combining m;
    REQUIRE_TEST(crosses(a, b, obs, d, {}, m) == N4M_OK);
    // sommer 4.5.32 mmes on the incomplete factorial.
    compare(m.fit.variance, {5.47394708964726, 4.03044703696969, 1.62300390815818, .43}, 1e-5);
    near(m.fit.likelihood, -70.48769460719927);
    near(m.fit.blue[0], .644773804385999, 1e-5);
    std::vector<mixed::Prediction> pred;
    REQUIRE_TEST(predict_crosses(a, b, m, {{3, 7}, {0, 4}}, {1, 1}, pred) == N4M_OK);
    near(pred[0].mean, .816380870176139, 1e-5);
    compare(pred[0].terms, {2.48394140671526, -2.31233434092512, 0}, 1e-5);
    compare(pred[1].terms, {-2.67868388656545, 2.1226627687095, .837302139319406}, 1e-5);
    near(pred[0].terms[2], 0);
    for (size_t j = 0; j < 3; ++j)
        near(pred[1].terms[j], m.fit.blup[15 * j]);
    near(pred[0].mean, m.fit.blue[0] + m.fit.blup[12] + m.fit.blup[18]);
    CHECK_TEST(pred[0].pev > 0);
    Vector ka(16), kb(16);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j) {
            ka[i * 4 + j] = std::pow(.5, std::abs(num(i) - num(j)));
            kb[i * 4 + j] = std::pow(.3, std::abs(num(i) - num(j)));
        }
    a.kernel = view(ka, 4);
    b.kernel = view(kb, 4);
    REQUIRE_TEST(crosses(a, b, obs, d, {}, m, {1, 2, 3, .5}) == N4M_OK);
    REQUIRE_TEST(predict_crosses(a, b, m, {{3, 7}}, {1}, pred) == N4M_OK);
    // Compare with a dense plot-space covariance including the unseen cell.
    Vector cov(45 * 45), h(45);
    for (size_t i = 0; i < 45; ++i) {
        for (size_t j = 0; j <= 45; ++j) {
            size_t k = j == 45 ? 15 : id[j];
            double u = ka[id[i] / 4 * 4 + k / 4], v = kb[id[i] % 4 * 4 + k % 4];
            double value = u + 2 * v + 3 * u * v;
            if (j == 45)
                h[i] = value;
            else {
                cov[i * 45 + j] = value + (i == j ? .5 : 0.);
                near(m.kernels[2][id[i] * 15 + k], u * v);
            }
        }
    }
    double ld = 0;
    auto jy = solve(cov, y, ld), j1 = solve(cov, ones, ld), jh = solve(cov, h, ld);
    auto dot = [](const Vector& u, const Vector& v) {
        return std::inner_product(u.begin(), u.end(), v.begin(), 0.);
    };
    double info = dot(ones, j1), beta = dot(ones, jy) / info;
    near(pred[0].mean, beta + dot(h, jy) - dot(h, j1) * beta);
    near(pred[0].pev, 6 - dot(h, jh) + std::pow(1 - dot(h, j1), 2) / info);
    CHECK_TEST(predict_crosses(a, b, m, {{3, 8}}, {1}, pred) != N4M_OK);
    b.ids[0] = 0;
    CHECK_TEST(crosses(a, b, obs, d, {}, m) != N4M_OK);
}
// Two unrelated groups inside one shared pool keep the covariances of
// separate pools, and swapping the parents changes the reciprocal terms only.
void diallels() {
    const Crossing full{true, true, true};
    CHECK_TEST(full.terms() == 4 && Crossing{}.terms() == 3);
    auto terms = [&](double mk, double ml, double fk, double fl) {
        Vector v(4);
        full.covariances(mk, ml, fk, fl, [&](size_t h, double x) {
            v[h] = x;
        });
        return v;
    };
    compare(terms(2, 0, 0, 3), {5, 6, 5, 6});
    compare(terms(2, .5, .25, 3), {5.75, 6.125, 4.25, 5.875});
    compare(terms(.25, 3, 2, .5), {5.75, 6.125, -4.25, -5.875});
    Pool pool{{0, 1, 2}};
    std::vector<Cross> obs{{0, 1}, {1, 0}, {0, 2}, {2, 1}};
    Vector y{1, 2, 4, 3}, ones(4, 1);
    Indices id{0, 1, 2, 3};
    mixed::Data d{4, 1, 4, view(ones, 1), y.data(), id.data(), nullptr, {}};
    Combining m;
    REQUIRE_TEST(crosses(pool, pool, obs, d, {}, m, {1, 1, 1, 1, 1}, full) == N4M_OK);
    // Identity relationship: a shared parent counts once in the general term.
    compare(m.kernels[0], {2, 2, 1, 1, 2, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2});
    compare(m.kernels[1], {1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
    compare(m.kernels[2], {2, -2, 1, 1, -2, 2, -1, -1, 1, -1, 2, -1, 1, -1, -1, 2});
    compare(m.kernels[3], {1, -1, 0, 0, -1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
    std::vector<mixed::Prediction> pred;
    REQUIRE_TEST(predict_crosses(pool, pool, m, {{1, 2}, {0, 1}}, {1, 1}, pred) == N4M_OK);
    CHECK_TEST(pred[0].terms.size() == 4 && pred[0].pev > pred[1].pev);
    // Repeated pairs need their own variance around the cross mean.
    obs[3] = {0, 1};
    CHECK_TEST(crosses(pool, pool, obs, d, {}, m, {1, 1, 1, 1, 1}, full) != N4M_OK);
    Vector extra(16, .5);
    REQUIRE_TEST(crosses(pool, pool, obs, d, {}, m, {1, 1, 1, 1, 1}, full, extra) == N4M_OK);
    near(m.kernels[0][0], 2.5);
    near(m.kernels[0][3], 2);
    extra[5] = -1;
    CHECK_TEST(crosses(pool, pool, obs, d, {}, m, {1, 1, 1, 1, 1}, full, extra) != N4M_OK);
    Pool other{{0, 1, 3}};
    CHECK_TEST(crosses(pool, other, obs, d, {}, m, {1, 1, 1, 1, 1}, full, Vector(16)) != N4M_OK);
}
// Optional scale driver. Persist the raw sum between bounded jobs so each
// command fits the campaign time slice. Run in an empty scratch directory.
int scale(size_t start, size_t batch) {
    constexpr size_t n = 10000, m = 50000;
    if (start >= m || !batch)
        return 1;
    std::vector<uint8_t> packed(n / 4 * m);
    Calls calls{n, m, packed.data(), nullptr, packed.size()};
    QC q;
    q.rows.resize(n);
    std::iota(q.rows.begin(), q.rows.end(), 0);
    if (!start) {
        std::mt19937 gen(375);
        for (auto& x : packed)
            x = static_cast<uint8_t>(gen());
        std::clock_t t = std::clock();
        if (qc(calls, q.rows, {}, q) != N4M_OK || q.kept.size() != m)
            return 2;
        std::printf("QC %.6f\n", static_cast<double>(std::clock() - t) / CLOCKS_PER_SEC);
        std::ofstream in("calls.bin", std::ios::binary);
        in.write(reinterpret_cast<char*>(packed.data()),
                 static_cast<std::streamsize>(packed.size()));
        in.write(reinterpret_cast<char*>(q.frequency.data()), m * sizeof(double));
        if (!in)
            return 3;
    } else {
        q.frequency.resize(m);
        q.reason.resize(m);
        q.kept.resize(m);
        std::iota(q.kept.begin(), q.kept.end(), 0);
        std::ifstream in("calls.bin", std::ios::binary);
        in.read(reinterpret_cast<char*>(packed.data()),
                static_cast<std::streamsize>(packed.size()));
        in.read(reinterpret_cast<char*>(q.frequency.data()), m * sizeof(double));
        if (!in)
            return 4;
    }
    Coding c;
    if (coding(q, {}, c) != N4M_OK)
        return 5;
    Vector k(n * n);
    if (start) {
        std::ifstream in("sum.bin", std::ios::binary);
        for (size_t i = 0; i < n; ++i)
            in.read(reinterpret_cast<char*>(&k[i * n]),
                    static_cast<std::streamsize>((i + 1) * sizeof(double)));
        if (!in)
            return 6;
    }
    size_t end = std::min(start + batch, m);
    auto t = std::clock();
    if (accumulate(calls, c, start, end, k) != N4M_OK)
        return 7;
    if (end == m) {
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j)
                k[i * n + j] = k[j * n + i] = k[i * n + j] / c.denominator;
    }
    std::printf("batch %zu %zu %.6f %.15g %.15g\n",
                start,
                end,
                static_cast<double>(std::clock() - t) / CLOCKS_PER_SEC,
                k[0],
                k[n * (n - 1)]);
    if (end < m) {
        std::ofstream out("sum.bin", std::ios::binary);
        for (size_t i = 0; i < n; ++i)
            out.write(reinterpret_cast<char*>(&k[i * n]),
                      static_cast<std::streamsize>((i + 1) * sizeof(double)));
        if (!out)
            return 8;
    } else {
        double check = 0;
        for (size_t j = 0; j < m; ++j)
            check += c.code(calls(0, j), j) * c.code(calls(n - 1, j), j);
        if (std::abs(check / c.denominator - k[n - 1]) > 1e-9)
            return 9;
    }
    return 0;
}
}  // namespace
int main(int argc, char** argv) {
    if (argc == 3)
        return scale(std::strtoul(argv[1], nullptr, 10), std::strtoul(argv[2], nullptr, 10));
    quality();
    thinning();
    relationships();
    public_roles();
    regression();
    routes();
    isolation();
    inheritance();
    hybrids();
    diallels();
    return failures ? 1 : 0;
}
