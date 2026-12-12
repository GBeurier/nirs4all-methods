// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The draw facade (core/common/draws.h, draws.hpp). Internal streams must
// reproduce the pre-facade draws bit for bit: the SplitMix64 selector stream
// is compared with a frozen copy of the former DrawSource code, the PCG64
// stream with direct calls of the aug_rng_utils / rng_pcg64 primitives, and a
// custom engine with its own callbacks. External records follow one set of
// refusal rules for every kind: wrong length, outside the domain, exhaustion
// and leftovers are refused with the call site named.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "core/augmentation/aug_rng_utils.h"
#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/common/rng_pcg64.h"
#include "core/filters/_vendored/min_cov_det.h"

namespace {

int g_failures = 0;

#define DCHECK(cond)                                                       \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// ---- Frozen copy of the pre-facade SplitMix64 DrawSource ------------------
struct OldSplitMix {
    std::uint64_t state;
    std::uint64_t word() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(word() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = unit();
        if (u1 < 1e-300) u1 = 1e-300;
        const double u2 = unit();
        return std::sqrt(-2.0 * std::log(u1)) *
               std::cos(6.283185307179586476925286766559 * u2);
    }
    std::uint64_t bounded(std::uint64_t upper) { return upper <= 1U ? 0U : word() % upper; }
};

void test_splitmix_frozen() {
    for (std::uint64_t seed : {0ULL, 7ULL, 123456789ULL}) {
        n4m::core::Context ctx;
        n4m::core::DrawSource src(seed);
        OldSplitMix old{seed};
        std::vector<double> u, z;
        DCHECK(src.uniforms(ctx, "u", 9, u) == N4M_OK);
        for (double v : u) DCHECK(same_bits(v, old.unit()));
        DCHECK(src.normals(ctx, "z", 7, z) == N4M_OK);
        for (double v : z) DCHECK(same_bits(v, old.normal()));
        std::vector<std::int64_t> perm, want(11);
        DCHECK(src.permutation(ctx, "p", 11, perm) == N4M_OK);
        std::iota(want.begin(), want.end(), std::int64_t{0});
        for (std::size_t i = want.size(); i > 1; --i)
            std::swap(want[i - 1], want[static_cast<std::size_t>(old.bounded(i))]);
        DCHECK(perm == want);
        std::vector<std::int64_t> c;
        DCHECK(src.choices(ctx, "c", 5, 13, {}, c) == N4M_OK);
        for (std::int64_t v : c) DCHECK(v == static_cast<std::int64_t>(old.bounded(13)));
        const std::vector<double> w{0.5, 0.0, 2.0, 1.5};
        DCHECK(src.choices(ctx, "cw", 6, 4, w, c) == N4M_OK);
        const double cum[4] = {0.5, 0.5, 2.5, 4.0};
        for (std::int64_t v : c) {
            const double t = old.unit() * 4.0;
            std::size_t j = 0;
            while (j + 1 < 4 && (cum[j] <= t || w[j] <= 0.0)) ++j;
            DCHECK(v == static_cast<std::int64_t>(j));
        }
        DCHECK(src.calls() == 5);
        DCHECK(src.finish(ctx) == N4M_OK);
    }
}

// ---- PCG64: the numpy primitives, unchanged -------------------------------
void test_pcg64_primitives() {
    for (std::uint64_t seed : {0ULL, 42ULL, 20261212ULL}) {
        n4m_draws d;
        n4m_draws_init_pcg64(&d, seed);
        n4m_rng_pcg64 rng;
        n4m_pcg64_engine_seed(&rng, seed);
        double a[17], b[17];
        DCHECK(n4m_draws_normal(&d, "n", 0.0, 1.0, a, 17) == N4M_OK);
        n4m_pcg64_engine_standard_normal_fill(&rng, b, 17);
        for (int i = 0; i < 17; ++i) DCHECK(same_bits(a[i], b[i]));
        DCHECK(n4m_draws_normal(&d, "n2", 0.5, 3.0, a, 17) == N4M_OK);
        n4m_aug_rng_normal_fill(&rng, 0.5, 3.0, b, 17);
        for (int i = 0; i < 17; ++i) DCHECK(same_bits(a[i], b[i]));
        DCHECK(n4m_draws_uniform(&d, "u", -2.0, 5.0, a, 17) == N4M_OK);
        n4m_aug_rng_uniform_fill(&rng, -2.0, 5.0, b, 17);
        for (int i = 0; i < 17; ++i) DCHECK(same_bits(a[i], b[i]));
        std::int64_t p[23], q[23];
        DCHECK(n4m_draws_integers(&d, "i", 3, 40, p, 23) == N4M_OK);
        for (int i = 0; i < 23; ++i)
            DCHECK(p[i] == 3 + static_cast<std::int64_t>(n4m_aug_rng_integers(&rng, 37)));
        DCHECK(n4m_draws_permutation(&d, "p", 23, p) == N4M_OK);
        n4m_pcg64_engine_permutation(&rng, q, 23);
        DCHECK(std::equal(p, p + 23, q));
        DCHECK(n4m_draws_choice(&d, "c", 50, 9, 0, p) == N4M_OK);
        DCHECK(n4m_aug_rng_choice_no_replace(&rng, 50, 9, q) == 0);
        DCHECK(std::equal(p, p + 9, q));
        DCHECK(n4m_draws_beta(&d, "b", 0.7, 2.5, a, 5) == N4M_OK);
        for (int i = 0; i < 5; ++i) DCHECK(same_bits(a[i], n4m_aug_rng_beta(&rng, 0.7, 2.5)));
        DCHECK(d.calls == 7);
        // A borrowed engine advances the caller's state.
        n4m_rng_pcg64 shared;
        n4m_pcg64_engine_seed(&shared, seed);
        n4m_draws borrowed;
        n4m_draws_init_pcg64_borrowed(&borrowed, &shared);
        DCHECK(n4m_draws_uniform(&borrowed, "u", 0.0, 1.0, a, 3) == N4M_OK);
        n4m_pcg64_engine_seed(&rng, seed);
        for (int i = 0; i < 3; ++i) DCHECK(same_bits(a[i], n4m_pcg64_engine_next_double(&rng)));
        DCHECK(same_bits(n4m_pcg64_engine_next_double(&shared),
                         n4m_pcg64_engine_next_double(&rng)));
    }
}

// ---- Custom engine: the method's own generator -----------------------------
double mt_unit(void* s) {
    return static_cast<double>((*static_cast<std::mt19937_64*>(s))() >> 11) *
           (1.0 / 9007199254740992.0);
}
std::uint64_t mt_bounded(void* s, std::uint64_t n) {
    return (*static_cast<std::mt19937_64*>(s))() % n;
}
constexpr n4m_draws_engine kMt{mt_unit, nullptr, mt_bounded};

void test_custom_engine() {
    std::mt19937_64 mine(99), ref(99);
    n4m::core::Context ctx;
    auto src = n4m::core::DrawSource::custom(&kMt, &mine);
    std::vector<std::int64_t> c;
    DCHECK(src.choices(ctx, "boot", 8, 8, {}, c) == N4M_OK);
    for (std::int64_t v : c) DCHECK(v == static_cast<std::int64_t>(ref() % 8));
    double z = 0.0;
    DCHECK(src.normal(ctx, "z", z) == N4M_ERR_INTERNAL);  // no normal sampler declared
    DCHECK(std::strstr(ctx.last_error(), "z") != nullptr);
}

// ---- External records: one refusal policy for every kind -----------------
struct External {
    std::vector<double> values;
    std::vector<std::int64_t> lengths;
    void add(std::vector<double> r) {
        lengths.push_back(static_cast<std::int64_t>(r.size()));
        values.insert(values.end(), r.begin(), r.end());
    }
    n4m::core::DrawSource source() const {
        return n4m::core::DrawSource(values.data(), static_cast<std::int64_t>(values.size()),
                                     lengths.data(), static_cast<std::int64_t>(lengths.size()));
    }
};

bool refused(n4m_status_t st, const n4m::core::Context& ctx, const char* needle) {
    return st != N4M_OK && std::strstr(ctx.last_error(), needle) != nullptr;
}

void test_external_accepts() {
    External e;
    e.add({1.5, -2.0});         // uniform [-2, 2]
    e.add({0.25, -7.0, 3.0});   // normal
    e.add({4.0, 9.0});          // integers [4, 10)
    e.add({2.0, 0.0, 1.0});     // permutation
    e.add({3.0, 3.0});          // choice with replacement
    e.add({0.0, 1.0});          // beta
    n4m::core::Context ctx;
    auto src = e.source();
    src.bind(ctx);
    n4m_draws* d = src.c();
    double a[3];
    std::int64_t p[3];
    DCHECK(src.validate(ctx) == N4M_OK);
    DCHECK(n4m_draws_uniform(d, "u", 2.0, -2.0, a, 2) == N4M_OK && a[1] == -2.0);
    DCHECK(n4m_draws_normal(d, "n", 1.0, 5.0, a, 3) == N4M_OK && a[1] == -7.0);
    DCHECK(n4m_draws_integers(d, "i", 4, 10, p, 2) == N4M_OK && p[1] == 9);
    DCHECK(n4m_draws_permutation(d, "p", 3, p) == N4M_OK && p[0] == 2);
    DCHECK(n4m_draws_choice(d, "c", 4, 2, 1, p) == N4M_OK && p[1] == 3);
    DCHECK(n4m_draws_beta(d, "b", 2.0, 2.0, a, 2) == N4M_OK && a[1] == 1.0);
    DCHECK(src.finish(ctx) == N4M_OK);
}

void test_external_refusals() {
    double a[4];
    std::int64_t p[4];
    auto one = [](std::vector<double> r) {
        External e;
        e.add(std::move(r));
        return e;
    };
    struct Case {
        External e;
        std::function<n4m_status_t(n4m_draws*)> call;
        const char* needle;
    };
    const std::vector<Case> cases = {
        {one({0.5}), [&](n4m_draws* d) { return n4m_draws_uniform(d, "site_u", 0, 1, a, 2); },
         "site_u"},
        {one({1.5}), [&](n4m_draws* d) { return n4m_draws_uniform(d, "site_u", 0, 1, a, 1); },
         "uniform outside"},
        {one({std::nan("")}),
         [&](n4m_draws* d) { return n4m_draws_normal(d, "site_n", 0, 1, a, 1); }, "non-finite"},
        {one({10.0}), [&](n4m_draws* d) { return n4m_draws_integers(d, "site_i", 4, 10, p, 1); },
         "outside the sampled range"},
        {one({4.5}), [&](n4m_draws* d) { return n4m_draws_integers(d, "site_i", 4, 10, p, 1); },
         "outside the sampled range"},
        {one({0.0, 0.0}), [&](n4m_draws* d) { return n4m_draws_permutation(d, "site_p", 2, p); },
         "not a permutation"},
        {one({1.0, 1.0}), [&](n4m_draws* d) { return n4m_draws_choice(d, "site_c", 3, 2, 0, p); },
         "outside the sampled set"},
        {one({1.25}), [&](n4m_draws* d) { return n4m_draws_beta(d, "site_b", 2, 2, a, 1); },
         "beta outside"},
        {External{}, [&](n4m_draws* d) { return n4m_draws_normal(d, "site_x", 0, 1, a, 1); },
         "exhausted"},
    };
    for (const Case& c : cases) {
        n4m::core::Context ctx;
        auto src = c.e.source();
        src.bind(ctx);
        DCHECK(src.validate(ctx) == N4M_OK);
        DCHECK(refused(c.call(src.c()), ctx, c.needle));
    }
    // Leftover records are refused at finish().
    External two;
    two.add({0.1});
    two.add({0.2});
    n4m::core::Context ctx;
    auto src = two.source();
    DCHECK(src.uniform(ctx, "first", a[0]) == N4M_OK);
    DCHECK(refused(src.finish(ctx), ctx, "1 of 2 records"));
    // Lengths that do not add up to the values are refused by validate().
    const double v[3] = {0, 0, 0};
    const std::int64_t bad[2] = {1, 1};
    n4m::core::DrawSource mismatched(v, 3, bad, 2);
    DCHECK(refused(mismatched.validate(ctx), ctx, "add up"));
}

void test_randomization_null_calibration() {
    constexpr int n = 20;
    constexpr int replicates = 300;
    std::mt19937_64 rng(20261212);
    std::normal_distribution<double> normal;
    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    DCHECK(n4m_context_create(&ctx) == N4M_OK);
    DCHECK(n4m_config_create(&cfg) == N4M_OK);
    DCHECK(n4m_config_set_n_components(cfg, 1) == N4M_OK);
    std::vector<double> p_values;
    for (int seed = 0; seed < replicates; ++seed) {
        double x[n], y[n];
        for (int i = 0; i < n; ++i) {
            x[i] = normal(rng);
            y[i] = normal(rng);
        }
        n4m_matrix_view_t X{}, Y{};
        DCHECK(n4m_matrix_view_init_rowmajor(&X, x, n, 1, N4M_DTYPE_F64) == N4M_OK);
        DCHECK(n4m_matrix_view_init_rowmajor(&Y, y, n, 1, N4M_DTYPE_F64) == N4M_OK);
        n4m_method_result_t* result = nullptr;
        DCHECK(n4m_feature_selection_randomization_select(
                   ctx, cfg, &X, &Y, 99, static_cast<std::uint64_t>(seed), 0.05, &result) == N4M_OK);
        const double* p = nullptr;
        std::int64_t rows = 0, cols = 0;
        DCHECK(n4m_method_result_get_double_matrix(result, "p_values", &p, &rows, &cols) == N4M_OK);
        if (p && rows * cols == 1) p_values.push_back(p[0]);
        n4m_method_result_destroy(result);
    }
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
    DCHECK(p_values.size() == replicates);
    std::sort(p_values.begin(), p_values.end());
    double ks = 0.0;
    for (std::size_t i = 0; i < p_values.size(); ++i) {
        ks = std::max({ks, p_values[i] - static_cast<double>(i) / replicates,
                       static_cast<double>(i + 1) / replicates - p_values[i]});
    }
    DCHECK(ks < 0.10);
}

void test_mcd_paper_special_cases() {
    auto* mcd = n4m_mcd_new();
    auto options = n4m_mcd_defaults();
    n4m_draws draws{};
    n4m_draws_init_pcg64(&draws, 42);

    const double univariate[] = {100, 1, 0, 3, 5, 7};
    DCHECK(n4m_mcd_fit(mcd, univariate, 6, 1, &options, &draws) == N4M_OK);
    auto* fit = n4m_mcd_get_summary(mcd);
    DCHECK(fit != nullptr && fit->raw_count == 4 && fit->reweight_count == 4);
    if (fit) {
        DCHECK(fit->location[0] == 2.25);
        DCHECK(fit->scatter[0] == 3.6875);
        DCHECK(draws.calls == 0);
    }

    const double full[] = {0, 0, 3, 0, 0, 3};
    DCHECK(n4m_mcd_fit(mcd, full, 3, 2, &options, &draws) == N4M_OK);
    fit = n4m_mcd_get_summary(mcd);
    DCHECK(fit != nullptr && fit->raw_count == 3 && fit->reweight_count == 3);
    if (fit) {
        DCHECK(fit->location[0] == 1 && fit->location[1] == 1);
        DCHECK(fit->scatter[0] == 2 && fit->scatter[1] == -1);
        DCHECK(draws.calls == 0);
    }

    const double plane[] = {0, 3, 1, 5, 2, 7, 3, 9, 4, 11, 5, 13, 1, 0, 3, 7};
    DCHECK(n4m_mcd_fit(mcd, plane, 8, 2, &options, &draws) == N4M_OK);
    fit = n4m_mcd_get_summary(mcd);
    DCHECK(fit != nullptr && fit->exact_fit && fit->raw_count == 6);
    double d[8]{};
    DCHECK(n4m_mcd_mahalanobis_sq(mcd, plane, 8, 2, d) == N4M_OK);
    DCHECK(d[0] == 0 && d[5] == 0 && std::isinf(d[6]) && std::isinf(d[7]));
    n4m_mcd_free(mcd);
}

void test_mcd_nested_draw_order() {
    std::mt19937_64 rng(42);
    std::normal_distribution<double> normal;
    auto* mcd = n4m_mcd_new();
    auto options = n4m_mcd_defaults();
    options.nsamp = 12;
    for (const int n : {600, 601, 900, 901, 1499, 1500, 1700}) {
        std::vector<double> x(static_cast<std::size_t>(n) * 2);
        for (auto& value : x) value = normal(rng);
        const int blocks = n <= 600 ? 1 : (n < 1500 ? (n - 1) / 300 : 5);
        const int merged = std::min(n, 1500);
        std::vector<double> records;
        std::vector<std::int64_t> lengths;
        auto permutation = [&](int size) {
            lengths.push_back(size);
            std::vector<double> order(static_cast<std::size_t>(size));
            std::iota(order.begin(), order.end(), 0.0);
            std::shuffle(order.begin(), order.end(), rng);
            records.insert(records.end(), order.begin(), order.end());
        };
        if (blocks > 1) permutation(n);
        for (int block = 0; block < blocks; ++block) {
            const int size = merged / blocks + (block < merged % blocks);
            for (int trial = 0; trial < 12 / blocks + (block < 12 % blocks); ++trial)
                permutation(size);
        }
        n4m_draws draws{};
        n4m_draws_init_external(&draws, records.data(), static_cast<std::int64_t>(records.size()),
                                lengths.data(), static_cast<std::int64_t>(lengths.size()));
        DCHECK(n4m_mcd_fit(mcd, x.data(), n, 2, &options, &draws) == N4M_OK);
        DCHECK(n4m_draws_finish(&draws) == N4M_OK);
        const auto* fit = n4m_mcd_get_summary(mcd);
        DCHECK(fit && fit->raw_count == (n + 3) / 2 && !fit->exact_fit);
    }
    n4m_mcd_free(mcd);
}

}  // namespace

int run_internal_draws_tests();

int run_internal_draws_tests() {
    const int before = g_failures;
    test_splitmix_frozen();
    test_pcg64_primitives();
    test_custom_engine();
    test_external_accepts();
    test_external_refusals();
    test_randomization_null_calibration();
    test_mcd_paper_special_cases();
    test_mcd_nested_draw_order();
    std::printf("internal draws facade: %d failure(s)\n", g_failures - before);
    return g_failures - before;
}
