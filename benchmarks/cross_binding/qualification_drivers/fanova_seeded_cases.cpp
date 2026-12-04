// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Seeded fANOVA cases for cross-build comparison of the production sources.
// Every fitted output is printed as binary64 bits, so native and WebAssembly
// builds can be compared with diff. The data use only exact arithmetic on
// small integers and dyadic fractions (no libm), so inputs are identical.
//
// Cases cover the witness 2x2 factorial (seed 2^53+1), tied continuous values,
// unobserved categories (fair-coin assignment), feature subsampling
// (max_features < p, feature shuffle) and a domain wider than DBL_MAX.
//
//   c++/em++ -std=c++17 -O2 -ffp-contract=off -DN4M_WITH_RFR=1 -DN4M_STATIC=1 \
//     -DCEREAL_RAPIDJSON_NOMEMBERITERATORCLASS -Icpp/include -Icpp/src -I<build>/generated \
//     -isystem cpp/backends/rfr/include fanova_seeded_cases.cpp \
//     cpp/src/core/component_analysis/fanova.cpp cpp/src/c_api/c_api_fanova.cpp \
//     cpp/src/core/common/matrix_view.cpp   (em++ adds -fwasm-exceptions)
#include "n4m/fanova.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
void emit(const double* values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        std::printf(" %016" PRIx64, bits);
    }
}

struct Case {
    const char* name;
    size_t p;
    std::vector<uint32_t> types;
    std::vector<double> bounds, X, y, Xv, yv;
    uint32_t max_features = 0, max_order = 2, trees = 12;
};

int run(const Case& c, uint64_t seed) {
    const auto n = static_cast<int64_t>(c.y.size());
    const auto p = static_cast<int64_t>(c.p);
    const n4m_matrix_view_t x{const_cast<double*>(c.X.data()), n, p, p, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t y{const_cast<double*>(c.y.data()), n, 1, 1, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t b{const_cast<double*>(c.bounds.data()), p, 2, 2, 1, N4M_DTYPE_F64, 0};
    const auto nv = static_cast<int64_t>(c.yv.size());
    const n4m_matrix_view_t xv{const_cast<double*>(c.Xv.data()), nv, p, p, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t yv{const_cast<double*>(c.yv.data()), nv, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_fanova_options_v1_t options{};
    if (n4m_fanova_options_init_v1(&options) != N4M_OK) return 1;
    options.num_trees = c.trees;
    options.max_order = c.max_order;
    options.max_features = c.max_features;
    options.seed = seed;
    std::vector<double> mains(c.p * 2), pairs(c.p * c.p * 2);
    n4m_fanova_summary_v1_t s{};
    s.struct_size = sizeof(s);
    const auto status = n4m_fanova_fit_v1(&x, &y, &b, c.types.data(), nv ? &xv : nullptr, nv ? &yv : nullptr,
                                          &options, mains.data(), static_cast<int64_t>(mains.size()),
                                          pairs.data(), static_cast<int64_t>(pairs.size()), &s);
    std::printf("%s seed=%" PRIu64 " status=%d", c.name, seed, static_cast<int>(status));
    const double summary[] = {
        double(s.fit_state), double(s.observations), double(s.features), double(s.trees),
        double(s.informative_trees), double(s.marginal_evaluations), s.mean_tree_variance,
        s.remainder_fraction, s.train_rmse, s.validation_rmse, s.validation_r2};
    std::printf(" mains");
    emit(mains.data(), mains.size());
    std::printf(" pairs");
    emit(pairs.data(), pairs.size());
    std::printf(" summary");
    emit(summary, 11);
    std::puts("");
    return status == N4M_OK ? 0 : 2;
}
}  // namespace

int main() {
    if (!n4m_fanova_backend_available_v1()) {
        std::puts("backend_off");
        return 0;
    }
    std::vector<Case> cases;
    for (int test = 0; test < 3; ++test) {  // the qualification witness (fanova_native.cpp)
        Case c{test == 0 ? "witness_main_only" : test == 1 ? "witness_interaction" : "witness_constant",
               2, {0, 2}, {0, 1, 0, 1}, {}, {}, {}, {}};
        for (int i = 0; i < 32; ++i) {
            const double a = (i / 2) % 2, b2 = i % 2;
            c.X.insert(c.X.end(), {a, b2});
            c.y.push_back(test == 0 ? 2 * a + b2 : test == 1 ? 2 * a + b2 + 3 * a * b2 : 2);
        }
        if (test < 2) {
            c.Xv = {0, 0, 0, 1, 1, 0, 1, 1};
            c.yv.assign(c.y.begin(), c.y.begin() + 4);
        }
        c.max_order = test == 0 ? 1 : 2;
        cases.push_back(c);
    }
    {  // Continuous values on a coarse grid: many exact ties in both features.
        Case c{"continuous_ties", 2, {0, 0}, {-1, 3, 0, 8}, {}, {}, {}, {}};
        for (int i = 0; i < 96; ++i) {
            const double u = (i * 7 % 9) / 4.0 - 1, v = (i * 5 % 11) * 0.75;
            c.X.insert(c.X.end(), {u, v});
            c.y.push_back(u * u - 0.5 * v + 0.25 * u * v + ((i * 13) % 17) / 64.0);
        }
        c.Xv = {-1, 0, 0.5, 4, 3, 8};
        c.yv = {1, -1.875, 2};
        cases.push_back(c);
    }
    {  // Five declared categories, three observed: unobserved codes use the fair coin.
        Case c{"unobserved_categories", 3, {5, 0, 3}, {0, 4, 0, 1, 0, 2}, {}, {}, {}, {}};
        for (int i = 0; i < 90; ++i) {
            const double k = i % 3, t = (i * 11 % 16) / 16.0, g = (i / 3) % 3;
            c.X.insert(c.X.end(), {k, t, g});
            c.y.push_back((k == 1 ? 2.5 : k == 2 ? -1 : 0) + t * (1 + g) + ((i * 29) % 7) / 32.0);
        }
        c.Xv = {0, 0.5, 1, 2, 0.25, 2};
        c.yv = {0.75, 0};
        cases.push_back(c);
    }
    {  // Feature subsampling: one of four features per split (shuffle-dependent).
        Case c{"feature_subsample", 4, {0, 2, 0, 4}, {0, 1, 0, 1, 0, 1, 0, 3}, {}, {}, {}, {}};
        for (int i = 0; i < 80; ++i) {
            const double a = (i * 3 % 10) / 10.0, b2 = i % 2, d = (i * 7 % 5) / 4.0, e = (i / 2) % 4;
            c.X.insert(c.X.end(), {a, b2, d, e});
            c.y.push_back(3 * a + b2 - 2 * d * b2 + (e == 3 ? 1.5 : 0) + ((i * 17) % 11) / 16.0);
        }
        c.max_features = 1;
        c.trees = 20;
        cases.push_back(c);
    }
    {  // A finite domain whose width exceeds DBL_MAX.
        Case c{"wide_domain", 2, {0, 2}, {-1e308, 1e308, 0, 1}, {}, {}, {}, {}};
        for (int i = 0; i < 64; ++i) {
            const double a = (i % 4 - 1.5) * 5e307, b2 = (i / 4) % 2;
            c.X.insert(c.X.end(), {a, b2});
            c.y.push_back((i % 4) * 0.5 + 2 * b2 + ((i * 5) % 3) / 8.0);
        }
        c.max_order = 2;
        cases.push_back(c);
    }
    const uint64_t seeds[] = {0, 1, UINT64_C(9007199254740992), UINT64_C(9007199254740993),
                              UINT64_C(18446744073709551615)};
    int failures = 0;
    for (const auto& c : cases)
        for (uint64_t seed : seeds)
            failures += run(c, seed) != 0;
    return failures;
}
