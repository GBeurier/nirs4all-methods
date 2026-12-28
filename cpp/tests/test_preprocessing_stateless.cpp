// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Parity tests for the Phase 2 stateless preprocessing operators (SNV,
// LocalSNV, RobustSNV, AreaNormalization, Normalize, SimpleScale,
// LogTransform). For each operator the test loads a JSON fixture produced
// by parity/python_generator/scripts/generate_phase2_fixtures.py, decodes
// the input/output matrices from big-endian hex doubles, applies the C
// engine through its public ABI, and asserts byte-equality (or 1e-12 abs /
// 1e-13 rel tolerance) against the reference output.
//
// Each operator contributes two tests:
//
//   * a smoke test exercising create/transform/destroy on a small inline
//     matrix to validate the public ABI surface and lifecycle semantics;
//   * a parity test sweeping every case in the fixture and asserting the
//     output matches the reference within tolerance.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "n4m/n4m.h"

#include "fixture_parser.hpp"
#include "harness.hpp"
#include "../src/core/preprocessing/scatter/snv.h"

#ifndef N4M_PARITY_FIXTURE_DIR
#  error "N4M_PARITY_FIXTURE_DIR must be defined"
#endif

namespace {

using ParityFixture = ::n4m_testing::Fixture;
using ParityCase    = ::n4m_testing::Case;

ParityFixture load_fixture(const std::string& filename) {
    return ::n4m_testing::load_fixture(
        std::string(N4M_PARITY_FIXTURE_DIR) + "/" + filename,
        /*require_per_case_output_shape=*/false);
}

using ::n4m_testing::params_get_bool;
using ::n4m_testing::params_get_double;
using ::n4m_testing::params_get_int;
using ::n4m_testing::params_get_string;

void assert_close(const std::vector<double>& got,
                  const std::vector<double>& want,
                  const std::string& tag) {
    ::n4m_testing::assert_close(got, want, tag, /*abs_tol=*/1e-12,
                                 /*rel_tol=*/1e-13);
}

// ---------------------------------------------------------------------------
// Smoke tests — exercise the create/transform/destroy lifecycle on a small
// hand-crafted matrix for each operator.
// ---------------------------------------------------------------------------

n4m_matrix_view_t make_rowmajor_view(double* data, std::int64_t rows,
                                      std::int64_t cols) {
    n4m_matrix_view_t v{};
    const n4m_status_t st =
        n4m_matrix_view_init_rowmajor(&v, data, rows, cols, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(st == N4M_OK);
    return v;
}

void test_snv_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_snv_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_snv_create(&h, /*with_mean=*/1, /*with_std=*/1,
                                         /*ddof=*/0) == N4M_OK);
    N4M_TEST_REQUIRE(h != nullptr);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_snv_transform(h, Xv, Yv) == N4M_OK);
    // Row 0: mean = 2, std = sqrt(2/3); expected SNV ≈ [-1.224..., 0, 1.224...]
    N4M_TEST_REQUIRE(std::fabs(Y[1] - 0.0) < 1e-12);
    N4M_TEST_REQUIRE(Y[0] < 0.0 && Y[2] > 0.0);
    n4m_transform_snv_destroy(h);
    n4m_transform_snv_destroy(nullptr);  // null-safe
}

// Numerical guards with analytic references: constant rows stay flat, and
// extreme amplitudes standardize to the scale-free pattern of the row.
void test_snv_numerical_guards() {
    n4m_pp_snv_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_snv_create(&h, 1, 1, 0) == N4M_OK);
    const auto apply = [&](std::vector<double> x, std::int64_t rows, std::int64_t cols) {
        std::vector<double> y(x.size(), -7.0);
        N4M_TEST_REQUIRE(n4m_transform_snv_transform(h, make_rowmajor_view(x.data(), rows, cols),
            make_rowmajor_view(y.data(), rows, cols)) == N4M_OK);
        return y;
    };
    // Eleven 0.1: the naive mean leaves a rounding residue that numpy would
    // standardize into eleven 1.0; SNV of a flat row is exactly zero.
    for (double v : apply(std::vector<double>(11, 0.1), 1, 11)) N4M_TEST_REQUIRE(v == 0.0);
    const double r32 = std::sqrt(1.5);  // [a, 0, -a]: population SD a*sqrt(2/3)
    // 2^-1074 is the smallest subnormal: halving it gives zero (review b1fix #1).
    for (double a : {1e200, 1e-200, 1e-310, std::ldexp(1.0, -1074), std::ldexp(1.0, -1073)}) {
        const auto y = apply({a, 0.0, -a}, 1, 3);
        N4M_TEST_REQUIRE(std::fabs(y[0] - r32) < 1e-12 && y[1] == 0.0 &&
                         std::fabs(y[2] + r32) < 1e-12);
    }
    // Overflowing sum: [M, M, -M] has mean M/3 and SD M*sqrt(8/9).
    const double M = 1e308;
    const auto big = apply({M, M, -M}, 1, 3);
    N4M_TEST_REQUIRE(std::fabs(big[0] - std::sqrt(0.5)) < 1e-12 &&
                     std::fabs(big[1] - std::sqrt(0.5)) < 1e-12 &&
                     std::fabs(big[2] + std::sqrt(2.0)) < 1e-12);
    // Non-finite rows keep propagating (unchanged contract).
    const auto nan_row = apply({1.0, std::nan(""), 3.0}, 1, 3);
    N4M_TEST_REQUIRE(std::isnan(nan_row[0]) && std::isnan(nan_row[2]));
    n4m_transform_snv_destroy(h);
    // Without centring a constant row is left unscaled.
    N4M_TEST_REQUIRE(n4m_transform_snv_create(&h, 0, 1, 0) == N4M_OK);
    for (double v : apply(std::vector<double>(4, 0.1), 1, 4)) N4M_TEST_REQUIRE(v == 0.1);
    n4m_transform_snv_destroy(h);
}

// The private kernel is compiled as an own test source so bounds are tested
// directly without adding an ABI export or routing through fixed Preflight.
void test_snv_variance_domain() {
    std::vector<std::string> failures;
    const double data[3][4] = {
        {1, 3, 8, 20}, {5, 5, 5, 5}, {1, std::numeric_limits<double>::quiet_NaN(), 8, 20}};
    int checked = 0;
    for (int mean : {0, 1})
        for (int scale : {0, 1})
            for (int ddof : {0, 1, 3, 4, 5, std::numeric_limits<int>::max()})
                for (int kind : {0, 1, 2})
                    for (bool inplace : {false, true}) {
                        double x[4], out[4], saved[4], bound = 12345.0;
                        std::memcpy(x, data[kind], sizeof x);
                        for (double& value : out)
                            value = -12345.0;
                        double* dest = inplace ? x : out;
                        std::memcpy(saved, dest, sizeof saved);
                        auto* state = n4m_pp_snv_state_new(mean, scale, ddof);
                        N4M_TEST_REQUIRE(state != nullptr);
                        const auto status = n4m_pp_snv_apply_bounded(state, x, 1, 4, dest, &bound);
                        n4m_pp_snv_state_free(state);
                        const bool invalid = scale && ddof >= 4;
                        bool ok = status == (invalid ? N4M_ERR_INVALID_ARGUMENT : N4M_OK);
                        if (invalid)
                            ok = ok && std::memcmp(saved, dest, sizeof saved) == 0
                                 && bound == 12345.0;
                        if (!invalid && !scale && kind < 2) {
                            const double center = mean ? (kind == 0 ? 8.0 : 5.0) : 0.0;
                            for (int j = 0; j < 4; ++j)
                                ok = ok && dest[j] == data[kind][j] - center;
                        }
                        const std::string label =
                            "mean=" + std::to_string(mean) + "/std=" + std::to_string(scale)
                            + "/ddof=" + std::to_string(ddof) + "/kind=" + std::to_string(kind)
                            + "/inplace=" + std::to_string(inplace);
                        std::printf("snv_domain %s status=%d %s\n",
                                    label.c_str(),
                                    status,
                                    ok ? "PASS" : "FAIL");
                        if (!ok)
                            failures.push_back(label);
                        ++checked;
                    }
    auto* state = n4m_pp_snv_state_new(1, 1, 1);
    double x = 5.0, out = 12345.0, bound = 12345.0;
    const auto singleton = n4m_pp_snv_apply_bounded(state, &x, 1, 1, &out, &bound);
    if (singleton != N4M_ERR_INVALID_ARGUMENT || out != 12345.0 || bound != 12345.0)
        failures.push_back("singleton-invalid-variance");
    n4m_pp_snv_state_free(state);
    state = n4m_pp_snv_state_new(1, 1, 0);
    if (n4m_pp_snv_apply(state, &x, 1, 1, &out) != N4M_OK || out != 0.0)
        failures.push_back("singleton-valid-constant");
    n4m_pp_snv_state_free(state);
    state = n4m_pp_snv_state_new(0, 0, std::numeric_limits<int>::max());
    if (n4m_pp_snv_apply(state, &x, 1, 1, &out) != N4M_OK || out != x)
        failures.push_back("singleton-variance-unused");
    n4m_pp_snv_state_free(state);
    state = n4m_pp_snv_state_new(1, 1, 0);
    if (n4m_pp_snv_apply(state, &x, 0, 1, &out) != N4M_OK)
        failures.push_back("empty-rows");
    if (n4m_pp_snv_apply(state, &x, 1, 0, &out) != N4M_OK)
        failures.push_back("empty-cols");
    if (n4m_pp_snv_apply(state, &x, -1, 1, &out) != N4M_ERR_INVALID_ARGUMENT)
        failures.push_back("negative-rows");
    if (n4m_pp_snv_apply(state, nullptr, 1, 1, &out) != N4M_ERR_NULL_POINTER)
        failures.push_back("null-input");
    n4m_pp_snv_state_free(state);
    n4m_pp_snv_handle_t* handle = nullptr;
    if (n4m_transform_snv_create(&handle, 1, 1, -1) != N4M_ERR_INVALID_ARGUMENT || handle)
        failures.push_back("negative-constructor");
    for (const auto& failure : failures)
        std::fprintf(stderr, "FAIL snv_domain %s\n", failure.c_str());
    std::printf("snv_domain: %d matrix rows, singleton and shape controls, %zu failures\n",
                checked,
                failures.size());
    N4M_TEST_REQUIRE(failures.empty());
}

// Rows go through SNV by four: each has the bytes that it gets alone, also
// next to a constant row, a row with a missing value and rows of other sizes.
void test_snv_rows_are_independent() {
    constexpr std::int64_t rows = 15, cols = 131;
    std::vector<double> X(rows * cols), Y(rows * cols), one(cols);
    for (std::size_t i = 0; i < X.size(); ++i) {
        const std::size_t row = i / cols;
        X[i] = std::sin(static_cast<double>(i * i % 9973)) * std::pow(10.0, 25.0 * static_cast<double>(row % 5) - 50.0);
        if (row == 9) X[i] = 2.5;
    }
    X[14 * cols + 3] = std::nan("");
    n4m_pp_snv_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_snv_create(&h, 1, 1, 1) == N4M_OK);
    const auto view = [](double* data, std::int64_t n) { return make_rowmajor_view(data, n, cols); };
    N4M_TEST_REQUIRE(n4m_transform_snv_transform(h, view(X.data(), rows), view(Y.data(), rows)) == N4M_OK);
    for (std::int64_t i = 0; i < rows; ++i) {
        N4M_TEST_REQUIRE(n4m_transform_snv_transform(h, view(X.data() + i * cols, 1),
                                                     view(one.data(), 1)) == N4M_OK);
        N4M_TEST_REQUIRE(std::memcmp(one.data(), Y.data() + i * cols, cols * sizeof(double)) == 0);
    }
    N4M_TEST_REQUIRE(n4m_transform_snv_transform(h, view(X.data(), rows), view(X.data(), rows)) == N4M_OK);
    N4M_TEST_REQUIRE(std::memcmp(X.data(), Y.data(), sizeof(double) * cols * 14) == 0);
    n4m_transform_snv_destroy(h);
}

void test_lsnv_smoke() {
    double X[10] = {1.0, 1.0, 2.0, 5.0, 3.0, 2.0, 4.0, 6.0, 5.0, 3.0};
    double Y[10] = {0};
    n4m_pp_lsnv_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_local_snv_create(&h, /*window=*/3, /*pad_mode=*/0,
                                          /*constant_value=*/0.0) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 10);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 10);
    N4M_TEST_REQUIRE(n4m_transform_local_snv_transform(h, Xv, Yv) == N4M_OK);
    n4m_transform_local_snv_destroy(h);
}

void test_lsnv_small_variance() {
    n4m_pp_lsnv_handle_t* handle = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_local_snv_create(&handle, 3, 0, 0.0) == N4M_OK);
    const auto check_ramp = [&](double offset, double step, bool first_only) {
        double x[5], out[5] = {};
        for (int j = 0; j < 5; ++j) x[j] = offset + step * j;
        N4M_TEST_REQUIRE(n4m_transform_local_snv_transform(
                             handle, make_rowmajor_view(x, 1, 5), make_rowmajor_view(out, 1, 5))
                         == N4M_OK);
        const double edge = std::sqrt(2.0);
        const double expected[5] = {-edge, 0.0, 0.0, 0.0, edge};
        for (int j = 0; j < (first_only ? 1 : 5); ++j) {
            N4M_TEST_REQUIRE(std::fabs(out[j] - expected[j]) <= 1e-8 * edge);
        }
    };
    for (double step : {1e-4, 1e-6, 1e-8}) check_ramp(1.0, step, true);
    check_ramp(1e8, 1.0, false);
    for (double step : {1e-200, 1e-12, 1.0, 1e12, 1e200}) {
        check_ramp(0.0, step, false);
        check_ramp(1024.0 * step, step, false);
    }
    double constant[] = {1e8, 1e8, 1e8};
    double out[3] = {};
    N4M_TEST_REQUIRE(n4m_transform_local_snv_transform(
                         handle, make_rowmajor_view(constant, 1, 3), make_rowmajor_view(out, 1, 3))
                     == N4M_OK);
    for (double value : out) N4M_TEST_REQUIRE(value == 0.0);
    n4m_transform_local_snv_destroy(handle);
}

void test_rnv_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_rnv_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_robust_snv_create(&h, /*center=*/1, /*scale=*/1,
                                        /*k=*/1.4826) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_robust_snv_transform(h, Xv, Yv) == N4M_OK);
    n4m_transform_robust_snv_destroy(h);
}

void test_area_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_area_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_area_normalization_create(&h, /*sum=*/0) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_area_normalization_transform(h, Xv, Yv) == N4M_OK);
    // Row 0 area = 6 → [1/6, 2/6, 3/6]; row 1 area = 15 → [4/15, 5/15, 6/15].
    N4M_TEST_REQUIRE(std::fabs(Y[0] - 1.0 / 6.0) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[5] - 6.0 / 15.0) < 1e-15);
    n4m_transform_area_normalization_destroy(h);
}

void test_normalize_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_normalize_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_normalize_create(&h, /*min=*/-1.0, /*max=*/1.0)
                     == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_normalize_transform(h, Xv, Yv) == N4M_OK);
    n4m_transform_normalize_destroy(h);
}

void test_normalize_degenerate_columns() {
    const double next = std::nextafter(1.0, 2.0);
    double x[] = {0, 2, 3, 1, 0, 2, 4, next};
    double out[8] = {};
    auto input = make_rowmajor_view(x, 2, 4);
    auto output = make_rowmajor_view(out, 2, 4);
    n4m_pp_normalize_handle_t* handle = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_normalize_create(&handle, -1.0, 1.0) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_normalize_transform(handle, input, output) == N4M_OK);
    N4M_TEST_REQUIRE(out[0] == 0.0 && out[4] == 0.0);
    N4M_TEST_REQUIRE(std::fabs(out[1] - 1.0 / std::sqrt(2.0)) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(out[2] - 0.6) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(out[6] - 0.8) < 1e-15);
    n4m_transform_normalize_destroy(handle);

    N4M_TEST_REQUIRE(n4m_transform_normalize_create(&handle, 0.0, 1.0) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_normalize_transform(handle, input, output) == N4M_OK);
    const double expected[] = {0, 0, 0, 0, 0, 0, 1, next - 1.0};
    for (std::size_t i = 0; i < 8; ++i) N4M_TEST_REQUIRE(out[i] == expected[i]);
    n4m_transform_normalize_destroy(handle);
}

void test_simple_scale_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_simple_scale_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_simple_scale_create(&h) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_simple_scale_transform(h, Xv, Yv) == N4M_OK);
    // For axis=0 min-max: each column scales [min, max] → [0, 1].
    // Col 0: min=1, max=4 → Y[0]=(1-1)/3=0, Y[3]=(4-1)/3=1.
    N4M_TEST_REQUIRE(std::fabs(Y[0] - 0.0) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[3] - 1.0) < 1e-15);
    n4m_transform_simple_scale_destroy(h);
}

void test_simple_scale_zero_range() {
    const double next = std::nextafter(1.0, 2.0);
    double X[] = {2, 1, 1, 2, 5, next};
    double out[6] = {};
    n4m_pp_simple_scale_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_simple_scale_create(&h) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_simple_scale_transform(
                         h, make_rowmajor_view(X, 2, 3), make_rowmajor_view(out, 2, 3))
                     == N4M_OK);
    n4m_transform_simple_scale_destroy(h);
    const double expected[] = {0, 0, 0, 0, 1, next - 1.0};
    for (size_t i = 0; i < 6; ++i) N4M_TEST_REQUIRE(out[i] == expected[i]);
}

void test_log_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_log_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_log_transform_create(&h, /*base=*/0.0, /*offset=*/0.0,
                                        /*auto_offset=*/1, /*min_value=*/1e-8)
                     == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    // auto_offset = 1 requires _fit before _transform (Phase 5b).
    N4M_TEST_REQUIRE(n4m_transform_log_transform_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    N4M_TEST_REQUIRE(n4m_transform_log_transform_fit(h, Xv) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_log_transform_transform(h, Xv, Yv) == N4M_OK);
    N4M_TEST_REQUIRE(std::fabs(Y[0] - std::log(1.0)) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[5] - std::log(6.0)) < 1e-15);
    n4m_transform_log_transform_destroy(h);
}

// Phase 5b — explicit lifecycle checks for the auto_offset stateful split.
void test_log_fit_transform_split() {
    // 1. auto_offset == 0 stays stateless: _transform works without _fit.
    {
        double X[3] = {1.0, 2.0, 3.0};
        double Y[3] = {0};
        n4m_pp_log_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_log_transform_create(&h, /*base=*/0.0, /*offset=*/0.0,
                                            /*auto_offset=*/0,
                                            /*min_value=*/1e-8) == N4M_OK);
        int fitted = -1;
        N4M_TEST_REQUIRE(n4m_transform_log_transform_is_fitted(h, &fitted) == N4M_OK);
        N4M_TEST_REQUIRE(fitted == 0);
        n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 3);
        n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 3);
        // Stateless path — no NOT_FITTED, transform runs directly.
        N4M_TEST_REQUIRE(n4m_transform_log_transform_transform(h, Xv, Yv) == N4M_OK);
        N4M_TEST_REQUIRE(std::fabs(Y[2] - std::log(3.0)) < 1e-15);
        n4m_transform_log_transform_destroy(h);
    }
    // 2. auto_offset == 1 path: _fit caches the offset; _transform reuses it
    //    so a second matrix with a different min sees the SAME offset.
    {
        double X_fit[4]  = {-3.0, -1.0, 2.0, 5.0};   // fit data: min = -3
        double X_call[4] = {-10.0, 0.0, 1.0, 4.0};   // probe with different min
        double Y[4] = {0};
        n4m_pp_log_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_log_transform_create(&h, /*base=*/0.0, /*offset=*/0.0,
                                            /*auto_offset=*/1,
                                            /*min_value=*/1e-3) == N4M_OK);
        n4m_matrix_view_t XvFit  = make_rowmajor_view(X_fit, 1, 4);
        N4M_TEST_REQUIRE(n4m_transform_log_transform_fit(h, XvFit) == N4M_OK);
        int fitted = -1;
        N4M_TEST_REQUIRE(n4m_transform_log_transform_is_fitted(h, &fitted) == N4M_OK);
        N4M_TEST_REQUIRE(fitted == 1);
        // Fitted offset := 1e-3 - (-3) = 3.001
        // X_call[0] + offset = -10 + 3.001 = -6.999 -> clamped to min_value=1e-3
        // X_call[1] + offset = 3.001
        n4m_matrix_view_t XvCall = make_rowmajor_view(X_call, 1, 4);
        n4m_matrix_view_t Yv     = make_rowmajor_view(Y, 1, 4);
        N4M_TEST_REQUIRE(n4m_transform_log_transform_transform(h, XvCall, Yv) == N4M_OK);
        N4M_TEST_REQUIRE(std::fabs(Y[0] - std::log(1e-3)) < 1e-14);
        N4M_TEST_REQUIRE(std::fabs(Y[1] - std::log(3.001)) < 1e-14);
        n4m_transform_log_transform_destroy(h);
    }
}

// ---------------------------------------------------------------------------
// Parity tests — load fixture, dispatch each case to the matching engine.
// ---------------------------------------------------------------------------

void verify_snv_parity() {
    ParityFixture fx = load_fixture("snv_v1.json");
    for (const auto& c : fx.cases) {
        const int with_mean = params_get_bool(c.params_json, "with_mean", true) ? 1 : 0;
        const int with_std  = params_get_bool(c.params_json, "with_std",  true) ? 1 : 0;
        const int ddof      = static_cast<int>(params_get_int(c.params_json, "ddof", 0));

        n4m_pp_snv_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_snv_create(&h, with_mean, with_std, ddof) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_snv_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "snv/" + c.name);
        n4m_transform_snv_destroy(h);
    }
}

void verify_lsnv_parity() {
    ParityFixture fx = load_fixture("lsnv_v1.json");
    for (const auto& c : fx.cases) {
        const int window = static_cast<int>(params_get_int(c.params_json, "window", 11));
        const std::string pad = params_get_string(c.params_json, "pad_mode", "reflect");
        const double cv = params_get_double(c.params_json, "constant_value", 0.0);
        int pad_mode = 0;
        if      (pad == "reflect")  pad_mode = 0;
        else if (pad == "edge")     pad_mode = 1;
        else if (pad == "constant") pad_mode = 2;
        else throw std::runtime_error("lsnv: unknown pad_mode " + pad);

        n4m_pp_lsnv_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_local_snv_create(&h, window, pad_mode, cv) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_local_snv_transform(h, Xv, Yv) == N4M_OK);
        // Use the archived inputs with the pairwise-difference identity
        // Var(x) = sum_{a < b}(x_a - x_b)^2 / w^2. The archived outputs were
        // calculated by subtracting raw moments.
        std::vector<double> expected(in.size());
        std::vector<long double> scratch(static_cast<std::size_t>(window));
        long double* samples = scratch.data();
        for (int64_t row = 0; row < fx.rows; ++row) {
            for (int64_t col = 0; col < fx.cols; ++col) {
                for (int k = 0; k < window; ++k) {
                    int64_t index = col + k - window / 2;
                    if (index >= 0 && index < fx.cols) {
                        samples[k] =
                            static_cast<long double>(in[static_cast<std::size_t>(row * fx.cols + index)]);
                    } else if (pad_mode == 2) {
                        samples[k] = static_cast<long double>(cv);
                    } else if (pad_mode == 1 || fx.cols == 1) {
                        index = index < 0 ? 0 : fx.cols - 1;
                        samples[k] =
                            static_cast<long double>(in[static_cast<std::size_t>(row * fx.cols + index)]);
                    } else {
                        while (index < 0 || index >= fx.cols) {
                            index = index < 0 ? -index : 2 * (fx.cols - 1) - index;
                        }
                        samples[k] =
                            static_cast<long double>(in[static_cast<std::size_t>(row * fx.cols + index)]);
                    }
                }
                long double numerator = 0, pairwise_sq = 0;
                for (int a = 0; a < window; ++a) {
                    numerator += samples[window / 2] - samples[a];
                    for (int b = a + 1; b < window; ++b) {
                        const long double diff = samples[a] - samples[b];
                        pairwise_sq += diff * diff;
                    }
                }
                expected[static_cast<std::size_t>(row * fx.cols + col)] =
                    pairwise_sq == 0 ? 0 : static_cast<double>(numerator / std::sqrt(pairwise_sq));
            }
        }
        ::n4m_testing::assert_close(out, expected, "lsnv/" + c.name,
                                    /*abs_tol=*/1e-12, /*rel_tol=*/1e-10);
        n4m_transform_local_snv_destroy(h);
    }
}

void verify_rnv_parity() {
    ParityFixture fx = load_fixture("rnv_v1.json");
    for (const auto& c : fx.cases) {
        const int with_center = params_get_bool(c.params_json, "with_center", true) ? 1 : 0;
        const int with_scale  = params_get_bool(c.params_json, "with_scale",  true) ? 1 : 0;
        const double k        = params_get_double(c.params_json, "k", 1.4826);

        n4m_pp_rnv_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_robust_snv_create(&h, with_center, with_scale, k) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_robust_snv_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "rnv/" + c.name);
        n4m_transform_robust_snv_destroy(h);
    }
}

void verify_area_parity() {
    ParityFixture fx = load_fixture("area_norm_v1.json");
    for (const auto& c : fx.cases) {
        const std::string m = params_get_string(c.params_json, "method", "sum");
        int method = 0;
        if      (m == "sum")     method = 0;
        else if (m == "abs_sum") method = 1;
        else if (m == "trapz")   method = 2;
        else throw std::runtime_error("area: unknown method " + m);

        n4m_pp_area_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_area_normalization_create(&h, method) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_area_normalization_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "area/" + c.name);
        n4m_transform_area_normalization_destroy(h);
    }
}

void verify_normalize_parity() {
    ParityFixture fx = load_fixture("normalize_v1.json");
    for (const auto& c : fx.cases) {
        const double fmin = params_get_double(c.params_json, "feature_min", -1.0);
        const double fmax = params_get_double(c.params_json, "feature_max",  1.0);

        n4m_pp_normalize_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_normalize_create(&h, fmin, fmax) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_normalize_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "normalize/" + c.name);
        n4m_transform_normalize_destroy(h);
    }
}

void verify_simple_scale_parity() {
    ParityFixture fx = load_fixture("simple_scale_v1.json");
    for (const auto& c : fx.cases) {
        n4m_pp_simple_scale_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_simple_scale_create(&h) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_simple_scale_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "simple_scale/" + c.name);
        n4m_transform_simple_scale_destroy(h);
    }
}

void verify_log_parity() {
    ParityFixture fx = load_fixture("log_transform_v1.json");
    for (const auto& c : fx.cases) {
        const double base       = params_get_double(c.params_json, "base", 0.0);
        const double offset     = params_get_double(c.params_json, "offset", 0.0);
        const int auto_offset   = params_get_bool(c.params_json, "auto_offset", true) ? 1 : 0;
        const double min_value  = params_get_double(c.params_json, "min_value", 1e-8);

        n4m_pp_log_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_log_transform_create(&h, base, offset, auto_offset, min_value)
                         == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),  fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        // Phase 5b: auto_offset != 0 requires an explicit _fit step on the same
        // matrix that fixture generation captured via `fit_transform`. The
        // stateless (auto_offset == 0) path skips _fit and uses the offset
        // directly.
        if (auto_offset) {
            N4M_TEST_REQUIRE(n4m_transform_log_transform_fit(h, Xv) == N4M_OK);
        }
        N4M_TEST_REQUIRE(n4m_transform_log_transform_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "log/" + c.name);
        n4m_transform_log_transform_destroy(h);
    }
}

}  // namespace

void register_preprocessing_stateless_tests(n4m_testing::Runner& r);
void register_preprocessing_stateless_tests(n4m_testing::Runner& r) {
    r.run("pp_snv_variance_domain", test_snv_variance_domain);
    r.run("pp_snv_smoke",                  test_snv_smoke);
    r.run("pp_snv_rows_are_independent",   test_snv_rows_are_independent);
    r.run("pp_snv_numerical_guards",       test_snv_numerical_guards);
    r.run("pp_snv_parity",                 verify_snv_parity);
    r.run("pp_lsnv_small_variance",        test_lsnv_small_variance);
    r.run("pp_lsnv_smoke",                 test_lsnv_smoke);
    r.run("pp_lsnv_parity",                verify_lsnv_parity);
    r.run("pp_rnv_smoke",                  test_rnv_smoke);
    r.run("pp_rnv_parity",                 verify_rnv_parity);
    r.run("pp_area_smoke",                 test_area_smoke);
    r.run("pp_area_parity",                verify_area_parity);
    r.run("pp_normalize_degenerate_columns", test_normalize_degenerate_columns);
    r.run("pp_normalize_smoke",            test_normalize_smoke);
    r.run("pp_normalize_parity",           verify_normalize_parity);
    r.run("pp_simple_scale_smoke",         test_simple_scale_smoke);
    r.run("pp_simple_scale_zero_range",    test_simple_scale_zero_range);
    r.run("pp_simple_scale_parity",        verify_simple_scale_parity);
    r.run("pp_log_smoke",                  test_log_smoke);
    r.run("pp_log_fit_transform_split",    test_log_fit_transform_split);
    r.run("pp_log_parity",                 verify_log_parity);
}
