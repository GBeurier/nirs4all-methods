// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Parity tests for the Phase 3 stateful preprocessing operators (MSC,
// EMSC, Baseline column-centering, Derivate). Each operator contributes:
//
//   * a smoke test exercising create / fit / transform / destroy on a
//     small inline matrix to validate the public ABI surface and
//     lifecycle semantics;
//   * a parity test loading a JSON fixture (fit on a training matrix,
//     transform on a test matrix, validate byte-equality / 1e-10 abs /
//     1e-11 rel tolerance against the reference output);
//   * a NOT_FITTED test asserting `_transform` before `_fit` returns
//     N4M_ERR_NOT_FITTED.
//
// Baseline also gets an inverse-transform test, and Derivate gets a
// dedicated `n4m_transform_derivative_output_cols(2, 200) == 198` shape-helper
// test. Total contributions: 4 smoke + 4 parity + 4 not-fitted + 1
// inverse + 1 output-cols = 14 new tests.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "n4m/n4m.h"

#include "fixture_parser.hpp"
#include "harness.hpp"

#ifndef N4M_PARITY_FIXTURE_DIR
#  error "N4M_PARITY_FIXTURE_DIR must be defined"
#endif

namespace {

using ParityFixture = ::n4m_testing::Fixture;
using ParityCase    = ::n4m_testing::Case;

ParityFixture load_fixture(const std::string& filename) {
    return ::n4m_testing::load_fixture(
        std::string(N4M_PARITY_FIXTURE_DIR) + "/" + filename,
        /*require_per_case_output_shape=*/true);
}

using ::n4m_testing::params_get_bool;
using ::n4m_testing::params_get_double;
using ::n4m_testing::params_get_int;
using ::n4m_testing::params_get_string;

void assert_close(const std::vector<double>& got,
                  const std::vector<double>& want,
                  const std::string& tag,
                  double abs_tol = 1e-10,
                  double rel_tol = 1e-11) {
    ::n4m_testing::assert_close(got, want, tag, abs_tol, rel_tol);
}

n4m_matrix_view_t make_rowmajor_view(double* data, std::int64_t rows,
                                      std::int64_t cols) {
    n4m_matrix_view_t v{};
    const n4m_status_t st =
        n4m_matrix_view_init_rowmajor(&v, data, rows, cols, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(st == N4M_OK);
    return v;
}

// ---------------------------------------------------------------------------
// Smoke tests
// ---------------------------------------------------------------------------

void test_msc_smoke() {
    // Three "spectra" with a linear scatter pattern so MSC has something to
    // learn. Each row has a different multiplier on a reference signal.
    double Xfit[12] = {
        1.0, 2.0, 3.0, 4.0,
        2.0, 4.0, 6.0, 8.0,
        0.5, 1.0, 1.5, 2.0,
    };
    double Xt[8] = {
        1.5, 3.0, 4.5, 6.0,
        2.5, 5.0, 7.5, 10.0,
    };
    double Y[8] = {0};
    n4m_pp_msc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&h) == N4M_OK);
    N4M_TEST_REQUIRE(h != nullptr);

    int fitted = 1;
    N4M_TEST_REQUIRE(n4m_transform_msc_is_fitted(h, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 0);

    n4m_matrix_view_t Xfv = make_rowmajor_view(Xfit, 3, 4);
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(h, Xfv) == N4M_OK);

    N4M_TEST_REQUIRE(n4m_transform_msc_is_fitted(h, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 1);

    n4m_matrix_view_t Xv = make_rowmajor_view(Xt, 2, 4);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 4);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, Xv, Yv) == N4M_OK);
    // The Xfit columns are scalar multiples of [1, 2, 3, 4] so each MSC
    // (a, b) per column should be exact; the resulting MSC-transformed
    // rows are the per-row mean (after scatter correction). Just sanity-
    // check that none of the outputs is NaN/Inf.
    for (int k = 0; k < 8; ++k) {
        N4M_TEST_REQUIRE(std::isfinite(Y[k]));
    }
    n4m_transform_msc_destroy(h);
    n4m_transform_msc_destroy(nullptr);  // null-safe
}

void test_msc_refuses_a_constant_row() {
    // The mean of 0.1, 0.1, 0.1 is not 0.1 in binary64, so the slope of the last row is
    // 1.7e-32 and not 0. The first row is twice the reference plus 1.
    double reference[3] = {0.1, 0.2, 0.4};
    double test[6] = {1.2, 1.4, 1.8, 0.1, 0.1, 0.1};
    double out[6] = {0};
    n4m_pp_msc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&h) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_set_reference(h, reference, 3) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, make_rowmajor_view(test, 1, 3),
                                                   make_rowmajor_view(out, 1, 3)) == N4M_OK);
    for (int i = 0; i < 3; ++i) N4M_TEST_REQUIRE(std::fabs(out[i] - reference[i]) < 1e-15);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, make_rowmajor_view(test, 2, 3),
                         make_rowmajor_view(out, 2, 3)) == N4M_ERR_NUMERICAL_FAILURE);
    n4m_transform_msc_destroy(h);
}

void test_msc_rejects_unresolved_column_means() {
    // Each row has its opposite. Summing the rows in this order loses the
    // second row, so the computed mean looks like a nonconstant spectrum.
    const double d = std::ldexp(1.0, -55);
    for (double scale : {1.0, std::ldexp(1.0, 60)}) {
        double x[] = {1, 2, 4, d, -d, d, -1, -2, -4, -d, d, -d};
        for (double& value : x) value *= scale;
        auto train = make_rowmajor_view(x, 4, 3);
        n4m_pp_msc_handle_t* msc = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_msc_create(&msc) == N4M_OK);
        const auto status = n4m_transform_msc_fit(msc, train);
        n4m_transform_msc_destroy(msc);
        N4M_TEST_REQUIRE(status == N4M_ERR_NUMERICAL_FAILURE);

        n4m_context_t* ctx = nullptr;
        n4m_pipeline_t* pipeline = nullptr;
        N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_pipeline_create(&pipeline) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_pipeline_add_operator(pipeline, N4M_OP_MSC, nullptr, 0) == N4M_OK);
        const auto fit = n4m_pipeline_fit(ctx, pipeline, &train, nullptr);
        n4m_pipeline_destroy(pipeline);
        n4m_context_destroy(ctx);
        N4M_TEST_REQUIRE(fit == N4M_ERR_NUMERICAL_FAILURE);
    }
}

void test_msc_after_column_centering() {
    // Rounding the mean of the original columns happens before the MSC fit.
    // Even in different units the true mean of the centered columns is zero.
    for (double scale : {1.0, 100.0}) {
        double x[] = {0.180, 0.191, 0.220, 0.181, 0.190, 0.220,
                      0.179, 0.191, 0.221, 0.181, 0.191, 0.219};
        for (double& value : x) value *= scale;
        auto train = make_rowmajor_view(x, 4, 3);
        for (auto op : {N4M_OP_CENTER, N4M_OP_AUTOSCALE, N4M_OP_PARETO_SCALE}) {
            n4m_context_t* ctx = nullptr;
            n4m_pipeline_t* pipeline = nullptr;
            N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_pipeline_create(&pipeline) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_pipeline_add_operator(pipeline, op, nullptr, 0) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_pipeline_fit(ctx, pipeline, &train, nullptr) == N4M_OK);
            double z[12] = {};
            auto centered = make_rowmajor_view(z, 4, 3);
            N4M_TEST_REQUIRE(n4m_pipeline_transform(ctx, pipeline, &train, &centered) == N4M_OK);
            n4m_pp_msc_handle_t* msc = nullptr;
            N4M_TEST_REQUIRE(n4m_transform_msc_create(&msc) == N4M_OK);
            const auto status = n4m_transform_msc_fit(msc, centered);
            n4m_transform_msc_destroy(msc);
            N4M_TEST_REQUIRE(status == N4M_ERR_NUMERICAL_FAILURE);
            N4M_TEST_REQUIRE(n4m_pipeline_add_operator(pipeline, N4M_OP_MSC, nullptr, 0) == N4M_OK);
            const auto fit = n4m_pipeline_fit(ctx, pipeline, &train, nullptr);
            n4m_pipeline_destroy(pipeline);
            n4m_context_destroy(ctx);
            N4M_TEST_REQUIRE(fit == N4M_ERR_NUMERICAL_FAILURE);
        }
    }
}

void test_msc_resolves_low_contrast_despite_offsets() {
    const double d = std::ldexp(1.0, -40);
    double x[] = {1, 1 + d, 1 - d, 3, 3 + d, 3 - d};
    auto train = make_rowmajor_view(x, 2, 3);
    n4m_pp_msc_handle_t* msc = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&msc) == N4M_OK);
    // When the offsets cancel as well, the entire mean lies below the
    // resolution of the observations, as in standardized gain-only data.
    double centered[] = {-1, -1 + d, -1 - d, 1, 1 + d, 1 - d};
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(msc, make_rowmajor_view(centered, 2, 3))
                     == N4M_ERR_NUMERICAL_FAILURE);
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(msc, train) == N4M_OK);
    double result[6] = {};
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(msc, train, make_rowmajor_view(result, 2, 3))
                     == N4M_OK);
    n4m_transform_msc_destroy(msc);
    for (int i = 0; i < 6; ++i) N4M_TEST_REQUIRE(result[i] == 1 + x[i % 3]);
}

void test_msc_tiny_reference_still_refuses_constant_rows() {
    // Rounding 0.1 in the row mean creates a spurious nonzero slope when
    // divided by the much smaller squared norm of the reference.
    const double d = std::ldexp(1.0, -150);
    double x[] = {0.1 * d, 0.2 * d, 0.4 * d, 0.2 * d, 0.4 * d, 0.8 * d};
    double flat[] = {0.1, 0.1, 0.1};
    double result[3] = {};
    auto train = make_rowmajor_view(x, 2, 3);
    auto row = make_rowmajor_view(flat, 1, 3);
    auto out = make_rowmajor_view(result, 1, 3);
    n4m_pp_msc_handle_t* msc = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&msc) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(msc, train) == N4M_OK);
    const auto status = n4m_transform_msc_transform(msc, row, out);
    n4m_transform_msc_destroy(msc);
    N4M_TEST_REQUIRE(status == N4M_ERR_NUMERICAL_FAILURE);

    n4m_context_t* ctx = nullptr;
    n4m_pipeline_t* pipeline = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_pipeline_create(&pipeline) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_pipeline_add_operator(pipeline, N4M_OP_MSC, nullptr, 0) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_pipeline_fit(ctx, pipeline, &train, nullptr) == N4M_OK);
    const auto transform = n4m_pipeline_transform(ctx, pipeline, &row, &out);
    n4m_pipeline_destroy(pipeline);
    n4m_context_destroy(ctx);
    N4M_TEST_REQUIRE(transform == N4M_ERR_NUMERICAL_FAILURE);
}

void test_msc_small_reference_is_resolved() {
    // The spectra differ only by a gain. Their mean remains identifiable
    // even when its sum of squared deviations is far below machine epsilon.
    const double d = std::ldexp(1.0, -150);
    double x[] = {d, 2 * d, 3 * d, 3 * d, 6 * d, 9 * d};
    auto train = make_rowmajor_view(x, 2, 3);
    double result[6] = {};
    auto out = make_rowmajor_view(result, 2, 3);
    n4m_pp_msc_handle_t* msc = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&msc) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(msc, train) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(msc, train, out) == N4M_OK);
    n4m_transform_msc_destroy(msc);
    for (int i = 0; i < 6; ++i) N4M_TEST_REQUIRE(result[i] == 2 * (1 + i % 3) * d);

    n4m_context_t* ctx = nullptr;
    n4m_pipeline_t* pipeline = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_pipeline_create(&pipeline) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_pipeline_add_operator(pipeline, N4M_OP_MSC, nullptr, 0) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_pipeline_fit(ctx, pipeline, &train, nullptr) == N4M_OK);
    // Predictions may have a very different amplitude from the training spectra.
    double held[] = {1, 2, 3};
    auto test = make_rowmajor_view(held, 1, 3);
    out = make_rowmajor_view(result + 3, 1, 3);
    N4M_TEST_REQUIRE(n4m_pipeline_transform(ctx, pipeline, &test, &out) == N4M_OK);
    n4m_pipeline_destroy(pipeline);
    n4m_context_destroy(ctx);
    for (int i = 0; i < 3; ++i) N4M_TEST_REQUIRE(result[i + 3] == 2 * (1 + i) * d);
}

void test_msc_reference_roundtrip() {
    double train[12] = {1.0, 2.0, 3.0, 4.0,
                        2.5, 4.0, 6.5, 8.0,
                        0.8, 1.4, 2.2, 3.1};
    double test[8] = {1.2, 2.2, 3.3, 4.7,
                      1.9, 3.8, 5.5, 7.5};
    double original[8] = {0}, restored[8] = {0};
    double reference[4] = {0};
    n4m_pp_msc_handle_t *fitted = nullptr, *imported = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&fitted) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&imported) == N4M_OK);
    int64_t cols = -1;
    N4M_TEST_REQUIRE(n4m_transform_msc_reference_size(fitted, &cols) == N4M_ERR_NOT_FITTED);
    N4M_TEST_REQUIRE(n4m_transform_msc_get_reference(fitted, reference, 4) == N4M_ERR_NOT_FITTED);
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(fitted, make_rowmajor_view(train, 3, 4)) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_reference_size(fitted, &cols) == N4M_OK);
    N4M_TEST_REQUIRE(cols == 4);
    N4M_TEST_REQUIRE(n4m_transform_msc_get_reference(fitted, reference, 3) == N4M_ERR_SHAPE_MISMATCH);
    N4M_TEST_REQUIRE(n4m_transform_msc_get_reference(fitted, reference, 4) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_set_reference(imported, reference, 4) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(fitted, make_rowmajor_view(test, 2, 4),
                                                   make_rowmajor_view(original, 2, 4)) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(imported, make_rowmajor_view(test, 2, 4),
                                                   make_rowmajor_view(restored, 2, 4)) == N4M_OK);
    for (int i = 0; i < 8; ++i) N4M_TEST_REQUIRE(original[i] == restored[i]);
    double invalid[4] = {1.0, 2.0, std::numeric_limits<double>::infinity(), 4.0};
    N4M_TEST_REQUIRE(n4m_transform_msc_set_reference(imported, invalid, 4) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_transform_msc_reference_size(imported, &cols) == N4M_OK);
    N4M_TEST_REQUIRE(cols == 4);
    n4m_transform_msc_destroy(fitted);
    n4m_transform_msc_destroy(imported);
}

void test_emsc_smoke() {
    /* The mean spectrum must not be a quadratic in the channel index, or the
     * EMSC basis [reference, 1, t, t^2] is rank deficient. */
    double X[15] = {
        1.0, 2.0, 1.5, 4.0, 3.0,
        1.5, 2.5, 2.0, 4.5, 3.4,
        2.0, 3.2, 2.4, 5.0, 4.1,
    };
    double Y[15] = {0};
    n4m_pp_emsc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_emsc_create(&h, /*degree=*/2) == N4M_OK);
    N4M_TEST_REQUIRE(h != nullptr);

    n4m_matrix_view_t Xv = make_rowmajor_view(X, 3, 5);
    N4M_TEST_REQUIRE(n4m_transform_emsc_fit(h, Xv) == N4M_OK);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 3, 5);
    N4M_TEST_REQUIRE(n4m_transform_emsc_transform(h, Xv, Yv) == N4M_OK);
    for (int k = 0; k < 15; ++k) {
        N4M_TEST_REQUIRE(std::isfinite(Y[k]));
    }
    n4m_transform_emsc_destroy(h);
}

void test_emsc_reference_roundtrip() {
    double train[15] = {1.2, 2.1, 2.9, 4.4, 5.0,
                        1.6, 2.8, 3.5, 4.2, 5.8,
                        1.1, 1.9, 3.2, 4.8, 5.3};
    double test[10] = {1.4, 2.3, 3.4, 4.3, 5.5,
                       1.7, 2.5, 3.1, 4.9, 5.9};
    double original[10] = {0}, restored[10] = {0}, reference[5] = {0};
    n4m_pp_emsc_handle_t *fitted = nullptr, *imported = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_emsc_create(&fitted, 2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_create(&imported, 2) == N4M_OK);
    int64_t cols = -1;
    N4M_TEST_REQUIRE(n4m_transform_emsc_reference_size(fitted, &cols) ==
                     N4M_ERR_NOT_FITTED);
    N4M_TEST_REQUIRE(n4m_transform_emsc_fit(
                         fitted, make_rowmajor_view(train, 3, 5)) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_reference_size(fitted, &cols) == N4M_OK);
    N4M_TEST_REQUIRE(cols == 5);
    N4M_TEST_REQUIRE(n4m_transform_emsc_get_reference(fitted, reference, 4) ==
                     N4M_ERR_SHAPE_MISMATCH);
    N4M_TEST_REQUIRE(n4m_transform_emsc_get_reference(fitted, reference, 5) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_set_reference(imported, reference, 5) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_transform(
                         fitted, make_rowmajor_view(test, 2, 5),
                         make_rowmajor_view(original, 2, 5)) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_transform(
                         imported, make_rowmajor_view(test, 2, 5),
                         make_rowmajor_view(restored, 2, 5)) == N4M_OK);
    for (int i = 0; i < 10; ++i) N4M_TEST_REQUIRE(original[i] == restored[i]);
    double polynomial[5] = {0, 1, 4, 9, 16};
    N4M_TEST_REQUIRE(n4m_transform_emsc_set_reference(imported, polynomial, 5) ==
                     N4M_ERR_NUMERICAL_FAILURE);
    double kept[5] = {};
    N4M_TEST_REQUIRE(n4m_transform_emsc_get_reference(imported, kept, 5) == N4M_OK);
    for (int i = 0; i < 5; ++i) N4M_TEST_REQUIRE(kept[i] == reference[i]);
    double invalid[5] = {1.0, 2.0, std::numeric_limits<double>::infinity(), 4.0, 5.0};
    N4M_TEST_REQUIRE(n4m_transform_emsc_set_reference(imported, invalid, 5) ==
                     N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_transform_emsc_reference_size(imported, &cols) == N4M_OK);
    n4m_transform_emsc_destroy(fitted);
    n4m_transform_emsc_destroy(imported);
}

void test_baseline_smoke() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_baseline_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_create(&h) == N4M_OK);

    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_fit(h, Xv) == N4M_OK);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, Xv, Yv) == N4M_OK);

    // Column means: (1+4)/2=2.5, (2+5)/2=3.5, (3+6)/2=4.5.
    // Row 0: [1-2.5, 2-3.5, 3-4.5] = [-1.5, -1.5, -1.5]
    N4M_TEST_REQUIRE(std::fabs(Y[0] + 1.5) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[1] + 1.5) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[2] + 1.5) < 1e-15);
    // Row 1: [4-2.5, 5-3.5, 6-4.5] = [1.5, 1.5, 1.5]
    N4M_TEST_REQUIRE(std::fabs(Y[3] - 1.5) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[5] - 1.5) < 1e-15);
    n4m_transform_baseline_center_destroy(h);
}

void test_baseline_inverse() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    double Z[6] = {0};
    n4m_pp_baseline_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_create(&h) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    n4m_matrix_view_t Zv = make_rowmajor_view(Z, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_fit(h, Xv) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, Xv, Yv) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_inverse_transform(h, Yv, Zv) == N4M_OK);
    for (int k = 0; k < 6; ++k) {
        N4M_TEST_REQUIRE(std::fabs(Z[k] - X[k]) < 1e-15);
    }
    n4m_transform_baseline_center_destroy(h);
}

void test_derivate_smoke() {
    double X[8] = {1.0, 2.0, 4.0, 7.0,    /* diff1: [1, 2, 3], diff2: [1, 1] */
                   2.0, 3.0, 5.0, 8.0};
    double Y[6] = {0};  // output cols = 4 - 1 = 3, rows = 2
    n4m_pp_derivate_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_derivative_create(&h, /*order=*/1,
                                              /*delta=*/1.0) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 4);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_derivative_fit(h, Xv) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_derivative_transform(h, Xv, Yv) == N4M_OK);
    // Row 0 diffs: [2-1, 4-2, 7-4] = [1, 2, 3]
    N4M_TEST_REQUIRE(std::fabs(Y[0] - 1.0) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[1] - 2.0) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[2] - 3.0) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[3] - 1.0) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(Y[5] - 3.0) < 1e-15);
    n4m_transform_derivative_destroy(h);
}

void test_derivate_output_cols() {
    N4M_TEST_REQUIRE(n4m_transform_derivative_output_cols(2, 200) == 198);
    N4M_TEST_REQUIRE(n4m_transform_derivative_output_cols(1, 10)  == 9);
    N4M_TEST_REQUIRE(n4m_transform_derivative_output_cols(3, 200) == 197);
    // Degenerate: order >= input_cols → 0 (out-of-range).
    N4M_TEST_REQUIRE(n4m_transform_derivative_output_cols(10, 10) == 0);
    N4M_TEST_REQUIRE(n4m_transform_derivative_output_cols(1, 1)   == 0);
}

// ---------------------------------------------------------------------------
// NOT_FITTED tests
// ---------------------------------------------------------------------------

void test_msc_not_fitted() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_msc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&h) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    N4M_TEST_REQUIRE(n4m_transform_msc_inverse_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    n4m_transform_msc_destroy(h);
}

void test_emsc_not_fitted() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_emsc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_emsc_create(&h, 2) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_emsc_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    n4m_transform_emsc_destroy(h);
}

void test_baseline_not_fitted() {
    double X[6] = {1, 2, 3, 4, 5, 6};
    double Y[6] = {0};
    n4m_pp_baseline_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_create(&h) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 3);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_inverse_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    n4m_transform_baseline_center_destroy(h);
}

void test_derivate_not_fitted() {
    double X[8] = {1, 2, 4, 7, 2, 3, 5, 8};
    double Y[6] = {0};
    n4m_pp_derivate_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_derivative_create(&h, 1, 1.0) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 2, 4);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 2, 3);
    N4M_TEST_REQUIRE(n4m_transform_derivative_transform(h, Xv, Yv) == N4M_ERR_NOT_FITTED);
    n4m_transform_derivative_destroy(h);
}

// ---------------------------------------------------------------------------
// Parity tests
// ---------------------------------------------------------------------------

void verify_msc_parity() {
    ParityFixture fx = load_fixture("msc_v1.json");
    for (const auto& c : fx.cases) {
        const std::string variant = params_get_string(c.params_json, "variant", "");
        n4m_pp_msc_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_msc_create(&h) == N4M_OK);
        std::vector<double> fit_in = fx.fit_input;
        n4m_matrix_view_t Xfv = make_rowmajor_view(fit_in.data(),
                                                    fx.fit_rows, fx.fit_cols);
        N4M_TEST_REQUIRE(n4m_transform_msc_fit(h, Xfv) == N4M_OK);

        if (variant == "inverse") {
            // The reference for this case is inverse_transform(transform(test)).
            // First apply transform to the test matrix, then inverse_transform.
            std::vector<double> in = fx.input;
            std::vector<double> mid(in.size(), 0.0);
            std::vector<double> out(in.size(), 0.0);
            n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                       fx.rows, fx.cols);
            n4m_matrix_view_t Mv = make_rowmajor_view(mid.data(),
                                                       fx.rows, fx.cols);
            n4m_matrix_view_t Ov = make_rowmajor_view(out.data(),
                                                       fx.rows, fx.cols);
            N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, Xv, Mv) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_transform_msc_inverse_transform(h, Mv, Ov) == N4M_OK);
            assert_close(out, c.expected_output, "msc/" + c.name);
        } else {
            std::vector<double> in = fx.input;
            std::vector<double> out(in.size(), 0.0);
            n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                       fx.rows, fx.cols);
            n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                       fx.rows, fx.cols);
            N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, Xv, Yv) == N4M_OK);
            assert_close(out, c.expected_output, "msc/" + c.name);
        }
        n4m_transform_msc_destroy(h);
    }
}

void verify_emsc_parity() {
    ParityFixture fx = load_fixture("emsc_v1.json");
    for (const auto& c : fx.cases) {
        const int degree = static_cast<int>(params_get_int(c.params_json,
                                                            "degree", 2));
        n4m_pp_emsc_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_emsc_create(&h, degree) == N4M_OK);
        std::vector<double> fit_in = fx.fit_input;
        n4m_matrix_view_t Xfv = make_rowmajor_view(fit_in.data(),
                                                    fx.fit_rows, fx.fit_cols);
        N4M_TEST_REQUIRE(n4m_transform_emsc_fit(h, Xfv) == N4M_OK);

        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                   fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                   fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_emsc_transform(h, Xv, Yv) == N4M_OK);
        /* Expected outputs: R EMSC 0.9.4 EMSC::EMSC on the same inputs
         * (reference, constant and powers of the channel index). The
         * campaign budget is atol 1e-12 + rtol 1e-10. */
        assert_close(out, c.expected_output, "emsc/" + c.name,
                     /*abs=*/1e-12, /*rel=*/1e-10);
        n4m_transform_emsc_destroy(h);
    }
}

void verify_baseline_parity() {
    ParityFixture fx = load_fixture("baseline_center_v1.json");
    for (const auto& c : fx.cases) {
        const std::string variant = params_get_string(c.params_json, "variant", "");
        n4m_pp_baseline_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_baseline_center_create(&h) == N4M_OK);
        std::vector<double> fit_in = fx.fit_input;
        n4m_matrix_view_t Xfv = make_rowmajor_view(fit_in.data(),
                                                    fx.fit_rows, fx.fit_cols);
        N4M_TEST_REQUIRE(n4m_transform_baseline_center_fit(h, Xfv) == N4M_OK);

        if (variant == "test") {
            std::vector<double> in = fx.input;
            std::vector<double> out(in.size(), 0.0);
            n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                       fx.rows, fx.cols);
            n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                       fx.rows, fx.cols);
            N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, Xv, Yv) == N4M_OK);
            assert_close(out, c.expected_output, "baseline/" + c.name,
                         1e-12, 1e-13);
        } else if (variant == "inverse") {
            // transform(fit_X) then inverse_transform.
            std::vector<double> in = fx.fit_input;
            std::vector<double> mid(in.size(), 0.0);
            std::vector<double> out(in.size(), 0.0);
            n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                       fx.fit_rows, fx.fit_cols);
            n4m_matrix_view_t Mv = make_rowmajor_view(mid.data(),
                                                       fx.fit_rows, fx.fit_cols);
            n4m_matrix_view_t Ov = make_rowmajor_view(out.data(),
                                                       fx.fit_rows, fx.fit_cols);
            N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, Xv, Mv) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_transform_baseline_center_inverse_transform(h, Mv, Ov) == N4M_OK);
            assert_close(out, c.expected_output, "baseline/" + c.name,
                         1e-12, 1e-13);
        } else {
            // default: fit on fit_X then transform on fit_X.
            std::vector<double> in = fx.fit_input;
            std::vector<double> out(in.size(), 0.0);
            n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                       fx.fit_rows, fx.fit_cols);
            n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                       fx.fit_rows, fx.fit_cols);
            N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, Xv, Yv) == N4M_OK);
            assert_close(out, c.expected_output, "baseline/" + c.name,
                         1e-12, 1e-13);
        }
        n4m_transform_baseline_center_destroy(h);
    }
}

void verify_derivate_parity() {
    ParityFixture fx = load_fixture("derivate_v1.json");
    for (const auto& c : fx.cases) {
        const int order  = static_cast<int>(params_get_int(c.params_json,
                                                            "order", 1));
        const double delta = params_get_double(c.params_json, "delta", 1.0);
        n4m_pp_derivate_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_derivative_create(&h, order, delta) == N4M_OK);
        std::vector<double> fit_in = fx.fit_input;
        n4m_matrix_view_t Xfv = make_rowmajor_view(fit_in.data(),
                                                    fx.fit_rows, fx.fit_cols);
        N4M_TEST_REQUIRE(n4m_transform_derivative_fit(h, Xfv) == N4M_OK);

        std::vector<double> in = fx.input;
        const std::int64_t out_size = c.output_rows * c.output_cols;
        std::vector<double> out(static_cast<std::size_t>(out_size), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                   fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                   c.output_rows, c.output_cols);
        N4M_TEST_REQUIRE(n4m_transform_derivative_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "derivate/" + c.name,
                     1e-12, 1e-13);
        n4m_transform_derivative_destroy(h);
    }
}

/* Refit contract: calling _fit twice on the same handle must replace prior
 * state. We verify by fitting on X1, transforming X3 to capture output_A,
 * then fitting again on X2 (different stats), and transforming the same X3
 * to capture output_B. output_A must differ from output_B because the fit
 * state was overwritten. */
void test_msc_refit_replaces_state() {
    n4m_pp_msc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_msc_create(&h) == N4M_OK);

    /* X1: ascending rows */
    double X1[6] = {1.0, 2.0, 3.0,
                    4.0, 5.0, 6.0};
    /* X2: different distribution */
    double X2[6] = {10.0,  20.0,  30.0,
                     5.0,  15.0,  25.0};
    /* X3: shared transform input */
    double X3[6] = {2.0, 4.0, 6.0,
                    3.0, 5.0, 7.0};
    double outA[6], outB[6];
    n4m_matrix_view_t vX1, vX2, vX3, voutA, voutB;
    n4m_matrix_view_init_rowmajor(&vX1, X1, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX2, X2, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX3, X3, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutA, outA, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutB, outB, 2, 3, N4M_DTYPE_F64);

    N4M_TEST_REQUIRE(n4m_transform_msc_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, vX3, voutA) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_fit(h, vX2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_msc_transform(h, vX3, voutB) == N4M_OK);
    /* outputs must differ — different references produce different regressions */
    bool any_diff = false;
    for (int i = 0; i < 6; ++i) {
        if (std::fabs(outA[i] - outB[i]) > 1e-9) { any_diff = true; break; }
    }
    N4M_TEST_REQUIRE(any_diff);
    n4m_transform_msc_destroy(h);
}

// A refit relearns the reference from the new X (here of another width)
// unless one was given at create.
void test_align_refit_relearns_reference() {
    n4m_pp_xcorr_align_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_create(&h, nullptr, 0, 0, 1) == N4M_OK);
    double X1[6] = {1.0, 3.0, 2.0,
                    2.0, 4.0, 3.0};
    double X2[8] = {1.0, 2.0, 5.0, 2.0,
                    2.0, 3.0, 6.0, 3.0};
    double out[8];
    n4m_matrix_view_t vX1, vX2, vout;
    n4m_matrix_view_init_rowmajor(&vX1, X1, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX2, X2, 2, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vout, out, 2, 4, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_fit(h, vX2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_transform(h, vX2, vout) == N4M_OK);
    n4m_transform_xcorr_align_destroy(h);

    const double reference[3] = {1.0, 3.0, 2.0};
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_create(&h, reference, 3, 0, 1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_xcorr_align_fit(h, vX2) == N4M_ERR_SHAPE_MISMATCH);
    n4m_transform_xcorr_align_destroy(h);
}

void test_emsc_refit_replaces_state() {
    n4m_pp_emsc_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_emsc_create(&h, 2) == N4M_OK);
    double X1[10] = {1.0, 2.0, 1.5, 4.0, 3.0,
                     2.0, 3.0, 2.2, 5.0, 4.4};
    double X2[10] = {10.0,  5.0, 20.0, 15.0, 2.0,
                     -1.0, -2.0, -3.0, -4.0, 1.0};
    double X3[10] = {3.0, 4.0, 5.5, 6.0, 4.0,
                     2.5, 3.5, 4.0, 5.5, 3.0};
    double outA[10], outB[10];
    n4m_matrix_view_t vX1, vX2, vX3, voutA, voutB;
    n4m_matrix_view_init_rowmajor(&vX1, X1, 2, 5, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX2, X2, 2, 5, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX3, X3, 2, 5, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutA, outA, 2, 5, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutB, outB, 2, 5, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(n4m_transform_emsc_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_transform(h, vX3, voutA) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_fit(h, vX2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_emsc_transform(h, vX3, voutB) == N4M_OK);
    bool any_diff = false;
    for (int i = 0; i < 10; ++i) {
        if (std::fabs(outA[i] - outB[i]) > 1e-9) { any_diff = true; break; }
    }
    N4M_TEST_REQUIRE(any_diff);
    n4m_transform_emsc_destroy(h);
}

void test_baseline_refit_replaces_state() {
    n4m_pp_baseline_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_create(&h) == N4M_OK);
    double X1[6] = {0.0,  0.0,  0.0,
                    0.0,  0.0,  0.0};
    double X2[6] = {10.0, 20.0, 30.0,
                    40.0, 50.0, 60.0};
    double X3[6] = {1.0,  2.0,  3.0,
                    4.0,  5.0,  6.0};
    double outA[6], outB[6];
    n4m_matrix_view_t vX1, vX2, vX3, voutA, voutB;
    n4m_matrix_view_init_rowmajor(&vX1, X1, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX2, X2, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX3, X3, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutA, outA, 2, 3, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutB, outB, 2, 3, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, vX3, voutA) == N4M_OK);
    /* mean(X1) is all zeros, so outA == X3 */
    for (int i = 0; i < 6; ++i) N4M_TEST_REQUIRE(std::fabs(outA[i] - X3[i]) < 1e-15);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_fit(h, vX2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_baseline_center_transform(h, vX3, voutB) == N4M_OK);
    /* mean(X2) = [25, 35, 45], so outB[0] = X3[0] - 25 = -24, etc. */
    const double expected[6] = { 1.0 - 25.0, 2.0 - 35.0, 3.0 - 45.0,
                                  4.0 - 25.0, 5.0 - 35.0, 6.0 - 45.0 };
    for (int i = 0; i < 6; ++i) N4M_TEST_REQUIRE(std::fabs(outB[i] - expected[i]) < 1e-15);
    n4m_transform_baseline_center_destroy(h);
}

}  // namespace

void register_preprocessing_stateful_tests(n4m_testing::Runner& r);
void register_preprocessing_stateful_tests(n4m_testing::Runner& r) {
    r.run("pp_msc_smoke",            test_msc_smoke);
    r.run("pp_msc_constant_row",     test_msc_refuses_a_constant_row);
    r.run("pp_msc_unresolved_means", test_msc_rejects_unresolved_column_means);
    r.run("pp_msc_centered",         test_msc_after_column_centering);
    r.run("pp_msc_low_contrast",     test_msc_resolves_low_contrast_despite_offsets);
    r.run("pp_msc_tiny_flat_row",    test_msc_tiny_reference_still_refuses_constant_rows);
    r.run("pp_msc_small_reference",  test_msc_small_reference_is_resolved);
    r.run("pp_msc_reference_roundtrip", test_msc_reference_roundtrip);
    r.run("pp_msc_not_fitted",       test_msc_not_fitted);
    r.run("pp_msc_parity",           verify_msc_parity);
    r.run("pp_msc_refit",            test_msc_refit_replaces_state);
    r.run("pp_align_refit",          test_align_refit_relearns_reference);
    r.run("pp_emsc_smoke",           test_emsc_smoke);
    r.run("pp_emsc_reference_roundtrip", test_emsc_reference_roundtrip);
    r.run("pp_emsc_not_fitted",      test_emsc_not_fitted);
    r.run("pp_emsc_parity",          verify_emsc_parity);
    r.run("pp_emsc_refit",           test_emsc_refit_replaces_state);
    r.run("pp_baseline_smoke",       test_baseline_smoke);
    r.run("pp_baseline_inverse",     test_baseline_inverse);
    r.run("pp_baseline_not_fitted",  test_baseline_not_fitted);
    r.run("pp_baseline_parity",      verify_baseline_parity);
    r.run("pp_baseline_refit",       test_baseline_refit_replaces_state);
    r.run("pp_derivate_smoke",       test_derivate_smoke);
    r.run("pp_derivate_output_cols", test_derivate_output_cols);
    r.run("pp_derivate_not_fitted",  test_derivate_not_fitted);
    r.run("pp_derivate_parity",      verify_derivate_parity);
}
