// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Model-fixture parity tests for the extra-PLS model families that are
// reachable through dedicated public `n4m_*_fit` entry points returning a
// n4m_method_result_t (rather than the n4m_model_fit / n4m_model_get_array
// path used by the core solver families in test_models_pls.cpp):
//
//   - MB-PLS        n4m_estimators_mb_pls_fit       (block-weighted multi-block PLS)
//   - PLS-LDA       n4m_estimators_pls_lda_fit      (LDA on PLS scores)
//   - PLS-Logistic  n4m_estimators_pls_logistic_fit (multinomial logistic on PLS scores)
//   - LW-PLS        n4m_estimators_lw_pls_fit       (Gaussian-weighted local PLS)
//
// Fixtures + expected arrays come from the generated headers under
// cpp/tests/fixtures/. Per parity/tolerances.md the relevant rows
// (`sklearn/PLSRegression-block-weighted-MBPLS`,
//  `sklearn/PLSRegression-scores-plus-numpy-LDA`,
//  `sklearn/PLSRegression-scores-plus-numpy-logistic`) gate at abs/rel 1e-8.
//
// LW-PLS gates against synthetic_lw_pls_local_window_v1, regenerated from the
// Gaussian-weighted local-PLS algorithm the engine implements (the reference
// mirrors nirs4all lwpls.py::_lwpls_predict bit-for-bit; the generated
// fixture agrees with the C++ core to ~7e-16). The default NIPALS solver
// selects the Gaussian path; neighbor indices are the rows sorted by raw
// squared Euclidean distance and are checked exactly.

#include "n4m/n4m.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "fixtures/lw_pls_fixtures.hpp"
#include "fixtures/mb_pls_fixtures.hpp"
#include "fixtures/pls_lda_fixtures.hpp"
#include "fixtures/pls_logistic_fixtures.hpp"
#include "core/method_result.hpp"
#include "harness.hpp"

void register_models_extra_tests(n4m_testing::Runner& r);

namespace {

using ::n4m::test::fixtures::MatrixRef;

constexpr double kAbsTol = 1e-8;
constexpr double kRelTol = 1e-8;

n4m_matrix_view_t make_view(const MatrixRef& ref) {
    n4m_matrix_view_t v{};
    const n4m_status_t st = n4m_matrix_view_init_rowmajor(
        &v, const_cast<double*>(ref.values), ref.rows, ref.cols, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(st == N4M_OK);
    return v;
}

void check_close(const char* tag, const double* actual, std::size_t n,
                 const MatrixRef& expected) {
    N4M_TEST_REQUIRE(n == expected.size);
    for (std::size_t i = 0; i < expected.size; ++i) {
        const double diff  = std::fabs(actual[i] - expected.values[i]);
        const double scale = std::max(std::max(std::fabs(actual[i]),
                                               std::fabs(expected.values[i])), 1.0);
        if (diff > kAbsTol && diff > kRelTol * scale) {
            throw std::runtime_error(std::string(tag) + " mismatch at i=" +
                std::to_string(i) + " got=" + std::to_string(actual[i]) +
                " want=" + std::to_string(expected.values[i]) +
                " diff=" + std::to_string(diff));
        }
    }
}

// Read a named double matrix from a method result and compare to a MatrixRef.
void check_result_matrix(const n4m_method_result_t* result, const char* key,
                         const MatrixRef& expected) {
    const double* data = nullptr;
    std::int64_t rows = 0, cols = 0;
    N4M_TEST_REQUIRE(
        n4m_method_result_get_double_matrix(result, key, &data, &rows, &cols) == N4M_OK);
    N4M_TEST_REQUIRE(data != nullptr);
    N4M_TEST_REQUIRE(rows == expected.rows);
    N4M_TEST_REQUIRE(cols == expected.cols);
    check_close(key, data, static_cast<std::size_t>(rows * cols), expected);
}

void test_mb_pls() {
    for (const auto& fx : ::n4m::test::fixtures::kMbPlsFixtures) {
        n4m_context_t* ctx = nullptr;
        n4m_config_t*  cfg = nullptr;
        N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION) == N4M_OK);

        n4m_matrix_view_t X = make_view(fx.X);
        n4m_matrix_view_t Y = make_view(fx.Y);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_mb_pls_fit(
            ctx, cfg, &X, &Y, fx.block_sizes.values,
            static_cast<std::int64_t>(fx.block_sizes.size), &result) == N4M_OK);
        N4M_TEST_REQUIRE(result != nullptr);

        double n_blocks = 0.0;
        N4M_TEST_REQUIRE(n4m_method_result_get_scalar(result, "n_blocks", &n_blocks) == N4M_OK);
        N4M_TEST_REQUIRE(static_cast<std::size_t>(n_blocks) == fx.block_sizes.size);

        check_result_matrix(result, "predictions",   fx.predictions);
        check_result_matrix(result, "coefficients",  fx.coefficients);
        check_result_matrix(result, "intercept",     fx.intercept);
        check_result_matrix(result, "x_mean",        fx.x_mean);
        check_result_matrix(result, "x_scale",       fx.x_scale);
        check_result_matrix(result, "block_weights", fx.block_weights);

        n4m_method_result_destroy(result);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
    }
}

// n4m_config_set_mb_pls_scale_y. The expected values are a NumPy calculation on
// the fixture: centre and scale Y by its sample standard deviation, fit PLS2 on
// X, with each column divided by its sample standard deviation and by the square
// root of its block width, with an exact singular vector for each weight, and
// return the coefficients to the units of Y.
void test_mb_pls_scale_y() {
    const auto& fx = ::n4m::test::fixtures::kMbPlsFixtures[0];
    static const double kCoefficients[14] = {
        0.5307342534749054, 0.3983463243994398, -0.5306767846325569, 0.8152404338915208,
        -0.0828389790726045, -0.44468029354155764, 0.19368453159955681, -0.20066462760662948,
        -0.21127169910024016, 0.618300408298911, 0.3325263026535758, 0.0549191735867898,
        0.10482661934573258, 0.16789306412486424};
    static const double kIntercept[2] = {-0.02925315082378055, -0.018311641260345943};

    n4m_context_t* ctx = nullptr;
    n4m_config_t*  cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS) == N4M_OK);
    n4m_matrix_view_t X = make_view(fx.X);

    struct Fit {
        std::vector<double> coefficients, intercept, predictions;
    };
    const auto fit = [&](std::vector<double> y) {
        n4m_matrix_view_t Y{};
        N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
            &Y, y.data(), fx.Y.rows, fx.Y.cols, N4M_DTYPE_F64) == N4M_OK);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_mb_pls_fit(
            ctx, cfg, &X, &Y, fx.block_sizes.values,
            static_cast<std::int64_t>(fx.block_sizes.size), &result) == N4M_OK);
        const auto read = [&](const char* key) {
            const double* data = nullptr;
            std::int64_t rows = 0, cols = 0;
            N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(
                result, key, &data, &rows, &cols) == N4M_OK);
            return std::vector<double>(data, data + rows * cols);
        };
        Fit out{read("coefficients"), read("intercept"), read("predictions")};
        n4m_method_result_destroy(result);
        return out;
    };
    // The predictions are the affine model in the units of Y.
    const auto check_affine = [&](const Fit& f) {
        for (std::size_t i = 0; i < 20; ++i) {
            for (std::size_t t = 0; t < 2; ++t) {
                double value = f.intercept[t];
                for (std::size_t j = 0; j < 7; ++j)
                    value += fx.X.values[i * 7 + j] * f.coefficients[j * 2 + t];
                N4M_TEST_REQUIRE(std::fabs(value - f.predictions[i * 2 + t]) <=
                                 1e-10 * std::max(1.0, std::fabs(value)));
            }
        }
    };

    std::int32_t enabled = -1;
    N4M_TEST_REQUIRE(n4m_config_get_mb_pls_scale_y(cfg, &enabled) == N4M_OK && enabled == 0);
    const std::vector<double> y(fx.Y.values, fx.Y.values + fx.Y.size);
    const Fit plain = fit(y);
    // scale_y, on by default, has no effect on MB-PLS.
    N4M_TEST_REQUIRE(n4m_config_set_scale_y(cfg, 0) == N4M_OK);
    N4M_TEST_REQUIRE(fit(y).coefficients == plain.coefficients);

    N4M_TEST_REQUIRE(n4m_config_set_mb_pls_scale_y(nullptr, 1) == N4M_ERR_NULL_POINTER);
    N4M_TEST_REQUIRE(n4m_config_get_mb_pls_scale_y(cfg, nullptr) == N4M_ERR_NULL_POINTER);
    N4M_TEST_REQUIRE(n4m_config_set_mb_pls_scale_y(cfg, 1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_mb_pls_scale_y(cfg, 2) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_config_get_mb_pls_scale_y(cfg, &enabled) == N4M_OK && enabled == 1);

    // The unit of a response changes its own coefficients only.
    for (const double unit : {1.0, 100.0}) {
        std::vector<double> scaled = y, coefficients(kCoefficients, kCoefficients + 14);
        for (std::size_t i = 0; i < scaled.size(); i += 2) scaled[i] *= unit;
        for (std::size_t j = 0; j < coefficients.size(); j += 2) coefficients[j] *= unit;
        const double intercept[2] = {kIntercept[0] * unit, kIntercept[1]};
        const Fit f = fit(scaled);
        check_close("coefficients", f.coefficients.data(), 14,
                    MatrixRef{7, 2, coefficients.data(), 14, false});
        check_close("intercept", f.intercept.data(), 2, MatrixRef{1, 2, intercept, 2, false});
        check_affine(f);
    }

    // A constant response is not divided and does not change the other one.
    std::vector<double> constant = y;
    for (std::size_t i = 1; i < constant.size(); i += 2) constant[i] = 5.0;
    const Fit scaled_constant = fit(constant);
    N4M_TEST_REQUIRE(n4m_config_set_mb_pls_scale_y(cfg, 0) == N4M_OK);
    const Fit plain_constant = fit(constant);
    for (std::size_t j = 0; j < 14; ++j)
        N4M_TEST_REQUIRE(std::fabs(scaled_constant.coefficients[j] -
                                   plain_constant.coefficients[j]) < 1e-12);
    for (std::size_t i = 1; i < 40; i += 2)
        N4M_TEST_REQUIRE(std::fabs(scaled_constant.predictions[i] - 5.0) < 1e-12);
    // Switched off again, the fit has the bits of the default.
    N4M_TEST_REQUIRE(fit(y).coefficients == plain.coefficients);

    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

void test_pls_lda() {
    for (const auto& fx : ::n4m::test::fixtures::kPlsLdaFixtures) {
        n4m_context_t* ctx = nullptr;
        n4m_config_t*  cfg = nullptr;
        N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION) == N4M_OK);

        n4m_matrix_view_t X = make_view(fx.X);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_pls_lda_fit(
            ctx, cfg, &X, fx.labels.values,
            static_cast<std::int64_t>(fx.labels.size), fx.n_classes, &result) == N4M_OK);
        N4M_TEST_REQUIRE(result != nullptr);

        double n_classes = 0.0;
        N4M_TEST_REQUIRE(n4m_method_result_get_scalar(result, "n_classes", &n_classes) == N4M_OK);
        N4M_TEST_REQUIRE(static_cast<std::int32_t>(n_classes) == fx.n_classes);

        check_result_matrix(result, "decision_scores", fx.decision_scores);

        // Integer class predictions — exact match.
        const std::int32_t* pred = nullptr;
        std::int32_t pred_size = 0;
        N4M_TEST_REQUIRE(
            n4m_method_result_get_int_vector(result, "predictions", &pred, &pred_size) == N4M_OK);
        N4M_TEST_REQUIRE(pred != nullptr);
        N4M_TEST_REQUIRE(static_cast<std::size_t>(pred_size) == fx.predictions.size);
        for (std::size_t i = 0; i < fx.predictions.size; ++i) {
            N4M_TEST_REQUIRE(pred[i] == fx.predictions.values[i]);
        }

        n4m_method_result_destroy(result);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
    }
}

void test_pls_logistic() {
    for (const auto& fx : ::n4m::test::fixtures::kPlsLogisticFixtures) {
        n4m_context_t* ctx = nullptr;
        n4m_config_t*  cfg = nullptr;
        N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION) == N4M_OK);

        n4m_matrix_view_t X = make_view(fx.X);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_pls_logistic_fit(
            ctx, cfg, &X, fx.labels.values,
            static_cast<std::int64_t>(fx.labels.size), fx.n_classes, &result) == N4M_OK);
        N4M_TEST_REQUIRE(result != nullptr);

        double n_classes = 0.0;
        N4M_TEST_REQUIRE(n4m_method_result_get_scalar(result, "n_classes", &n_classes) == N4M_OK);
        N4M_TEST_REQUIRE(static_cast<std::int32_t>(n_classes) == fx.n_classes);

        check_result_matrix(result, "decision_scores", fx.decision_scores);
        check_result_matrix(result, "probabilities",   fx.probabilities);
        check_result_matrix(result, "intercepts",      fx.intercepts);
        check_result_matrix(result, "coefficients",    fx.coefficients);

        const std::int32_t* pred = nullptr;
        std::int32_t pred_size = 0;
        N4M_TEST_REQUIRE(
            n4m_method_result_get_int_vector(result, "predictions", &pred, &pred_size) == N4M_OK);
        N4M_TEST_REQUIRE(pred != nullptr);
        N4M_TEST_REQUIRE(static_cast<std::size_t>(pred_size) == fx.predictions.size);
        for (std::size_t i = 0; i < fx.predictions.size; ++i) {
            N4M_TEST_REQUIRE(pred[i] == fx.predictions.values[i]);
        }

        n4m_method_result_destroy(result);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
    }
}

void test_lw_pls() {
    for (const auto& fx : ::n4m::test::fixtures::kLwPlsFixtures) {
        n4m_context_t* ctx = nullptr;
        n4m_config_t*  cfg = nullptr;
        N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION) == N4M_OK);
        // The default NIPALS solver selects the Gaussian-weighted local PLS the
        // fixture encodes; SIMPLS would opt into the legacy k-NN cutoff variant.
        N4M_TEST_REQUIRE(n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION) == N4M_OK);

        n4m_matrix_view_t X = make_view(fx.X);
        n4m_matrix_view_t Y = make_view(fx.Y);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_lw_pls_fit(
            ctx, cfg, &X, &Y, fx.n_neighbors, &result) == N4M_OK);
        N4M_TEST_REQUIRE(result != nullptr);

        double n_neighbors = 0.0;
        N4M_TEST_REQUIRE(n4m_method_result_get_scalar(result, "n_neighbors", &n_neighbors) == N4M_OK);
        N4M_TEST_REQUIRE(static_cast<std::int32_t>(n_neighbors) == fx.n_neighbors);

        check_result_matrix(result, "predictions", fx.predictions);

        // Neighbor indices — exact int64 match.
        const std::int64_t* nbr = nullptr;
        std::int64_t nbr_size = 0;
        N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(
            result, "neighbor_indices_i64", &nbr, &nbr_size) == N4M_OK);
        N4M_TEST_REQUIRE(nbr != nullptr);
        N4M_TEST_REQUIRE(static_cast<std::size_t>(nbr_size) == fx.neighbor_indices.size);
        for (std::size_t i = 0; i < fx.neighbor_indices.size; ++i) {
            N4M_TEST_REQUIRE(nbr[i] == fx.neighbor_indices.values[i]);
        }

        n4m_method_result_destroy(result);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
    }
}

void test_fused_sparse_spectral_reversal() {
    constexpr int rows = 40, cols = 7;
    double x[rows * cols], reversed[rows * cols], y[rows];
    for (int r = 0; r < rows; ++r) {
        y[r] = std::cos(0.23 * r);
        for (int c = 0; c < cols; ++c) {
            const double value = std::sin((r + 1) * (c + 1) * 0.19) + 0.1 * (c + 1) * y[r];
            x[r * cols + c] = value;
            reversed[r * cols + cols - 1 - c] = value;
        }
    }
    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 1) == N4M_OK);
    n4m_matrix_view_t Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y, rows, 1, N4M_DTYPE_F64) == N4M_OK);
    const auto fitted_predictions = [&](double* values, double fusion) {
        n4m_matrix_view_t X{};
        N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, values, rows, cols, N4M_DTYPE_F64)
                         == N4M_OK);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_fused_sparse_pls_fit(
                             ctx, cfg, &X, &Y, 0.0, fusion, &result)
                         == N4M_OK);
        const double* predictions = nullptr;
        int64_t n = 0, targets = 0;
        N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(
                             result, "predictions", &predictions, &n, &targets)
                         == N4M_OK);
        N4M_TEST_REQUIRE(n == rows && targets == 1);
        std::vector<double> out(predictions, predictions + n);
        n4m_method_result_destroy(result);
        return out;
    };
    for (double fusion : {0.0, 0.05, 1.0}) {
        const auto forward = fitted_predictions(x, fusion);
        const auto backward = fitted_predictions(reversed, fusion);
        for (std::size_t r = 0; r < forward.size(); ++r) {
            N4M_TEST_REQUIRE(std::fabs(forward[r] - backward[r]) <= 1e-12);
        }
    }
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

// R pls 2.8.5 cppls(lower = gamma, upper = gamma), two components: the `small`
// design of parity/fixtures/cppls_gamma_v1.json (parity/cppls_reference.R), with
// centred targets when there are two.
void test_cppls_gamma() {
    double x[] = {1, 0, 2, 3, 2, 1, 0, 2, 3, 2, 1, 0, 4, 1, 3, 1,
                  5, 3, 2, 4, 6, 2, 4, 2, 7, 4, 1, 5, 8, 3, 5, 3};
    double y[2][16] = {{3, 4, 5, 2, 5, 5, 9, 9}, {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3}};
    struct Case {
        double gamma;
        std::vector<double> coefficients;
    };
    const Case cases[] = {
        {0, {0.715686274509804, 0, 0, 0.4117647058823528}},
        {0.3, {0.6627344833891953, 0.2354197682543464, -0.2064566403231548, 0.4618950103006084}},
        {0.5, {0.5801736666617333, 0.49396154613945564, -0.21182418286157115, 0.3676261250501728}},
        {0.8, {0.5026077861847968, 0.8005451289036002, -0.19085120179553716, 0.16365532318052406}},
        {1, {0.2797202797202799, 1.2237762237762235, 0, 0}},
        {0, {0.715686274509804, 0.7941176470588235, 0, 0,
              0, 0, 0.4117647058823528, -1.196078431372549}},
        {0.3, {0.7064204109641408, 0.8995132752783614, 0.22155716760398356, 0.5866695674552243,
              0.03881206892401446, -0.6735232201290976, 0.1329589245320553, -1.5274377033872573}},
        {0.5, {0.6110418312673266, 0.7559142884599812, 0.3536175713106127, 0.770732382421306,
              0.10619117958562141, -0.4990601703318301, 0.16269500102599846, -1.5443024651646828}},
        {0.8, {0.541777294587915, 0.553849346604543, 0.5328515244949322, 1.0488679299944696,
              0.06126928582498671, -0.2885044590736473, 0.2119149518087306, -1.5412630188607725}},
        {1, {0, 0, 1.5263157894736843, 1.9342105263157894,
              0, 0, 0.21052631578947364, -1.526315789473684}},
    };
    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 2) == N4M_OK);
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, x, 8, 4, N4M_DTYPE_F64) == N4M_OK);
    for (const auto& expected : cases) {
        const auto q = static_cast<std::int64_t>(expected.coefficients.size() / 4);
        N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y[q - 1], 8, q, N4M_DTYPE_F64) ==
                         N4M_OK);
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_cppls_fit(ctx, cfg, &X, &Y, expected.gamma, &result) ==
                         N4M_OK);
        const double* got = nullptr;
        std::int64_t rows = 0, cols = 0;
        N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(result, "coefficients", &got, &rows,
                                                             &cols) == N4M_OK);
        N4M_TEST_REQUIRE(rows == 4 && cols == q);
        for (std::size_t i = 0; i < expected.coefficients.size(); ++i) {
            N4M_TEST_REQUIRE(std::fabs(got[i] - expected.coefficients[i]) <= 1e-12);
        }
        n4m_method_result_destroy(result);
    }
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

void test_fused_sparse_penalty() {
    // Two targets exercise the fused sparse C ABI
    // output, including prediction from the penalized coefficient matrix.
    double x_data[] = {
        1, 0, 2, 3,  2, 1, 0, 2,  3, 2, 1, 0,  4, 1, 3, 1,
        5, 3, 2, 4,  6, 2, 4, 2,  7, 4, 1, 5,  8, 3, 5, 3};
    double y_data[16]{};
    for (std::size_t i = 0; i < 8; ++i) {
        y_data[2 * i] = 2 * x_data[4 * i] + 0.3 * x_data[4 * i + 1] -
                        x_data[4 * i + 2] + 1;
        y_data[2 * i + 1] = -x_data[4 * i] + 0.5 * x_data[4 * i + 2] +
                            0.7 * x_data[4 * i + 3] - 2;
    }
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, x_data, 8, 4, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y_data, 8, 2, N4M_DTYPE_F64) == N4M_OK);
    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 2) == N4M_OK);
    auto fit = [&](double lambda) {
        n4m_method_result_t* result = nullptr;
        N4M_TEST_REQUIRE(n4m_estimators_fused_sparse_pls_fit(
            ctx, cfg, &X, &Y, lambda, 0.0, &result) == N4M_OK);
        N4M_TEST_REQUIRE(result != nullptr);
        return result;
    };
    n4m_method_result_t* baseline = fit(0.0);
    n4m_method_result_t* shrunk = fit(0.2);
    n4m_method_result_t* zero = fit(1e6);
    auto matrix = [](n4m_method_result_t* result, const char* key) {
        const double* data = nullptr;
        std::int64_t rows = 0, cols = 0;
        N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(
            result, key, &data, &rows, &cols) == N4M_OK);
        return std::vector<double>(data, data + rows * cols);
    };
    const auto b0 = matrix(baseline, "coefficients");
    const auto b1 = matrix(shrunk, "coefficients");
    const auto bz = matrix(zero, "coefficients");
    const auto p0 = matrix(baseline, "predictions");
    const auto p1 = matrix(shrunk, "predictions");
    const auto pz = matrix(zero, "predictions");
    const auto xm = matrix(shrunk, "x_mean");
    const auto ym = matrix(shrunk, "y_mean");
    double n_groups = 0;
    N4M_TEST_REQUIRE(n4m_method_result_get_scalar(shrunk, "n_groups", &n_groups) == N4M_OK);
    N4M_TEST_REQUIRE(n_groups == 1.0);
    double max_change = 0.0;
    double max_prediction_change = 0.0;
    double norm_sq = 0.0;
    for (double coefficient : b0) norm_sq += coefficient * coefficient;
    const double factor = 1.0 - 0.2 / std::sqrt(norm_sq);
    for (std::size_t k = 0; k < b0.size(); ++k) {
        N4M_TEST_REQUIRE(std::fabs(b1[k] - b0[k] * factor) < 1e-10);
        N4M_TEST_REQUIRE(bz[k] == 0.0);
        max_change = std::max(max_change, std::fabs(b1[k] - b0[k]));
    }
    for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t t = 0; t < 2; ++t) {
            double expected = ym[t];
            for (std::size_t f = 0; f < 4; ++f)
                expected += (x_data[i * 4 + f] - xm[f]) * b1[f * 2 + t];
            const auto k = i * 2 + t;
            N4M_TEST_REQUIRE(std::fabs(p1[k] - expected) < 1e-10);
            N4M_TEST_REQUIRE(std::fabs(pz[k] - ym[t]) < 1e-10);
            max_prediction_change = std::max(max_prediction_change, std::fabs(p1[k] - p0[k]));
        }
    }
    N4M_TEST_REQUIRE(max_change > 1e-6);
    N4M_TEST_REQUIRE(max_prediction_change > 1e-6);
    n4m_model_t* affine_model = nullptr;
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, shrunk, &affine_model) == N4M_OK);
    N4M_TEST_REQUIRE(affine_model != nullptr);
    n4m_method_result_destroy(shrunk);
    shrunk = nullptr;
    double heldout_data[] = {2.5, 1.5, -0.5, 3.0, 9.0, 4.0, 2.0, 1.0};
    double heldout_predictions[4]{};
    n4m_matrix_view_t heldout_X{}, heldout_Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &heldout_X, heldout_data, 2, 4, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &heldout_Y, heldout_predictions, 2, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(ctx, affine_model, &heldout_X, &heldout_Y) == N4M_OK);
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t t = 0; t < 2; ++t) {
            double expected = ym[t];
            for (std::size_t f = 0; f < 4; ++f)
                expected += (heldout_data[i * 4 + f] - xm[f]) * b1[f * 2 + t];
            N4M_TEST_REQUIRE(std::fabs(heldout_predictions[i * 2 + t] - expected) < 1e-10);
        }
    }
    std::size_t model_bytes = 0;
    N4M_TEST_REQUIRE(n4m_model_export_size(affine_model, &model_bytes) == N4M_OK);
    std::vector<unsigned char> payload(model_bytes);
    std::size_t written = 0;
    N4M_TEST_REQUIRE(n4m_model_export_to_buffer(
        affine_model, payload.data(), payload.size(), &written) == N4M_OK);
    n4m_serialized_model_info_v1_t info{};
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
        payload.data(), written, &info) == N4M_OK);
    N4M_TEST_REQUIRE(info.algorithm == N4M_ALGO_IMPORTED_LINEAR_PREDICTOR);
    N4M_TEST_REQUIRE(info.training_samples == 8);
    N4M_TEST_REQUIRE(info.n_components == 0);
    N4M_TEST_REQUIRE(info.capabilities ==
                     (N4M_SERIALIZED_MODEL_CAPABILITY_PREDICT |
                      N4M_SERIALIZED_MODEL_CAPABILITY_AFFINE));
    n4m_model_destroy(affine_model);
    affine_model = nullptr;
    n4m_model_t* restored = nullptr;
    N4M_TEST_REQUIRE(n4m_model_import_from_buffer(
        ctx, payload.data(), written, &restored) == N4M_OK);
    double restored_predictions[4]{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &heldout_Y, restored_predictions, 2, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(ctx, restored, &heldout_X, &heldout_Y) == N4M_OK);
    for (std::size_t i = 0; i < 4; ++i)
        N4M_TEST_REQUIRE(std::fabs(restored_predictions[i] - heldout_predictions[i]) < 1e-12);
    n4m_model_destroy(restored);
    n4m_method_result_destroy(zero);
    n4m_method_result_destroy(baseline);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

void test_continuum_maximum() {
    // At gamma=3, J is proportional to (1-u)(1+8u)^2 for u=w[0]^2.
    // The projected response vanishes at the leading pole. Newton returns
    // u=0, whereas the maximum needs a null-space contribution of u=5/8.
    double x[] = {3, 0, -3, 0, 0, 1, 0, -1}, y[] = {0, 0, 1, -1};
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, x, 4, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y, 4, 1, N4M_DTYPE_F64) == N4M_OK);
    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 2) == N4M_OK);
    for (double alpha : {0.75, 0.0, 0.25, 0.0}) {
        if (alpha == 0.25) {
            // Multiple positive ridge roots. The upper branch loses even
            // to the feasible second axis.
            x[0] = 100.0;
            x[2] = -100.0;
            y[0] = 0.1;
            y[1] = -0.1;
        }
        n4m_method_result_t* result = nullptr;
        if (alpha == 0.0) std::feclearexcept(FE_DIVBYZERO);
        N4M_TEST_REQUIRE(n4m_estimators_continuum_regression_fit_v2(
            ctx, cfg, &X, &Y, alpha, &result) == N4M_OK);
        if (alpha == 0.0) N4M_TEST_REQUIRE(std::fetestexcept(FE_DIVBYZERO) == 0);
        const double* w = nullptr;
        std::int64_t rows = 0, cols = 0;
        N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(
            result, "directions", &w, &rows, &cols) == N4M_OK);
        N4M_TEST_REQUIRE(rows == 2 && cols == (alpha == 0.0 ? 1 : 2));
        if (alpha == 0.75) {
            N4M_TEST_REQUIRE(std::fabs(w[0] * w[0] - 0.625) < 1e-12);
            N4M_TEST_REQUIRE(std::fabs(9 * w[0] * w[1] + w[2] * w[3]) < 1e-12);
        } else if (alpha == 0.0) {
            // The second OLS fit uses both axes of the anisotropic design.
            N4M_TEST_REQUIRE(std::fabs(w[0] - (y[0] / x[0]) * w[1]) < 1e-12);
            N4M_TEST_REQUIRE(std::fabs(w[0] * w[0] + w[1] * w[1] - 1.0) < 1e-12);
        } else {
            const double cov = 10 * w[0] + w[2];
            const double var = 10000 * w[0] * w[0] + w[2] * w[2];
            N4M_TEST_REQUIRE(cov * cov * std::pow(var, -2.0 / 3.0) > 1.01);
        }
        n4m_method_result_destroy(result);
    }
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

void test_superseded_regression_symbols_refuse() {
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    n4m_method_result_s sentinel;
    n4m_method_result_t* result = &sentinel;
    N4M_TEST_REQUIRE(n4m_estimators_continuum_regression_fit(
        ctx, nullptr, nullptr, nullptr, 0.5, &result) == N4M_ERR_UNSUPPORTED);
    N4M_TEST_REQUIRE(result == &sentinel);
    N4M_TEST_REQUIRE(std::strstr(n4m_context_last_error(ctx),
        "n4m_estimators_continuum_regression_fit_v2") != nullptr);
    N4M_TEST_REQUIRE(n4m_estimators_group_sparse_pls_fit(
        ctx, nullptr, nullptr, nullptr, nullptr, 0, 0.05, &result) == N4M_ERR_UNSUPPORTED);
    N4M_TEST_REQUIRE(result == &sentinel);
    N4M_TEST_REQUIRE(std::strstr(n4m_context_last_error(ctx),
        "n4m_estimators_group_sparse_pls_fit_v2") != nullptr);
    n4m_context_destroy(ctx);
}

void test_affine_method_result_validation() {
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    n4m_method_result_s result;
    result.set_double_matrix("coefficients", {2.0, -1.0}, 2, 1);
    result.set_double_matrix("x_mean", {1.0, 2.0}, 1, 2);
    result.set_double_matrix("y_mean", {3.0}, 1, 1);
    n4m_model_t* model = reinterpret_cast<n4m_model_t*>(0x1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(model == nullptr);
    result.set_scalar("affine_predictor", 1.0);
    result.set_double_matrix("x_mean", {1.0}, 1, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    result.set_double_matrix("x_mean", {1.0, 2.0}, 1, 2);
    result.set_double_matrix("y_mean", {std::numeric_limits<double>::quiet_NaN()}, 1, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    result.set_double_matrix("intercept", {5.0}, 1, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) == N4M_OK);
    N4M_TEST_REQUIRE(model != nullptr);
    double input[] = {4.0, 6.0};
    double output[] = {0.0};
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, input, 1, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, output, 1, 1, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(ctx, model, &X, &Y) == N4M_OK);
    N4M_TEST_REQUIRE(output[0] == 7.0);
    // A result without predictions has unknown training-row provenance.
    std::size_t size = 0;
    N4M_TEST_REQUIRE(n4m_model_export_size(model, &size) == N4M_OK);
    std::vector<unsigned char> bytes(size);
    std::size_t written = 0;
    N4M_TEST_REQUIRE(n4m_model_export_to_buffer(
        model, bytes.data(), bytes.size(), &written) == N4M_OK);
    n4m_serialized_model_info_v1_t info{};
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
        bytes.data(), written, &info) == N4M_OK);
    N4M_TEST_REQUIRE(info.training_samples == 0);
    n4m_model_destroy(model);
    result.set_double_matrix("predictions", {1.0, 2.0, 3.0}, 3, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_export_size(model, &size) == N4M_OK);
    bytes.resize(size);
    N4M_TEST_REQUIRE(n4m_model_export_to_buffer(
        model, bytes.data(), bytes.size(), &written) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
        bytes.data(), written, &info) == N4M_OK);
    N4M_TEST_REQUIRE(info.training_samples == 3);
    n4m_model_destroy(model);
    result.set_double_matrix("predictions", {1.0, 2.0, 3.0}, 3, 2);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    result.set_double_matrix("predictions", {1.0, 2.0}, 3, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    result.set_double_matrix("predictions", {std::numeric_limits<double>::infinity()}, 1, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    result.set_double_matrix("predictions", {}, 0, 1);
    N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, &result, &model) ==
                     N4M_ERR_INVALID_ARGUMENT);
    n4m_context_destroy(ctx);
}

void test_ensemble_simpls_small_spectral_gap() {
    constexpr double cross = 1.0 / 4096.0;
    constexpr double coefficient = (1.0 + cross) / 2.0;
    std::vector<double> x;
    std::vector<double> y;
    const double corners[][2] = {{-1.0, -1.0}, {-1.0, 1.0}, {1.0, -1.0}, {1.0, 1.0}};
    for (int repeat = 0; repeat < 5; ++repeat) {
        for (const auto& corner : corners) {
            x.insert(x.end(), {corner[0], corner[1]});
            y.insert(y.end(), {corner[0] + cross * corner[1], cross * corner[0] + corner[1]});
        }
    }
    double evaluation[] = {1.0, 0.0, 0.0, 1.0, 2.0, 2.0, 1.0, -1.0};
    double predictions[8]{};
    n4m_matrix_view_t X{}, Y{}, heldout_X{}, heldout_Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, x.data(), 20, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y.data(), 20, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &heldout_X, evaluation, 4, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &heldout_Y, predictions, 4, 2, N4M_DTYPE_F64) == N4M_OK);

    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 1) == N4M_OK);
    // X'X is a scaled identity. The leading left singular vector of X'Y is
    // proportional to (1, 1), so both coefficients in each target equal the
    // leading singular value of X'Y / n divided by two.
    const auto check_fit = [&](n4m_method_result_t* fitted) {
        n4m_model_t* model = nullptr;
        N4M_TEST_REQUIRE(n4m_model_from_method_result(ctx, fitted, &model) == N4M_OK);
        n4m_method_result_destroy(fitted);
        N4M_TEST_REQUIRE(n4m_model_predict(ctx, model, &heldout_X, &heldout_Y) == N4M_OK);
        n4m_model_destroy(model);
        for (std::size_t row = 0; row < 4; ++row) {
            const double expected = coefficient * (evaluation[2 * row] + evaluation[2 * row + 1]);
            N4M_TEST_REQUIRE(std::fabs(predictions[2 * row] - expected) < 1e-12);
            N4M_TEST_REQUIRE(std::fabs(predictions[2 * row + 1] - expected) < 1e-12);
        }
    };
    n4m_method_result_t* fitted = nullptr;
    N4M_TEST_REQUIRE(n4m_ensemble_boosting_pls_fit(ctx, cfg, &X, &Y, 1, 1.0, &fitted) == N4M_OK);
    check_fit(fitted);
    fitted = nullptr;
    N4M_TEST_REQUIRE(n4m_ensemble_random_subspace_pls_fit(
        ctx, cfg, &X, &Y, 1, 2, 11, &fitted) == N4M_OK);
    check_fit(fitted);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

}  // namespace

void register_models_extra_tests(n4m_testing::Runner& r) {
    r.run("models_extra/mb_pls",       test_mb_pls);
    r.run("models_extra/mb_pls_scale_y", test_mb_pls_scale_y);
    r.run("models_extra/pls_lda",      test_pls_lda);
    r.run("models_extra/pls_logistic", test_pls_logistic);
    r.run("models_extra/lw_pls",       test_lw_pls);
    r.run("models_extra/fused_sparse_spectral_reversal", test_fused_sparse_spectral_reversal);
    r.run("models_extra/cppls_gamma", test_cppls_gamma);
    r.run("models_extra/fused_sparse_penalty", test_fused_sparse_penalty);
    r.run("models_extra/continuum_maximum", test_continuum_maximum);
    r.run("models_extra/superseded_regression_symbols_refuse", test_superseded_regression_symbols_refuse);
    r.run("models_extra/affine_method_result_validation", test_affine_method_result_validation);
    r.run("models_extra/ensemble_simpls_small_spectral_gap", test_ensemble_simpls_small_spectral_gap);
}
