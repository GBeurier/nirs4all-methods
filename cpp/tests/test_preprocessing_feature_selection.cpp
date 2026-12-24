// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Parity tests for the Phase 9 (partial) feature-selection /
// dimensionality-reduction operators (FlexiblePCA, FlexibleSVD).
//
// CARS and MCUVE require an internal PLS callback and are deferred to a
// later phase. Only the SVD-based operators are exercised here.
//
// Each operator contributes:
//   * a smoke test exercising create / fit / transform / destroy /
//     output_cols / is_fitted on a small inline matrix to validate the
//     public ABI surface and lifecycle semantics;
//   * a parity test loading a JSON fixture (fit on a training matrix,
//     transform on a test matrix, validate per-case 1e-10 abs / 1e-11 rel
//     tolerance against the frozen NumPy reference);
//   * a refit-replaces-state test asserting that a second `_fit` on the
//     same handle overrides the prior fit (sklearn-style refit semantics).
//
// Total contributions: 2 smoke + 2 parity + 2 refit = 6 new tests.
//
// Since main.cpp is frozen, the new register function is chained from
// `register_preprocessing_stateful_tests` in test_preprocessing_stateful.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

using ::n4m_testing::params_get_double;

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

void test_flex_pca_smoke() {
    // 3 samples in 4 features. Choose data with one dominant component so
    // we can sanity-check that count_mode picks a 1-d projection that
    // captures most of the variance.
    double Xfit[12] = {
        1.0, 2.0, 3.0, 4.0,
        2.0, 4.0, 6.0, 8.0,
        3.0, 6.0, 9.0, 12.0,
    };
    n4m_pp_flex_pca_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_create(&h, /*n_components=*/2.0) == N4M_OK);
    N4M_TEST_REQUIRE(h != nullptr);

    int fitted = 1;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_is_fitted(h, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 0);

    /* output_cols before fit -> NOT_FITTED */
    int64_t kcols = -1;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_output_cols(h, &kcols)
                     == N4M_ERR_NOT_FITTED);

    n4m_matrix_view_t Xfv = make_rowmajor_view(Xfit, 3, 4);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_fit(h, Xfv) == N4M_OK);

    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_is_fitted(h, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 1);

    /* With 3 samples and 4 features, k_full = min(3, 4) = 3. We requested
     * 2 components, so we should get 2. */
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_output_cols(h, &kcols) == N4M_OK);
    N4M_TEST_REQUIRE(kcols == 2);

    /* transform the fit matrix back through the operator. */
    double Y[6] = {0};
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 3, 2);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_transform(h, Xfv, Yv) == N4M_OK);
    for (int k = 0; k < 6; ++k) {
        N4M_TEST_REQUIRE(std::isfinite(Y[k]));
    }
    /* The data is a perfect rank-1 multiple — the second component should
     * have essentially zero magnitude. Allow a small floating-point
     * cushion since we're not testing exact bit-equality here. */
    double max_pc2 = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double v = std::fabs(Y[i * 2 + 1]);
        if (v > max_pc2) max_pc2 = v;
    }
    N4M_TEST_REQUIRE(max_pc2 < 1e-10);

    /* shape-mismatch transform: ask for k=3 -> SHAPE_MISMATCH */
    double Ybad[9] = {0};
    n4m_matrix_view_t Ybadv = make_rowmajor_view(Ybad, 3, 3);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_transform(h, Xfv, Ybadv)
                     == N4M_ERR_SHAPE_MISMATCH);

    /* not-fitted transform after a fresh handle */
    n4m_pp_flex_pca_handle_t* h2 = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_create(&h2, 1.0) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_transform(h2, Xfv, Yv)
                     == N4M_ERR_NOT_FITTED);
    n4m_decomposition_flexible_pca_destroy(h2);

    /* invalid constructor (n_components <= 0) */
    n4m_pp_flex_pca_handle_t* h_bad = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_create(&h_bad, 0.0)
                     == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(h_bad == nullptr);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_create(&h_bad, -1.0)
                     == N4M_ERR_INVALID_ARGUMENT);

    n4m_decomposition_flexible_pca_destroy(h);
    n4m_decomposition_flexible_pca_destroy(nullptr);  // null-safe
}

void test_flex_svd_smoke() {
    double Xfit[12] = {
        1.0, 2.0, 3.0, 4.0,
        2.0, 1.0, 0.0, 5.0,
        3.0, 5.0, 2.0, 1.0,
    };
    n4m_pp_flex_svd_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_create(&h, /*n_components=*/2.0) == N4M_OK);

    int fitted = 1;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_is_fitted(h, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 0);

    int64_t kcols = -1;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_output_cols(h, &kcols)
                     == N4M_ERR_NOT_FITTED);

    n4m_matrix_view_t Xfv = make_rowmajor_view(Xfit, 3, 4);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_fit(h, Xfv) == N4M_OK);

    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_is_fitted(h, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 1);

    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_output_cols(h, &kcols) == N4M_OK);
    N4M_TEST_REQUIRE(kcols == 2);

    double Y[6] = {0};
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 3, 2);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_transform(h, Xfv, Yv) == N4M_OK);
    for (int k = 0; k < 6; ++k) {
        N4M_TEST_REQUIRE(std::isfinite(Y[k]));
    }
    /* shape-mismatch */
    double Ybad[9] = {0};
    n4m_matrix_view_t Ybadv = make_rowmajor_view(Ybad, 3, 3);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_transform(h, Xfv, Ybadv)
                     == N4M_ERR_SHAPE_MISMATCH);

    /* not-fitted */
    n4m_pp_flex_svd_handle_t* h2 = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_create(&h2, 1.0) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_transform(h2, Xfv, Yv)
                     == N4M_ERR_NOT_FITTED);
    n4m_decomposition_flexible_svd_destroy(h2);

    /* invalid constructor */
    n4m_pp_flex_svd_handle_t* h_bad = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_create(&h_bad, 0.0)
                     == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(h_bad == nullptr);

    n4m_decomposition_flexible_svd_destroy(h);
    n4m_decomposition_flexible_svd_destroy(nullptr);
}

// ---------------------------------------------------------------------------
// Parity tests
// ---------------------------------------------------------------------------

void verify_flex_pca_parity() {
    ParityFixture fx = load_fixture("flexible_pca_v1.json");
    for (const auto& c : fx.cases) {
        const double n_components =
            params_get_double(c.params_json, "n_components", 5.0);
        n4m_pp_flex_pca_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_create(&h, n_components) == N4M_OK);

        std::vector<double> fit_in = fx.fit_input;
        n4m_matrix_view_t Xfv = make_rowmajor_view(fit_in.data(),
                                                    fx.fit_rows, fx.fit_cols);
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_fit(h, Xfv) == N4M_OK);

        int64_t k_learned = -1;
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_output_cols(h, &k_learned) == N4M_OK);
        N4M_TEST_REQUIRE(k_learned == c.output_cols);

        std::vector<double> in = fx.input;
        const std::int64_t out_size = c.output_rows * c.output_cols;
        std::vector<double> out(static_cast<std::size_t>(out_size), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                   fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                   c.output_rows, c.output_cols);
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_transform(h, Xv, Yv) == N4M_OK);
        /* Tolerance widened to 1e-10 abs / 1e-11 rel — the gap between
         * the n4m Jacobi SVD and NumPy's LAPACK gesdd is a few ULPs on
         * mid-to-low singular values, well within this budget. */
        assert_close(out, c.expected_output, "flex_pca/" + c.name);
        n4m_decomposition_flexible_pca_destroy(h);
    }
}

void verify_flex_svd_parity() {
    ParityFixture fx = load_fixture("flexible_svd_v1.json");
    for (const auto& c : fx.cases) {
        const double n_components =
            params_get_double(c.params_json, "n_components", 5.0);
        n4m_pp_flex_svd_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_create(&h, n_components) == N4M_OK);

        std::vector<double> fit_in = fx.fit_input;
        n4m_matrix_view_t Xfv = make_rowmajor_view(fit_in.data(),
                                                    fx.fit_rows, fx.fit_cols);
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_fit(h, Xfv) == N4M_OK);

        int64_t k_learned = -1;
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_output_cols(h, &k_learned) == N4M_OK);
        N4M_TEST_REQUIRE(k_learned == c.output_cols);

        std::vector<double> in = fx.input;
        const std::int64_t out_size = c.output_rows * c.output_cols;
        std::vector<double> out(static_cast<std::size_t>(out_size), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(),
                                                   fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(),
                                                   c.output_rows, c.output_cols);
        N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_transform(h, Xv, Yv) == N4M_OK);
        assert_close(out, c.expected_output, "flex_svd/" + c.name);
        n4m_decomposition_flexible_svd_destroy(h);
    }
}

// ---------------------------------------------------------------------------
// Refit-replaces-state tests
// ---------------------------------------------------------------------------

void test_flex_pca_refit_replaces_state() {
    n4m_pp_flex_pca_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_create(&h, 1.0) == N4M_OK);

    /* X1 vs X2 produce very different principal axes; a third matrix X3
     * projected through each fit should give different outputs. */
    double X1[12] = {1.0, 0.0, 0.0, 0.0,
                     0.0, 1.0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0};
    double X2[12] = {0.0, 0.0, 0.0, 1.0,
                     0.0, 0.0, 1.0, 0.0,
                     1.0, 0.0, 0.0, 0.0};
    double X3[8]  = {1.0, 0.0, 0.5, 0.25,
                     0.0, 0.5, 0.0, 0.75};
    double outA[2], outB[2];

    n4m_matrix_view_t vX1, vX2, vX3, voutA, voutB;
    n4m_matrix_view_init_rowmajor(&vX1, X1, 3, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX2, X2, 3, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX3, X3, 2, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutA, outA, 2, 1, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutB, outB, 2, 1, N4M_DTYPE_F64);

    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_transform(h, vX3, voutA) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_fit(h, vX2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_pca_transform(h, vX3, voutB) == N4M_OK);

    bool any_diff = false;
    for (int i = 0; i < 2; ++i) {
        if (std::fabs(outA[i] - outB[i]) > 1e-9) { any_diff = true; break; }
    }
    N4M_TEST_REQUIRE(any_diff);
    n4m_decomposition_flexible_pca_destroy(h);
}

void test_flex_svd_refit_replaces_state() {
    n4m_pp_flex_svd_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_create(&h, 1.0) == N4M_OK);

    double X1[12] = {1.0, 0.0, 0.0, 0.0,
                     0.0, 1.0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0};
    double X2[12] = {0.0, 0.0, 0.0, 1.0,
                     0.0, 0.0, 1.0, 0.0,
                     1.0, 0.0, 0.0, 0.0};
    double X3[8]  = {1.0, 0.0, 0.5, 0.25,
                     0.0, 0.5, 0.0, 0.75};
    double outA[2], outB[2];

    n4m_matrix_view_t vX1, vX2, vX3, voutA, voutB;
    n4m_matrix_view_init_rowmajor(&vX1, X1, 3, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX2, X2, 3, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&vX3, X3, 2, 4, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutA, outA, 2, 1, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&voutB, outB, 2, 1, N4M_DTYPE_F64);

    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_fit(h, vX1) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_transform(h, vX3, voutA) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_fit(h, vX2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_decomposition_flexible_svd_transform(h, vX3, voutB) == N4M_OK);

    bool any_diff = false;
    for (int i = 0; i < 2; ++i) {
        if (std::fabs(outA[i] - outB[i]) > 1e-9) { any_diff = true; break; }
    }
    N4M_TEST_REQUIRE(any_diff);
    n4m_decomposition_flexible_svd_destroy(h);
}

// ABI <= 2.28 entry points of the eleven rewritten stochastic selectors keep
// their 2.28 signatures and refuse: N4M_ERR_UNSUPPORTED, *out_result left
// untouched, and a context error naming the _v2 replacement.
void test_superseded_selector_symbols_refuse() {
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    n4m_method_result_t* const sentinel =
        reinterpret_cast<n4m_method_result_t*>(static_cast<std::uintptr_t>(0x4242));
    const double values[1] = {0.5};
    struct Call { const char* name; n4m_status_t status; };
    std::vector<Call> calls;
    n4m_method_result_t* out = sentinel;
    auto add = [&](const char* name, n4m_status_t st) {
        calls.push_back({name, st});
        N4M_TEST_REQUIRE(out == sentinel);
        const std::string error = n4m_context_last_error(ctx);
        N4M_TEST_REQUIRE(error.find(std::string(name) + "_v2") != std::string::npos);
    };
    add("n4m_feature_selection_uve_select",
        n4m_feature_selection_uve_select(ctx, nullptr, nullptr, nullptr, nullptr, 0, 1, &out));
    add("n4m_feature_selection_cars_select",
        n4m_feature_selection_cars_select(ctx, nullptr, nullptr, nullptr, nullptr, 50, 2, &out));
    add("n4m_feature_selection_random_frog_select",
        n4m_feature_selection_random_frog_select(ctx, nullptr, nullptr, nullptr, nullptr, 100, 2,
                                                 1, 10, 5, 1, &out));
    add("n4m_feature_selection_scars_select",
        n4m_feature_selection_scars_select(ctx, nullptr, nullptr, nullptr, nullptr, 50, 2, 0.8, 1,
                                           &out));
    add("n4m_feature_selection_ga_select",
        n4m_feature_selection_ga_select(ctx, nullptr, nullptr, nullptr, nullptr, 10, 20, 2, 10, 0.1,
                                        1, &out));
    add("n4m_feature_selection_vissa_select",
        n4m_feature_selection_vissa_select(ctx, nullptr, nullptr, nullptr, nullptr, 20, 100, 0.1,
                                           0.5, 0.01, 1, &out));
    add("n4m_feature_selection_bve_select",
        n4m_feature_selection_bve_select(ctx, nullptr, nullptr, nullptr, nullptr, 10, 2, &out));
    add("n4m_feature_selection_emcuve_select",
        n4m_feature_selection_emcuve_select(ctx, nullptr, nullptr, nullptr, nullptr, 0, 1, 10, 0.5,
                                            &out));
    add("n4m_feature_selection_rep_select",
        n4m_feature_selection_rep_select(ctx, nullptr, nullptr, nullptr, nullptr, 10, 2, 1, &out));
    add("n4m_feature_selection_ipw_select",
        n4m_feature_selection_ipw_select(ctx, nullptr, nullptr, nullptr, nullptr, 10, 5, 0.5, 0.01,
                                         &out));
    add("n4m_feature_selection_st_select",
        n4m_feature_selection_st_select(ctx, nullptr, nullptr, nullptr, nullptr, values, 1, 2,
                                        &out));
    add("n4m_feature_selection_bipls_select",
        n4m_feature_selection_bipls_select(ctx, nullptr, nullptr, nullptr, nullptr, 10, 1, &out));
    add("n4m_feature_selection_shaving_select",
        n4m_feature_selection_shaving_select(ctx, nullptr, nullptr, nullptr, nullptr, 5, 2, 0.2,
                                             &out));
    add("n4m_feature_selection_t2_select",
        n4m_feature_selection_t2_select(ctx, nullptr, nullptr, nullptr, nullptr, values, 1, 5,
                                        &out));
    add("n4m_feature_selection_wvc_threshold_select",
        n4m_feature_selection_wvc_threshold_select(ctx, nullptr, nullptr, 2, 1, 0.5, 1.0, 2,
                                                   &out));
    add("n4m_feature_selection_spa_select",
        n4m_feature_selection_spa_select(ctx, nullptr, nullptr, nullptr, 5, &out));
    add("n4m_feature_selection_vip_spa_select",
        n4m_feature_selection_vip_spa_select(ctx, nullptr, nullptr, nullptr, 1.0, 5, &out));
    add("n4m_feature_selection_iriv_select",
        n4m_feature_selection_iriv_select(ctx, nullptr, nullptr, nullptr, nullptr, 5, 1, &out));
    add("n4m_feature_selection_irf_select",
        n4m_feature_selection_irf_select(ctx, nullptr, nullptr, nullptr, nullptr, 10, 5, 5, 3, 1,
                                         &out));
    add("n4m_feature_selection_stability_select",
        n4m_feature_selection_stability_select(ctx, nullptr, nullptr, nullptr, nullptr, 5, &out));
    for (const Call& call : calls) N4M_TEST_REQUIRE(call.status == N4M_ERR_UNSUPPORTED);
    n4m_context_destroy(ctx);
}

// IRIV (libPLS iriv.m): rounds until no variable is removed, then backward
// elimination; the traces have one entry per round variable, and a design
// with 4 or fewer variables is refused (iriv.m cannot draw its matrix).
void test_iriv_select_v2() {
    constexpr int64_t n = 24;
    constexpr int64_t p = 12;
    std::vector<double> x(static_cast<std::size_t>(n * p));
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < p; ++j) {
            x[static_cast<std::size_t>(i * p + j)] =
                std::sin(0.7 * static_cast<double>(i + 1) * static_cast<double>(j + 1)) +
                0.03 * static_cast<double>((i * j) % 7);
        }
        y[static_cast<std::size_t>(i)] =
            2.0 * x[static_cast<std::size_t>(i * p + 1)] - x[static_cast<std::size_t>(i * p + 4)];
    }
    n4m_matrix_view_t X{x.data(), n, p, p, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Y{y.data(), n, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    n4m_method_result_t* mr = nullptr;
    N4M_TEST_REQUIRE(n4m_feature_selection_iriv_select_v2(ctx, &X, &Y, 4, 4, 0, 11, &mr) == N4M_OK);
    const int64_t* sel = nullptr;
    int64_t n_sel = 0;
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(mr, "selected_indices", &sel, &n_sel) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(n_sel >= 1 && n_sel <= p);
    const double* remaining = nullptr;
    int64_t rows = 0, cols = 0;
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(mr, "remaining_per_round", &remaining,
                                                         &rows, &cols) == N4M_OK);
    N4M_TEST_REQUIRE(rows == 1 && cols >= 2 && remaining[0] == static_cast<double>(p));
    int64_t total = 0;
    for (int64_t k = 0; k + 1 < cols; ++k) total += static_cast<int64_t>(remaining[k]);
    const double* pv = nullptr;
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(mr, "p_values", &pv, &rows, &cols) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(cols == total);
    n4m_method_result_destroy(mr);
    mr = nullptr;
    n4m_matrix_view_t X4{x.data(), n, 4, p, 1, N4M_DTYPE_F64, 0};
    N4M_TEST_REQUIRE(n4m_feature_selection_iriv_select_v2(ctx, &X4, &Y, 4, 4, 0, 11, &mr) ==
                     N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(mr == nullptr);
    n4m_context_destroy(ctx);
}

// SPA (the authors' spa.m): leave-one-out and validation-set modes, the
// phase-2 chain prefix within [m_min, m_max], elimination keeping at least
// m_min variables, and the refusals of the declared domain.
void test_spa_selection_v2() {
    constexpr int64_t n = 16;
    constexpr int64_t p = 7;
    std::vector<double> x(static_cast<std::size_t>(n * p));
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < p; ++j) {
            x[static_cast<std::size_t>(i * p + j)] =
                std::sin(0.9 * static_cast<double>(i + 1) * static_cast<double>(j + 2)) +
                0.05 * static_cast<double>(i * j % 5);
        }
        y[static_cast<std::size_t>(i)] = 1.5 * x[static_cast<std::size_t>(i * p + 2)] -
                                         x[static_cast<std::size_t>(i * p + 5)] +
                                         0.02 * std::cos(static_cast<double>(3 * i));
    }
    n4m_matrix_view_t X{x.data(), n, p, p, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Y{y.data(), n, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Xc{x.data(), 12, p, p, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Yc{y.data(), 12, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Xv{x.data() + 12 * p, 4, p, p, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Yv{y.data() + 12, 4, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    auto check = [&](n4m_method_result_t* mr, int64_t m_min, int64_t m_max) {
        const int64_t* sel = nullptr;
        const int64_t* phase2 = nullptr;
        int64_t n_sel = 0, n_phase2 = 0;
        N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(mr, "selected_indices", &sel,
                                                            &n_sel) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(mr, "phase2_indices", &phase2,
                                                            &n_phase2) == N4M_OK);
        N4M_TEST_REQUIRE(n_phase2 >= m_min && n_phase2 <= m_max);
        N4M_TEST_REQUIRE(n_sel >= m_min && n_sel <= n_phase2);
        for (int64_t k = 0; k < n_sel; ++k) {
            N4M_TEST_REQUIRE(sel[k] >= 0 && sel[k] < p);
            if (k > 0) N4M_TEST_REQUIRE(sel[k] > sel[k - 1]);
            N4M_TEST_REQUIRE(std::find(phase2, phase2 + n_phase2, sel[k]) != phase2 + n_phase2);
        }
        n4m_method_result_destroy(mr);
    };
    n4m_method_result_t* mr = nullptr;
    N4M_TEST_REQUIRE(n4m_feature_selection_spa_select_v2(ctx, &X, &Y, nullptr, nullptr, 1, 0, 0,
                                                         1, &mr) == N4M_OK);
    check(mr, 1, p);  // m_max 0: min(N - 2, K) = K
    mr = nullptr;
    N4M_TEST_REQUIRE(n4m_feature_selection_spa_select_v2(ctx, &Xc, &Yc, &Xv, &Yv, 2, 5, 1, 1,
                                                         &mr) == N4M_OK);
    check(mr, 2, 5);
    mr = nullptr;
    N4M_TEST_REQUIRE(n4m_feature_selection_vip_spa_select_v2(ctx, &X, &Y, nullptr, nullptr, 2,
                                                             1.0, 1, 50, 0, 1, &mr) == N4M_OK);
    check(mr, 1, p);  // m_max capped at the candidate count
    mr = nullptr;
    N4M_TEST_REQUIRE(n4m_feature_selection_spa_select_v2(ctx, &X, &Y, nullptr, nullptr, 1, p + 1,
                                                         0, 1, &mr) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_feature_selection_spa_select_v2(ctx, &X, &Y, &Xv, nullptr, 1, 0, 0, 1,
                                                         &mr) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_feature_selection_spa_select_v2(ctx, &X, &Y, nullptr, nullptr, 3, 2, 0,
                                                         1, &mr) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(mr == nullptr);
    n4m_context_destroy(ctx);
}

// biPLS (iToolbox bipls) and siPLS (iToolbox sipls): equidistant intervals
// with the remainder in the first ones, every model at the first local
// minimum of its RMSECV over 1..n_components components.
void test_itoolbox_interval_selectors() {
    constexpr int64_t n = 18;
    constexpr int64_t p = 10;
    std::vector<double> x(static_cast<std::size_t>(n * p));
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < p; ++j) {
            x[static_cast<std::size_t>(i * p + j)] =
                std::sin(0.7 * static_cast<double>(i + 1) * static_cast<double>(j + 1)) +
                0.1 * static_cast<double>(j);
        }
        y[static_cast<std::size_t>(i)] = 2.0 * x[static_cast<std::size_t>(i * p + 1)] -
                                         x[static_cast<std::size_t>(i * p + 7)] +
                                         0.01 * std::cos(static_cast<double>(i));
    }
    n4m_matrix_view_t X{x.data(), n, p, p, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Y{y.data(), n, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = nullptr;
    n4m_config_t* cfg = nullptr;
    n4m_validation_plan_t* plan = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_validation_plan_create(&plan) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_validation_plan_set_n_samples(plan, n) == N4M_OK);
    for (int64_t f = 0; f < 3; ++f) {
        std::vector<int64_t> train, test;
        for (int64_t i = 0; i < n; ++i) (i / 6 == f ? test : train).push_back(i);
        N4M_TEST_REQUIRE(n4m_validation_plan_add_fold(plan, train.data(),
                                                      static_cast<int64_t>(train.size()),
                                                      test.data(),
                                                      static_cast<int64_t>(test.size())) == N4M_OK);
    }

    n4m_method_result_t* res = nullptr;
    N4M_TEST_REQUIRE(n4m_feature_selection_bipls_select_v2(ctx, cfg, &X, &Y, plan, 4, 1, &res) ==
                     N4M_OK);
    const int64_t* v = nullptr;
    int64_t size = 0;
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(res, "intervals", &v, &size) == N4M_OK);
    const int64_t expected[] = {0, 3, 3, 3, 6, 2, 8, 2};  // 10 = 3 + 3 + 2 + 2
    N4M_TEST_REQUIRE(size == 8);
    for (int64_t i = 0; i < 8; ++i) N4M_TEST_REQUIRE(v[i] == expected[i]);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(res, "components_path", &v, &size) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(size == 4);  // full model and three removals down to one interval
    for (int64_t i = 0; i < size; ++i) N4M_TEST_REQUIRE(v[i] == 1 || v[i] == 2);
    n4m_method_result_destroy(res);
    res = nullptr;
    // Each model lowers a larger bound to its own columns: 10 down to one interval of 3 or 2.
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 50) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_feature_selection_bipls_select_v2(ctx, cfg, &X, &Y, plan, 4, 1, &res) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(res, "components_path", &v, &size) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(size == 4 && v[0] >= 1 && v[0] <= 10 && v[3] >= 1 && v[3] <= 3);
    n4m_method_result_destroy(res);
    res = nullptr;
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 2) == N4M_OK);

    N4M_TEST_REQUIRE(n4m_feature_selection_sipls_select(ctx, cfg, &X, &Y, plan, 3, 2, &res) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(
        n4m_method_result_get_int64_vector(res, "components_by_combination", &v, &size) == N4M_OK);
    N4M_TEST_REQUIRE(size == 6);  // four intervals of 3, 3, 3 and 1 columns, pairs
    for (int64_t i = 0; i < size; ++i) N4M_TEST_REQUIRE(v[i] == 1 || v[i] == 2);
    n4m_method_result_destroy(res);

    n4m_validation_plan_destroy(plan);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

// Shaving, T2-PLS and thresholded WVC (plsVarSel shaving, T2_pls and
// WVC_pls(threshold)); the published-reference parity runs in the
// selector qualification lane, this checks the C entry points.
void test_plsvarsel_selectors_v2() {
    constexpr int64_t n = 24;
    constexpr int64_t p = 12;
    std::vector<double> x(static_cast<std::size_t>(n * p));
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < p; ++j) {
            x[static_cast<std::size_t>(i * p + j)] =
                std::sin(0.37 * static_cast<double>(i + 1) * static_cast<double>(j + 2)) +
                0.05 * static_cast<double>(i * j % 7);
        }
        y[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i * p + 2)] -
                                         0.5 * x[static_cast<std::size_t>(i * p + 9)];
    }
    n4m_matrix_view_t X{x.data(), n, p, p, 1, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t Y{y.data(), n, 1, 1, 1, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    n4m_method_result_t* res = nullptr;
    const double* m = nullptr;
    int64_t rows = 0, cols = 0, size = 0;
    const int64_t* v = nullptr;

    // Shaving with the selectivity ratio, 20 % of the columns per step, down to 2.
    N4M_TEST_REQUIRE(n4m_feature_selection_shaving_select_v2(ctx, &X, &Y, 3, 0, 0.2, 2.0, 0, 4,
                                                             7, &res) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(res, "retained_counts", &m, &rows,
                                                         &cols) == N4M_OK);
    const double counts[] = {12, 10, 8, 6, 5, 4, 3, 2};  // round(0.2 left), at least 1
    N4M_TEST_REQUIRE(rows * cols == 8);
    for (int64_t i = 0; i < 8; ++i) N4M_TEST_REQUIRE(m[i] == counts[i]);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(res, "selected_indices", &v, &size) ==
                     N4M_OK);
    double best = 0.0;
    N4M_TEST_REQUIRE(n4m_method_result_get_scalar(res, "best_step", &best) == N4M_OK);
    N4M_TEST_REQUIRE(static_cast<double>(size) == counts[static_cast<int64_t>(best)]);
    n4m_method_result_destroy(res);
    res = nullptr;
    // sMC is not implemented.
    N4M_TEST_REQUIRE(n4m_feature_selection_shaving_select_v2(ctx, &X, &Y, 3, 2, 0.2, 2.0, 0, 4,
                                                             7, &res) == N4M_ERR_UNSUPPORTED);

    // T2-PLS: at least five variables at every alpha.
    const double alpha[] = {0.2, 0.05};
    N4M_TEST_REQUIRE(n4m_feature_selection_t2_select_v2(ctx, &X, &Y, 3, alpha, 2, 0.75, 7,
                                                        &res) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(res, "selected_counts", &m, &rows,
                                                         &cols) == N4M_OK);
    N4M_TEST_REQUIRE(rows * cols == 2);
    N4M_TEST_REQUIRE(m[0] >= 5.0 && m[1] >= 5.0 && m[1] <= m[0]);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(res, "calibration_rows", &v, &size) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(size == 18);  // floor(24 * 0.75)
    n4m_method_result_destroy(res);
    res = nullptr;

    // Thresholded WVC: weights below the threshold are zero, the support is selected.
    N4M_TEST_REQUIRE(n4m_feature_selection_wvc_threshold_select_v2(ctx, &X, &Y, 2, 1, 0.5,
                                                                   &res) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(res, "weights_w", &m, &rows, &cols) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(rows == p && cols == 2);
    std::vector<int64_t> support;
    for (int64_t j = 0; j < p; ++j)
        if (m[j * 2] != 0.0 || m[j * 2 + 1] != 0.0) support.push_back(j);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(res, "selected_indices", &v, &size) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(static_cast<std::size_t>(size) == support.size() && size < p);
    for (int64_t i = 0; i < size; ++i) N4M_TEST_REQUIRE(v[i] == support[static_cast<std::size_t>(i)]);
    n4m_method_result_destroy(res);
    n4m_context_destroy(ctx);
}

}  // namespace

void register_preprocessing_feature_selection_tests(n4m_testing::Runner& r);
void register_preprocessing_feature_selection_tests(n4m_testing::Runner& r) {
    r.run("pp_flex_pca_smoke",  test_flex_pca_smoke);
    r.run("pp_flex_pca_parity", verify_flex_pca_parity);
    r.run("pp_flex_pca_refit",  test_flex_pca_refit_replaces_state);
    r.run("pp_flex_svd_smoke",  test_flex_svd_smoke);
    r.run("pp_flex_svd_parity", verify_flex_svd_parity);
    r.run("pp_flex_svd_refit",  test_flex_svd_refit_replaces_state);
    r.run("superseded_selector_symbols_refuse", test_superseded_selector_symbols_refuse);
    r.run("iriv_select_v2", test_iriv_select_v2);
    r.run("spa_selection_v2", test_spa_selection_v2);
    r.run("itoolbox_interval_selectors", test_itoolbox_interval_selectors);
    r.run("plsvarsel_selectors_v2", test_plsvarsel_selectors_v2);
}
