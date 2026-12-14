// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include <array>
#include <cmath>
#include <memory>

#include "harness.hpp"
#include "n4m/estimator.h"
#include "n4m/transform/scatter.h"

namespace {

void test_published_vsn() {
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> context(ctx,
                                                                           n4m_context_destroy);
    n4m_vsn_config_v2_t config{
        sizeof(config), 2, 2, 2, 0.125, 1, N4M_VSN_CORRECTION_AUTO, N4M_VSN_CONSENSUS_STRICT,
        N4M_VSN_EMPTY_CONSENSUS_REFUSE, N4M_VSN_POLYNOMIAL_WEIGHTED_EMSC, 42, nullptr, 0};
    n4m_pp_vsn_v2_handle_t* handle = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_vsn_create_v2(ctx, &handle, &config) == N4M_OK);
    std::unique_ptr<n4m_pp_vsn_v2_handle_t, decltype(&n4m_transform_vsn_destroy_v2)> model(
        handle, n4m_transform_vsn_destroy_v2);

    double train[] = {0, 1, 2, 1, 3, 5, 2, 5, 8, 3, 7, 42, 4, 30, 61};
    double query[] = {1, -999, 3, -999, 5, -999, 7, -999, 9};
    std::array<double, 9> actual;
    actual.fill(-999);
    n4m_matrix_view_t x{}, new_x{}, out{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_colmajor(&x, train, 3, 5, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_strided(&new_x, query, 1, 5, 10, 2, N4M_DTYPE_F64)
                     == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_strided(&out, actual.data(), 1, 5, 10, 2, N4M_DTYPE_F64)
                     == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_vsn_transform_v2(ctx, handle, new_x, out) == N4M_ERR_NOT_FITTED);

    constexpr double draws[] = {1, 0, 0, 1, 0, 4, 2, 0, 0, 1, 0, 4};
    constexpr int64_t lengths[] = {2, 2, 2, 2, 2, 2};
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &x;
    inputs.draws = draws;
    inputs.n_draws = 12;
    inputs.draw_lengths = lengths;
    inputs.n_draw_calls = 6;
    N4M_TEST_REQUIRE(n4m_transform_vsn_fit_v2(ctx, handle, &inputs) == N4M_OK);
    int32_t fitted = 0;
    N4M_TEST_REQUIRE(n4m_transform_vsn_is_fitted_v2(handle, &fitted) == N4M_OK);
    N4M_TEST_REQUIRE(fitted == 1);

    n4m_vsn_fitted_params_v2_t resolved{};
    resolved.struct_size = sizeof(resolved);
    N4M_TEST_REQUIRE(n4m_transform_vsn_get_fitted_params_v2(handle, &resolved) == N4M_OK);
    N4M_TEST_REQUIRE(resolved.consensus_threshold == N4M_VSN_CONSENSUS_STRICT);
    N4M_TEST_REQUIRE(resolved.empty_consensus == N4M_VSN_EMPTY_CONSENSUS_REFUSE);
    N4M_TEST_REQUIRE(resolved.polynomial_correction == N4M_VSN_POLYNOMIAL_WEIGHTED_EMSC);
    N4M_TEST_REQUIRE(resolved.n_parameters == 2);
    N4M_TEST_REQUIRE(resolved.n_pairs == 2);
    N4M_TEST_REQUIRE(resolved.n_iterations == 2);
    N4M_TEST_REQUIRE(resolved.n_features == 5);
    N4M_TEST_REQUIRE(resolved.tolerance == config.tolerance);
    N4M_TEST_REQUIRE(resolved.correction == N4M_VSN_WEIGHTED_SNV);

    std::array<double, 5> weights{}, effective{};
    N4M_TEST_REQUIRE(n4m_transform_vsn_get_weights_v2(handle, weights.data(), nullptr, 4)
                     == N4M_ERR_SHAPE_MISMATCH);
    N4M_TEST_REQUIRE(n4m_transform_vsn_get_weights_v2(handle, weights.data(), effective.data(), 5)
                     == N4M_OK);
    const std::array<double, 5> expected_weights{1, 1, 1, 0.5, 0};
    N4M_TEST_REQUIRE(weights == expected_weights);
    N4M_TEST_REQUIRE(effective == expected_weights);
    N4M_TEST_REQUIRE(n4m_transform_vsn_transform_v2(ctx, handle, new_x, out) == N4M_OK);
    const std::array<double, 5> numerator{-18, -4, 10, 24, 38};
    for (std::size_t j = 0; j < numerator.size(); ++j) {
        N4M_TEST_REQUIRE(std::abs(actual[j * 2] - numerator[j] / std::sqrt(146.0)) < 1e-12);
    }
    for (std::size_t j = 1; j < actual.size(); j += 2)
        N4M_TEST_REQUIRE(actual[j] == -999);

    inputs.n_draw_calls = 1;
    inputs.n_draws = 2;
    N4M_TEST_REQUIRE(n4m_transform_vsn_fit_v2(ctx, handle, &inputs) != N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_vsn_get_weights_v2(handle, weights.data(), nullptr, 5)
                     == N4M_OK);
    N4M_TEST_REQUIRE(weights == expected_weights);
}

void test_legacy_vsn() {
    n4m_pp_vsn_handle_t* handle = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_vsn_create(&handle, 0.25) == N4M_OK);
    std::unique_ptr<n4m_pp_vsn_handle_t, decltype(&n4m_transform_vsn_destroy)> model(
        handle, n4m_transform_vsn_destroy);
    double train[] = {0, 0, 1, 2, 4, 1, 4, 8, 1};
    double query[] = {1, 5, 7};
    double actual[3]{};
    n4m_matrix_view_t x{}, new_x{}, out{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&x, train, 3, 3, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&new_x, query, 1, 3, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&out, actual, 1, 3, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_vsn_fit(handle, x) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transform_vsn_transform(handle, new_x, out) == N4M_OK);
    const double mean = 31.0 / 9;
    const double scale = std::sqrt(
        (4 * (1 - mean) * (1 - mean) + 4 * (5 - mean) * (5 - mean) + (7 - mean) * (7 - mean)) / 9);
    for (std::size_t j = 0; j < 3; ++j)
        N4M_TEST_REQUIRE(std::abs(actual[j] - (query[j] - mean) / scale) < 1e-14);
}

}  // namespace

int main() {
    n4m_testing::Runner runner("vsn");
    runner.run("published VSN replays draws with strided views", test_published_vsn);
    runner.run("historical VSN ABI retains correlation-weighted SNV", test_legacy_vsn);
    return runner.finalize();
}
