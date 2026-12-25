// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Parity tests for the Phase 4 stateless derivative & smoothing operators
// (SavitzkyGolay, FirstDerivative, SecondDerivative, NorrisWilliams,
// Gaussian).  For each operator the test loads a JSON fixture produced by
// parity/python_generator/scripts/generate_phase4_fixtures.py, decodes the
// input / expected matrices from big-endian hex doubles, applies the C
// engine through its public ABI, and asserts byte-equality or 1e-10 / 1e-11
// tolerance (loosened for SG and Gaussian, which depart by a few ULPs from
// the SVD / FFT paths SciPy uses internally on the same algorithm).
//
// Each operator contributes one smoke test exercising the create/transform/
// destroy lifecycle and one parity test sweeping the full fixture.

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
        /*require_per_case_output_shape=*/false);
}

using ::n4m_testing::params_get_double;
using ::n4m_testing::params_get_int;
using ::n4m_testing::params_get_string;

// ---------------------------------------------------------------------------
// Tolerance check.  SG & Gaussian deviate up to ~5e-11 from the SciPy SVD /
// FFT paths because the underlying small-system solvers differ in rounding;
// FirstDerivative / SecondDerivative / NorrisWilliams are pure arithmetic
// and hit 1e-12 byte-tolerant comparisons.
// ---------------------------------------------------------------------------

void assert_close_with(const std::vector<double>& got,
                       const std::vector<double>& want,
                       const std::string& tag,
                       double abs_tol, double rel_tol) {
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
// Smoke tests.
// ---------------------------------------------------------------------------

void test_savgol_smoke() {
    double X[10] = {1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 29.0, 37.0, 46.0};
    double Y[10] = {0};
    n4m_pp_savgol_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(&h, /*w=*/5, /*p=*/2, /*d=*/0,
                                            /*delta=*/1.0,
                                            N4M_PP_SAVGOL_MIRROR, 0.0) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(h != nullptr);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 10);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 10);
    N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_transform(h, Xv, Yv) == N4M_OK);
    // The polynomial 1, 2, 4, 7, 11, ... is monotonically increasing; the
    // SG-smoothed values stay close to the raw values away from edges.
    N4M_TEST_REQUIRE(Y[4] > 9.0 && Y[4] < 12.0);
    // Invalid parameters.
    n4m_pp_savgol_handle_t* h_bad = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(&h_bad, /*w=*/0, 2, 0, 1.0,
                                            N4M_PP_SAVGOL_MIRROR, 0.0) ==
                     N4M_ERR_INVALID_ARGUMENT);  // nonpositive window
    N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(&h_bad, /*w=*/5, 5, 0, 1.0,
                                            N4M_PP_SAVGOL_MIRROR, 0.0) ==
                     N4M_ERR_INVALID_ARGUMENT);  // polyorder >= window
    n4m_transform_savitzky_golay_destroy(h);
    n4m_transform_savitzky_golay_destroy(nullptr);
}

// Independent SciPy 1.17.1 literals from Root's frozen helper:
// ceab07b3ffcae1ea8678a56b6d2f68097b332a5fd0dc24aeb89f1df29775d5b5
// No libn4m output or runtime SciPy call supplies an expected array here.
void test_savgol_literal_contract() {
    const std::vector<double> input = {
        0.5, 1.25, -0.75, 3.0, 2.5, -1.0, 4.25, 0.0,
        5.5, 2.0, -2.25, 6.0, 1.5, 3.75, -0.5, 7.0,
    };
    struct LiteralCase {
        const char* name;
        int window;
        int degree;
        int deriv;
        double delta;
        n4m_pp_savgol_mode_t mode;
        double cval;
        std::vector<double> expected;
    };
    const std::vector<LiteralCase> cases = {
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="interp", cval=0.0)
        {"even_interp", 10, 3, 0, 1.0,
         N4M_PP_SAVGOL_INTERP, 0.0, {
             0.6000000000000022, 0.7136363636363636, 0.9181818181818171, 1.1909090909090896,
             1.5090909090909084, 2.4656250000000024, 1.987500000000021, 1.9468750000000061,
             2.0687500000000147, 2.8000000000000105, 1.7328125000000134, 1.681002331002326,
             1.816200466200459, 2.3671911421911345, 3.450815850815845, 5.183916083916084,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=1, delta=0.25,
        //     axis=-1, mode="interp", cval=0.0)
        {"even_derivative", 10, 3, 1, 0.25,
         N4M_PP_SAVGOL_INTERP, 0.0, {
             0.24242424242423105, 0.6515151515151453, 0.9696969696969675, 1.1969696969696977,
             1.3333333333333357, 2.894036519036521, -1.6588966588966545, 0.8190559440559428,
             -0.11344211344211136, 0.01418026418026308, -0.6744852369852319, -0.13500388500389632,
             1.294483294483288, 3.1913364413364427, 5.555555555555569, 8.387140637140666,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="interp", cval=0.0)
        {"even_minimum_width", 10, 3, 0, 1.0,
         N4M_PP_SAVGOL_INTERP, 0.0, {
             0.6000000000000022, 0.7136363636363636, 0.9181818181818171, 1.1909090909090896,
             1.5090909090909084, 1.8499999999999996, 2.1909090909090914, 2.50909090909091,
             2.7818181818181826, 2.986363636363636,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="mirror", cval=0.0)
        {"even_mirror", 10, 3, 0, 1.0,
         N4M_PP_SAVGOL_MIRROR, 0.0, {
             0.8609374999999931, 0.5828125000000072, 1.4390625000000108, 1.0484375000000181,
             1.678125000000017, 2.4656250000000024, 1.987500000000021, 1.9468750000000061,
             2.0687500000000147, 2.8000000000000105, 1.7328125000000134, 2.687500000000008,
             2.1171875000000027, 2.8500000000000134, 2.7343750000000284, 2.7343749999999893,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="constant", cval=1.25)
        {"even_constant", 10, 3, 0, 1.0,
         N4M_PP_SAVGOL_CONSTANT, 1.25, {
             1.1671874999999994, 0.8109375000000103, 1.264062500000004, 1.0484375000000181,
             1.678125000000017, 2.4656250000000024, 1.987500000000021, 1.9468750000000061,
             2.0687500000000147, 2.8000000000000105, 1.7328125000000134, 2.534375000000013,
             2.401562499999998, 3.007812500000011, 3.151562500000013, 2.1265624999999906,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="nearest", cval=0.0)
        {"even_nearest", 10, 3, 0, 1.0,
         N4M_PP_SAVGOL_NEAREST, 0.0, {
             0.9609375000000026, 0.7500000000000139, 1.3015625000000075, 1.1140625000000206,
             1.678125000000017, 2.4656250000000024, 1.987500000000021, 1.9468750000000061,
             2.0687500000000147, 2.8000000000000105, 1.7328125000000134, 2.03125000000003,
             2.1140625000000237, 3.4750000000000423, 4.732812500000049, 5.001562500000031,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="wrap", cval=0.0)
        {"even_wrap", 10, 3, 0, 1.0,
         N4M_PP_SAVGOL_WRAP, 0.0, {
             2.1234374999999974, 1.2812500000000029, 1.632812500000002, 0.5453124999999992,
             1.678125000000017, 2.4656250000000024, 1.987500000000021, 1.9468750000000061,
             2.0687500000000147, 2.8000000000000105, 1.7328125000000134, 2.600000000000011,
             2.373437499999997, 3.084375000000004, 2.7781250000000144, 1.6515624999999943,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=0, delta=0.0,
        //     axis=-1, mode="interp", cval=0.0)
        {"zero_delta_smoothing", 10, 3, 0, 0.0,
         N4M_PP_SAVGOL_INTERP, 0.0, {
             0.6000000000000022, 0.7136363636363636, 0.9181818181818171, 1.1909090909090896,
             1.5090909090909084, 2.4656250000000024, 1.987500000000021, 1.9468750000000061,
             2.0687500000000147, 2.8000000000000105, 1.7328125000000134, 1.681002331002326,
             1.816200466200459, 2.3671911421911345, 3.450815850815845, 5.183916083916084,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=11, polyorder=3, deriv=0, delta=1.0,
        //     axis=-1, mode="interp", cval=0.0)
        {"odd_interp", 11, 3, 0, 1.0,
         N4M_PP_SAVGOL_INTERP, 0.0, {
             1.0489510489510474, 0.41433566433566105, 0.43181818181817677, 0.8916083916083842,
             1.5839160839160753, 2.298951048951052, 1.8141025641025799, 2.221445221445235,
             1.8846153846153932, 2.4959207459207504, 2.1853146853147076, 1.737762237762254,
             1.5891608391608565, 1.998251748251762, 3.2237762237762317, 5.52447552447552,
         }},
        // scipy.signal.savgol_filter(
        //     np.array([0.5,1.25,-0.75,3,2.5,-1,4.25,0,5.5,2,-2.25,6,1.5,3.75,-0.5,7], dtype=np.float64),
        //     window_length=10, polyorder=3, deriv=4, delta=1.0,
        //     axis=-1, mode="interp", cval=0.0)
        {"derivative_above_polyorder", 10, 3, 4, 1.0,
         N4M_PP_SAVGOL_INTERP, 0.0, {
             0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0,
         }},
    };
    for (const auto& c : cases) {
        n4m_pp_savgol_handle_t* handle = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(
            &handle, c.window, c.degree, c.deriv, c.delta, c.mode, c.cval) == N4M_OK);
        std::vector<double> source(input.begin(), input.begin() + static_cast<std::vector<double>::difference_type>(c.expected.size()));
        std::vector<double> actual(source.size(), -12345.0);
        const auto width = static_cast<std::int64_t>(source.size());
        N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_transform(
            handle, make_rowmajor_view(source.data(), 1, width),
            make_rowmajor_view(actual.data(), 1, width)) == N4M_OK);
        assert_close_with(actual, c.expected, c.name, 1e-9, 1e-10);
        // The shared kernel also stages in-place even-window calls correctly.
        auto view = make_rowmajor_view(source.data(), 1, width);
        N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_transform(
            handle, view, view) == N4M_OK);
        assert_close_with(source, c.expected, c.name, 1e-9, 1e-10);
        n4m_transform_savitzky_golay_destroy(handle);
    }
    // SciPy 1.17.1's deriv=1, delta=0.0 generating call raises
    // ZeroDivisionError. The C ABI expresses that invalid spacing as a status.
    for (int deriv : {1, 4}) {
        n4m_pp_savgol_handle_t* handle = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(
            &handle, 10, 3, deriv, 0.0, N4M_PP_SAVGOL_INTERP, 0.0)
            == N4M_ERR_INVALID_ARGUMENT);
        N4M_TEST_REQUIRE(handle == nullptr);
    }
}

/* A flat row comes back exactly, and its derivatives are 0. A rounding of 1e-16 at the
 * edges would reach values above 20 in a step such as SNV. */
void test_savgol_flat_rows() {
    for (const auto mode : {N4M_PP_SAVGOL_INTERP, N4M_PP_SAVGOL_MIRROR, N4M_PP_SAVGOL_NEAREST,
                            N4M_PP_SAVGOL_WRAP, N4M_PP_SAVGOL_CONSTANT}) {
        for (int deriv : {0, 1, 2}) {
            n4m_pp_savgol_handle_t* handle = nullptr;
            N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(&handle, 11, 3, deriv, 0.5, mode, 0.1) == N4M_OK);
            constexpr std::int64_t rows = 4, cols = 200;
            const double level[rows] = {0.1, 3.3, 65535.7, 0.0};
            std::vector<double> x(rows * cols), y(x.size(), -1.0);
            for (std::int64_t i = 0; i < rows * cols; ++i) x[static_cast<std::size_t>(i)] = level[i / cols];
            N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_transform(
                handle, make_rowmajor_view(x.data(), rows, cols), make_rowmajor_view(y.data(), rows, cols)) == N4M_OK);
            /* Constant padding keeps only the row equal to its value outside (0.1). */
            const std::int64_t flat = mode == N4M_PP_SAVGOL_CONSTANT ? 1 : rows;
            for (std::int64_t i = 0; i < flat * cols; ++i)
                N4M_TEST_REQUIRE(y[static_cast<std::size_t>(i)] == (deriv == 0 ? level[i / cols] : 0.0));
            if (mode == N4M_PP_SAVGOL_CONSTANT && deriv == 0) N4M_TEST_REQUIRE(y[cols] < 3.0);
            n4m_transform_savitzky_golay_destroy(handle);
        }
    }
}

void test_derivatives_flat_rows() {
    constexpr std::int64_t rows = 3, cols = 40;
    const double level[rows] = {0.1, 3.3, 65535.7};
    std::vector<double> x(rows * cols);
    for (std::int64_t i = 0; i < rows * cols; ++i) x[static_cast<std::size_t>(i)] = level[i / cols];
    const auto is_zero = [&](auto transform, const auto* handle) {
        std::vector<double> y(x.size(), -1.0);
        N4M_TEST_REQUIRE(transform(handle, make_rowmajor_view(x.data(), rows, cols),
                                   make_rowmajor_view(y.data(), rows, cols)) == N4M_OK);
        for (const double value : y) N4M_TEST_REQUIRE(value == 0.0);
    };
    for (int edge_order : {1, 2}) {
        n4m_pp_first_derivative_handle_t* first = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_first_derivative_create(&first, 0.3, edge_order) == N4M_OK);
        is_zero(n4m_transform_first_derivative_transform, first);
        n4m_transform_first_derivative_destroy(first);
        n4m_pp_second_derivative_handle_t* second = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_second_derivative_create(&second, 0.3, edge_order) == N4M_OK);
        is_zero(n4m_transform_second_derivative_transform, second);
        n4m_transform_second_derivative_destroy(second);
    }
    for (int order : {1, 2}) {
        n4m_pp_norris_williams_handle_t* gap = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_norris_williams_create(&gap, 5, 7, order, 0.3) == N4M_OK);
        is_zero(n4m_transform_norris_williams_transform, gap);
        n4m_transform_norris_williams_destroy(gap);
    }
}

void test_first_derivative_smoke() {
    double X[5] = {0.0, 1.0, 4.0, 9.0, 16.0};  /* x^2 sampled */
    double Y[5] = {0};
    n4m_pp_first_derivative_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_first_derivative_create(&h, /*delta=*/1.0,
                                                      /*edge_order=*/2) ==
                     N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 5);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 5);
    N4M_TEST_REQUIRE(n4m_transform_first_derivative_transform(h, Xv, Yv) == N4M_OK);
    // Interior derivative of x^2 at integer points is 2x:
    // Y[1] = (4 - 0) / 2 = 2; Y[2] = (9 - 1) / 2 = 4; Y[3] = (16 - 4) / 2 = 6.
    N4M_TEST_REQUIRE(std::fabs(Y[1] - 2.0) < 1e-12);
    N4M_TEST_REQUIRE(std::fabs(Y[2] - 4.0) < 1e-12);
    N4M_TEST_REQUIRE(std::fabs(Y[3] - 6.0) < 1e-12);
    n4m_transform_first_derivative_destroy(h);
}

void test_second_derivative_smoke() {
    double X[7] = {0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0};  /* x^2 */
    double Y[7] = {0};
    n4m_pp_second_derivative_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_second_derivative_create(&h, /*delta=*/1.0,
                                                       /*edge_order=*/2) ==
                     N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 7);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 7);
    N4M_TEST_REQUIRE(n4m_transform_second_derivative_transform(h, Xv, Yv) == N4M_OK);
    // d^2/dx^2 (x^2) = 2 — the second derivative is exactly 2 everywhere
    // for the interior of a parabola sampled on the integers.
    N4M_TEST_REQUIRE(std::fabs(Y[3] - 2.0) < 1e-10);
    n4m_transform_second_derivative_destroy(h);
}

void test_norris_williams_smoke() {
    double X[7] = {1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0};
    double Y[7] = {0};
    n4m_pp_norris_williams_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_norris_williams_create(&h, /*segment=*/3,
                                                     /*gap=*/1,
                                                     /*derivative_order=*/1,
                                                     /*delta=*/1.0) ==
                     N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 7);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 7);
    N4M_TEST_REQUIRE(n4m_transform_norris_williams_transform(h, Xv, Yv) == N4M_OK);
    // Smoke check: the gap-1 derivative produces a sequence centred around
    // the local slope of the input (positive and increasing in this case).
    N4M_TEST_REQUIRE(Y[3] > 0.0);
    N4M_TEST_REQUIRE(Y[5] > Y[1]);
    n4m_transform_norris_williams_destroy(h);
    n4m_transform_norris_williams_destroy(nullptr);
}

void test_gaussian_smoke() {
    double X[7] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
    double Y[7] = {0};
    n4m_pp_gaussian_handle_t* h = nullptr;
    N4M_TEST_REQUIRE(n4m_transform_gaussian_create(&h, /*sigma=*/1.0, /*order=*/0,
                                              N4M_PP_GAUSSIAN_REFLECT, 0.0,
                                              4.0) == N4M_OK);
    n4m_matrix_view_t Xv = make_rowmajor_view(X, 1, 7);
    n4m_matrix_view_t Yv = make_rowmajor_view(Y, 1, 7);
    N4M_TEST_REQUIRE(n4m_transform_gaussian_transform(h, Xv, Yv) == N4M_OK);
    // Gaussian smoothing of a perfect ramp should leave the centre nearly
    // unchanged.
    N4M_TEST_REQUIRE(std::fabs(Y[3] - 4.0) < 1e-10);
    n4m_transform_gaussian_destroy(h);
}

// ---------------------------------------------------------------------------
// Parity tests — load fixtures and run every case.
// ---------------------------------------------------------------------------

n4m_pp_savgol_mode_t savgol_mode_from_string(const std::string& m) {
    if (m == "mirror")   return N4M_PP_SAVGOL_MIRROR;
    if (m == "constant") return N4M_PP_SAVGOL_CONSTANT;
    if (m == "nearest")  return N4M_PP_SAVGOL_NEAREST;
    if (m == "wrap")     return N4M_PP_SAVGOL_WRAP;
    if (m == "interp")   return N4M_PP_SAVGOL_INTERP;
    throw std::runtime_error("savgol: unknown mode " + m);
}

n4m_pp_gaussian_mode_t gaussian_mode_from_string(const std::string& m) {
    if (m == "reflect")  return N4M_PP_GAUSSIAN_REFLECT;
    if (m == "constant") return N4M_PP_GAUSSIAN_CONSTANT;
    if (m == "nearest")  return N4M_PP_GAUSSIAN_NEAREST;
    if (m == "mirror")   return N4M_PP_GAUSSIAN_MIRROR;
    if (m == "wrap")     return N4M_PP_GAUSSIAN_WRAP;
    throw std::runtime_error("gaussian: unknown mode " + m);
}

void verify_savgol_parity() {
    ParityFixture fx = load_fixture("savgol_v1.json");
    for (const auto& c : fx.cases) {
        const int w = static_cast<int>(
            params_get_int(c.params_json, "window_length", 11));
        const int p = static_cast<int>(
            params_get_int(c.params_json, "polyorder", 3));
        const int d = static_cast<int>(
            params_get_int(c.params_json, "deriv", 0));
        const double delta = params_get_double(c.params_json, "delta", 1.0);
        const std::string m = params_get_string(c.params_json, "mode",
                                                  "mirror");
        const double cv = params_get_double(c.params_json, "cval", 0.0);

        n4m_pp_savgol_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_create(&h, w, p, d, delta,
                                                savgol_mode_from_string(m),
                                                cv) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(), fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_savitzky_golay_transform(h, Xv, Yv) == N4M_OK);
        // SG: SVD-based scipy lstsq vs our Vandermonde-QR may diverge by a
        // few ULPs on the coefficient computation, then amplified by the
        // convolution sum.  1e-9 abs / 1e-10 rel gives us a comfortable
        // margin while still catching algorithmic bugs.
        assert_close_with(out, c.expected_output, "savgol/" + c.name,
                           1e-9, 1e-10);
        n4m_transform_savitzky_golay_destroy(h);
    }
}

void verify_first_derivative_parity() {
    ParityFixture fx = load_fixture("first_derivative_v1.json");
    for (const auto& c : fx.cases) {
        const double delta = params_get_double(c.params_json, "delta", 1.0);
        const int edge = static_cast<int>(
            params_get_int(c.params_json, "edge_order", 2));
        n4m_pp_first_derivative_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_first_derivative_create(&h, delta, edge) ==
                         N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(), fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_first_derivative_transform(h, Xv, Yv) ==
                         N4M_OK);
        // Pure arithmetic — byte-exact tolerance.
        assert_close_with(out, c.expected_output,
                           "first_derivative/" + c.name, 1e-12, 1e-13);
        n4m_transform_first_derivative_destroy(h);
    }
}

void verify_second_derivative_parity() {
    ParityFixture fx = load_fixture("second_derivative_v1.json");
    for (const auto& c : fx.cases) {
        const double delta = params_get_double(c.params_json, "delta", 1.0);
        const int edge = static_cast<int>(
            params_get_int(c.params_json, "edge_order", 2));
        n4m_pp_second_derivative_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_second_derivative_create(&h, delta, edge) ==
                         N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(), fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_second_derivative_transform(h, Xv, Yv) ==
                         N4M_OK);
        assert_close_with(out, c.expected_output,
                           "second_derivative/" + c.name, 1e-12, 1e-13);
        n4m_transform_second_derivative_destroy(h);
    }
}

void verify_norris_williams_parity() {
    ParityFixture fx = load_fixture("norris_williams_v1.json");
    for (const auto& c : fx.cases) {
        const int seg = static_cast<int>(
            params_get_int(c.params_json, "segment", 5));
        const int gap = static_cast<int>(
            params_get_int(c.params_json, "gap", 5));
        const int d = static_cast<int>(
            params_get_int(c.params_json, "derivative_order", 1));
        const double delta = params_get_double(c.params_json, "delta", 1.0);
        n4m_pp_norris_williams_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_norris_williams_create(&h, seg, gap, d,
                                                         delta) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(), fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_norris_williams_transform(h, Xv, Yv) ==
                         N4M_OK);
        // Pure arithmetic — tight tolerance.
        assert_close_with(out, c.expected_output,
                           "norris_williams/" + c.name, 1e-12, 1e-13);
        n4m_transform_norris_williams_destroy(h);
    }
}

void verify_gaussian_parity() {
    ParityFixture fx = load_fixture("gaussian_v1.json");
    for (const auto& c : fx.cases) {
        const double sigma = params_get_double(c.params_json, "sigma", 1.0);
        const int order = static_cast<int>(
            params_get_int(c.params_json, "order", 0));
        const std::string m = params_get_string(c.params_json, "mode",
                                                  "reflect");
        const double cv = params_get_double(c.params_json, "cval", 0.0);
        const double tr = params_get_double(c.params_json, "truncate", 4.0);
        n4m_pp_gaussian_handle_t* h = nullptr;
        N4M_TEST_REQUIRE(n4m_transform_gaussian_create(&h, sigma, order,
                                                  gaussian_mode_from_string(m),
                                                  cv, tr) == N4M_OK);
        std::vector<double> in = fx.input;
        std::vector<double> out(in.size(), 0.0);
        n4m_matrix_view_t Xv = make_rowmajor_view(in.data(), fx.rows, fx.cols);
        n4m_matrix_view_t Yv = make_rowmajor_view(out.data(), fx.rows, fx.cols);
        N4M_TEST_REQUIRE(n4m_transform_gaussian_transform(h, Xv, Yv) == N4M_OK);
        // Gaussian: kernel sum + convolution differ by a couple of ULPs vs
        // scipy's correlate1d (which may use FFT for larger kernels).  We
        // keep the same tolerance as SG.
        assert_close_with(out, c.expected_output,
                           "gaussian/" + c.name, 1e-9, 1e-10);
        n4m_transform_gaussian_destroy(h);
    }
}

}  // namespace

void register_preprocessing_smoothing_tests(n4m_testing::Runner& r);
void register_preprocessing_smoothing_tests(n4m_testing::Runner& r) {
    r.run("pp_savgol_smoke",                test_savgol_smoke);
    r.run("pp_savgol_parity",               verify_savgol_parity);
    r.run("pp_savgol_literal_contract",     test_savgol_literal_contract);
    r.run("pp_savgol_flat_rows",            test_savgol_flat_rows);
    r.run("pp_derivatives_flat_rows",       test_derivatives_flat_rows);
    r.run("pp_first_derivative_smoke",      test_first_derivative_smoke);
    r.run("pp_first_derivative_parity",     verify_first_derivative_parity);
    r.run("pp_second_derivative_smoke",     test_second_derivative_smoke);
    r.run("pp_second_derivative_parity",    verify_second_derivative_parity);
    r.run("pp_norris_williams_smoke",       test_norris_williams_smoke);
    r.run("pp_norris_williams_parity",      verify_norris_williams_parity);
    r.run("pp_gaussian_smoke",              test_gaussian_smoke);
    r.run("pp_gaussian_parity",             verify_gaussian_parity);
}
