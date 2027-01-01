// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal-core unit tests for the shared dense linear-algebra helpers in
// core/common/linalg.c (Householder QR + Q^T apply + back-substitution).
// These functions are hidden in libn4m, so this TU is linked into
// n4m_internal_tests (static archive) rather than n4m_tests.
//
// Covered:
//   - A well-conditioned least-squares solve is correct (and is unchanged by
//     the cancellation-free ||v||^2 reformulation in n4m_householder_qr).
//   - A rank-deficient design (two identical columns) is flagged by
//     n4m_back_solve_R with N4M_ERR_NUMERICAL_FAILURE rather than silently
//     returning a garbage huge solution.
//   - A near-axis-aligned column (the case the cancellation-free reformulation
//     targets) factorises to an orthonormal Q to high accuracy.
//   - The factorisation by rows gives the bits of the textbook loops by columns.

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(N4M_USE_CUDA)
#  include <string>

#  include "core/cuda_dispatch.hpp"
#endif

extern "C" {
#include "core/common/dense.h"
#include "core/common/linalg.h"
#include "core/splitters/split_common.h"
}

int run_internal_linalg_tests();

namespace {

int g_linalg_failures = 0;

#define LIN_CHECK(cond)                                                       \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);     \
            ++g_linalg_failures;                                              \
        }                                                                     \
    } while (0)

// Solve a (rows x cols) least-squares problem A x ~= b via the shared QR
// helpers, leaving the caller to inspect the status. A and b are copied so the
// in-place factorisation does not clobber the originals.
n4m_status_t qr_lstsq(const std::vector<double>& A_in, int64_t rows,
                      int64_t cols, const std::vector<double>& b_in,
                      std::vector<double>* x_out) {
    std::vector<double> A = A_in;
    std::vector<double> b = b_in;
    std::vector<double> tau(static_cast<size_t>(cols), 0.0);
    n4m_status_t st = n4m_householder_qr(A.data(), rows, cols, tau.data());
    if (st != N4M_OK) return st;
    st = n4m_apply_qt(A.data(), rows, cols, tau.data(), b.data());
    if (st != N4M_OK) return st;
    x_out->assign(static_cast<size_t>(cols), 0.0);
    return n4m_back_solve_R(A.data(), rows, cols, b.data(), x_out->data());
}

#if defined(N4M_USE_CUDA)
n4m_status_t qr_square_multi(const std::vector<double>& A_in,
                             std::size_t n,
                             const std::vector<double>& B,
                             std::size_t q,
                             std::vector<double>* X_out) {
    std::vector<double> A = A_in;
    std::vector<double> tau(n, 0.0);
    n4m_status_t st = n4m_householder_qr(
        A.data(), static_cast<int64_t>(n), static_cast<int64_t>(n), tau.data());
    if (st != N4M_OK) return st;

    X_out->assign(n * q, 0.0);
    std::vector<double> rhs(n, 0.0);
    std::vector<double> sol(n, 0.0);
    for (std::size_t target = 0; target < q; ++target) {
        for (std::size_t i = 0; i < n; ++i) {
            rhs[i] = B[i * q + target];
        }
        st = n4m_apply_qt(A.data(), static_cast<int64_t>(n),
                          static_cast<int64_t>(n), tau.data(), rhs.data());
        if (st != N4M_OK) return st;
        st = n4m_back_solve_R(A.data(), static_cast<int64_t>(n),
                              static_cast<int64_t>(n), rhs.data(), sol.data());
        if (st != N4M_OK) return st;
        for (std::size_t i = 0; i < n; ++i) {
            (*X_out)[i * q + target] = sol[i];
        }
    }
    return N4M_OK;
}

void fill_moment_build_design(std::size_t n,
                              std::size_t p,
                              std::size_t q,
                              std::vector<double>& X,
                              std::vector<double>& Y) {
    X.assign(n * p, 0.0);
    Y.assign(n * q, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < p; ++col) {
            const double a = static_cast<double>((row + 1) * (col + 3));
            const double b = static_cast<double>((row + 5) * (col + 1));
            X[row * p + col] =
                0.2 * std::sin(0.017 * a) + 0.1 * std::cos(0.031 * b);
        }
        for (std::size_t target = 0; target < q; ++target) {
            const double phase = static_cast<double>((row + 7) * (target + 2));
            Y[row * q + target] =
                0.3 * std::sin(0.023 * phase) +
                0.05 * static_cast<double>(target + 1);
        }
    }
}

void reference_moments(const std::vector<double>& X,
                       const std::vector<double>& Y,
                       std::size_t n,
                       std::size_t p,
                       std::size_t q,
                       std::vector<double>& XtX,
                       std::vector<double>& XtY,
                       std::vector<double>& YtY) {
    XtX.assign(p * p, 0.0);
    XtY.assign(p * q, 0.0);
    YtY.assign(q * q, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            double sum = 0.0;
            for (std::size_t row = 0; row < n; ++row) {
                sum += X[row * p + i] * X[row * p + j];
            }
            XtX[i * p + j] = sum;
        }
        for (std::size_t target = 0; target < q; ++target) {
            double sum = 0.0;
            for (std::size_t row = 0; row < n; ++row) {
                sum += X[row * p + i] * Y[row * q + target];
            }
            XtY[i * q + target] = sum;
        }
    }
    for (std::size_t i = 0; i < q; ++i) {
        for (std::size_t j = 0; j < q; ++j) {
            double sum = 0.0;
            for (std::size_t row = 0; row < n; ++row) {
                sum += Y[row * q + i] * Y[row * q + j];
            }
            YtY[i * q + j] = sum;
        }
    }
}

void reference_gram(const std::vector<double>& X,
                    std::size_t n,
                    std::size_t p,
                    std::vector<double>& K) {
    K.assign(n * n, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            double sum = 0.0;
            for (std::size_t feature = 0; feature < p; ++feature) {
                sum += X[row * p + feature] * X[col * p + feature];
            }
            K[row * n + col] = sum;
        }
    }
}

double max_abs_diff(const std::vector<double>& lhs,
                    const std::vector<double>& rhs) {
    LIN_CHECK(lhs.size() == rhs.size());
    const std::size_t n = lhs.size() < rhs.size() ? lhs.size() : rhs.size();
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = std::fabs(lhs[i] - rhs[i]);
        if (diff > max_abs) max_abs = diff;
    }
    return max_abs;
}

#endif

// Well-conditioned overdetermined system with an exact solution:
//   x = [2, -1, 0.5]; b = A x exactly, so the least-squares fit recovers x.
void test_wellconditioned_solve() {
    const int64_t rows = 5;
    const int64_t cols = 3;
    // A row-major (5 x 3); deliberately well-spread columns.
    const std::vector<double> A = {
        1.0,  0.0,  2.0,
        0.0,  1.0,  3.0,
        1.0,  1.0, -1.0,
        2.0, -1.0,  0.0,
       -1.0,  2.0,  1.0,
    };
    const std::vector<double> x_true = {2.0, -1.0, 0.5};
    std::vector<double> b(static_cast<size_t>(rows), 0.0);
    for (int64_t i = 0; i < rows; ++i) {
        double s = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            s += A[static_cast<size_t>(i) * static_cast<size_t>(cols) +
                   static_cast<size_t>(j)] * x_true[static_cast<size_t>(j)];
        }
        b[static_cast<size_t>(i)] = s;
    }
    std::vector<double> x;
    n4m_status_t st = qr_lstsq(A, rows, cols, b, &x);
    LIN_CHECK(st == N4M_OK);
    if (st == N4M_OK) {
        for (int64_t j = 0; j < cols; ++j) {
            LIN_CHECK(std::fabs(x[static_cast<size_t>(j)] -
                                x_true[static_cast<size_t>(j)]) < 1e-12);
        }
    }
}

// Rank-deficient design: columns 0 and 2 are identical, so R has a
// (numerically) zero pivot. The back-substitution must flag this rather than
// return a garbage huge solution.
void test_rankdeficient_flagged() {
    const int64_t rows = 4;
    const int64_t cols = 3;
    const std::vector<double> A = {
        1.0,  0.5, 1.0,
        2.0, -1.0, 2.0,
       -1.0,  3.0, -1.0,
        0.5,  2.0, 0.5,
    };
    const std::vector<double> b = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> x;
    n4m_status_t st = qr_lstsq(A, rows, cols, b, &x);
    LIN_CHECK(st == N4M_ERR_NUMERICAL_FAILURE);
}

// Near-axis-aligned first column (Akk ~= sigma): the historical formula
// computed ||v||^2 = vk0^2 + (sigma^2 - Akk^2) where the parenthesised term is
// a catastrophic-cancellation difference of two near-equal numbers. The
// cancellation-free form keeps Q orthonormal to ~machine precision. We check
// orthonormality of the reconstructed Q columns (Q^T Q = I).
void test_near_axis_orthonormal() {
    const int64_t rows = 4;
    const int64_t cols = 2;
    // Column 0 is dominated by its first entry (near axis-aligned).
    const std::vector<double> A_in = {
        1.0e8, 1.0,
        1.0,   2.0,
        2.0,  -1.0,
       -1.0,   3.0,
    };
    std::vector<double> A = A_in;
    std::vector<double> tau(static_cast<size_t>(cols), 0.0);
    LIN_CHECK(n4m_householder_qr(A.data(), rows, cols, tau.data()) == N4M_OK);

    // Reconstruct the explicit Q columns by applying Q to the identity basis.
    // Q e_j = (apply each reflection in reverse order). We instead form Q^T's
    // action and reuse it: Q's columns q_j satisfy q_j = Q e_j, so we apply the
    // reflections to e_j in reverse. Simpler: build Q^T columns then check
    // orthonormality of the rows of Q^T (== columns of Q). We apply Q^T to each
    // standard basis vector, giving the rows of Q^T == columns of Q.
    std::vector<std::vector<double>> qcols(static_cast<size_t>(rows));
    for (int64_t j = 0; j < rows; ++j) {
        std::vector<double> e(static_cast<size_t>(rows), 0.0);
        e[static_cast<size_t>(j)] = 1.0;
        // Apply Q to e_j: reflections in reverse order H_{cols-1}...H_0.
        for (int64_t k = cols - 1; k >= 0; --k) {
            if (tau[static_cast<size_t>(k)] == 0.0) continue;
            double dot = e[static_cast<size_t>(k)];
            for (int64_t i = k + 1; i < rows; ++i) {
                dot += A[static_cast<size_t>(i) * static_cast<size_t>(cols) +
                         static_cast<size_t>(k)] * e[static_cast<size_t>(i)];
            }
            const double coef = tau[static_cast<size_t>(k)] * dot;
            e[static_cast<size_t>(k)] -= coef;
            for (int64_t i = k + 1; i < rows; ++i) {
                e[static_cast<size_t>(i)] -=
                    coef * A[static_cast<size_t>(i) * static_cast<size_t>(cols) +
                             static_cast<size_t>(k)];
            }
        }
        qcols[static_cast<size_t>(j)] = e;  // Q's column j (= Q e_j).
    }
    // Q is rows x rows orthogonal; check the first `cols` columns are
    // orthonormal: <q_a, q_b> == delta_ab to ~1e-12.
    for (int64_t a = 0; a < cols; ++a) {
        for (int64_t b = 0; b < cols; ++b) {
            double dot = 0.0;
            for (int64_t i = 0; i < rows; ++i) {
                dot += qcols[static_cast<size_t>(a)][static_cast<size_t>(i)] *
                       qcols[static_cast<size_t>(b)][static_cast<size_t>(i)];
            }
            const double expect = (a == b) ? 1.0 : 0.0;
            LIN_CHECK(std::fabs(dot - expect) < 1e-12);
        }
    }
}

// The textbook loops, one column after the other. The fixtures come from them.
void householder_by_columns(std::vector<double>& A, size_t rows, size_t cols,
                            std::vector<double>& tau) {
    for (size_t k = 0; k < cols; ++k) {
        double sigma = 0.0;
        for (size_t i = k; i < rows; ++i) sigma += A[i * cols + k] * A[i * cols + k];
        sigma = std::sqrt(sigma);
        const double akk = A[k * cols + k];
        const double alpha = akk >= 0.0 ? -sigma : sigma;
        tau[k] = 0.0;
        if (sigma == 0.0) continue;
        const double vk0 = akk - alpha;
        const double inverse = 1.0 / vk0;
        tau[k] = 2.0 / (-2.0 * alpha * vk0) * vk0 * vk0;
        A[k * cols + k] = alpha;
        for (size_t i = k + 1; i < rows; ++i) A[i * cols + k] *= inverse;
        for (size_t j = k + 1; j < cols; ++j) {
            double dot = A[k * cols + j];
            for (size_t i = k + 1; i < rows; ++i) dot += A[i * cols + k] * A[i * cols + j];
            const double coef = tau[k] * dot;
            A[k * cols + j] -= coef;
            for (size_t i = k + 1; i < rows; ++i) A[i * cols + j] -= coef * A[i * cols + k];
        }
    }
}

void test_rows_in_order_keep_the_bits() {
    const size_t shapes[][2] = {{1, 1}, {7, 1}, {5, 5}, {40, 13}, {130, 64}};
    std::uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (const auto& shape : shapes) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        std::vector<double> A(rows * cols);
        for (size_t i = 0; i < A.size(); ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            const double unit = static_cast<double>(s >> 11) / 9007199254740992.0;
            // Columns of very different sizes, and a column of zeros.
            A[i] = i % cols == 3 ? 0.0
                                 : (unit - 0.5) * std::pow(10.0, static_cast<double>(i % cols % 7));
        }
        std::vector<double> expected = A;
        std::vector<double> tau(cols, 7.0);
        std::vector<double> expected_tau(cols);
        householder_by_columns(expected, rows, cols, expected_tau);
        LIN_CHECK(n4m_householder_qr(A.data(), static_cast<int64_t>(rows),
                                     static_cast<int64_t>(cols), tau.data()) == N4M_OK);
        LIN_CHECK(std::memcmp(A.data(), expected.data(), A.size() * sizeof(double)) == 0);
        LIN_CHECK(std::memcmp(tau.data(), expected_tau.data(), cols * sizeof(double)) == 0);
    }
}

std::vector<double> random_values(std::int64_t count) {
    std::vector<double> out(static_cast<size_t>(count));
    std::uint64_t s = 99;
    for (double& value : out) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        value = static_cast<double>(s >> 32) / 4294967296.0 - 0.5;
    }
    return out;
}

// The blocked product has the bits of the plain loop, for every size around the
// tiles and blocks and for both directions of the operands.
void test_blocked_product_matches_the_plain_loop() {
    for (const std::int64_t m : {1, 4, 67, 130}) {
        for (const std::int64_t n : {1, 8, 13, 401}) {
            for (const std::int64_t depth : {1, 5, 300}) {
                for (const bool turned : {false, true}) {
                    const std::vector<double> A = random_values(m * depth);
                    const std::vector<double> B = random_values(n * depth);
                    const n4m_strided_t a = turned ? n4m_strided_t{A.data(), 1, m}
                                                   : n4m_strided_t{A.data(), depth, 1};
                    const n4m_strided_t b = turned ? n4m_strided_t{B.data(), 1, depth}
                                                   : n4m_strided_t{B.data(), n, 1};
                    const std::int64_t ldc = n + 3;
                    std::vector<double> expected = random_values(m * ldc);
                    std::vector<double> whole = expected;
                    std::vector<double> upper = expected;
                    for (std::int64_t i = 0; i < m; ++i) {
                        for (std::int64_t j = 0; j < n; ++j) {
                            for (std::int64_t k = 0; k < depth; ++k) {
                                expected[static_cast<size_t>(i * ldc + j)] -=
                                    a.data[i * a.down + k * a.across] *
                                    b.data[k * b.down + j * b.across];
                            }
                        }
                    }
                    LIN_CHECK(n4m_multiply_add(m, n, depth, -1.0, a, b, whole.data(), ldc,
                                               N4M_WHOLE) == N4M_OK);
                    LIN_CHECK(n4m_multiply_add(m, n, depth, -1.0, a, b, upper.data(), ldc,
                                               N4M_UPPER) == N4M_OK);
                    LIN_CHECK(whole == expected);
                    for (std::int64_t i = 0; i < m; ++i) {
                        for (std::int64_t j = i; j < n; ++j) {
                            const auto at = static_cast<size_t>(i * ldc + j);
                            LIN_CHECK(upper[at] == expected[at]);
                        }
                    }
                }
            }
        }
    }
}

void test_cholesky_solves_and_refuses() {
    const std::int64_t n = 150;
    const std::int64_t q = 2;
    const std::vector<double> X = random_values(n * n);
    std::vector<double> G(static_cast<size_t>(n * n), 0.0);
    LIN_CHECK(n4m_multiply_add(n, n, n, 1.0, {X.data(), 1, n}, {X.data(), n, 1}, G.data(), n,
                               N4M_WHOLE) == N4M_OK);
    for (std::int64_t i = 0; i < n; ++i) G[static_cast<size_t>(i * n + i)] += 1.0;
    const std::vector<double> expected = random_values(n * q);
    std::vector<double> B(static_cast<size_t>(n * q), 0.0);
    LIN_CHECK(n4m_multiply_add(n, q, n, 1.0, {G.data(), n, 1}, {expected.data(), q, 1}, B.data(),
                               q, N4M_WHOLE) == N4M_OK);
    std::vector<double> factor = G;
    LIN_CHECK(n4m_cholesky(factor.data(), n) == N4M_OK);
    LIN_CHECK(n4m_cholesky_solve(factor.data(), n, B.data(), q) == N4M_OK);
    for (size_t i = 0; i < B.size(); ++i) LIN_CHECK(std::fabs(B[i] - expected[i]) < 1e-12);

    G[static_cast<size_t>(100 * n + 100)] = -1.0;
    LIN_CHECK(n4m_cholesky(G.data(), n) == N4M_ERR_NUMERICAL_FAILURE);
}

// The chosen samples are those of the plain algorithm on the full matrix of
// distances. Rounded values give many equal distances.
void test_farthest_samples_match_the_full_matrix() {
    const int64_t cols = 3;
    std::uint64_t s = 12345;
    for (const int64_t n : {2, 9, 16, 61}) {
        std::vector<double> X(static_cast<size_t>(n * cols));
        for (double& value : X) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            value = static_cast<double>(s >> 61);
        }
        for (int32_t metric = 0; metric < 3; ++metric) {
            std::vector<double> D(static_cast<size_t>(n * n), 0.0);
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    if (i == j) continue;
                    const double* a = &X[static_cast<size_t>(i * cols)];
                    const double* b = &X[static_cast<size_t>(j * cols)];
                    double value = 0.0;
                    for (int64_t c = 0; c < cols; ++c) value += (a[c] - b[c]) * (a[c] - b[c]);
                    D[static_cast<size_t>(i * n + j)] =
                        metric == 0 ? std::sqrt(value) : n4m_split_pair_distance(a, b, cols, metric);
                }
            }
            const int64_t train = n - n / 4;
            std::vector<int64_t> expected = {0, 1};
            double largest = 0.0;
            for (int64_t k = 0; k < n * n; ++k) {
                if (D[static_cast<size_t>(k)] > largest) {
                    largest = D[static_cast<size_t>(k)];
                    expected = {k / n, k % n};
                }
            }
            while (static_cast<int64_t>(expected.size()) < train) {
                int64_t best = -1;
                double best_distance = -1.0;
                for (int64_t j = 0; j < n; ++j) {
                    double nearest = HUGE_VAL;
                    for (const int64_t i : expected) {
                        nearest = std::fmin(nearest, i == j ? -2.0 : D[static_cast<size_t>(i * n + j)]);
                    }
                    if (nearest > best_distance) {
                        best = j;
                        best_distance = nearest;
                    }
                }
                expected.push_back(best);
            }
            n4m_split_distances_t d;
            LIN_CHECK(n4m_split_distances_init(&d, X.data(), n, cols, metric, 0, nullptr, 0,
                                               N4M_SPLIT_X_ONLY) == N4M_OK);
            std::vector<int64_t> chosen(static_cast<size_t>(n));
            LIN_CHECK(n4m_split_max_min_selection(&d, train, chosen.data(),
                                                  chosen.data() + train) == N4M_OK);
            n4m_split_distances_free(&d);
            chosen.resize(static_cast<size_t>(train));
            LIN_CHECK(chosen == expected);
        }
    }
}

// CGS2 reorthogonalisation gate for the SIMPLS deflation basis. SIMPLS deflates
// the cross-covariance by projecting out an orthonormal basis V built, one
// component at a time, by Gram-Schmidt against the prior basis columns (see
// fit_pls_regression_simpls in model.cpp). A SINGLE classical Gram-Schmidt pass
// loses orthogonality on near-collinear designs as the component count grows;
// the production fix runs the projection twice (CGS2), which restores
// orthonormality to ~machine precision.
//
// We can't observe the internal basis_v through the model API, so this gate
// reproduces the exact deflation recurrence on a deliberately near-collinear
// loading sequence and demonstrates the numerical contract the production code
// relies on: single-pass CGS drifts (>1e-7) while CGS2 stays orthonormal
// (<1e-12). It locks in the rationale for the two-pass loop in model.cpp.
void test_simpls_cgs2_reorthogonalisation() {
    const int p = 50;       // feature dimension
    const int k = 30;       // components / basis columns
    const int latent = 4;   // true rank of the loading generator (collinear)

    // Deterministic LCG (no RNG dependency): map state -> [-1, 1).
    std::uint64_t s = 0x9E3779B97F4A7C15ULL;
    auto next = [&s]() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<double>(s >> 11) / 9007199254740992.0) * 2.0 - 1.0;
    };

    // A sequence of k raw loading vectors that is deliberately ill-conditioned:
    // each vector is a near-duplicate of a small set of `latent` base directions
    // plus a shrinking perturbation, so successive vectors are nearly parallel.
    // This is the classic regime where a single classical Gram-Schmidt pass
    // loses orthogonality (the residual after one projection still has a large
    // relative component along the existing basis).
    std::vector<double> basedir(static_cast<size_t>(latent * p));
    for (auto& b : basedir) b = next();
    std::vector<std::vector<double>> raw(static_cast<size_t>(k));
    for (int c = 0; c < k; ++c) {
        std::vector<double> col(static_cast<size_t>(p), 0.0);
        // Dominant near-parallel part: heavily weight one base direction so the
        // vectors cluster, with a geometrically shrinking off-direction so the
        // independent content of later components is tiny relative to the bulk.
        const int dom = c % latent;
        const double shrink = std::pow(1e-1, c);  // 1, 0.1, 0.01, ... -> ill-cond
        for (int f = 0; f < p; ++f) {
            col[static_cast<size_t>(f)] =
                basedir[static_cast<size_t>(dom * p + f)] +
                shrink * basedir[static_cast<size_t>(((c + 1) % latent) * p + f)] +
                1e-9 * next();
        }
        raw[static_cast<size_t>(c)] = col;
    }

    // Orthonormalise the raw loadings with `passes` Gram-Schmidt passes per
    // component (1 = single classical GS, 2 = CGS2), exactly mirroring the
    // production fit_pls_regression_simpls deflation, and report the worst
    // off-diagonal of V^T V.
    auto build_and_measure = [&](int passes) -> double {
        std::vector<std::vector<double>> V;
        for (int c = 0; c < k; ++c) {
            std::vector<double> v = raw[static_cast<size_t>(c)];
            for (int pass = 0; pass < passes; ++pass) {
                for (const auto& q : V) {
                    double proj = 0.0;
                    for (int f = 0; f < p; ++f) proj += q[static_cast<size_t>(f)] *
                                                        v[static_cast<size_t>(f)];
                    for (int f = 0; f < p; ++f) v[static_cast<size_t>(f)] -=
                        q[static_cast<size_t>(f)] * proj;
                }
            }
            double nrm = 0.0;
            for (int f = 0; f < p; ++f) nrm += v[static_cast<size_t>(f)] *
                                               v[static_cast<size_t>(f)];
            nrm = std::sqrt(nrm);
            if (nrm <= 1e-300) break;  // basis vanished (rank exhausted)
            for (int f = 0; f < p; ++f) v[static_cast<size_t>(f)] /= nrm;
            V.push_back(std::move(v));
        }
        double max_off = 0.0;
        for (size_t a = 0; a < V.size(); ++a) {
            for (size_t b = a + 1; b < V.size(); ++b) {
                double dot = 0.0;
                for (int f = 0; f < p; ++f) dot += V[a][static_cast<size_t>(f)] *
                                                   V[b][static_cast<size_t>(f)];
                if (std::fabs(dot) > max_off) max_off = std::fabs(dot);
            }
        }
        return max_off;
    };

    const double off_single = build_and_measure(1);
    const double off_double = build_and_measure(2);
    // Single-pass must visibly drift (the bug the audit flagged) and CGS2 must
    // restore orthonormality to ~machine precision. If single-pass did NOT drift
    // this design is not stressful enough to be a meaningful gate.
    LIN_CHECK(off_single > 1e-7);
    LIN_CHECK(off_double < 1e-12);
}

#if defined(N4M_USE_CUDA)
void test_cuda_build_moments_matches_host() {
    if (!n4m::cuda_dispatch::cuda_runtime_available()) {
        std::printf("[internal] CUDA moment build ... skipped (no GPU)\n");
        return;
    }

    constexpr std::size_t n = 96;
    constexpr std::size_t p = 160;
    constexpr std::size_t q = 3;
    constexpr double kBuildTol = 1e-8;

    std::vector<double> X;
    std::vector<double> Y;
    fill_moment_build_design(n, p, q, X, Y);

    std::vector<double> xtx_ref;
    std::vector<double> xty_ref;
    std::vector<double> yty_ref;
    reference_moments(X, Y, n, p, q, xtx_ref, xty_ref, yty_ref);

    std::vector<double> xtx_dev(p * p, 0.0);
    std::vector<double> xty_dev(p * q, 0.0);
    std::vector<double> yty_dev(q * q, 0.0);
    std::string err;
    int status = n4m::cuda_dispatch::build_moments_device(
        n, p, q, X.data(), Y.data(), xtx_dev.data(), xty_dev.data(),
        yty_dev.data(), &err);
    LIN_CHECK(status == 0);
    if (status != 0) return;

    LIN_CHECK(max_abs_diff(xtx_ref, xtx_dev) <= kBuildTol);
    LIN_CHECK(max_abs_diff(xty_ref, xty_dev) <= kBuildTol);
    LIN_CHECK(max_abs_diff(yty_ref, yty_dev) <= kBuildTol);

    std::vector<double> xtx_skip(p * p, 0.0);
    std::vector<double> xty_skip(p * q, 0.0);
    err.clear();
    status = n4m::cuda_dispatch::build_moments_device(
        n, p, q, X.data(), Y.data(), xtx_skip.data(), xty_skip.data(),
        nullptr, &err);
    LIN_CHECK(status == 0);
    if (status == 0) {
        LIN_CHECK(max_abs_diff(xtx_ref, xtx_skip) <= kBuildTol);
        LIN_CHECK(max_abs_diff(xty_ref, xty_skip) <= kBuildTol);
    }
}

void test_cuda_build_gram_matches_host() {
    if (!n4m::cuda_dispatch::cuda_runtime_available()) {
        std::printf("[internal] CUDA gram build ... skipped (no GPU)\n");
        return;
    }

    constexpr std::size_t n = 96;
    constexpr std::size_t p = 160;
    constexpr std::size_t q = 3;
    constexpr double kBuildTol = 1e-8;

    std::vector<double> X;
    std::vector<double> Y;
    fill_moment_build_design(n, p, q, X, Y);

    std::vector<double> k_ref;
    reference_gram(X, n, p, k_ref);

    std::vector<double> k_dev(n * n, 0.0);
    std::string err;
    const int status = n4m::cuda_dispatch::build_gram_device(
        n, p, X.data(), k_dev.data(), &err);
    LIN_CHECK(status == 0);
    if (status == 0) {
        LIN_CHECK(max_abs_diff(k_ref, k_dev) <= kBuildTol);
    }
}

void test_cuda_spd_solve_matches_qr() {
    if (!n4m::cuda_dispatch::cuda_runtime_available()) {
        std::printf("[internal] CUDA SPD solve ... skipped (no GPU)\n");
        return;
    }

    constexpr std::size_t n = 64;
    constexpr std::size_t q = 3;
    constexpr double kSpdTol = 1e-8;

    std::vector<double> G(n * n, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            const double a = static_cast<double>((row + 1) * (col + 3));
            const double b = static_cast<double>((row + 5) * (col + 1));
            G[row * n + col] = 0.05 * (std::sin(0.17 * a) + std::cos(0.11 * b));
        }
    }

    std::vector<double> A(n * n, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += G[k * n + row] * G[k * n + col];
            }
            A[row * n + col] = sum / static_cast<double>(n);
        }
        A[row * n + row] += 1.0;
    }

    std::vector<double> B(n * q, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t target = 0; target < q; ++target) {
            const double phase = static_cast<double>((row + 1) * (target + 2));
            B[row * q + target] =
                0.25 * std::sin(0.13 * phase) + 0.1 * static_cast<double>(target + 1);
        }
    }

    std::vector<double> X_ref;
    LIN_CHECK(qr_square_multi(A, n, B, q, &X_ref) == N4M_OK);

    std::vector<double> X_dev(n * q, 0.0);
    std::string err;
    const int spd_status =
        n4m::cuda_dispatch::spd_solve(n, q, A.data(), B.data(), X_dev.data(), &err);
    LIN_CHECK(spd_status == 0);
    if (spd_status == 0 && X_ref.size() == X_dev.size()) {
        double max_abs = 0.0;
        for (std::size_t i = 0; i < X_ref.size(); ++i) {
            const double diff = std::fabs(X_ref[i] - X_dev[i]);
            if (diff > max_abs) max_abs = diff;
        }
        LIN_CHECK(max_abs <= kSpdTol);
    }

    std::vector<double> A_singular(n * n, 0.0);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        A_singular[i * n + i] = 1.0;
    }
    std::vector<double> X_singular(n * q, 0.0);
    err.clear();
    LIN_CHECK(n4m::cuda_dispatch::spd_solve(
                  n, q, A_singular.data(), B.data(), X_singular.data(), &err) == 1);
}

void test_cuda_prepared_dual_ridge_matches_spd_solve() {
    if (!n4m::cuda_dispatch::cuda_runtime_available()) {
        std::printf("[internal] CUDA prepared dual Ridge ... skipped (no GPU)\n");
        return;
    }

    constexpr std::size_t n = 64;
    constexpr std::size_t q = 3;
    constexpr double kSpdTol = 1e-8;

    std::vector<double> G(n * n, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            const double a = static_cast<double>((row + 2) * (col + 5));
            const double b = static_cast<double>((row + 7) * (col + 3));
            G[row * n + col] =
                0.05 * (std::sin(0.19 * a) + std::cos(0.07 * b));
        }
    }

    std::vector<double> K(n * n, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += G[k * n + row] * G[k * n + col];
            }
            K[row * n + col] = sum / static_cast<double>(n);
        }
    }

    std::vector<double> B(n * q, 0.0);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t target = 0; target < q; ++target) {
            const double phase = static_cast<double>((row + 3) * (target + 1));
            B[row * q + target] =
                0.2 * std::sin(0.17 * phase) +
                0.05 * static_cast<double>(target + 1);
        }
    }

    std::string err;
    n4m::cuda_dispatch::PreparedDualRidge* h =
        n4m::cuda_dispatch::prepare_dual_ridge(
            n, q, K.data(), B.data(), &err);
    LIN_CHECK(h != nullptr);
    if (h == nullptr) {
        return;
    }

    const double lambdas[] = {1e-3, 0.1, 1.0, 10.0};
    for (double lambda : lambdas) {
        std::vector<double> Klambda = K;
        for (std::size_t i = 0; i < n; ++i) {
            Klambda[i * n + i] += lambda;
        }
        std::vector<double> X_ref(n * q, 0.0);
        err.clear();
        LIN_CHECK(n4m::cuda_dispatch::spd_solve(
                      n, q, Klambda.data(), B.data(), X_ref.data(), &err) == 0);

        std::vector<double> X_dev(n * q, 0.0);
        err.clear();
        LIN_CHECK(n4m::cuda_dispatch::dual_ridge_solve(
                      h, lambda, X_dev.data(), &err) == 0);

        double max_abs = 0.0;
        for (std::size_t i = 0; i < X_ref.size(); ++i) {
            const double diff = std::fabs(X_ref[i] - X_dev[i]);
            if (diff > max_abs) max_abs = diff;
        }
        LIN_CHECK(max_abs <= kSpdTol);
    }
    n4m::cuda_dispatch::destroy_dual_ridge(h);

    std::vector<double> K_singular(n * n, 0.0);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        K_singular[i * n + i] = 1.0;
    }
    n4m::cuda_dispatch::PreparedDualRidge* h_singular =
        n4m::cuda_dispatch::prepare_dual_ridge(
            n, q, K_singular.data(), B.data(), &err);
    LIN_CHECK(h_singular != nullptr);
    if (h_singular != nullptr) {
        std::vector<double> X_singular(n * q, 0.0);
        err.clear();
        LIN_CHECK(n4m::cuda_dispatch::dual_ridge_solve(
                      h_singular, 0.0, X_singular.data(), &err) == 1);
        n4m::cuda_dispatch::destroy_dual_ridge(h_singular);
    }
}

#endif

}  // namespace

// Entry point invoked from the n4m_internal_tests main (test_internal_rng_choice.cpp).
int run_internal_linalg_tests() {
    g_linalg_failures = 0;
    test_wellconditioned_solve();
    test_rankdeficient_flagged();
    test_near_axis_orthonormal();
    test_rows_in_order_keep_the_bits();
    test_blocked_product_matches_the_plain_loop();
    test_cholesky_solves_and_refuses();
    test_farthest_samples_match_the_full_matrix();
    test_simpls_cgs2_reorthogonalisation();
#if defined(N4M_USE_CUDA)
    test_cuda_build_moments_matches_host();
    test_cuda_build_gram_matches_host();
    test_cuda_spd_solve_matches_qr();
    test_cuda_prepared_dual_ridge_matches_spd_solve();
#endif
    if (g_linalg_failures == 0) {
        std::printf("[internal] linalg QR/back-solve ... ok\n");
    } else {
        std::printf("[internal] linalg QR/back-solve ... %d failure(s)\n",
                    g_linalg_failures);
    }
    return g_linalg_failures;
}
