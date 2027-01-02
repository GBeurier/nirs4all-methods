// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Direct (closed-form) multi-output Ridge regression. See ridge.hpp.

#include "core/ridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "core/common/dense.h"
#include "core/common/linalg.h"
#include "core/common/svd.h"
#include "core/common/matrix_view.hpp"
#include "core/common/column_stats.hpp"

namespace n4m::core {

namespace {

// Copy a (rows x cols) row-major matrix out of a (possibly strided) view,
// rejecting NaN/Inf. Mirrors the convention in extra_pls.cpp / ecr.cpp.
[[nodiscard]] n4m_status_t copy_matrix(Context& ctx, const n4m_matrix_view_t& V,
                                       const char* name,
                                       std::vector<double>& out,
                                       std::size_t& rows, std::size_t& cols) {
    if (validate_nonnull_view(V) != N4M_OK ||
        (V.dtype != N4M_DTYPE_F64 && V.dtype != N4M_DTYPE_F32)) {
        ctx.set_errorf("%s must be a finite row-major F64/F32 matrix", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    rows = static_cast<std::size_t>(V.rows);
    cols = static_cast<std::size_t>(V.cols);
    out.resize(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        copy_row(V, r, out.data() + r * cols);
        if (!all_finite(out.data() + r * cols, cols)) {
            ctx.set_errorf("%s contains NaN or Inf", name);
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

using detail::column_means;
using detail::column_scales;

void apply_column_scale(std::vector<double>& mat, std::size_t rows,
                        std::size_t cols, const std::vector<double>& scales) {
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) mat[r * cols + c] /= scales[c];
    }
}

[[nodiscard]] double sum_of_squares(const std::vector<double>& X) {
    std::array<double, 8> sums{};
    std::size_t i = 0;
    for (; i + sums.size() <= X.size(); i += sums.size()) {
        for (std::size_t k = 0; k < sums.size(); ++k) sums[k] += X[i + k] * X[i + k];
    }
    double squares = std::accumulate(sums.begin(), sums.end(), 0.0);
    for (; i < X.size(); ++i) squares += X[i] * X[i];
    return squares;
}

// X'X, or XX' for the dual: the upper triangle only.
[[nodiscard]] n4m_status_t gram_product(const std::vector<double>& X, std::size_t n, std::size_t p,
                                        bool dual, std::vector<double>& product) {
    const auto rows = static_cast<std::int64_t>(n);
    const auto cols = static_cast<std::int64_t>(p);
    const n4m_strided_t plain{X.data(), cols, 1};
    const n4m_strided_t transposed{X.data(), 1, cols};
    const std::int64_t order = dual ? rows : cols;
    product.assign(static_cast<std::size_t>(order) * static_cast<std::size_t>(order), 0.0);
    return n4m_multiply_add(order, order, dual ? cols : rows, 1.0, dual ? plain : transposed,
                            dual ? transposed : plain, product.data(), order, N4M_UPPER);
}

// At zero penalty, centered one-hot columns and other valid designs need not
// be full rank. Reuse the native compact SVD to obtain the minimum-norm least-
// squares solution; never form X'X, which squares its condition number.
[[nodiscard]] n4m_status_t solve_zero_penalty_svd(
    const std::vector<double>& X, const std::vector<double>& Y,
    std::size_t n, std::size_t p, std::size_t q, std::vector<double>& B) {
    const std::size_t k = std::min(n, p);
    std::vector<double> work = X;
    std::vector<double> U(n * k), S(k), Vt(k * p);
    const n4m_status_t st = n4m_svd_compact(
        work.data(), static_cast<std::int64_t>(n), static_cast<std::int64_t>(p),
        U.data(), S.data(), Vt.data());
    if (st != N4M_OK) return st;
    // The relative rank cutoff matches the conventional dense least-squares
    // criterion. An all-zero matrix has rank zero and leaves B exactly zero.
    if (!std::isfinite(S[0]) || S[0] < 0.0) return N4M_ERR_NUMERICAL_FAILURE;
    const double cutoff = (std::numeric_limits<double>::epsilon() *
                           static_cast<double>(std::max(n, p))) * S[0];
    for (std::size_t j = 0; j < k; ++j) {
        if (!std::isfinite(S[j]) || S[j] < 0.0) return N4M_ERR_NUMERICAL_FAILURE;
        if (S[j] <= cutoff) continue;
        for (std::size_t t = 0; t < q; ++t) {
            double projection = 0.0;
            for (std::size_t r = 0; r < n; ++r)
                projection += U[r * k + j] * Y[r * q + t];
            projection /= S[j];
            for (std::size_t c = 0; c < p; ++c)
                B[c * q + t] += Vt[j * p + c] * projection;
        }
    }
    for (double value : B)
        if (!std::isfinite(value)) return N4M_ERR_NUMERICAL_FAILURE;
    return N4M_OK;
}

}  // namespace

n4m_status_t ridge_from_product(const std::vector<double>& X, const std::vector<double>& Y,
                                std::size_t n, std::size_t p, std::size_t q, double lambda,
                                double squares, bool dual, std::vector<double> factor,
                                std::vector<double>& B) {
    // Condition number of the penalised system, from above, less one.
    const double condition = squares / lambda;
    if (!(condition <= 1e13)) return N4M_ERR_NUMERICAL_FAILURE;
    const auto rows = static_cast<std::int64_t>(n);
    const auto cols = static_cast<std::int64_t>(p);
    const auto targets = static_cast<std::int64_t>(q);
    const std::int64_t order = dual ? rows : cols;
    const n4m_strided_t plain{X.data(), cols, 1};
    const n4m_strided_t transposed{X.data(), 1, cols};
    // out += sign * X in, and out = X' in (all destinations start at zero).
    const auto add_x = [&](double sign, const std::vector<double>& in, std::vector<double>& out) {
        return n4m_multiply_add(rows, targets, cols, sign, plain, {in.data(), targets, 1},
                                out.data(), targets, N4M_WHOLE);
    };
    const auto add_xt = [&](const std::vector<double>& in, std::vector<double>& out) {
        if (targets == 1) {
            n4m_multiply_transposed_vector(X.data(), rows, cols, cols, in.data(), out.data());
            return N4M_OK;
        }
        return n4m_multiply_add(cols, targets, rows, 1.0, transposed, {in.data(), targets, 1},
                                out.data(), targets, N4M_WHOLE);
    };

    const auto size = static_cast<std::size_t>(order);
    for (std::size_t i = 0; i < size; ++i) factor[i * size + i] += lambda;
    n4m_status_t st = n4m_cholesky(factor.data(), order);
    if (st != N4M_OK) return st;

    // Each step divides the error by about 1e16 / condition.
    const int steps = condition <= 1e6 ? 1 : 2;
    std::vector<double> solution(size * q, 0.0), product(p * q);
    for (int step = 0; step <= steps; ++step) {
        std::vector<double> residual = Y;
        if (dual) {
            if (step > 0) {
                std::fill(product.begin(), product.end(), 0.0);
                st = add_xt(solution, product);
                if (st == N4M_OK) st = add_x(-1.0, product, residual);
            }
        } else {
            if (step > 0) st = add_x(-1.0, solution, residual);
            std::vector<double> gradient(p * q, 0.0);
            if (st == N4M_OK) st = add_xt(residual, gradient);
            residual = std::move(gradient);
        }
        if (st != N4M_OK) return st;
        for (std::size_t i = 0; i < residual.size(); ++i) residual[i] -= lambda * solution[i];
        st = n4m_cholesky_solve(factor.data(), order, residual.data(), targets);
        if (st != N4M_OK) return st;
        for (std::size_t i = 0; i < residual.size(); ++i) solution[i] += residual[i];
    }
    if (!dual) {
        B = std::move(solution);
        return N4M_OK;
    }
    B.assign(p * q, 0.0);
    return add_xt(solution, B);
}

n4m_status_t fit_ridge(Context& ctx, const Config& cfg,
                       const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                       double lambda, RidgeSolver solver, bool fit_intercept,
                       RidgeResult& out, std::vector<double>* product) {
    if (!std::isfinite(lambda) || lambda < 0.0) {
        ctx.set_errorf("ridge lambda must be finite and >= 0 (got %g)", lambda);
        return N4M_ERR_INVALID_ARGUMENT;
    }

    std::vector<double> Xc, Yc;
    std::size_t n = 0, p = 0, ny = 0, q = 0;
    n4m_status_t st = copy_matrix(ctx, X, "X", Xc, n, p);
    if (st != N4M_OK) return st;
    st = copy_matrix(ctx, Y, "Y", Yc, ny, q);
    if (st != N4M_OK) return st;
    if (n == 0 || p == 0 || q == 0) {
        ctx.set_error("ridge requires non-empty X and Y");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (ny != n) {
        ctx.set_error("ridge: X and Y must have the same number of rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }

    // --- standardize ---------------------------------------------------------
    out.x_mean.assign(p, 0.0);
    out.y_mean.assign(q, 0.0);
    out.x_scale.assign(p, 1.0);
    const bool center = fit_intercept;  // centering is what makes the intercept
    if (center && cfg.center_x != 0) {
        column_means(Xc, n, p, out.x_mean);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < p; ++c) Xc[r * p + c] -= out.x_mean[c];
    }
    if (center && cfg.center_y != 0) {
        column_means(Yc, n, q, out.y_mean);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < q; ++c) Yc[r * q + c] -= out.y_mean[c];
    }
    if (cfg.scale_x != 0) {
        column_scales(Xc, n, p, out.x_mean, out.x_scale);
        apply_column_scale(Xc, n, p, out.x_scale);
    }

    // --- solver selection ----------------------------------------------------
    RidgeSolver chosen = solver;
    if (chosen == RidgeSolver::kAuto)
        chosen = (p > n) ? RidgeSolver::kDual : RidgeSolver::kPrimal;

    // Coefficients on the *scaled, centered* X. B is p x q row-major.
    std::vector<double> B(p * q, 0.0);
    const bool dual = chosen == RidgeSolver::kDual;
    std::vector<double> own;
    std::vector<double>& gram = product != nullptr ? *product : own;
    bool solved = false;
    const double squares = lambda > 0.0 ? sum_of_squares(Xc) : 0.0;
    if (lambda > 0.0 && squares <= 1e13 * lambda) {
        if (gram.empty()) {
            st = gram_product(Xc, n, p, dual, gram);
            if (st != N4M_OK) return st;
        }
        st = ridge_from_product(Xc, Yc, n, p, q, lambda, squares, dual, gram, B);
        if (st != N4M_OK && st != N4M_ERR_NUMERICAL_FAILURE) return st;
        solved = st == N4M_OK;
    }

    if (lambda == 0.0) {
        st = solve_zero_penalty_svd(Xc, Yc, n, p, q, B);
        if (st != N4M_OK) {
            ctx.set_error("ridge zero-penalty least-squares SVD failed");
            return st;
        }
    } else if (solved) {
        // Nothing more to do.
    } else if (!dual) {
        // Augmented QR: stack [Xc; sqrt(lambda) I_p] (rows n+p, cols p) and
        // [Yc; 0] per column, then least-squares solve. The normal equations
        // of this augmented system are exactly (Xc'Xc + lambda I) B = Xc'Yc.
        const std::size_t m = n + p;
        const double sl = std::sqrt(lambda);
        std::vector<double> Aug(m * p, 0.0);
        std::copy(Xc.begin(), Xc.end(), Aug.begin());
        for (std::size_t c = 0; c < p; ++c) Aug[(n + c) * p + c] = sl;

        std::vector<double> tau(p, 0.0);
        st = n4m_householder_qr(Aug.data(), static_cast<std::int64_t>(m),
                                static_cast<std::int64_t>(p), tau.data());
        if (st != N4M_OK) {
            ctx.set_error("ridge primal QR factorisation failed");
            return st;
        }
        std::vector<double> rhs(m, 0.0);
        std::vector<double> sol(p, 0.0);
        for (std::size_t t = 0; t < q; ++t) {
            for (std::size_t r = 0; r < n; ++r) rhs[r] = Yc[r * q + t];
            for (std::size_t r = n; r < m; ++r) rhs[r] = 0.0;
            st = n4m_apply_qt(Aug.data(), static_cast<std::int64_t>(m),
                              static_cast<std::int64_t>(p), tau.data(),
                              rhs.data());
            if (st != N4M_OK) return st;
            st = n4m_back_solve_R(Aug.data(), static_cast<std::int64_t>(m),
                                  static_cast<std::int64_t>(p), rhs.data(),
                                  sol.data());
            if (st != N4M_OK) {
                ctx.set_error("ridge primal back-substitution failed "
                              "(singular system; lambda=0 with rank-deficient X?)");
                return st;
            }
            for (std::size_t c = 0; c < p; ++c) B[c * q + t] = sol[c];
        }
    } else {
        // Dual: K = Xc Xc' (n x n), solve (K + lambda I_n) A = Yc, B = Xc' A.
        if (gram.empty()) {
            st = gram_product(Xc, n, p, true, gram);
            if (st != N4M_OK) return st;
        }
        std::vector<double> K = gram;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < i; ++j) K[i * n + j] = K[j * n + i];
        }
        for (std::size_t i = 0; i < n; ++i) K[i * n + i] += lambda;

        std::vector<double> A(n * q, 0.0);
        std::vector<double> tau(n, 0.0);
        std::vector<double> rhs(n, 0.0);
        std::vector<double> sol(n, 0.0);
        const auto order = static_cast<std::int64_t>(n);
        st = n4m_householder_qr(K.data(), order, order, tau.data());
        for (std::size_t t = 0; t < q && st == N4M_OK; ++t) {
            for (std::size_t i = 0; i < n; ++i) rhs[i] = Yc[i * q + t];
            st = n4m_apply_qt(K.data(), order, order, tau.data(), rhs.data());
            if (st == N4M_OK) st = n4m_back_solve_R(K.data(), order, order, rhs.data(), sol.data());
            for (std::size_t i = 0; i < n; ++i) A[i * q + t] = sol[i];
        }
        if (st != N4M_OK) {
            ctx.set_error("ridge dual solve failed "
                          "(singular K+lambda*I; lambda=0 with rank-deficient X?)");
            return st;
        }
        // B = Xc' A  -> B[c,t] = sum_i Xc[i,c] * A[i,t]
        for (std::size_t c = 0; c < p; ++c) {
            for (std::size_t t = 0; t < q; ++t) {
                double acc = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    acc += Xc[i * p + c] * A[i * q + t];
                B[c * q + t] = acc;
            }
        }
    }

    // --- de-scale coefficients back to the original X scale ------------------
    // B was fit on Xc/x_scale; B_orig[c,t] = B[c,t] / x_scale[c].
    if (cfg.scale_x != 0) {
        for (std::size_t c = 0; c < p; ++c) {
            const double inv = 1.0 / out.x_scale[c];
            for (std::size_t t = 0; t < q; ++t) B[c * q + t] *= inv;
        }
    }

    // --- intercept = y_mean - x_mean . B (penalty not applied to intercept) --
    out.intercept.assign(q, 0.0);
    if (fit_intercept) {
        for (std::size_t t = 0; t < q; ++t) {
            double acc = out.y_mean[t];
            for (std::size_t c = 0; c < p; ++c) acc -= out.x_mean[c] * B[c * q + t];
            out.intercept[t] = acc;
        }
    }

    out.coefficients = std::move(B);
    out.n_samples = static_cast<std::int64_t>(n);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.lambda = lambda;
    out.solver_used = chosen;

    // --- predictions on ORIGINAL X + intercept, and in-sample RMSE -----------
    out.predictions.resize(n * q);
    for (std::size_t i = 0; i < n * q; ++i) out.predictions[i] = out.intercept[i % q];
    const double* original = static_cast<const double*>(X.data);
    std::int64_t down = X.row_stride, across = X.col_stride;
    if (X.dtype != N4M_DTYPE_F64) {
        for (std::size_t i = 0; i < n; ++i) copy_row(X, i, Xc.data() + i * p);
        original = Xc.data();
        down = X.cols;
        across = 1;
    }
    st = n4m_multiply_add(X.rows, Y.cols, X.cols, 1.0, {original, down, across},
                          {out.coefficients.data(), Y.cols, 1}, out.predictions.data(), Y.cols,
                          N4M_WHOLE);
    if (st != N4M_OK) return st;
    double sumsq = 0.0;
    std::vector<double> truth(q);
    for (std::size_t i = 0; i < n; ++i) {
        copy_row(Y, i, truth.data());
        for (std::size_t t = 0; t < q; ++t) {
            const double d = truth[t] - out.predictions[i * q + t];
            sumsq += d * d;
        }
    }
    out.rmse = std::sqrt(sumsq / static_cast<double>(n * q));

    return N4M_OK;
}

}  // namespace n4m::core
