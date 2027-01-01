// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/component_count.hpp"
#include "core/multiblock_extensions.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "core/common/centring.hpp"
#include "core/common/double_double.hpp"
#include "core/common/linalg.h"
#include "core/common/matrix_view.hpp"
#include "core/common/svd.h"
#include "core/method_result.hpp"
#include "core/model.hpp"

namespace n4m::core {

namespace {

constexpr double kEps = 1e-12;

[[maybe_unused]] inline std::size_t idx(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

[[nodiscard]] n4m_status_t copy_matrix(::n4m::core::Context& ctx,
                                        const n4m_matrix_view_t& V,
                                        const char* name,
                                        std::vector<double>& out) {
    if (validate_nonnull_view(V) != N4M_OK || V.dtype != N4M_DTYPE_F64) {
        ctx.set_errorf("%s must be a finite F64 row-major matrix", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::size_t rows = static_cast<std::size_t>(V.rows);
    const std::size_t cols = static_cast<std::size_t>(V.cols);
    out.assign(rows * cols, 0.0);
    const auto* data = static_cast<const double*>(V.data);
    if (data == nullptr) {
        if (rows > 0 && cols > 0) {
            ctx.set_errorf("%s has null data", name);
            return N4M_ERR_NULL_POINTER;
        }
        return N4M_OK;
    }
    const std::size_t rs = static_cast<std::size_t>(V.row_stride);
    const std::size_t cs = static_cast<std::size_t>(V.col_stride);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double v = data[r * rs + c * cs];
            if (!std::isfinite(v)) {
                ctx.set_errorf("%s contains NaN or Inf", name);
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[r * cols + c] = v;
        }
    }
    return N4M_OK;
}

void column_means(const std::vector<double>& mat, std::size_t rows,
                  std::size_t cols, std::vector<double>& means) {
    means.assign(cols, 0.0);
    if (rows == 0) return;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            means[c] += mat[r * cols + c];
        }
    }
    const double inv = 1.0 / static_cast<double>(rows);
    for (std::size_t c = 0; c < cols; ++c) means[c] *= inv;
}

void subtract_means(std::vector<double>& mat, std::size_t rows,
                    std::size_t cols, const std::vector<double>& means) {
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            mat[r * cols + c] -= means[c];
        }
    }
}

// A column that is constant up to rounding (as in `guarded_scale`) holds no signal. Alone in
// its block, its rounding errors would pass limits that are relative to the block.
void clear_constant_columns(std::vector<double>& centred, std::size_t rows,
                            const std::vector<double>& means) {
    const std::size_t cols = means.size();
    for (std::size_t c = 0; c < cols; ++c) {
        double ss = 0.0;
        for (std::size_t r = 0; r < rows; ++r) ss += centred[r * cols + c] * centred[r * cols + c];
        const double rounding = static_cast<double>(rows) *
                                std::numeric_limits<double>::epsilon() * std::fabs(means[c]);
        if (ss > static_cast<double>(rows) * rounding * rounding) continue;
        for (std::size_t r = 0; r < rows; ++r) centred[r * cols + c] = 0.0;
    }
}

double squared_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double value : v) s += value * value;
    return s;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

[[nodiscard]] bool dominant_direction(const std::vector<double>& M,
                                       std::size_t rows, std::size_t cols,
                                       std::vector<double>& out, double floor = 1e-6);

// Standard NIPALS PLS1: returns weights W (p × k), x-scores T (n × k),
// x-loadings P (p × k), regression coefficients (p × q) computed in
// centered space. Y must be (n × q). Operates on already-centered xk/yk;
// the caller restores intercepts. An X'Y not larger than `floor`, its rounding error,
// gives null components, and so does a score with a sum of squares below `score_floor`.
[[nodiscard]] n4m_status_t nipals_pls(std::vector<double>& xk,
                                       std::vector<double>& yk,
                                       std::size_t n, std::size_t p,
                                       std::size_t q, std::size_t k,
                                       std::vector<double>& W,
                                       std::vector<double>& T,
                                       std::vector<double>& P,
                                       std::vector<double>& Q,
                                       std::vector<double>& B, double floor = 1e-6,
                                       double score_floor = kEps) {
    W.assign(p * k, 0.0);
    T.assign(n * k, 0.0);
    P.assign(p * k, 0.0);
    Q.assign(q * k, 0.0);
    B.assign(k, 0.0);
    std::vector<double> w(p, 0.0);
    std::vector<double> t(n, 0.0);
    std::vector<double> p_load(p, 0.0);
    std::vector<double> q_load(q, 0.0);

    std::vector<double> S(p * q, 0.0);
    for (std::size_t comp = 0; comp < k; ++comp) {
        // The converged NIPALS PLS2 weight is the leading left singular vector
        // of X'Y (multiblock::sopls computes it exactly). Signed as the first
        // NIPALS step from the first response, w ~ X'y1; one response needs no
        // iteration.
        std::fill(S.begin(), S.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) {
                const double x = xk[i * p + f];
                for (std::size_t target = 0; target < q; ++target) {
                    S[f * q + target] += x * yk[i * q + target];
                }
            }
        }
        if (!dominant_direction(S, p, q, w, floor)) {
            std::fill(w.begin(), w.end(), 0.0);
        } else {
            double first = 0.0;
            for (std::size_t f = 0; f < p; ++f) first += w[f] * S[f * q];
            if (first < 0.0) {
                for (double& v : w) v = -v;
            }
        }
        // t = X w
        std::fill(t.begin(), t.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) {
                t[i] += xk[i * p + f] * w[f];
            }
        }
        // c = Y' t / (t.t), u = Y c / (c.c)
        std::vector<double> u(n, 0.0);
        const double tt = squared_norm(t);
        std::fill(q_load.begin(), q_load.end(), 0.0);
        if (tt > 0.0 && tt >= score_floor) {
            for (std::size_t target = 0; target < q; ++target) {
                for (std::size_t i = 0; i < n; ++i) {
                    q_load[target] += yk[i * q + target] * t[i];
                }
                q_load[target] /= tt;
            }
            const double cc = squared_norm(q_load);
            if (cc > 0.0) {
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t target = 0; target < q; ++target) {
                        u[i] += yk[i * q + target] * q_load[target];
                    }
                    u[i] /= cc;
                }
            }
        }

        // p_load = X' t / (t.t)
        const double tt2 = squared_norm(t);
        if (!(tt2 > 0.0) || tt2 < score_floor) {
            for (std::size_t f = 0; f < p; ++f) {
                W[f * k + comp] = w[f];
            }
            continue;
        }
        std::fill(p_load.begin(), p_load.end(), 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t i = 0; i < n; ++i) {
                p_load[f] += xk[i * p + f] * t[i];
            }
            p_load[f] /= tt2;
        }
        // b = u' t / (t.t)
        double ut = 0.0;
        for (std::size_t i = 0; i < n; ++i) ut += u[i] * t[i];
        const double b = ut / tt2;

        for (std::size_t f = 0; f < p; ++f) W[f * k + comp] = w[f];
        for (std::size_t i = 0; i < n; ++i) T[i * k + comp] = t[i];
        for (std::size_t f = 0; f < p; ++f) P[f * k + comp] = p_load[f];
        for (std::size_t target = 0; target < q; ++target)
            Q[target * k + comp] = q_load[target];
        B[comp] = b;

        // Deflate xk and yk
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) {
                xk[i * p + f] -= t[i] * p_load[f];
            }
            for (std::size_t target = 0; target < q; ++target) {
                yk[i * q + target] -= b * t[i] * q_load[target];
            }
        }
    }
    return N4M_OK;
}

// Compute coefficients = W (P' W)^{-1} diag(B) Q' for NIPALS results.
// Inputs are p × k, k × k, k, q × k. Output is p × q row-major; `rotation`,
// when given, receives R = W (P' W)^{-1} (p × k), so that T = X R.
void coefficients_from_nipals(const std::vector<double>& W,
                              const std::vector<double>& P,
                              const std::vector<double>& Q_load,
                              const std::vector<double>& B,
                              std::size_t p, std::size_t q, std::size_t k,
                              std::vector<double>& coefficients,
                              std::vector<double>* rotation = nullptr) {
    // Compute P' W (k × k)
    std::vector<double> pw(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += P[f * k + i] * W[f * k + j];
            }
            pw[i * k + j] = s;
        }
    }
    // Invert pw via Gauss-Jordan elimination (k is small).
    std::vector<double> inv(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) inv[i * k + i] = 1.0;
    std::vector<double> a = pw;
    for (std::size_t col = 0; col < k; ++col) {
        // Pivot
        std::size_t pivot = col;
        double pivot_val = std::fabs(a[col * k + col]);
        for (std::size_t r = col + 1; r < k; ++r) {
            const double v = std::fabs(a[r * k + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < k; ++c) {
                std::swap(a[col * k + c], a[pivot * k + c]);
                std::swap(inv[col * k + c], inv[pivot * k + c]);
            }
        }
        const double diag = a[col * k + col];
        for (std::size_t c = 0; c < k; ++c) {
            a[col * k + c] /= diag;
            inv[col * k + c] /= diag;
        }
        for (std::size_t r = 0; r < k; ++r) {
            if (r == col) continue;
            const double factor = a[r * k + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < k; ++c) {
                a[r * k + c] -= factor * a[col * k + c];
                inv[r * k + c] -= factor * inv[col * k + c];
            }
        }
    }
    // R = W * inv(P' W) (p × k)
    std::vector<double> R(p * k, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                s += W[f * k + i] * inv[i * k + j];
            }
            R[f * k + j] = s;
        }
    }
    // coefficients[f, t] = sum_j R[f, j] * B[j] * Q[t, j]
    coefficients.assign(p * q, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t t = 0; t < q; ++t) {
            double s = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                s += R[f * k + j] * B[j] * Q_load[t * k + j];
            }
            coefficients[f * q + t] = s;
        }
    }
    if (rotation != nullptr) *rotation = std::move(R);
}

// ---------- OmicsPLS::o2m helpers ---------------------------------------

// General row-major matmul: C (m × n) = A (m × k) @ B (k × n).
void matmul(const std::vector<double>& A, const std::vector<double>& B,
            std::size_t m, std::size_t k, std::size_t n,
            std::vector<double>& C) {
    C.assign(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t l = 0; l < k; ++l) {
            const double a = A[i * k + l];
            if (a == 0.0) continue;
            for (std::size_t j = 0; j < n; ++j) {
                C[i * n + j] += a * B[l * n + j];
            }
        }
    }
}

// matmul_NT: C (m × n) = A (m × k) @ B^T (k × n). B is stored as (n × k).
void matmul_NT(const std::vector<double>& A, const std::vector<double>& B,
               std::size_t m, std::size_t k, std::size_t n,
               std::vector<double>& C) {
    C.assign(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t l = 0; l < k; ++l) {
            const double a = A[i * k + l];
            if (a == 0.0) continue;
            for (std::size_t j = 0; j < n; ++j) {
                C[i * n + j] += a * B[j * k + l];   // B^T[l, j] = B[j, l]
            }
        }
    }
}

// Copy the leading `k` columns of a (rows × full_k) row-major matrix into
// `out` shaped (rows × k).
void copy_leading_cols(const std::vector<double>& src, std::size_t rows,
                       std::size_t full_k, std::size_t k,
                       std::vector<double>& out) {
    out.assign(rows * k, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < k; ++c) {
            out[r * k + c] = src[r * full_k + c];
        }
    }
}

// Transpose helper: B (cols × rows) = A^T where A is (rows × cols).
void transpose(const std::vector<double>& A, std::size_t rows,
               std::size_t cols, std::vector<double>& B) {
    B.assign(cols * rows, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            B[c * rows + r] = A[r * cols + c];
        }
    }
}

// Fit the uncentered joint-SVD O2PLS formulation used by OmicsPLS, with
// direct score regressions and explicit residual-subspace coordinates.
// Store the predictor as one (p × q) coefficient matrix G.
//
// Sign convention: the W and C blocks come from SVD of (Y^T X). The predict
// formula `(I - W_Yosc P_Yosc.T) W B_T C^T` is invariant under column-wise
// sign flips of W, C, and W_Yosc, so the LAPACK-vs-n4m_svd_compact sign
// difference is benign.
[[nodiscard]] n4m_status_t o2m_coefficients(
    ::n4m::core::Context& ctx,
    const std::vector<double>& X_in, const std::vector<double>& Y_in,
    std::size_t n, std::size_t p, std::size_t q,
    std::size_t n_pred, std::size_t nx, std::size_t ny,
    std::vector<double>& coefficients) {
    // Working copies (mutated by orthogonal deflation).
    std::vector<double> X = X_in;
    std::vector<double> Y = Y_in;

    std::vector<double> W_Yosc;   // p × nx
    std::vector<double> P_Yosc;   // p × nx

    // Reusable SVD scratch.
    auto svd = [&ctx](const std::vector<double>& A_in,
                       std::size_t rows, std::size_t cols,
                       std::vector<double>& U_out, std::vector<double>& S_out,
                       std::vector<double>& Vt_out) -> n4m_status_t {
        if (rows == 0 || cols == 0) {
            ctx.set_error("o2pls: empty matrix in SVD");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> work = A_in;
        const std::size_t k = std::min(rows, cols);
        U_out.assign(rows * k, 0.0);
        S_out.assign(k, 0.0);
        Vt_out.assign(k * cols, 0.0);
        const n4m_status_t st = n4m_svd_compact(work.data(),
            static_cast<std::int64_t>(rows),
            static_cast<std::int64_t>(cols),
            U_out.data(), S_out.data(), Vt_out.data());
        if (st != N4M_OK) ctx.set_error("o2pls: SVD failed");
        return st;
    };
    auto has_rank = [](const std::vector<double>& values, std::size_t dimension,
                       std::size_t requested) {
        const double cutoff = std::numeric_limits<double>::epsilon() *
            static_cast<double>(dimension) * values.front();
        return requested <= values.size() && values[requested - 1] > cutoff;
    };

    // Solve score regressions on their design matrices directly. Forming
    // the Gram matrix squares the condition number and its absolute pivot
    // threshold depends on the units used for either input block.
    auto solve_scores = [&svd, &has_rank, &ctx, n](const std::vector<double>& scores,
                            std::size_t score_cols, const std::vector<double>& target,
                            std::size_t target_cols, std::vector<double>& solution) {
        std::vector<double> U, S, Vt;
        const n4m_status_t st = svd(scores, n, score_cols, U, S, Vt);
        if (st != N4M_OK) return st;
        const auto rank = S.size();
        if (!has_rank(S, std::max(n, score_cols), score_cols)) {
            ctx.set_error("o2pls: score regression is rank deficient");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        solution.assign(score_cols * target_cols, 0.0);
        std::vector<double> projection(target_cols);
        for (std::size_t j = 0; j < rank; ++j) {
            std::fill(projection.begin(), projection.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t t = 0; t < target_cols; ++t) {
                    projection[t] += U[i * rank + j] * target[i * target_cols + t];
                }
            }
            for (std::size_t i = 0; i < score_cols; ++i) {
                for (std::size_t t = 0; t < target_cols; ++t) {
                    solution[i * target_cols + t] += Vt[j * score_cols + i] * (projection[t] / S[j]);
                }
            }
        }
        return N4M_OK;
    };

    // Factor the predictive basis and work in its orthogonal complement.
    // Subtracting X W W^T from X before computing the covariance loses the
    // residual when the block already lies close to the predictive subspace.
    auto residual_weights = [&ctx, &svd, &has_rank, n](const std::vector<double>& block,
                                std::size_t cols, const std::vector<double>& basis,
                                std::size_t predictive_cols, std::size_t count,
                                std::vector<double>& weights) {
        const auto residual_cols = cols - predictive_cols;

        std::vector<double> qr = basis;
        std::vector<double> tau(predictive_cols);
        const auto qr_rows = static_cast<std::int64_t>(cols);
        const auto qr_cols = static_cast<std::int64_t>(predictive_cols);
        n4m_status_t st = n4m_householder_qr(qr.data(), qr_rows, qr_cols, tau.data());
        if (st != N4M_OK) return st;

        std::vector<double> scores;
        matmul(block, basis, n, cols, predictive_cols, scores);
        std::vector<double> covariance(residual_cols * predictive_cols, 0.0);
        std::vector<double> row(cols);
        for (std::size_t i = 0; i < n; ++i) {
            std::copy_n(block.data() + i * cols, cols, row.data());
            st = n4m_apply_qt(qr.data(), qr_rows, qr_cols, tau.data(), row.data());
            if (st != N4M_OK) return st;
            for (std::size_t j = 0; j < residual_cols; ++j) {
                for (std::size_t k = 0; k < predictive_cols; ++k) {
                    covariance[j * predictive_cols + k] +=
                        row[predictive_cols + j] * scores[i * predictive_cols + k];
                }
            }
        }

        std::vector<double> U, S, Vt;
        st = svd(covariance, residual_cols, predictive_cols, U, S, Vt);
        if (st != N4M_OK) return st;
        if (!has_rank(S, std::max(residual_cols, predictive_cols), count)) {
            ctx.set_error("o2pls: residual covariance has insufficient rank");
            return N4M_ERR_NUMERICAL_FAILURE;
        }

        weights.assign(cols * count, 0.0);
        for (std::size_t c = 0; c < count; ++c) {
            std::fill_n(row.data(), predictive_cols, 0.0);
            for (std::size_t i = 0; i < residual_cols; ++i) {
                row[predictive_cols + i] = U[i * S.size() + c];
            }
            // Apply Q to lift the reduced direction into the original block.
            for (std::size_t k = predictive_cols; k-- > 0;) {
                double dot = row[k];
                for (std::size_t i = k + 1; i < cols; ++i) {
                    dot += qr[i * predictive_cols + k] * row[i];
                }
                const double factor = tau[k] * dot;
                row[k] -= factor;
                for (std::size_t i = k + 1; i < cols; ++i) {
                    row[i] -= factor * qr[i * predictive_cols + k];
                }
            }
            for (std::size_t i = 0; i < cols; ++i) weights[i * count + c] = row[i];
        }
        return N4M_OK;
    };

    // The joint SVD takes n2 directions of each block, and the orthogonal
    // components of a block come from its remaining dimensions.
    const std::size_t n2 = n_pred + std::max(nx, ny);
    if (n2 + ny > q || n2 + nx > p) {
        const bool targets = n2 + ny > q;
        const auto ull = [](std::size_t v) { return static_cast<unsigned long long>(v); };
        ctx.set_errorf("O2PLS with n_predictive=%llu, n_x_orthogonal=%llu and "
                       "n_y_orthogonal=%llu needs at least %llu %s, the data has %llu",
                       ull(n_pred), ull(nx), ull(ny), ull(targets ? n2 + ny : n2 + nx),
                       targets ? "targets" : "features", ull(targets ? q : p));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_pred > n) {
        ctx.set_error("o2pls: predictive count exceeds score dimensions");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    // Step 1: orthogonal-component removal using the bootstrap SVD.
    // SVD(Y^T X) with n2 = n_pred + max(nx, ny).
    std::vector<double> C_full;          // q × n2
    std::vector<double> W_full;          // p × n2
    if (nx + ny > 0) {
        // Build Y^T X (q × p).
        std::vector<double> YtX(q * p, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t r = 0; r < q; ++r) {
                const double yir = Y[i * q + r];
                if (yir == 0.0) continue;
                for (std::size_t c = 0; c < p; ++c) {
                    YtX[r * p + c] += yir * X[i * p + c];
                }
            }
        }
        std::vector<double> U_svd, S_svd, Vt_svd;
        n4m_status_t st = svd(YtX, q, p, U_svd, S_svd, Vt_svd);
        if (st != N4M_OK) return st;
        if (!has_rank(S_svd, std::max(p, q), n2)) {
            ctx.set_error("o2pls: bootstrap covariance has insufficient rank");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        // C = U_svd[:, :n2]   (q × n2)
        const std::size_t k_full = std::min(q, p);
        copy_leading_cols(U_svd, q, k_full, n2, C_full);
        // W = Vt_svd^T[:, :n2]  (p × n2)
        // Vt_svd is (k_full × p); transpose then take leading n2 cols.
        std::vector<double> V_full;     // p × k_full
        transpose(Vt_svd, k_full, p, V_full);
        copy_leading_cols(V_full, p, k_full, n2, W_full);

        if (nx > 0) {
            st = residual_weights(X, p, W_full, n2, nx, W_Yosc);
            if (st != N4M_OK) return st;
            // T_Yosc = X W_Yosc  (n × nx)
            std::vector<double> T_Yosc;
            matmul(X, W_Yosc, n, p, nx, T_Yosc);
            std::vector<double> regression;
            st = solve_scores(T_Yosc, nx, X, p, regression);
            if (st != N4M_OK) return st;
            transpose(regression, nx, p, P_Yosc);
            // X = X - T_Yosc P_Yosc^T
            std::vector<double> def;
            matmul_NT(T_Yosc, P_Yosc, n, nx, p, def);
            for (std::size_t i = 0; i < n * p; ++i) X[i] -= def[i];
        }

        if (ny > 0) {
            std::vector<double> C_Xosc;
            st = residual_weights(Y, q, C_full, n2, ny, C_Xosc);
            if (st != N4M_OK) return st;
            std::vector<double> U_Xosc;
            matmul(Y, C_Xosc, n, q, ny, U_Xosc);
            std::vector<double> regression;
            st = solve_scores(U_Xosc, ny, Y, q, regression);
            if (st != N4M_OK) return st;
            std::vector<double> P_Xosc;
            transpose(regression, ny, q, P_Xosc);
            std::vector<double> def;
            matmul_NT(U_Xosc, P_Xosc, n, ny, q, def);
            for (std::size_t i = 0; i < n * q; ++i) Y[i] -= def[i];
        }
    }

    // Step 2: final SVD on the deflated (Y^T X), keep the first n_pred
    // components.
    std::vector<double> YtX_final(q * p, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t r = 0; r < q; ++r) {
            const double yir = Y[i * q + r];
            if (yir == 0.0) continue;
            for (std::size_t c = 0; c < p; ++c) {
                YtX_final[r * p + c] += yir * X[i * p + c];
            }
        }
    }
    std::vector<double> U_fin, S_fin, Vt_fin;
    n4m_status_t st = svd(YtX_final, q, p, U_fin, S_fin, Vt_fin);
    if (st != N4M_OK) return st;
    if (!has_rank(S_fin, std::max(p, q), n_pred)) {
        ctx.set_error("o2pls: predictive covariance has insufficient rank");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    const std::size_t k_fin = std::min(q, p);
    std::vector<double> C(q * n_pred);          // q × n_pred
    copy_leading_cols(U_fin, q, k_fin, n_pred, C);
    std::vector<double> V_fin;                  // p × k_fin
    transpose(Vt_fin, k_fin, p, V_fin);
    std::vector<double> W(p * n_pred);          // p × n_pred
    copy_leading_cols(V_fin, p, k_fin, n_pred, W);

    // Tt = X W (deflated X)
    std::vector<double> Tt;
    matmul(X, W, n, p, n_pred, Tt);
    // U = Y C (deflated Y)
    std::vector<double> U;
    matmul(Y, C, n, q, n_pred, U);
    std::vector<double> B_T;
    st = solve_scores(Tt, n_pred, U, n_pred, B_T);
    if (st != N4M_OK) return st;

    // Build coefficient matrix G (p × q) so that the OmicsPLS prediction
    // for a new row X_new (raw, uncentered) is X_new @ G.
    //
    //   G = (I - W_Yosc P_Yosc^T) W B_T C^T
    //     = M W B_T C^T,  where M = (I - W_Yosc P_Yosc^T)  (p × p)
    //
    // We avoid materialising the (p × p) projector and instead compute
    // sequentially:
    //   WBT  = W @ B_T        (p × n_pred)
    //   tmp  = M @ WBT        (p × n_pred)  = WBT - W_Yosc @ (P_Yosc^T WBT)
    //   G    = tmp @ C^T      (p × q)
    std::vector<double> WBT;
    matmul(W, B_T, p, n_pred, n_pred, WBT);
    std::vector<double> tmp = WBT;
    if (nx > 0) {
        // P_Yosc^T WBT  (nx × n_pred)
        std::vector<double> PtWBT(nx * n_pred, 0.0);
        for (std::size_t r = 0; r < nx; ++r) {
            for (std::size_t c = 0; c < p; ++c) {
                const double prc = P_Yosc[c * nx + r];  // P_Yosc is (p × nx)
                if (prc == 0.0) continue;
                for (std::size_t j = 0; j < n_pred; ++j) {
                    PtWBT[r * n_pred + j] += prc * WBT[c * n_pred + j];
                }
            }
        }
        std::vector<double> sub;
        matmul(W_Yosc, PtWBT, p, nx, n_pred, sub);
        for (std::size_t i = 0; i < p * n_pred; ++i) tmp[i] -= sub[i];
    }
    matmul_NT(tmp, C, p, n_pred, q, coefficients);  // G = tmp @ C^T
    return N4M_OK;
}

// Dominant left singular direction of M (rows × cols); false when no column of M is
// larger than `floor`.
[[nodiscard]] bool dominant_direction(const std::vector<double>& M,
                                       std::size_t rows, std::size_t cols,
                                       std::vector<double>& out, double floor) {
    // The exact leading left singular vector of M (rows x cols), signed so
    // that it correlates positively with the column of largest norm (the
    // former power-iteration start). Multiblock and OmicsPLS compute it by
    // SVD; the former 64-step power iteration stopped 1e-8 away from it.
    out.assign(rows, 0.0);
    if (rows == 0 || cols == 0) return false;
    std::vector<double> col_norm(cols, 0.0);
    for (std::size_t c = 0; c < cols; ++c) {
        for (std::size_t r = 0; r < rows; ++r) {
            const double v = M[r * cols + c];
            col_norm[c] += v * v;
        }
    }
    std::size_t best_col = 0;
    for (std::size_t c = 1; c < cols; ++c) {
        if (col_norm[c] > col_norm[best_col]) best_col = c;
    }
    if (!(std::sqrt(col_norm[best_col]) > floor)) return false;
    // n4m_svd_compact needs a tall operand: decompose M or M'.
    const bool tall = rows >= cols;
    const std::size_t m = tall ? rows : cols;
    const std::size_t n = tall ? cols : rows;
    std::vector<double> work(m * n, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if (tall) work[r * cols + c] = M[r * cols + c];
            else work[c * rows + r] = M[r * cols + c];
        }
    }
    std::vector<double> U(m * n, 0.0), S(n, 0.0), Vt(n * n, 0.0);
    if (n4m_svd_compact(work.data(), static_cast<std::int64_t>(m), static_cast<std::int64_t>(n),
                        U.data(), S.data(), Vt.data()) != N4M_OK) {
        return false;
    }
    std::size_t lead = 0;
    for (std::size_t k = 1; k < n; ++k) {
        if (S[k] > S[lead]) lead = k;
    }
    if (!(S[lead] > 0.0)) return false;
    for (std::size_t r = 0; r < rows; ++r) {
        out[r] = tall ? U[r * n + lead] : Vt[lead * n + r];
    }
    double norm = std::sqrt(squared_norm(out));
    if (norm < kEps) return false;
    double orient = 0.0;
    for (std::size_t r = 0; r < rows; ++r) orient += out[r] * M[r * cols + best_col];
    if (orient < 0.0) norm = -norm;
    for (double& v : out) v /= norm;
    return true;
}

// Thin SVD of a row-major m x n matrix: U (m x k), S (k), V (n x k) with
// k = min(m, n), through n4m_svd_compact on the tall orientation.
[[nodiscard]] bool thin_svd(const std::vector<double>& A, std::size_t m,
                            std::size_t n, std::vector<double>& U,
                            std::vector<double>& S, std::vector<double>& V) {
    const bool tall = m >= n;
    const std::size_t rows = tall ? m : n;
    const std::size_t k = tall ? n : m;
    std::vector<double> work(rows * k, 0.0);
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            if (tall) work[r * n + c] = A[r * n + c];
            else work[c * m + r] = A[r * n + c];
        }
    }
    std::vector<double> Uw(rows * k, 0.0), Vt(k * k, 0.0);
    S.assign(k, 0.0);
    if (n4m_svd_compact(work.data(), static_cast<std::int64_t>(rows),
                        static_cast<std::int64_t>(k), Uw.data(), S.data(),
                        Vt.data()) != N4M_OK) {
        return false;
    }
    // A = Uw S Vt (tall) or A' = Uw S Vt, i.e. A = Vt' S Uw' (wide).
    U.assign(m * k, 0.0);
    V.assign(n * k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        for (std::size_t r = 0; r < rows; ++r) {
            if (tall) U[r * k + j] = Uw[r * k + j];
            else V[r * k + j] = Uw[r * k + j];
        }
        for (std::size_t r = 0; r < k; ++r) {
            if (tall) V[r * k + j] = Vt[j * k + r];
            else U[r * k + j] = Vt[j * k + r];
        }
    }
    return true;
}

// Columns of the thin SVD above the numerical rank max(m, n) eps s_max.
std::size_t svd_rank(const std::vector<double>& S, std::size_t m, std::size_t n) {
    double s_max = 0.0;
    for (double v : S) s_max = std::max(s_max, v);
    const double cutoff = std::numeric_limits<double>::epsilon() *
                          static_cast<double>(std::max(m, n)) * s_max;
    std::size_t rank = 0;
    for (double v : S) rank += (v > cutoff) ? 1u : 0u;
    return rank;
}

// ROSA canonical candidate weight for several responses (multiblock::rosa,
// canonical = TRUE; canonical PLS of Indahl, Liland and Naes 2009): with
// W0 = Xb' Y and Z = Xb W0, a is the first canonical coefficient vector of
// Z against Y and w = W0 a / ||W0 a||.
[[nodiscard]] bool canonical_direction(const std::vector<double>& Xb,
                                       std::size_t n, std::size_t pb,
                                       const std::vector<double>& Y,
                                       std::size_t q,
                                       const std::vector<double>& W0,
                                       std::vector<double>& w) {
    std::vector<double> Z(n * q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < pb; ++f) {
            const double x = Xb[i * pb + f];
            for (std::size_t c = 0; c < q; ++c) Z[i * q + c] += x * W0[f * q + c];
        }
    }
    std::vector<double> Uz, Sz, Vz, Uy, Sy, Vy;
    if (!thin_svd(Z, n, q, Uz, Sz, Vz) || !thin_svd(Y, n, q, Uy, Sy, Vy)) return false;
    const std::size_t k = std::min(n, q);
    const std::size_t rz = svd_rank(Sz, n, q);
    const std::size_t ry = svd_rank(Sy, n, q);
    if (rz == 0 || ry == 0) return false;
    // Canonical correlations of the two column spaces: SVD of Uz_r' Uy_r.
    std::vector<double> M(rz * ry, 0.0);
    for (std::size_t a = 0; a < rz; ++a) {
        for (std::size_t b = 0; b < ry; ++b) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += Uz[i * k + a] * Uy[i * k + b];
            M[a * ry + b] = s;
        }
    }
    std::vector<double> g;
    if (!dominant_direction(M, rz, ry, g)) return false;
    // Z a = Uz_r g with a = Vz_r diag(1 / Sz_r) g.
    std::vector<double> coef(q, 0.0);
    for (std::size_t c = 0; c < q; ++c) {
        for (std::size_t a = 0; a < rz; ++a) coef[c] += Vz[c * k + a] * g[a] / Sz[a];
    }
    w.assign(pb, 0.0);
    for (std::size_t f = 0; f < pb; ++f) {
        for (std::size_t c = 0; c < q; ++c) w[f] += W0[f * q + c] * coef[c];
    }
    const double norm = std::sqrt(squared_norm(w));
    if (!(norm > 0.0)) return false;
    for (double& v : w) v /= norm;
    return true;
}

}  // namespace

// ---------- O2PLS --------------------------------------------------------

n4m_status_t fit_o2pls(Context& ctx,
                       const Config& cfg,
                       const n4m_matrix_view_t& X,
                       const n4m_matrix_view_t& Y,
                       std::int32_t n_predictive,
                       std::int32_t n_x_orthogonal,
                       std::int32_t n_y_orthogonal,
                       O2PlsResult& out) {
    out = O2PlsResult{};
    if (n_predictive < 1) {
        ctx.set_error("O2PLS needs at least one predictive component");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_x_orthogonal < 0 || n_y_orthogonal < 0) {
        ctx.set_error("orthogonal counts must be >= 0");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (X.rows != Y.rows) {
        ctx.set_error("X and Y must have the same row count");
        return N4M_ERR_SHAPE_MISMATCH;
    }

    std::vector<double> X_buf, Y_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;

    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    if (n < 2 || p < 1 || q < 1) {
        ctx.set_error("O2PLS requires at least 2 rows and 1 column on each side");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    out.n_samples = static_cast<std::int64_t>(n);
    out.n_features_x = static_cast<std::int32_t>(p);
    out.n_features_y = static_cast<std::int32_t>(q);
    out.n_predictive = n_predictive;
    out.n_x_orthogonal = n_x_orthogonal;
    out.n_y_orthogonal = n_y_orthogonal;

    // Dispatch: default = OmicsPLS::o2m (joint-SVD), opt-in legacy =
    // peel-then-PLS (Trygg & Wold 2003 §3.2 power-iteration recipe). The
    // legacy path is selected by setting `cfg.solver = N4M_SOLVER_NIPALS`;
    // every other solver (SVD, default) takes the OmicsPLS branch.
    const bool legacy = (cfg.solver == N4M_SOLVER_NIPALS);

    if (!legacy) {
        // The joint-SVD profile is uncentered. Zero stored means make the
        // C API's affine predictions equal to X_new @ G.
        out.x_mean.assign(p, 0.0);
        out.y_mean.assign(q, 0.0);
        status = o2m_coefficients(
            ctx, X_buf, Y_buf, n, p, q,
            static_cast<std::size_t>(n_predictive),
            static_cast<std::size_t>(n_x_orthogonal),
            static_cast<std::size_t>(n_y_orthogonal),
            out.coefficients);
        if (status != N4M_OK) return status;
        // The OmicsPLS path collapses all loadings into a single (p × q)
        // coefficient matrix; leave the per-component fields empty (they
        // describe the legacy decomposition only).
        out.w_predictive.clear();
        out.c_predictive.clear();
        out.w_x_orthogonal.clear();
        out.c_y_orthogonal.clear();
        out.b_predictive.clear();
        ctx.clear_error();
        return N4M_OK;
    }

    // ---- Legacy peel-then-PLS path (cfg.solver == N4M_SOLVER_NIPALS) ----
    column_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    subtract_means(Y_buf, n, q, out.y_mean);

    // Step 1: deflate X by its components orthogonal to Y. Strategy: at
    // each iteration compute the dominant direction of X' Y to get a
    // predictive direction w_p. Project w_p out via X' Y, then the
    // remaining variance in X' Y minus this column is "X-orthogonal".
    // We use the simplified O2PLS recipe from Trygg & Wold (2003).
    std::vector<double> Xk = X_buf;
    std::vector<double> Yk = Y_buf;

    // Remove X-orthogonal components: for each requested, find the
    // dominant direction of the residual that is NOT correlated with Y.
    out.w_x_orthogonal.assign(p * static_cast<std::size_t>(n_x_orthogonal), 0.0);
    for (std::int32_t comp = 0; comp < n_x_orthogonal; ++comp) {
        // Compute X' Y (p × q)
        std::vector<double> S(p * q, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t target = 0; target < q; ++target) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    s += Xk[i * p + f] * Yk[i * q + target];
                }
                S[f * q + target] = s;
            }
        }
        // Predictive direction
        std::vector<double> w_p;
        if (!dominant_direction(S, p, q, w_p)) break;
        // X-loading direction
        std::vector<double> t(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) t[i] += Xk[i * p + f] * w_p[f];
        }
        std::vector<double> p_load(p, 0.0);
        const double tt = squared_norm(t);
        if (tt < kEps) break;
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t i = 0; i < n; ++i) {
                p_load[f] += Xk[i * p + f] * t[i];
            }
            p_load[f] /= tt;
        }
        // X-orthogonal direction = p_load - w_p * (w_p . p_load)
        const double scal = dot(w_p, p_load);
        std::vector<double> w_o(p, 0.0);
        for (std::size_t f = 0; f < p; ++f) w_o[f] = p_load[f] - scal * w_p[f];
        const double n_o = std::sqrt(squared_norm(w_o));
        if (n_o < kEps) break;
        for (double& v : w_o) v /= n_o;
        // Score on orthogonal direction
        std::vector<double> t_o(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) t_o[i] += Xk[i * p + f] * w_o[f];
        }
        // Deflate Xk
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) {
                Xk[i * p + f] -= t_o[i] * w_o[f];
            }
        }
        for (std::size_t f = 0; f < p; ++f) {
            out.w_x_orthogonal[f * static_cast<std::size_t>(n_x_orthogonal) +
                               static_cast<std::size_t>(comp)] = w_o[f];
        }
    }

    // Symmetric Y-orthogonal removal.
    out.c_y_orthogonal.assign(q * static_cast<std::size_t>(n_y_orthogonal), 0.0);
    for (std::int32_t comp = 0; comp < n_y_orthogonal; ++comp) {
        std::vector<double> S(q * p, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            for (std::size_t f = 0; f < p; ++f) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    s += Yk[i * q + target] * Xk[i * p + f];
                }
                S[target * p + f] = s;
            }
        }
        std::vector<double> c_p;
        if (!dominant_direction(S, q, p, c_p)) break;
        std::vector<double> u(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t target = 0; target < q; ++target) {
                u[i] += Yk[i * q + target] * c_p[target];
            }
        }
        const double uu = squared_norm(u);
        if (uu < kEps) break;
        std::vector<double> q_load(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            for (std::size_t i = 0; i < n; ++i) {
                q_load[target] += Yk[i * q + target] * u[i];
            }
            q_load[target] /= uu;
        }
        const double scal = dot(c_p, q_load);
        std::vector<double> c_o(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            c_o[target] = q_load[target] - scal * c_p[target];
        }
        const double n_o = std::sqrt(squared_norm(c_o));
        if (n_o < kEps) break;
        for (double& v : c_o) v /= n_o;
        std::vector<double> u_o(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t target = 0; target < q; ++target) {
                u_o[i] += Yk[i * q + target] * c_o[target];
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t target = 0; target < q; ++target) {
                Yk[i * q + target] -= u_o[i] * c_o[target];
            }
        }
        for (std::size_t target = 0; target < q; ++target) {
            out.c_y_orthogonal[target * static_cast<std::size_t>(n_y_orthogonal) +
                               static_cast<std::size_t>(comp)] = c_o[target];
        }
    }

    // Step 2: run NIPALS PLS on the deflated Xk / Yk for n_predictive
    // components.
    std::vector<double> W, T, P_load, Q_load, B;
    status = nipals_pls(Xk, Yk, n, p, q,
                        static_cast<std::size_t>(n_predictive),
                        W, T, P_load, Q_load, B);
    if (status != N4M_OK) return status;
    out.w_predictive = std::move(W);
    out.c_predictive = std::move(Q_load);
    out.b_predictive = std::move(B);
    coefficients_from_nipals(out.w_predictive,
                              P_load,
                              out.c_predictive,
                              out.b_predictive,
                              p, q,
                              static_cast<std::size_t>(n_predictive),
                              out.coefficients);

    ctx.clear_error();
    return N4M_OK;
}

// ---------- SO-PLS ------------------------------------------------------

n4m_status_t fit_so_pls(Context& ctx,
                        const Config& cfg,
                        const std::vector<n4m_matrix_view_t>& X_blocks,
                        const n4m_matrix_view_t& Y,
                        const std::vector<std::int32_t>& n_components_per_block,
                        SoPlsResult& out) {
    (void)cfg;
    out = SoPlsResult{};
    if (X_blocks.empty()) {
        ctx.set_error("SO-PLS requires at least one X block");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_components_per_block.size() != X_blocks.size()) {
        ctx.set_error("n_components_per_block must have one entry per block");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::int64_t n_rows = Y.rows;
    for (const auto& X : X_blocks) {
        if (X.rows != n_rows) {
            ctx.set_error("all X blocks must have the same row count as Y");
            return N4M_ERR_SHAPE_MISMATCH;
        }
    }

    std::vector<double> Y_buf;
    n4m_status_t status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(n_rows);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);

    std::size_t p_total = 0;
    for (const auto& X : X_blocks) p_total += static_cast<std::size_t>(X.cols);
    out.n_blocks = static_cast<std::int32_t>(X_blocks.size());
    out.n_components_per_block = n_components_per_block;
    out.x_mean.assign(p_total, 0.0);
    out.coefficients.assign(p_total * q, 0.0);
    out.predictions.assign(n * q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t target = 0; target < q; ++target) {
            out.predictions[i * q + target] = out.y_mean[target];
        }
    }

    std::vector<double> Y_residual = Y_buf;
    std::vector<std::vector<double>> block_scores;
    // score_maps[b] (p_total × k_b): the scores of block b as a linear map of
    // the centered concatenated row, T_b = (x - x_mean) score_maps[b].
    std::vector<std::vector<double>> score_maps;
    block_scores.reserve(X_blocks.size());
    score_maps.reserve(X_blocks.size());
    std::vector<double> active_x, response_scores, loadings, scores;
    if (cfg.pooled_prediction) active_x.resize(n * p_total);

    std::size_t offset = 0;
    for (std::size_t block = 0; block < X_blocks.size(); ++block) {
        const n4m_matrix_view_t& Xv = X_blocks[block];
        std::vector<double> X_buf;
        status = copy_matrix(ctx, Xv, "X_block", X_buf);
        if (status != N4M_OK) return status;
        const std::size_t p = static_cast<std::size_t>(Xv.cols);
        std::vector<double> x_mean;
        column_means(X_buf, n, p, x_mean);
        subtract_means(X_buf, n, p, x_mean);
        clear_constant_columns(X_buf, n, x_mean);
        std::copy(x_mean.begin(), x_mean.end(),
                  out.x_mean.begin() + static_cast<std::ptrdiff_t>(offset));
        if (cfg.pooled_prediction && n_components_per_block[block] > 0) {
            for (std::size_t i = 0; i < n; ++i)
                std::copy_n(&X_buf[i * p], p, &active_x[i * p_total + offset]);
        }
        const std::size_t k_b =
            static_cast<std::size_t>(n_components_per_block[block]);
        // Smallest X'Y of a component: 1e-6, less for small data, and never below its rounding.
        // Smallest score: 5e-8 of the block. A weaker one leaves its own error, larger than that
        // rounding, to the later blocks.
        const std::size_t steps = n + std::min(k_b, n);
        const double x_norm = std::sqrt(squared_norm(X_buf));
        const double y_norm = std::sqrt(squared_norm(Y_buf));
        const double floor = std::max(
            std::min(1e-6, 1e-9 * x_norm * y_norm),
            rounding_error(X_buf, x_mean, {}, steps) * y_norm +
                rounding_error(Y_buf, out.y_mean, {}, steps) * x_norm);
        const double score_floor = 2.5e-15 * x_norm * x_norm;
        // M (p_total × p) maps the centered concatenated row to this block
        // after orthogonalization against the previous block scores.
        std::vector<double> M(p_total * p, 0.0);
        for (std::size_t f = 0; f < p; ++f) M[(offset + f) * p + f] = 1.0;
        for (std::size_t prev = 0; prev < block_scores.size(); ++prev) {
            const std::vector<double>& prev_scores = block_scores[prev];
            const std::size_t k_prev = prev_scores.size() / n;
            for (std::size_t kp = 0; kp < k_prev; ++kp) {
                std::vector<double> t_prev(n, 0.0);
                for (std::size_t i = 0; i < n; ++i)
                    t_prev[i] = prev_scores[i * k_prev + kp];
                const double tt = squared_norm(t_prev);
                if (!(tt > 0.0)) continue;
                for (std::size_t f = 0; f < p; ++f) {
                    double dot_val = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        dot_val += t_prev[i] * X_buf[i * p + f];
                    }
                    dot_val /= tt;
                    for (std::size_t i = 0; i < n; ++i) {
                        X_buf[i * p + f] -= dot_val * t_prev[i];
                    }
                    for (std::size_t r = 0; r < p_total; ++r) {
                        M[r * p + f] -= dot_val * score_maps[prev][r * k_prev + kp];
                    }
                }
            }
        }
        offset += p;

        if (k_b == 0) {
            block_scores.emplace_back();
            score_maps.emplace_back();
            continue;
        }
        std::vector<double> Y_centered = Y_residual;
        std::vector<double> W, T, P_load, Q_load, B;
        status = nipals_pls(X_buf, Y_centered, n, p, q, k_b,
                            W, T, P_load, Q_load, B, floor, score_floor);
        if (status != N4M_OK) return status;
        std::vector<double> coefs, R;
        coefficients_from_nipals(W, P_load, Q_load, B, p, q, k_b, coefs, &R);
        // Out-of-sample contribution: (x - x_mean) M coefs, scores (x - x_mean) M R.
        std::vector<double> map(p_total * k_b, 0.0);
        for (std::size_t r = 0; r < p_total; ++r) {
            for (std::size_t f = 0; f < p; ++f) {
                const double m = M[r * p + f];
                for (std::size_t target = 0; target < q; ++target) {
                    out.coefficients[r * q + target] += m * coefs[f * q + target];
                }
                for (std::size_t comp = 0; comp < k_b; ++comp) {
                    map[r * k_b + comp] += m * R[f * k_b + comp];
                }
            }
        }

        if (cfg.pooled_prediction) {
            // Recover each residual response score up to a column multiplier.
            // That multiplier cancels in the pooled prediction solve below.
            auto residual = Y_residual;
            for (std::size_t a = 0; a < k_b; ++a) {
                double norm2 = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double score = T[i * k_b + a];
                    norm2 += score * score;
                    scores.push_back(score);
                    double ry = 0;
                    for (std::size_t j = 0; j < q; ++j) {
                        const double loading = Q_load[j * k_b + a] * B[a];
                        ry += residual[i * q + j] * loading;
                        residual[i * q + j] -= score * loading;
                    }
                    response_scores.push_back(ry);
                }
                for (std::size_t j = 0; j < q; ++j)
                    loadings.push_back(Q_load[j * k_b + a] * B[a] * norm2);
            }
        }
        // In-sample block contribution T diag(B) Q', removed from the residual.
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t target = 0; target < q; ++target) {
                double s = 0.0;
                for (std::size_t comp = 0; comp < k_b; ++comp) {
                    s += T[i * k_b + comp] * B[comp] *
                         Q_load[target * k_b + comp];
                }
                out.predictions[i * q + target] += s;
                Y_residual[i * q + target] -= s;
            }
        }
        out.n_components_used.push_back(components_used(T, k_b));
        // Store scores for orthogonalization of the next block.
        block_scores.push_back(T);
        score_maps.push_back(std::move(map));
    }

    if (cfg.pooled_prediction && !loadings.empty()) {
        // predict.sopls uses X'Ry across *all* active blocks, including
        // earlier blocks for later scores. Solve (T'XX'Ry) A = T'Y.
        const auto k = loadings.size() / q;
        std::vector<double> weights(p_total * k), cross, gram, u, sigma, v;
        for (std::size_t j = 0; j < p_total; ++j)
            for (std::size_t a = 0; a < k; ++a)
                for (std::size_t i = 0; i < n; ++i)
                    weights[j * k + a] += active_x[i * p_total + j] * response_scores[a * n + i];
        matmul(active_x, weights, n, p_total, k, cross);
        matmul(scores, cross, k, n, k, gram);
        if (!thin_svd(gram, k, k, u, sigma, v) || svd_rank(sigma, k, k) < k) {
            ctx.set_error("multiblock predict.sopls: singular pooled score matrix");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        std::vector<double> projected(k * q), solution;
        for (std::size_t a = 0; a < k; ++a)
            for (std::size_t j = 0; j < q; ++j)
                for (std::size_t b = 0; b < k; ++b)
                    projected[a * q + j] += u[b * k + a] * loadings[b * q + j] / sigma[a];
        matmul(v, projected, k, k, q, solution);
        matmul(weights, solution, p_total, k, q, out.coefficients);
    }

    ctx.clear_error();
    return N4M_OK;
}

// ---------- OnPLS -------------------------------------------------------
//
// Faithful port of OnPLS (Löfstedt & Trygg 2011) matching the canonical
// `tomlof/OnPLS` Python reference. The algorithm:
//
//   1. Center each block per column.
//   2. Compute the globally-joint loading bank gjW[i] per block: stack
//      NIPALS-PCA loadings of X_j' X_i over all j with pred_comp[i][j] >
//      0, then truncate to the smallest non-zero pred_comp[i][:] and
//      normalize columns.
//   3. Filter out per-block orthogonal (unique) components: at each step
//      compute T_i = X_i gjW_i, residual E_i = X_i - T_i gjW_i', and run
//      NIPALS-PCA(1) on (T_i' E_i). Then t_o = X_i w_o,
//      p_o = X_i' t_o / (t_o' t_o); X_i ← X_i - t_o p_o'.
//   4. Build joint predictive components: for k = 0..n_joint-1 run a
//      single-component multiblock nPLS (Gauss-Seidel iteration on the
//      sum-of-pairwise-scores objective), save W/T/P, deflate.
//   5. Per block w accumulate X̂_w from the predictive components. For
//      each k, stack the connected-block scores Tiks = [T_i[:,k] for i
//      with pred_comp[i][w] > 0], solve beta = pinv(Tiks) @ T_w[:,k], and
//      add (Tiks beta) p_w[:,k]' to X̂_w.
//
// X̂_w is invariant under sign flips and rotational gauge freedom of the
// (W, T, P) triple, so it matches the Python reference exactly when both
// follow the same deterministic init (uniform ones, normalised) and
// tolerance.

namespace {

// The nPLS objective is a sum of cross-products. Its stopping threshold
// must scale quadratically with a common change of units, including at
// unit sum of squares. PCA instead compares unit-length loading vectors.
constexpr double kOnPlsRelativeTol = 1e-12;
constexpr double kOnPlsWeightTol = 5e-8;
constexpr double kOnPlsPcaEps = 1e-14;
constexpr int kOnPlsMaxIter = 1000;
constexpr double kOnPlsMinExplainedFraction = 0.01;

// (hi, lo) += row x. The loop has the same bits with any vector width.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline void add_scaled_row(const double* __restrict row, double x, std::size_t n,
                           double* __restrict hi, double* __restrict lo) {
    for (std::size_t i = 0; i < n; ++i) {
        const DD sum = dd_add(DD{hi[i], lo[i]}, dd_two_prod(row[i], x));
        hi[i] = sum.hi;
        lo[i] = sum.lo;
    }
}

#if defined(__GNUC__) && defined(__x86_64__)
// No fused multiply-add: it would change the bits.
__attribute__((target("avx2"))) void add_scaled_row_avx2(const double* row, double x,
                                                         std::size_t n, double* hi, double* lo) {
    add_scaled_row(row, x, n, hi, lo);
}
#endif

// y = M x in double-double for the row-major (rows x cols) transpose `Mt` of M. Each
// sum keeps the order of the plain loop and the sums of a row advance together.
void on_pls_product(const std::vector<double>& Mt, const std::vector<double>& x,
                    std::vector<double>& y, std::vector<double>& low) {
    const std::size_t n = y.size();
    std::fill(y.begin(), y.end(), 0.0);
    std::fill(low.begin(), low.end(), 0.0);
    for (std::size_t k = 0; k < x.size(); ++k) {
        const double* row = Mt.data() + k * n;
#if defined(__GNUC__) && defined(__x86_64__)
        if (__builtin_cpu_supports("avx2")) {
            add_scaled_row_avx2(row, x[k], n, y.data(), low.data());
            continue;
        }
#endif
        add_scaled_row(row, x[k], n, y.data(), low.data());
    }
}

// NIPALS-PCA single-component on M (rows × cols). Mirrors
// `OnPLS.estimators.PCA._compute_component`: start vector = column of
// largest squared norm; power-iterate p ← M' (M p), normalise p. Both stay
// zero when M is not larger than `floor`, its rounding error.
void on_pls_pca1(const std::vector<double>& M,
                 std::size_t rows, std::size_t cols,
                 std::vector<double>& p_out,
                 std::vector<double>& t_out, double floor) {
    p_out.assign(cols, 0.0);
    t_out.assign(rows, 0.0);
    if (!(std::sqrt(squared_norm(M)) > floor)) return;
    std::vector<double> col_ss(cols, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double v = M[r * cols + c];
            col_ss[c] += v * v;
        }
    }
    std::size_t best = 0;
    for (std::size_t c = 1; c < cols; ++c) {
        if (col_ss[c] > col_ss[best]) best = c;
    }
    std::vector<double> t(rows, 0.0);
    for (std::size_t r = 0; r < rows; ++r) t[r] = M[r * cols + best];
    std::vector<double> p(cols, 0.0);
    std::vector<double> Mt(M.size()), t_low(rows), p_low(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) Mt[c * rows + r] = M[r * cols + c];
    }
    on_pls_product(M, t, p, p_low);
    double pn = std::sqrt(squared_norm(p));
    if (pn > 0.0) {
        for (double& v : p) v /= pn;
    }
    std::vector<double> p_old(cols, 0.0);
    for (int it = 0; it < kOnPlsMaxIter; ++it) {
        on_pls_product(Mt, p, t, t_low);
        p_old = p;
        on_pls_product(M, t, p, p_low);
        pn = std::sqrt(squared_norm(p));
        if (pn > 0.0) {
            for (double& v : p) v /= pn;
        }
        double change = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            const double d = p[c] - p_old[c];
            change += d * d;
        }
        if (std::sqrt(change) < kOnPlsPcaEps) break;  // convergence uses eps
    }
    // Deflate with the score used to obtain this loading, as in OnPLS PCA.
    p_out = std::move(p);
    t_out = std::move(t);
}

// Multi-component NIPALS-PCA on M (rows × cols), returning P (cols × K)
// row-major. Deflates M between components.
void on_pls_pca_k(std::vector<double> M, std::size_t rows, std::size_t cols,
                  std::size_t K, std::vector<double>& P_out, double floor) {
    P_out.assign(cols * K, 0.0);
    if (K == 0) return;
    std::vector<double> p_vec, t_vec;
    for (std::size_t k = 0; k < K; ++k) {
        on_pls_pca1(M, rows, cols, p_vec, t_vec, floor);
        for (std::size_t c = 0; c < cols; ++c) P_out[c * K + k] = p_vec[c];
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                M[r * cols + c] = std::fma(-t_vec[r], p_vec[c], M[r * cols + c]);
            }
        }
    }
}

// Minimum strictly-positive entry of row. Returns 0 if no positive.
std::int32_t on_pls_least_non_zero(const std::vector<std::int32_t>& row) {
    std::int32_t mn = 0;
    bool any = false;
    for (std::int32_t v : row) {
        if (v > 0) {
            if (!any || v < mn) { mn = v; any = true; }
        }
    }
    return any ? mn : 0;
}

// Numerical rank of an (rows × cols) matrix. Implementation: compute
// singular values^2 of M as eigenvalues of M'M via deflated power
// iteration, then count those above the relative numpy threshold
// `max(rows, cols) * eps * sigma_max`.
std::size_t on_pls_column_rank(const std::vector<double>& M,
                                std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) return 0;
    std::vector<double> Gram(cols * cols, 0.0);
    for (std::size_t i = 0; i < cols; ++i) {
        for (std::size_t j = i; j < cols; ++j) {
            double s = 0.0;
            for (std::size_t r = 0; r < rows; ++r) {
                s += M[r * cols + i] * M[r * cols + j];
            }
            Gram[i * cols + j] = s;
            Gram[j * cols + i] = s;
        }
    }
    std::vector<double> sigmas;
    sigmas.reserve(cols);
    std::vector<double> v(cols, 0.0);
    std::vector<double> Gv(cols, 0.0);
    for (std::size_t k = 0; k < cols; ++k) {
        std::fill(v.begin(), v.end(),
                  1.0 / std::sqrt(static_cast<double>(cols)));
        double lambda = 0.0;
        for (int it = 0; it < 400; ++it) {
            std::fill(Gv.begin(), Gv.end(), 0.0);
            for (std::size_t i = 0; i < cols; ++i) {
                double s = 0.0;
                for (std::size_t j = 0; j < cols; ++j) {
                    s += Gram[i * cols + j] * v[j];
                }
                Gv[i] = s;
            }
            const double nrm = std::sqrt(squared_norm(Gv));
            if (nrm < 1e-300) { lambda = 0.0; break; }
            for (std::size_t i = 0; i < cols; ++i) Gv[i] /= nrm;
            double new_lambda = 0.0;
            for (std::size_t i = 0; i < cols; ++i) {
                double s = 0.0;
                for (std::size_t j = 0; j < cols; ++j) {
                    s += Gram[i * cols + j] * Gv[j];
                }
                new_lambda += Gv[i] * s;
            }
            const double diff = std::fabs(new_lambda - lambda);
            lambda = new_lambda;
            v = Gv;
            if (diff < 1e-14 * (std::fabs(lambda) + 1e-30)) break;
        }
        if (lambda <= 0.0) break;
        sigmas.push_back(std::sqrt(std::max(0.0, lambda)));
        for (std::size_t i = 0; i < cols; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                Gram[i * cols + j] -= lambda * v[i] * v[j];
            }
        }
    }
    if (sigmas.empty()) return 0;
    double smax = 0.0;
    for (double s : sigmas) if (s > smax) smax = s;
    const double thresh = smax *
        static_cast<double>(std::max(rows, cols)) *
        std::numeric_limits<double>::epsilon();
    std::size_t rank = 0;
    for (double s : sigmas) if (s > thresh) ++rank;
    return rank;
}

// Single-component nPLS via Gauss-Seidel iteration on the
// sum-of-pairwise-scores objective. Initial w_i = ones(p_i)/sqrt(p_i);
// update w_i ← X_i' Σ_{j : pred_comp[i][j]>0} X_j w_j and normalize.
// As in OnPLS.estimators.nPLS._fit, with a relative stopping criterion.
// An update no larger than its rounding error gives a null component.
void on_pls_npls_1(const std::vector<std::vector<double>>& Xb,
                   const std::vector<std::size_t>& pb,
                   std::size_t n,
                   const std::vector<std::vector<std::int32_t>>& pred_comp,
                   std::vector<std::vector<double>>& w_out,
                   std::vector<std::vector<double>>& t_out,
                   std::vector<std::vector<double>>& p_out,
                   const std::vector<double>& floor, double tolerance) {
    const std::size_t nb = Xb.size();
    w_out.assign(nb, {});
    t_out.assign(nb, {});
    p_out.assign(nb, {});
    for (std::size_t i = 0; i < nb; ++i) {
        w_out[i].assign(pb[i], 1.0 / std::sqrt(static_cast<double>(pb[i])));
    }
    std::vector<std::vector<double>> Xw(nb);
    for (std::size_t i = 0; i < nb; ++i) Xw[i].assign(n, 0.0);
    auto recompute_Xw = [&](std::size_t i) {
        std::fill(Xw[i].begin(), Xw[i].end(), 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < pb[i]; ++f) {
                s += Xb[i][r * pb[i] + f] * w_out[i][f];
            }
            Xw[i][r] = s;
        }
    };
    for (std::size_t i = 0; i < nb; ++i) recompute_Xw(i);
    auto func_value = [&]() {
        double val = 0.0;
        for (std::size_t i = 0; i < nb; ++i) {
            for (std::size_t j = 0; j < nb; ++j) {
                if (pred_comp[i][j] > 0) {
                    double s = 0.0;
                    for (std::size_t r = 0; r < n; ++r) {
                        s += Xw[i][r] * Xw[j][r];
                    }
                    val += s;
                }
            }
        }
        return val;
    };
    double prev_f = func_value();
    std::vector<double> rhs, size(nb, 0.0);
    for (int it = 0; it < kOnPlsMaxIter; ++it) {
        for (std::size_t i = 0; i < nb; ++i) {
            std::vector<double> accum(n, 0.0);
            for (std::size_t j = 0; j < nb; ++j) {
                if (pred_comp[i][j] > 0) {
                    for (std::size_t r = 0; r < n; ++r) accum[r] += Xw[j][r];
                }
            }
            rhs.assign(pb[i], 0.0);
            for (std::size_t f = 0; f < pb[i]; ++f) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += Xb[i][r * pb[i] + f] * accum[r];
                }
                rhs[f] = s;
            }
            size[i] = std::sqrt(squared_norm(rhs));
            if (size[i] > 0.0) {
                for (double& v : rhs) v /= size[i];
            }
            w_out[i] = rhs;
            recompute_Xw(i);
        }
        const double new_f = func_value();
        const double err = (it >= 1) ? (new_f - prev_f) : new_f;
        prev_f = new_f;
        if (std::fabs(err) <= tolerance) break;
    }
    for (std::size_t i = 0; i < nb; ++i) {
        if (!(size[i] > floor[i])) std::fill(w_out[i].begin(), w_out[i].end(), 0.0);
        t_out[i].assign(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < pb[i]; ++f) {
                s += Xb[i][r * pb[i] + f] * w_out[i][f];
            }
            t_out[i][r] = s;
        }
        p_out[i].assign(pb[i], 0.0);
        double tt = 0.0;
        for (double v : t_out[i]) tt += v * v;
        if (tt > 0.0) {
            for (std::size_t f = 0; f < pb[i]; ++f) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += Xb[i][r * pb[i] + f] * t_out[i][r];
                }
                p_out[i][f] = s / tt;
            }
        }
    }
}

// Moore-Penrose pseudo-inverse of A (n × k) → A_pinv (k × n) via Jacobi
// eigendecomposition of A'A.
void on_pls_pinv(const std::vector<double>& A,
                  std::size_t n, std::size_t k,
                  std::vector<double>& A_pinv) {
    if (n == 0 || k == 0) {
        A_pinv.assign(k * n, 0.0);
        return;
    }
    std::vector<double> AtA(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i; j < k; ++j) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                s += A[r * k + i] * A[r * k + j];
            }
            AtA[i * k + j] = s;
            AtA[j * k + i] = s;
        }
    }
    std::vector<double> V(k * k, 0.0);
    double size = 0.0;  // the limits below shrink with an A smaller than 1
    for (std::size_t i = 0; i < k; ++i) V[i * k + i] = 1.0;
    for (std::size_t i = 0; i < k; ++i) size += AtA[i * k + i];
    size = std::min(size, 1.0);
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                if (i != j) off += AtA[i * k + j] * AtA[i * k + j];
            }
        }
        if (off <= 1e-28 * size * size) break;
        for (std::size_t p_idx = 0; p_idx + 1 < k; ++p_idx) {
            for (std::size_t q_idx = p_idx + 1; q_idx < k; ++q_idx) {
                const double apq = AtA[p_idx * k + q_idx];
                if (std::fabs(apq) <= 1e-30 * size) continue;
                const double app = AtA[p_idx * k + p_idx];
                const double aqq = AtA[q_idx * k + q_idx];
                const double tau = (aqq - app) / (2.0 * apq);
                double t_val;
                if (tau >= 0.0) {
                    t_val = 1.0 / (tau + std::sqrt(1.0 + tau * tau));
                } else {
                    t_val = 1.0 / (tau - std::sqrt(1.0 + tau * tau));
                }
                const double cc = 1.0 / std::sqrt(1.0 + t_val * t_val);
                const double ss = t_val * cc;
                for (std::size_t r = 0; r < k; ++r) {
                    const double a_rp = AtA[r * k + p_idx];
                    const double a_rq = AtA[r * k + q_idx];
                    AtA[r * k + p_idx] = cc * a_rp - ss * a_rq;
                    AtA[r * k + q_idx] = ss * a_rp + cc * a_rq;
                }
                for (std::size_t r = 0; r < k; ++r) {
                    const double a_pr = AtA[p_idx * k + r];
                    const double a_qr = AtA[q_idx * k + r];
                    AtA[p_idx * k + r] = cc * a_pr - ss * a_qr;
                    AtA[q_idx * k + r] = ss * a_pr + cc * a_qr;
                }
                for (std::size_t r = 0; r < k; ++r) {
                    const double v_rp = V[r * k + p_idx];
                    const double v_rq = V[r * k + q_idx];
                    V[r * k + p_idx] = cc * v_rp - ss * v_rq;
                    V[r * k + q_idx] = ss * v_rp + cc * v_rq;
                }
            }
        }
    }
    double max_lambda = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const double v = AtA[i * k + i];
        if (v > max_lambda) max_lambda = v;
    }
    const double thresh = max_lambda *
        static_cast<double>(std::max(n, k)) *
        std::numeric_limits<double>::epsilon();
    std::vector<double> inv_lambda(k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        const double v = AtA[i * k + i];
        if (v > thresh) inv_lambda[i] = 1.0 / v;
    }
    std::vector<double> M(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (std::size_t r = 0; r < k; ++r) {
                s += V[i * k + r] * inv_lambda[r] * V[j * k + r];
            }
            M[i * k + j] = s;
        }
    }
    A_pinv.assign(k * n, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                s += M[i * k + j] * A[r * k + j];
            }
            A_pinv[i * n + r] = s;
        }
    }
}

}  // namespace (OnPLS helpers)

void publish_on_pls_fit_result(n4m_method_result_t& result,
                               OnPlsResult& fit, std::int64_t n_samples) {
    for (std::size_t block = 0; block < fit.x_mean_per_block.size(); ++block) {
        const auto suffix = std::to_string(block);
        const auto width = static_cast<std::int64_t>(fit.x_mean_per_block[block].size());
        result.set_double_matrix("joint_loadings_" + suffix,
                                 fit.joint_loadings_per_block[block], width, fit.n_joint);
        result.set_double_matrix("unique_loadings_" + suffix,
                                 fit.unique_loadings_per_block[block], width, fit.n_unique_per_block[block]);
        result.set_double_matrix("joint_scores_" + suffix,
                                 std::move(fit.joint_scores_per_block[block]), n_samples, fit.n_joint);
        result.set_double_matrix("block_reconstruction_" + suffix,
                                 std::move(fit.block_reconstruction_per_block[block]), n_samples, width);
    }
    result.set_scalar("n_blocks", static_cast<double>(fit.n_blocks));
    result.set_scalar("n_joint", static_cast<double>(fit.n_joint));
    result.set_scalar("n_joint_used", components_used(fit.joint_weights_per_block[0],
                                                      static_cast<std::size_t>(fit.n_joint)));
    std::vector<std::int32_t> unique_used;
    for (std::size_t block = 0; block < fit.x_mean_per_block.size(); ++block) {
        unique_used.push_back(static_cast<std::int32_t>(
            fit.unique_weights_per_block[block].size() / fit.x_mean_per_block[block].size()));
    }
    result.set_int_vector("n_unique_used", std::move(unique_used));
}

n4m_status_t fit_on_pls(Context& ctx,
                        const Config& cfg,
                        const std::vector<n4m_matrix_view_t>& X_blocks,
                        std::int32_t n_joint,
                        const std::vector<std::int32_t>& n_unique_per_block,
                        OnPlsResult& out) {
    (void)cfg;
    out = OnPlsResult{};
    if (X_blocks.size() < 2) {
        ctx.set_error("OnPLS requires at least 2 X blocks");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_unique_per_block.size() != X_blocks.size()) {
        ctx.set_error("n_unique_per_block must have one entry per block");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::int64_t n_rows = X_blocks[0].rows;
    for (const auto& X : X_blocks) {
        if (X.rows != n_rows) {
            ctx.set_error("all blocks must share row count");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (X.cols < 1) {
            ctx.set_error("every OnPLS block needs at least one column");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    if (n_joint < 0) {
        ctx.set_error("n_joint must be >= 0");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    const std::size_t n = static_cast<std::size_t>(n_rows);
    const std::size_t nb = X_blocks.size();

    // Step 1: copy + per-block centering.
    std::vector<std::vector<double>> Xc(nb);     // mutable centered blocks
    std::vector<std::vector<double>> means(nb);
    std::vector<std::size_t> pb(nb, 0);
    std::vector<double> block_ss(nb), error(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        n4m_status_t status = copy_matrix(ctx, X_blocks[b], "X_block", Xc[b]);
        if (status != N4M_OK) return status;
        pb[b] = static_cast<std::size_t>(X_blocks[b].cols);
        column_means(Xc[b], n, pb[b], means[b]);
        subtract_means(Xc[b], n, pb[b], means[b]);
        block_ss[b] = squared_norm(Xc[b]);
        error[b] = rounding_error(Xc[b], means[b], {}, 2 * n);
    }
    // Rounding error of X_i'X_j, and of the sum over the blocks j that nPLS uses.
    const auto cross_error = [&](std::size_t i, std::size_t j) {
        return error[i] * std::sqrt(block_ss[j]) + error[j] * std::sqrt(block_ss[i]);
    };
    std::vector<double> joint_error(nb, 0.0);
    double total_ss = 0.0;
    for (std::size_t i = 0; i < nb; ++i) {
        total_ss += block_ss[i];
        for (std::size_t j = 0; j < nb; ++j) {
            if (i != j) joint_error[i] += cross_error(i, j);
        }
    }

    // pred_comp[i][j] = n_joint for i ≠ j, 0 on diagonal (matches the
    // wiring used by `_OnPlsPythonReference`).
    std::vector<std::vector<std::int32_t>> pred_comp(
        nb, std::vector<std::int32_t>(nb, 0));
    for (std::size_t i = 0; i < nb; ++i) {
        for (std::size_t j = 0; j < nb; ++j) {
            if (i != j) pred_comp[i][j] = n_joint;
        }
    }

    // Step 2: globally-joint loading bank gjW per block.
    std::vector<std::vector<double>> gjW(nb);
    std::vector<std::size_t> gjW_cols(nb, 0);
    for (std::size_t i = 0; i < nb; ++i) {
        std::vector<std::vector<double>> chunks;
        std::vector<std::size_t> chunk_cols;
        for (std::size_t j = 0; j < nb; ++j) {
            if (pred_comp[i][j] > 0) {
                std::vector<double> Mat(pb[j] * pb[i], 0.0);
                for (std::size_t a = 0; a < pb[j]; ++a) {
                    for (std::size_t b2 = 0; b2 < pb[i]; ++b2) {
                        double s = 0.0;
                        for (std::size_t r = 0; r < n; ++r) {
                            s += Xc[j][r * pb[j] + a] *
                                 Xc[i][r * pb[i] + b2];
                        }
                        Mat[a * pb[i] + b2] = s;
                    }
                }
                const std::size_t K =
                    static_cast<std::size_t>(pred_comp[i][j]);
                std::vector<double> P_chunk;
                on_pls_pca_k(std::move(Mat), pb[j], pb[i], K, P_chunk, cross_error(i, j));
                chunks.push_back(std::move(P_chunk));
                chunk_cols.push_back(K);
            }
        }
        std::size_t total = 0;
        for (std::size_t c : chunk_cols) total += c;
        std::vector<double> W(pb[i] * total, 0.0);
        std::size_t col_off = 0;
        for (std::size_t cidx = 0; cidx < chunks.size(); ++cidx) {
            const std::size_t kk = chunk_cols[cidx];
            for (std::size_t r = 0; r < pb[i]; ++r) {
                for (std::size_t c = 0; c < kk; ++c) {
                    W[r * total + col_off + c] = chunks[cidx][r * kk + c];
                }
            }
            col_off += kk;
        }
        const std::size_t rank_W = on_pls_column_rank(W, pb[i], total);
        std::int32_t comps_pos = on_pls_least_non_zero(pred_comp[i]);
        if (comps_pos < 1) comps_pos = 1;
        std::size_t comps = std::min(rank_W,
            static_cast<std::size_t>(std::max(1, comps_pos)));
        std::vector<double> Wtrim(pb[i] * comps, 0.0);
        for (std::size_t r = 0; r < pb[i]; ++r) {
            for (std::size_t c = 0; c < comps; ++c) {
                Wtrim[r * comps + c] = W[r * total + c];
            }
        }
        for (std::size_t c = 0; c < comps; ++c) {
            double s = 0.0;
            for (std::size_t r = 0; r < pb[i]; ++r) {
                const double v = Wtrim[r * comps + c];
                s += v * v;
            }
            const double nrm = std::sqrt(s);
            const double denom = (nrm < kOnPlsWeightTol) ? 1.0 : nrm;
            for (std::size_t r = 0; r < pb[i]; ++r) {
                Wtrim[r * comps + c] /= denom;
            }
        }
        gjW[i] = std::move(Wtrim);
        gjW_cols[i] = comps;
    }

    // Step 3: per-block orthogonal (unique) component filtering.
    std::vector<std::vector<double>> Wo(nb), Po(nb);
    std::vector<std::size_t> ortho_cols(nb, 0);
    for (std::size_t i = 0; i < nb; ++i) {
        if (gjW_cols[i] < 1) continue;
        std::vector<double>& Xi = Xc[i];
        const std::size_t pi = pb[i];
        const std::size_t k_gj = gjW_cols[i];
        for (std::int32_t c = 0; c < n_unique_per_block[i]; ++c) {
            std::vector<double> Ti(n * k_gj, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t kk = 0; kk < k_gj; ++kk) {
                    double s = 0.0;
                    for (std::size_t f = 0; f < pi; ++f) {
                        s += Xi[r * pi + f] * gjW[i][f * k_gj + kk];
                    }
                    Ti[r * k_gj + kk] = s;
                }
            }
            std::vector<double> Ei(n * pi, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t f = 0; f < pi; ++f) {
                    double s = 0.0;
                    for (std::size_t kk = 0; kk < k_gj; ++kk) {
                        s += Ti[r * k_gj + kk] * gjW[i][f * k_gj + kk];
                    }
                    Ei[r * pi + f] = Xi[r * pi + f] - s;
                }
            }
            std::vector<double> Wortho(k_gj * pi, 0.0);
            for (std::size_t kk = 0; kk < k_gj; ++kk) {
                for (std::size_t f = 0; f < pi; ++f) {
                    double s = 0.0;
                    for (std::size_t r = 0; r < n; ++r) {
                        s += Ti[r * k_gj + kk] * Ei[r * pi + f];
                    }
                    Wortho[kk * pi + f] = s;
                }
            }
            std::vector<double> wortho, t_unused;
            // Zero when the block holds no more unique direction, up to the convergence
            // error of gjW.
            on_pls_pca1(Wortho, k_gj, pi, wortho, t_unused, 1e-9 * block_ss[i]);
            std::vector<double> tortho(n, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                double s = 0.0;
                for (std::size_t f = 0; f < pi; ++f) {
                    s += Xi[r * pi + f] * wortho[f];
                }
                tortho[r] = s;
            }
            double toto = 0.0;
            for (double v : tortho) toto += v * v;
            if (!(toto > 0.0)) break;
            std::vector<double> portho(pi, 0.0);
            for (std::size_t f = 0; f < pi; ++f) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += Xi[r * pi + f] * tortho[r];
                }
                portho[f] = s / toto;
            }
            if (toto * squared_norm(portho) < kOnPlsMinExplainedFraction * block_ss[i]) break;

            Wo[i].insert(Wo[i].end(), wortho.begin(), wortho.end());
            Po[i].insert(Po[i].end(), portho.begin(), portho.end());
            ++ortho_cols[i];
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t f = 0; f < pi; ++f) {
                    Xi[r * pi + f] -= tortho[r] * portho[f];
                }
            }
        }
    }

    // Step 4: predictive joint components via per-component nPLS.
    const std::size_t kk = static_cast<std::size_t>(n_joint);
    std::vector<std::vector<double>> W_pred(nb), T_pred(nb), P_pred(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        W_pred[i].assign(pb[i] * kk, 0.0);
        T_pred[i].assign(n * kk, 0.0);
        P_pred[i].assign(pb[i] * kk, 0.0);
    }
    std::int32_t fitted_joint = 0;
    for (std::int32_t k = 0; k < n_joint; ++k) {
        std::vector<std::vector<double>> wk, tk, pk;
        on_pls_npls_1(Xc, pb, n, pred_comp, wk, tk, pk, joint_error,
                      kOnPlsRelativeTol * total_ss);
        // A joint component after the first must explain at least 1% in
        // every block, relative to the original centered block. Keep
        // rejected columns zero in the fixed-width public results.
        if (k > 0) {
            bool significant = true;
            for (std::size_t i = 0; i < nb; ++i) {
                const double explained = squared_norm(tk[i]) * squared_norm(pk[i]);
                if (explained < kOnPlsMinExplainedFraction * block_ss[i]) {
                    significant = false;
                    break;
                }
            }
            if (!significant) break;
        }
        for (std::size_t i = 0; i < nb; ++i) {
            for (std::size_t f = 0; f < pb[i]; ++f) {
                W_pred[i][f * kk + static_cast<std::size_t>(k)] = wk[i][f];
                P_pred[i][f * kk + static_cast<std::size_t>(k)] = pk[i][f];
            }
            for (std::size_t r = 0; r < n; ++r) {
                T_pred[i][r * kk + static_cast<std::size_t>(k)] = tk[i][r];
            }
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t f = 0; f < pb[i]; ++f) {
                    Xc[i][r * pb[i] + f] -= tk[i][r] * pk[i][f];
                }
            }
        }
        ++fitted_joint;
    }

    // Pack the model. joint_loadings/scores/unique_loadings hold the
    // canonical OnPLS quantities.
    out.n_blocks = static_cast<std::int32_t>(nb);
    out.n_joint = n_joint;
    out.n_unique_per_block = n_unique_per_block;
    out.x_mean_per_block = std::move(means);
    out.unique_weights_per_block = std::move(Wo);
    out.joint_weights_per_block = std::move(W_pred);
    out.joint_loadings_per_block = std::move(P_pred);
    out.joint_scores_per_block = std::move(T_pred);
    out.unique_loadings_per_block.assign(nb, {});
    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t pi = pb[b];
        const std::size_t nu =
            static_cast<std::size_t>(n_unique_per_block[b]);
        std::vector<double> Po_packed(pi * nu, 0.0);
        for (std::size_t kc = 0; kc < std::min(nu, ortho_cols[b]); ++kc) {
            for (std::size_t f = 0; f < pi; ++f) {
                Po_packed[f * nu + kc] = Po[b][kc * pi + f];
            }
        }
        out.unique_loadings_per_block[b] = std::move(Po_packed);
    }

    // Step 5: in-sample reconstruction X̂_b for every block, matching
    // `OnPLS.predict(blocks)[b]`, from the joint scores of the training rows.
    std::vector<std::vector<double>> Tpred;
    const n4m_status_t score_status = on_pls_joint_scores(ctx, out, X_blocks, Tpred);
    if (score_status != N4M_OK) return score_status;
    const std::vector<std::vector<double>>& P_joint = out.joint_loadings_per_block;
    // Accumulate X̂_w from connected-block scores per component.
    std::vector<std::vector<double>> Xhat(nb);
    for (std::size_t w = 0; w < nb; ++w) {
        const std::size_t pw = pb[w];
        Xhat[w].assign(n * pw, 0.0);
        for (std::int32_t k = 0; k < fitted_joint; ++k) {
            std::vector<std::size_t> contrib;
            for (std::size_t i = 0; i < nb; ++i) {
                if (pred_comp[i][w] > 0) contrib.push_back(i);
            }
            if (contrib.empty()) continue;
            const std::size_t ndim = contrib.size();
            std::vector<double> Tiks(n * ndim, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < ndim; ++c) {
                    Tiks[r * ndim + c] = Tpred[contrib[c]][r * kk +
                        static_cast<std::size_t>(k)];
                }
            }
            std::vector<double> Tiks_pinv;
            on_pls_pinv(Tiks, n, ndim, Tiks_pinv);
            std::vector<double> Twk(n, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                Twk[r] = Tpred[w][r * kk + static_cast<std::size_t>(k)];
            }
            std::vector<double> beta(ndim, 0.0);
            for (std::size_t c = 0; c < ndim; ++c) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += Tiks_pinv[c * n + r] * Twk[r];
                }
                beta[c] = s;
            }
            std::vector<double> Thatwk(n, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                double s = 0.0;
                for (std::size_t c = 0; c < ndim; ++c) {
                    s += Tiks[r * ndim + c] * beta[c];
                }
                Thatwk[r] = s;
            }
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t f = 0; f < pw; ++f) {
                    Xhat[w][r * pw + f] += Thatwk[r] *
                        P_joint[w][f * kk + static_cast<std::size_t>(k)];
                }
            }
        }
    }

    // block_reconstruction_per_block is the sign- and rotation-invariant
    // prediction used by the parity gate.
    out.block_reconstruction_per_block = std::move(Xhat);

    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t on_pls_joint_scores(Context& ctx,
                                 const OnPlsResult& model,
                                 const std::vector<n4m_matrix_view_t>& X_blocks,
                                 std::vector<std::vector<double>>& scores) {
    const std::size_t nb = static_cast<std::size_t>(model.n_blocks);
    const std::size_t kk = static_cast<std::size_t>(model.n_joint);
    if (X_blocks.size() != nb) {
        ctx.set_error("OnPLS scores need one view per fitted block");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    scores.assign(nb, {});
    for (std::size_t i = 0; i < nb; ++i) {
        const std::size_t pi = model.x_mean_per_block[i].size();
        if (static_cast<std::size_t>(X_blocks[i].cols) != pi ||
            X_blocks[i].rows != X_blocks[0].rows) {
            ctx.set_error("OnPLS block shapes do not match the fitted model");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        std::vector<double> Xi;
        const n4m_status_t status = copy_matrix(ctx, X_blocks[i], "X_block", Xi);
        if (status != N4M_OK) return status;
        const std::size_t n = static_cast<std::size_t>(X_blocks[i].rows);
        subtract_means(Xi, n, pi, model.x_mean_per_block[i]);
        const std::vector<double>& Wo = model.unique_weights_per_block[i];
        const std::vector<double>& Po = model.unique_loadings_per_block[i];
        const std::size_t nu = static_cast<std::size_t>(model.n_unique_per_block[i]);
        for (std::size_t kc = 0; kc < Wo.size() / pi; ++kc) {
            for (std::size_t r = 0; r < n; ++r) {
                double t = 0.0;
                for (std::size_t f = 0; f < pi; ++f) t += Xi[r * pi + f] * Wo[kc * pi + f];
                for (std::size_t f = 0; f < pi; ++f) Xi[r * pi + f] -= t * Po[f * nu + kc];
            }
        }
        const std::vector<double>& W = model.joint_weights_per_block[i];
        const std::vector<double>& P = model.joint_loadings_per_block[i];
        scores[i].assign(n * kk, 0.0);
        for (std::size_t k = 0; k < kk; ++k) {
            for (std::size_t r = 0; r < n; ++r) {
                double t = 0.0;
                for (std::size_t f = 0; f < pi; ++f) t += Xi[r * pi + f] * W[f * kk + k];
                scores[i][r * kk + k] = t;
                for (std::size_t f = 0; f < pi; ++f) Xi[r * pi + f] -= t * P[f * kk + k];
            }
        }
    }
    return N4M_OK;
}

// ---------- ROSA --------------------------------------------------------

n4m_status_t fit_rosa(Context& ctx,
                      const Config& cfg,
                      const std::vector<n4m_matrix_view_t>& X_blocks,
                      const n4m_matrix_view_t& Y,
                      std::int32_t n_components,
                      bool canonical,
                      RosaResult& out) {
    (void)cfg;
    out = RosaResult{};
    if (X_blocks.empty()) {
        ctx.set_error("ROSA requires at least one X block");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_components < 1) {
        ctx.set_error("ROSA n_components must be >= 1");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::int64_t n_rows = Y.rows;
    for (const auto& X : X_blocks) {
        if (X.rows != n_rows) {
            ctx.set_error("all X blocks must match Y row count");
            return N4M_ERR_SHAPE_MISMATCH;
        }
    }

    std::vector<double> Y_buf;
    n4m_status_t status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(n_rows);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    const std::size_t n_blocks = X_blocks.size();
    std::vector<std::vector<double>> X_bufs(n_blocks);
    std::vector<std::size_t> p_block(n_blocks, 0);
    std::vector<std::size_t> offsets(n_blocks, 0);
    std::size_t p_total = 0;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        offsets[b] = p_total;
        p_total += static_cast<std::size_t>(X_blocks[b].cols);
    }
    out.x_mean.assign(p_total, 0.0);
    // x_maps[b] (p_total × p_b): the deflated block b as a linear map of the
    // centered concatenated row; score_maps[a] (p_total): score a likewise.
    std::vector<std::vector<double>> x_maps(n_blocks);
    std::vector<std::vector<double>> score_maps;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        status = copy_matrix(ctx, X_blocks[b], "X_block", X_bufs[b]);
        if (status != N4M_OK) return status;
        p_block[b] = static_cast<std::size_t>(X_blocks[b].cols);
        std::vector<double> mean;
        column_means(X_bufs[b], n, p_block[b], mean);
        subtract_means(X_bufs[b], n, p_block[b], mean);
        clear_constant_columns(X_bufs[b], n, mean);
        std::copy(mean.begin(), mean.end(),
                  out.x_mean.begin() + static_cast<std::ptrdiff_t>(offsets[b]));
        x_maps[b].assign(p_total * p_block[b], 0.0);
        for (std::size_t f = 0; f < p_block[b]; ++f) {
            x_maps[b][(offsets[b] + f) * p_block[b] + f] = 1.0;
        }
    }
    column_means(Y_buf, n, q, out.y_mean);
    const auto original = cfg.recycle_response_means ? Y_buf : std::vector<double>{};
    if (cfg.recycle_response_means) {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < q; ++j)
                Y_buf[i * q + j] -= out.y_mean[(j * n + i) % q];
    } else {
        subtract_means(Y_buf, n, q, out.y_mean);
    }

    out.n_components = n_components;
    out.selected_block_per_component.assign(
        static_cast<std::size_t>(n_components), 0);
    out.predictions.assign(n * q, 0.0);
    out.coefficients.assign(p_total * q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t target = 0; target < q; ++target) {
            out.predictions[i * q + target] = out.y_mean[target];
        }
    }

    std::vector<double> Y_residual = Y_buf;
    std::vector<std::vector<double>> previous_scores;  // shared across blocks
    // multiblock::rosa never deflates the blocks: the canonical rule needs
    // Z = X_b W0 on the centred block (W0 = X_b' R is the same on the
    // deflated block, because R is orthogonal to every earlier score).
    const std::vector<std::vector<double>> X_centred =
        (canonical && q > 1) ? X_bufs : std::vector<std::vector<double>>{};

    // Rounding error of X_b'Y: a block gives no component from a smaller one.
    const std::size_t steps = n + std::min(static_cast<std::size_t>(n_components), n);
    const double y_error = rounding_error(Y_buf, out.y_mean, {}, steps);
    std::vector<double> floor(n_blocks);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const auto first = out.x_mean.begin() + static_cast<std::ptrdiff_t>(offsets[b]);
        const std::vector<double> mean(first, first + static_cast<std::ptrdiff_t>(p_block[b]));
        floor[b] = rounding_error(X_bufs[b], mean, {}, steps) * std::sqrt(squared_norm(Y_buf)) +
                   y_error * std::sqrt(squared_norm(X_bufs[b]));
    }

    for (std::int32_t comp = 0; comp < n_components; ++comp) {
        std::int32_t best_block = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        std::vector<double> best_w;
        std::vector<double> best_t;
        std::vector<double> best_projections;

        for (std::size_t b = 0; b < n_blocks; ++b) {
            // Compute X_b' Y_residual.
            const std::size_t pb = p_block[b];
            std::vector<double> S(pb * q, 0.0);
            for (std::size_t f = 0; f < pb; ++f) {
                for (std::size_t target = 0; target < q; ++target) {
                    double s = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        s += X_bufs[b][i * pb + f] *
                             Y_residual[i * q + target];
                    }
                    S[f * q + target] = s;
                }
            }
            std::vector<double> w;
            if (!(std::sqrt(squared_norm(S)) > floor[b])) continue;
            const bool found = (canonical && q > 1)
                ? canonical_direction(X_centred[b], n, pb, Y_residual, q, S, w)
                : dominant_direction(S, pb, q, w, 0.0);
            if (!found) continue;
            std::vector<double> t(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t f = 0; f < pb; ++f) {
                    t[i] += X_bufs[b][i * pb + f] * w[f];
                }
            }
            // Orthogonalize t against previous scores. Less than 1e-7 of it is rounding, not a component.
            const double raw = squared_norm(t);
            std::vector<double> projections(previous_scores.size(), 0.0);
            for (std::size_t j = 0; j < previous_scores.size(); ++j) {
                const std::vector<double>& prev = previous_scores[j];
                const double tt_prev = squared_norm(prev);
                if (!(tt_prev > 0.0)) continue;
                double proj = 0.0;
                for (std::size_t i = 0; i < n; ++i) proj += prev[i] * t[i];
                proj /= tt_prev;
                for (std::size_t i = 0; i < n; ++i) t[i] -= proj * prev[i];
                projections[j] = proj;
            }
            const double tt = squared_norm(t);
            if (!(tt > 1e-14 * raw)) continue;
            // Score = correlation with Y_residual squared norm.
            double score = 0.0;
            for (std::size_t target = 0; target < q; ++target) {
                double dot_val = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    dot_val += t[i] * Y_residual[i * q + target];
                }
                score += dot_val * dot_val / tt;
            }
            if (score > best_score) {
                best_score = score;
                best_block = static_cast<std::int32_t>(b);
                best_w = std::move(w);
                best_t = std::move(t);
                best_projections = std::move(projections);
            }
        }

        if (best_block < 0) break;
        out.selected_block_per_component[static_cast<std::size_t>(comp)] =
            best_block;
        // Compute Y loadings and add contribution.
        const double tt = squared_norm(best_t);
        std::vector<double> q_load(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s += Y_residual[i * q + target] * best_t[i];
            }
            q_load[target] = s / tt;
        }
        // rosa.fit uses the recycled response for block selection only.
        // Its final loadings project the original response on each score.
        auto reported = q_load;
        if (cfg.recycle_response_means) {
            for (std::size_t j = 0; j < q; ++j) {
                double dot = 0;
                for (std::size_t i = 0; i < n; ++i) dot += original[i * q + j] * best_t[i];
                reported[j] = dot / tt;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t target = 0; target < q; ++target) {
                const double contribution = best_t[i] * q_load[target];
                out.predictions[i * q + target] += best_t[i] * reported[target];
                Y_residual[i * q + target] -= contribution;
            }
        }
        const auto bb = static_cast<std::size_t>(best_block);
        const std::size_t pb = p_block[bb];
        // Compute residual block loading p_load = X_b' t / (t.t)
        std::vector<double> p_load(pb, 0.0);
        for (std::size_t f = 0; f < pb; ++f) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s += X_bufs[bb][i * pb + f] * best_t[i];
            }
            p_load[f] = s / tt;
        }
        // The same score, deflation and response loading as linear maps of
        // the centered row: t = X_b w - sum_j proj_j t_j.
        std::vector<double> score_map(p_total, 0.0);
        for (std::size_t r = 0; r < p_total; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < pb; ++f) s += x_maps[bb][r * pb + f] * best_w[f];
            for (std::size_t j = 0; j < score_maps.size(); ++j) {
                s -= best_projections[j] * score_maps[j][r];
            }
            score_map[r] = s;
            for (std::size_t f = 0; f < pb; ++f) x_maps[bb][r * pb + f] -= s * p_load[f];
            for (std::size_t target = 0; target < q; ++target) {
                out.coefficients[r * q + target] += s * reported[target];
            }
        }
        // Deflate the chosen X block by t.
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < pb; ++f) {
                X_bufs[bb][i * pb + f] -= best_t[i] * p_load[f];
            }
        }
        previous_scores.push_back(best_t);
        score_maps.push_back(std::move(score_map));
    }
    out.n_components_used = static_cast<std::int32_t>(previous_scores.size());

    ctx.clear_error();
    return N4M_OK;
}

}  // namespace n4m::core
