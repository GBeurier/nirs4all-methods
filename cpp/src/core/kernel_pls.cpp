// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/component_count.hpp"
#include "core/kernel_pls.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <vector>

#include "core/common/centring.hpp"
#include "core/common/linalg.h"
#include "core/common/svd.h"
#include "core/common/linalg.hpp"
#include "core/common/matrix_view.hpp"
#include "core/model.hpp"

namespace n4m::core {

namespace {

[[nodiscard]] n4m_status_t copy_matrix(Context& ctx,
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

// Linear, RBF and polynomial entries; compute_gram evaluates sigmoid entries.
double kernel_value(KernelType kernel, double gamma, double coef0,
                    std::int32_t degree,
                    const double* a, const double* b, std::size_t p) {
    if (kernel == KernelType::LINEAR) {
        double s = 0.0;
        for (std::size_t i = 0; i < p; ++i) s += a[i] * b[i];
        return s;
    }
    if (kernel == KernelType::RBF) {
        double sumsq = 0.0;
        for (std::size_t i = 0; i < p; ++i) {
            const double d = a[i] - b[i];
            sumsq += d * d;
        }
        return std::exp(-gamma * sumsq);
    }
    double dot_val = 0.0;
    for (std::size_t i = 0; i < p; ++i) dot_val += a[i] * b[i];
    return std::pow(gamma * dot_val + coef0, static_cast<double>(degree));
}

// Sigmoid entries tanh(z) saturate at -1 or +1 for large |z|. Near
// saturation, tanh(z) rounds to within a few ulps of +-1 and the centering
// below cancels almost every remaining significant digit. Centering removes
// a common offset from training and query columns. Double centering also
// removes an independent offset from each query row. Evaluate the distance
// from the saturation level directly:
//   tanh(z) - 1 = -2 / (1 + exp(2 z)),  tanh(z) + 1 = 2 / (1 + exp(-2 z)),
// both evaluated with full relative precision. `level` is -1, 0 or +1.
double sigmoid_entry(double z, int level) {
    if (level > 0) return -2.0 / (1.0 + std::exp(2.0 * z));
    if (level < 0) return 2.0 / (1.0 + std::exp(-2.0 * z));
    return std::tanh(z);
}

// Saturation level nearest to the mean entry tanh(z) of a block of
// arguments: the constant that centering removes from that block.
int sigmoid_level(const double* z, std::size_t count) {
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) sum += std::tanh(z[i]);
    const double mean = sum / static_cast<double>(count);
    if (mean > 0.5) return 1;
    if (mean < -0.5) return -1;
    return 0;
}

// `per_row_level` selects one sigmoid saturation level per row (prediction
// rows are centered independently) instead of one for the whole matrix (the
// doubly centered training Gram matrix).
int compute_gram(KernelType kernel, double gamma, double coef0,
                 std::int32_t degree,
                 const std::vector<double>& X1, std::size_t n1,
                 const std::vector<double>& X2, std::size_t n2,
                 std::size_t p, bool per_row_level,
                 std::optional<int> fixed_level,
                 std::vector<double>& K) {
    K.assign(n1 * n2, 0.0);
    if (kernel != KernelType::SIGMOID) {
        for (std::size_t i = 0; i < n1; ++i) {
            for (std::size_t j = 0; j < n2; ++j) {
                K[i * n2 + j] = kernel_value(kernel, gamma, coef0, degree,
                                             X1.data() + i * p,
                                             X2.data() + j * p, p);
            }
        }
        return 0;
    }
    // Sigmoid arguments z = gamma <x1, x2> + coef0 first, then the entries.
    for (std::size_t i = 0; i < n1; ++i) {
        for (std::size_t j = 0; j < n2; ++j) {
            const double* a = X1.data() + i * p;
            const double* b = X2.data() + j * p;
            double dot_val = 0.0;
            for (std::size_t f = 0; f < p; ++f) dot_val += a[f] * b[f];
            K[i * n2 + j] = gamma * dot_val + coef0;
        }
    }
    const std::size_t blocks = per_row_level ? n1 : 1U;
    const std::size_t width = per_row_level ? n2 : n1 * n2;
    int level = 0;
    for (std::size_t block = 0; block < blocks; ++block) {
        double* z = K.data() + block * width;
        level = fixed_level ? *fixed_level : sigmoid_level(z, width);
        for (std::size_t i = 0; i < width; ++i) z[i] = sigmoid_entry(z[i], level);
    }
    return level;
}

double squared_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return s;
}

// SIMPLS regression on the centered Gram matrix `K_c` (n x n, symmetric,
// row & column means already zero) against centered target `Y_c` (n x q).
//
// `K_c` itself is the design matrix: the cross-covariance is K_c^T Y_c and
// each score is t = K_c r, as in ordinary PLS on a predictor matrix of n
// columns. This matches `pls::plsr(Y ~ K_c, ncomp=a, method="simpls",
// scale=FALSE)` from the R `pls` package. For one response the R `plsr`
// default (`kernelpls`, Dayal & MacGregor 1997, where "kernel" names the X'X
// cross-product trick, not a kernel method) gives the same coefficients. For
// several responses it does not: `kernelpls` computes NIPALS PLS2 directions
// and SIMPLS deflates the cross-covariance instead, so the reference for this
// estimator is `method = "simpls"`.
//
// Rosipal & Trejo's (2001) kernel PLS instead scores with
// t = K_c u and deflates the Gram matrix on both sides,
// K <- (I - t t') K (I - t t'). The two estimators can agree when K_c is a
// projector, as in the saturated RBF limit. The benchmark controls show
// different predictions with a linear kernel too. See parity/SCIENTIFIC_QUALIFICATION.md,
// "MIR-PLS, fused sparse PLS and kernel PLS references".
//
// Returns regression coefficients B (n x q row-major). In-sample predictions
// follow `Yhat = K_c @ B + y_mean`; out-of-sample predictions use the
// centered test-vs-train Gram matrix K_test_c.
//
// The fit stops when the residual covariance is not larger than `floor`, its
// rounding error: K_c or Y_c holds no further component.
[[nodiscard]] n4m_status_t simpls_kc_coefficients(
    Context& ctx,
    const std::vector<double>& K_c,   // n x n row-major
    const std::vector<double>& Y_c,   // n x q row-major (already y-centered)
    std::size_t n, std::size_t q,
    std::size_t a_requested, double floor,
    std::vector<double>& coefficients,  // n x q row-major
    std::int32_t& used) {
    (void)ctx;  // currently no error-message channel used inside SIMPLS
    coefficients.assign(n * q, 0.0);
    if (a_requested == 0U) {
        return N4M_OK;
    }

    // S = K_c^T @ Y_c  (n x q). K_c is symmetric, so K_c^T == K_c. We use
    // gemm with Trans_Yes so the math reads identical to the canonical
    // SIMPLS in core/model.cpp::fit_pls_regression_simpls.
    std::vector<double> S(n * q, 0.0);
    n4m::linalg::gemm(n4m::linalg::Trans_Yes, n4m::linalg::Trans_No,
                       n, q, n,
                       1.0,
                       K_c.data(), n,
                       Y_c.data(), q,
                       0.0,
                       S.data(), q);

    // Working buffers for components actually retained.
    std::vector<double> R_mat(n * a_requested, 0.0);   // rotations (one column per comp)
    std::vector<double> Q_mat(q * a_requested, 0.0);   // y_loadings
    std::vector<double> V_mat(n * a_requested, 0.0);   // deflation basis

    std::size_t a_used = 0;

    for (std::size_t comp = 0; comp < a_requested; ++comp) {
        // 1. Dominant left singular vector of S → `r` of length n.
        std::vector<double> r(n, 0.0);
        if (q == 1U) {
            // Single-target shortcut: r = S[:, 0] / ||S[:, 0]||.
            double rn = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                r[i] = S[i * q + 0];
                rn += r[i] * r[i];
            }
            if (!(std::sqrt(rn) > floor)) break;
            const double inv = 1.0 / std::sqrt(rn);
            for (double& v : r) v *= inv;
        } else {
            // Multi-target: power-iteration on S^T S to extract the
            // dominant left singular direction. Match the convention of
            // core/model.cpp::dominant_left_singular_direction so signs and
            // iteration ordering line up with R's SVD-based simpls.fit.
            std::size_t best_target = 0;
            double best_norm = 0.0;
            for (std::size_t t = 0; t < q; ++t) {
                double nrm = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double v = S[i * q + t];
                    nrm += v * v;
                }
                if (nrm > best_norm) {
                    best_norm = nrm;
                    best_target = t;
                }
            }
            if (!(std::sqrt(best_norm) > floor)) break;
            const double inv = 1.0 / std::sqrt(best_norm);
            for (std::size_t i = 0; i < n; ++i) {
                r[i] = S[i * q + best_target] * inv;
            }
            std::vector<double> right(q, 0.0);
            std::vector<double> next_r(n, 0.0);
            constexpr int kMaxIter = 500;
            const double stop_tol = 1e-13;
            bool converged = false;
            for (int it = 0; it < kMaxIter; ++it) {
                // right = S^T r
                for (std::size_t t = 0; t < q; ++t) {
                    double s = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        s += S[i * q + t] * r[i];
                    }
                    right[t] = s;
                }
                const double rn = std::sqrt(squared_norm(right));
                if (!(rn > 0.0)) { converged = false; break; }
                for (double& v : right) v /= rn;
                // next_r = S right
                for (std::size_t i = 0; i < n; ++i) {
                    double s = 0.0;
                    for (std::size_t t = 0; t < q; ++t) {
                        s += S[i * q + t] * right[t];
                    }
                    next_r[i] = s;
                }
                const double ln = std::sqrt(squared_norm(next_r));
                if (!(ln > 0.0)) { converged = false; break; }
                for (double& v : next_r) v /= ln;
                double dotrr = 0.0;
                for (std::size_t i = 0; i < n; ++i) dotrr += next_r[i] * r[i];
                if (dotrr < 0.0) for (double& v : next_r) v = -v;
                double diff = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double d = next_r[i] - r[i];
                    diff += d * d;
                }
                r = next_r;
                if (diff < stop_tol * stop_tol) { converged = true; break; }
            }
            if (!converged) break;
        }

        // 2. x_score t = K_c r ; t /= ||t|| ; r /= ||t||.
        std::vector<double> t(n, 0.0);
        n4m::linalg::gemv(n4m::linalg::Trans_No, n, n, 1.0,
                          K_c.data(), r.data(), 0.0, t.data());
        const double t_norm = std::sqrt(squared_norm(t));
        if (!(t_norm > 0.0)) break;
        const double inv_t = 1.0 / t_norm;
        for (double& v : t) v *= inv_t;
        for (double& v : r) v *= inv_t;

        // 3. p_loading = K_c^T t  (length n) ; q_loading = Y_c^T t (length q).
        std::vector<double> p_load(n, 0.0);
        n4m::linalg::gemv(n4m::linalg::Trans_Yes, n, n, 1.0,
                          K_c.data(), t.data(), 0.0, p_load.data());
        std::vector<double> q_load(q, 0.0);
        n4m::linalg::gemv(n4m::linalg::Trans_Yes, n, q, 1.0,
                          Y_c.data(), t.data(), 0.0, q_load.data());

        // 4. Deflation basis v_k = orth(p_load against V_{1..k-1}).
        std::vector<double> v(p_load);
        for (std::size_t prev = 0; prev < comp; ++prev) {
            double dotp = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                dotp += V_mat[i * a_requested + prev] * v[i];
            }
            for (std::size_t i = 0; i < n; ++i) {
                v[i] -= V_mat[i * a_requested + prev] * dotp;
            }
        }
        const double v_norm = std::sqrt(squared_norm(v));
        if (!(v_norm > 0.0)) break;
        const double inv_v = 1.0 / v_norm;
        for (double& x : v) x *= inv_v;

        // 5. Store r, q_load, v in the kth column.
        for (std::size_t i = 0; i < n; ++i) {
            R_mat[i * a_requested + comp] = r[i];
            V_mat[i * a_requested + comp] = v[i];
        }
        for (std::size_t target = 0; target < q; ++target) {
            Q_mat[target * a_requested + comp] = q_load[target];
        }

        // 6. Deflate S := S - v (v^T S).
        std::vector<double> vts(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s += v[i] * S[i * q + target];
            }
            vts[target] = s;
        }
        n4m::linalg::ger(n, q, -1.0, v.data(), vts.data(), S.data(), q);

        a_used = comp + 1;
    }

    used = static_cast<std::int32_t>(a_used);
    if (a_used == 0U) {
        // Nothing useful extracted — coefficients stay zero, predictions
        // collapse to y_mean (the analytic best when no signal is found).
        return N4M_OK;
    }

    // 7. coefficients = R @ Q^T  with the columns 0..a_used-1.
    //    Express as a single GEMM by packing the active columns.
    std::vector<double> R_packed(n * a_used, 0.0);
    std::vector<double> Q_packed(q * a_used, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < a_used; ++k) {
            R_packed[i * a_used + k] = R_mat[i * a_requested + k];
        }
    }
    for (std::size_t target = 0; target < q; ++target) {
        for (std::size_t k = 0; k < a_used; ++k) {
            Q_packed[target * a_used + k] = Q_mat[target * a_requested + k];
        }
    }
    // B (n x q) = R_packed (n x a_used) * Q_packed^T (a_used x q).
    n4m::linalg::gemm(n4m::linalg::Trans_No, n4m::linalg::Trans_Yes,
                       n, q, a_used,
                       1.0,
                       R_packed.data(), a_used,
                       Q_packed.data(), a_used,
                       0.0,
                       coefficients.data(), q);
    return N4M_OK;
}

// Least squares on the response-only scores, which need not be orthogonal.
[[nodiscard]] n4m_status_t response_only_coefficients(
    const std::vector<std::vector<double>>& scores,
    const std::vector<std::vector<double>>& directions,
    const std::vector<double>& response, std::size_t n, std::size_t q,
    std::vector<double>& alpha) {
    const std::size_t count = scores.size();
    if (count == 0) return N4M_OK;
    const auto rows = static_cast<std::int64_t>(n);
    const auto cols = static_cast<std::int64_t>(count);
    std::vector<double> qr(n * count), tau(count), target(n), coefficients(count);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t a = 0; a < count; ++a) qr[i * count + a] = scores[a][i];
    }
    auto status = n4m_householder_qr(qr.data(), rows, cols, tau.data());
    if (status != N4M_OK) return status;
    for (std::size_t j = 0; j < q; ++j) {
        for (std::size_t i = 0; i < n; ++i) target[i] = response[i * q + j];
        status = n4m_apply_qt(qr.data(), rows, cols, tau.data(), target.data());
        if (status != N4M_OK) return status;
        status = n4m_back_solve_R(qr.data(), rows, cols, target.data(), coefficients.data());
        if (status != N4M_OK) return status;
        for (std::size_t a = 0; a < count; ++a) {
            for (std::size_t i = 0; i < n; ++i) {
                alpha[i * q + j] += directions[a][i] * coefficients[a];
            }
        }
    }
    return N4M_OK;
}

// Rosipal and Trejo (2001), Section 4. Deflate the centered Gram matrix
// on both sides and the centered responses on the left. Track the dual
// directions that map the original Gram matrix to each deflated score.
// This triangular orthogonalization evaluates Eq. (10) without an inverse.
// The fit stops at the rounding errors `gram_floor` and `response_floor`.
[[nodiscard]] n4m_status_t rosipal_trejo_coefficients(
    Context& ctx, std::vector<double>& gram, std::vector<double>& response,
    std::size_t n, std::size_t q, KernelPlsResult& out, bool response_only,
    double gram_floor, double response_floor) {
    constexpr double tolerance = 1e-13;
    const int max_iter = response_only ? 1000 : 500;
    const auto requested = static_cast<std::size_t>(out.n_components);
    const auto limit = std::min(requested, n - 1);
    const auto original_gram = response_only ? std::vector<double>{} : gram;
    const auto original_response = response_only ? response : std::vector<double>{};

    std::vector<double> t(n), u(n), next_u(n), previous_t(n), dual(n), gram_t(n), loading(q);
    std::vector<std::vector<double>> scores, directions, original_gram_scores;
    for (std::size_t component = 0; component < limit; ++component) {
        // Start from the first non-null residual response column. A fixed
        // seed direction makes the otherwise arbitrary NIPALS start repeatable.
        double u_norm = 0.0;
        for (std::size_t j = 0; j < q; ++j) {
            for (std::size_t i = 0; i < n; ++i) next_u[i] = response[i * q + j];
            const double norm = std::sqrt(squared_norm(next_u));
            if (norm > u_norm) {
                u_norm = norm;
                u.swap(next_u);
            }
            if (!response_only && u_norm > response_floor) break;
        }
        if (u_norm <= response_floor) break;
        if (!response_only) {
            for (double& value : u) value /= u_norm;
        }
        std::fill(previous_t.begin(), previous_t.end(), 0.0);

        double t_norm = 0.0;
        bool converged = false;
        for (int iteration = 0; iteration < max_iter; ++iteration) {
            for (std::size_t i = 0; i < n; ++i) {
                const auto* row = gram.data() + i * n;
                t[i] = std::inner_product(row, row + n, u.begin(), 0.0);
            }
            t_norm = std::sqrt(squared_norm(t));
            if (t_norm <= gram_floor) break;
            for (double& value : t) value /= t_norm;

            std::fill(loading.begin(), loading.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < q; ++j) loading[j] += response[i * q + j] * t[i];
            }

            // The bilateral PLS1 direction converges in one pass.
            if (q == 1 && !response_only) {
                converged = true;
                break;
            }
            for (std::size_t i = 0; i < n; ++i) {
                next_u[i] = std::inner_product(loading.begin(), loading.end(),
                                               response.data() + i * q, 0.0);
            }
            const double next_norm = response_only ? squared_norm(loading)
                                                   : std::sqrt(squared_norm(next_u));
            if (next_norm <= (response_only ? tolerance : 0.0)) break;
            double change = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                next_u[i] /= next_norm;
                const double difference = response_only ? t[i] - previous_t[i]
                                                        : next_u[i] - u[i];
                change += difference * difference;
            }
            if (response_only) previous_t = t;
            if (change <= tolerance * tolerance) {
                converged = true;
                break;
            }
            u.swap(next_u);
        }
        if (t_norm <= gram_floor) break;
        if (!converged) {
            ctx.set_error("Rosipal-Trejo kernel PLS direction did not converge");
            return N4M_ERR_CONVERGENCE_FAILED;
        }

        dual = u;
        if (response_only) {
            for (double& value : dual) value /= t_norm;
            directions.push_back(dual);
            scores.push_back(t);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < q; ++j) response[i * q + j] -= t[i] * loading[j];
            }
            continue;
        }
        for (const auto& score : scores) {
            const double projection = std::inner_product(score.begin(), score.end(),
                                                         dual.begin(), 0.0);
            for (std::size_t i = 0; i < n; ++i) dual[i] -= projection * score[i];
        }
        for (double& value : dual) value /= t_norm;
        for (std::size_t k = 0; k < directions.size(); ++k) {
            const auto& kt = original_gram_scores[k];
            const double projection = std::inner_product(kt.begin(), kt.end(), dual.begin(), 0.0);
            for (std::size_t i = 0; i < n; ++i) dual[i] -= projection * directions[k][i];
        }
        directions.push_back(dual);
        scores.push_back(t);
        auto& original_kt = original_gram_scores.emplace_back(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto* row = original_gram.data() + i * n;
            original_kt[i] = std::inner_product(row, row + n, t.begin(), 0.0);
            const auto* deflated_row = gram.data() + i * n;
            gram_t[i] = std::inner_product(deflated_row, deflated_row + n, t.begin(), 0.0);
            for (std::size_t j = 0; j < q; ++j) {
                out.alpha[i * q + j] += dual[i] * loading[j];
                response[i * q + j] -= t[i] * loading[j];
            }
        }
        const double t_kt = std::inner_product(t.begin(), t.end(), gram_t.begin(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                gram[i * n + j] += t[i] * t_kt * t[j] - t[i] * gram_t[j] - gram_t[i] * t[j];
            }
        }
    }
    out.n_components = static_cast<std::int32_t>(scores.size());
    out.n_components_used = out.n_components;
    if (response_only) {
        const auto status = response_only_coefficients(scores, directions, original_response,
                                                       n, q, out.alpha);
        if (status != N4M_OK) ctx.set_error("could not solve response-only kernel PLS scores");
        return status;
    }
    return N4M_OK;
}

// Rantalainen et al. (2007), kernel OPLS. Keep dual coefficients for
// each score so the same projection can be applied to a query Gram row.
// No query-query Gram matrix or training deflation history is exported.
n4m_status_t orthogonal_kernel_coefficients(Context& ctx, const std::vector<double>& kernel,
                                            const std::vector<double>& y, std::size_t n,
                                            std::size_t q, std::size_t a, std::size_t orth,
                                            std::vector<double>& alpha) {
    if (a > q || a >= n || orth >= n - a) {
        ctx.set_error("K-OPLS needs predictive rank <= target count and total rank < rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    using Vec = std::vector<double>;
    // Multiply by a dense block with optional transpose of the left operand.
    const auto product = [](const Vec& l, const Vec& r, std::size_t m, std::size_t k,
                            std::size_t cols, bool transpose = false) {
        Vec result(m * cols);
        n4m::linalg::gemm(transpose ? n4m::linalg::Trans_Yes : n4m::linalg::Trans_No,
                          n4m::linalg::Trans_No, m, cols, k, 1.0, l.data(), transpose ? m : k,
                          r.data(), cols, 0.0, result.data(), cols);
        return result;
    };
    const auto left_vectors = [](Vec m, std::size_t width, Vec& u, Vec& sigma) {
        Vec vt(width * width);
        u.resize(width * width);
        sigma.resize(width);
        const auto size = static_cast<std::int64_t>(width);
        return n4m_svd_compact(m.data(), size, size, u.data(), sigma.data(), vt.data());
    };
    const double eps = 16.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(n);
    Vec c, sigma;
    auto st = left_vectors(product(y, product(kernel, y, n, n, q), q, n, q, true), q, c, sigma);
    if (st != N4M_OK) return st;
    if (!(sigma[a - 1] > eps * sigma[0])) {
        ctx.set_error("K-OPLS response rank is unresolved");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    Vec loadings(q * a);
    for (std::size_t j = 0; j < q; ++j)
        std::copy_n(c.begin() + static_cast<std::ptrdiff_t>(j * q), a,
                    loadings.begin() + static_cast<std::ptrdiff_t>(j * a));
    const auto u = product(y, loadings, n, q, a);
    Vec dual = u;
    for (std::size_t j = 0; j < dual.size(); ++j) dual[j] /= std::sqrt(sigma[j % a]);
    Vec t = product(kernel, dual, n, n, a);
    std::vector<Vec> directions, scores;
    for (std::size_t h = 0; h < orth; ++h) {
        // T is orthogonal to earlier removed scores. Thus T'K_h T
        // equals T'K T without forming a new n by n matrix.
        const auto kt = product(kernel, t, n, n, a);
        auto residual = product(t, kt, a, n, a, true);
        const auto tt = product(t, t, a, n, a, true);
        const auto explained = product(tt, tt, a, a, a);
        double magnitude = 0.0;
        for (std::size_t j = 0; j < residual.size(); ++j) {
            magnitude = std::max(magnitude, std::abs(residual[j]));
            residual[j] -= explained[j];
        }
        Vec vectors, values;
        st = left_vectors(std::move(residual), a, vectors, values);
        if (st != N4M_OK) return st;
        if (!(values[0] > eps * magnitude)) {
            ctx.set_error("K-OPLS orthogonal direction is unresolved");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        Vec direction(a);
        for (std::size_t k = 0; k < a; ++k) direction[k] = vectors[k * a];
        auto b = product(t, direction, n, a, 1);
        auto o = product(kt, direction, n, a, 1);
        for (std::size_t k = 0; k < h; ++k) {
            const double dot = std::inner_product(o.begin(), o.end(), scores[k].begin(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                o[i] -= dot * scores[k][i];
                b[i] -= dot * directions[k][i];
            }
        }
        const auto projection = product(tt, direction, a, a, 1);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < a; ++j) {
                b[i] -= dual[i * a + j] * projection[j];
                o[i] -= t[i * a + j] * projection[j];
            }
        }
        const double norm = std::sqrt(std::inner_product(o.begin(), o.end(), o.begin(), 0.0));
        if (!(norm > 0.0)) return N4M_ERR_NUMERICAL_FAILURE;
        for (std::size_t i = 0; i < n; ++i) {
            o[i] /= norm;
            b[i] /= norm;
        }
        const auto weights = product(o, t, 1, n, a, true);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < a; ++j) {
                t[i * a + j] -= o[i] * weights[j];
                dual[i * a + j] -= b[i] * weights[j];
            }
        }
        directions.emplace_back(std::move(b));
        scores.emplace_back(std::move(o));
    }
    // Final T-to-U regression. Solve T B = U by SVD, then fold C'
    // and the dual rotations into the usual centered kernel predictor.
    Vec left(n * a), sv(a), vt(a * a);
    st = n4m_svd_compact(t.data(), static_cast<std::int64_t>(n), static_cast<std::int64_t>(a),
                         left.data(), sv.data(), vt.data());
    if (st != N4M_OK) return st;
    if (!(sv.back() > eps * sv[0])) return N4M_ERR_NUMERICAL_FAILURE;
    auto scaled = product(left, u, a, n, a, true);
    for (std::size_t i = 0; i < scaled.size(); ++i) scaled[i] /= sv[i / a];
    const auto regression = product(vt, scaled, a, a, a, true);
    const auto fitted = product(dual, regression, n, a, a);
    n4m::linalg::gemm(n4m::linalg::Trans_No, n4m::linalg::Trans_Yes, n, q, a, 1.0,
                      fitted.data(), a, loadings.data(), a, 0.0, alpha.data(), q);
    return N4M_OK;
}

}  // namespace

n4m_status_t fit_kernel_pls(Context& ctx,
                             const Config& cfg,
                             KernelType kernel,
                             double gamma,
                             double coef0,
                             std::int32_t degree,
                             const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y,
                             KernelPlsResult& out,
                             KernelPlsFit fit, bool scale_response, std::int32_t orthogonal) {
    out = KernelPlsResult{};
    if (X.rows != Y.rows) {
        ctx.set_error("X and Y must share row count");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (cfg.n_components < 1) {
        ctx.set_error("n_components must be >= 1");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (degree < 1) {
        ctx.set_error("polynomial degree must be >= 1");
        return N4M_ERR_INVALID_ARGUMENT;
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
        ctx.set_error("kernel PLS requires at least 2 rows and 1 feature");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    if (gamma <= 0.0) {
        gamma = 1.0 / static_cast<double>(p);
    }

    out.n_train = static_cast<std::int64_t>(n);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = cfg.n_components;
    out.kernel_type = kernel;
    out.gamma = gamma;
    out.coef0 = coef0;
    out.degree = degree;
    out.x_train = X_buf;
    out.column_centered_only = fit == KernelPlsFit::ColumnCenteredPls2 ||
                               fit == KernelPlsFit::ColumnCenteredSimpls;

    // Center Y.
    out.y_mean.assign(q, 0.0);
    if (cfg.center_y != 0) {
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t target = 0; target < q; ++target) {
                out.y_mean[target] += Y_buf[r * q + target];
            }
        }
        for (std::size_t target = 0; target < q; ++target)
            out.y_mean[target] /= static_cast<double>(n);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t target = 0; target < q; ++target) {
                Y_buf[r * q + target] -= out.y_mean[target];
            }
        }
    }

    // Scale within the training partition, then fold the inverse scaling
    // into the dual coefficients so prediction needs no extra state.
    std::vector<double> scales;
    if (scale_response) {
        if (n < 2) return N4M_ERR_INVALID_ARGUMENT;
        scales.resize(q);
        for (std::size_t j = 0; j < q; ++j) {
            double ss = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double value = Y_buf[i * q + j];
                ss += value * value;
            }
            scales[j] = ss > 0 ? std::sqrt(ss / static_cast<double>(n - 1)) : 1.0;
            for (std::size_t i = 0; i < n; ++i) Y_buf[i * q + j] /= scales[j];
        }
    }
    const auto restore_units = [&]() {
        if (!scale_response) return;
        for (std::size_t i = 0; i < out.alpha.size(); ++i) out.alpha[i] *= scales[i % q];
    };

    // The rounding of the raw linear kernel grows with the square of the column means and can
    // hide true components. When the means exceed about 8,000 times the spread, the training
    // rows are centred first, which gives the same centred kernel.
    std::vector<double> x_mean;
    double x_floor = 0.0;
    if (kernel == KernelType::LINEAR && !out.column_centered_only) {
        std::vector<double> centred = X_buf, means(p, 0.0);
        for (std::size_t i = 0; i < n * p; ++i) means[i % p] += X_buf[i];
        for (double& m : means) m /= static_cast<double>(n);
        for (std::size_t i = 0; i < n * p; ++i) centred[i] -= means[i % p];
        const double spread = squared_norm(centred);
        if (static_cast<double>(n) * squared_norm(means) *
                std::sqrt(std::numeric_limits<double>::epsilon()) > spread) {
            x_floor = 2.0 * rounding_error(centred, means, {}, 0) * std::sqrt(spread);
            x_mean = std::move(means);
            X_buf = std::move(centred);
            out.x_train = X_buf;
        }
    }

    // Build Gram K_train.
    std::vector<double> K;
    const int level = compute_gram(kernel, gamma, coef0, degree, X_buf, n, X_buf, n,
                                   p, false, std::nullopt, K);
    if (out.column_centered_only) {
        // Each stored column mean is mean(K) - level. Keep the additive
        // correction in the existing cross-Gram centering formula.
        out.K_train_global_mean = -level;
        n4m_matrix_view_t gram{}, target{};
        n4m_matrix_view_init_rowmajor(&gram, K.data(), X.rows, X.rows, N4M_DTYPE_F64);
        n4m_matrix_view_init_rowmajor(&target, Y_buf.data(), Y.rows, Y.cols, N4M_DTYPE_F64);
        Config pls;
        pls.n_components = cfg.n_components;
        if (fit == KernelPlsFit::ColumnCenteredSimpls) {
            pls.solver = N4M_SOLVER_SIMPLS;
        } else {
            pls.solver = N4M_SOLVER_SVD;
            pls.tol = 1e-14;
        }
        pls.scale_x = pls.scale_y = pls.center_y = 0;
        std::unique_ptr<Model> fitted;
        status = fit_model(ctx, pls, gram, target, fitted);
        if (status != N4M_OK) return status;
        out.n_components_used = components_used(
            fitted->weights_w, static_cast<std::size_t>(fitted->n_components));
        out.alpha = std::move(fitted->coefficients);
        restore_units();
        out.K_train_row_means = std::move(fitted->x_mean);
        return N4M_OK;
    }
    // A saturated sigmoid kernel is constant to rounding, although K keeps its distance
    // from the level.
    const double raw_norm =
        std::hypot(std::sqrt(squared_norm(K)), level * static_cast<double>(n));
    // Centering of K: K_c = K - 1_n K - K 1_n + 1_n K 1_n  (== H K H with
    // H = I - 11'/n). Row & column means of K_c are zero by construction, and
    // K_c does not depend on a constant (the sigmoid saturation level) added
    // to every entry of K.
    out.K_train_row_means.assign(n, 0.0);
    double K_global = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out.K_train_row_means[i] += K[i * n + j];
        }
        K_global += out.K_train_row_means[i];
        out.K_train_row_means[i] /= static_cast<double>(n);
    }
    out.K_train_global_mean = K_global / static_cast<double>(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            K[i * n + j] = K[i * n + j] - out.K_train_row_means[i] -
                            out.K_train_row_means[j] +
                            out.K_train_global_mean;
        }
    }

    // Prediction multiplies raw query rows by the centred training rows.
    if (!x_mean.empty()) {
        for (std::size_t i = 0; i < n * p; ++i) {
            const double term = X_buf[i] * x_mean[i % p];
            out.K_train_row_means[i / p] += term;
            out.K_train_global_mean += term / static_cast<double>(n);
        }
    }

    // SIMPLS on the centered Gram matrix — canonical kernel PLS reference
    // matching R `pls::plsr(method="simpls"|"kernelpls", scale=FALSE)` on
    // `kernlab::kernelMatrix(...)`. The returned coefficients are the
    // dual-space regression weights `alpha` (n x q) such that
    //   y_hat = K_test_c @ alpha + y_mean.
    out.alpha.assign(n * q, 0.0);
    const std::size_t a_req = static_cast<std::size_t>(cfg.n_components);
    // Rounding errors of the centred kernel, measured on the raw one, and of Y: about twice
    // the largest seen. A strict bound, in n + p in place of its root, would hide true
    // components, since a kernel holds the squares of their sizes.
    const auto steps = static_cast<std::size_t>(std::sqrt(static_cast<double>(n + p)) / 2.0) + 1;
    const double k_floor = std::numeric_limits<double>::epsilon() * static_cast<double>(steps) *
                           raw_norm + x_floor;
    const double y_floor = rounding_error(Y_buf, out.y_mean, scales, steps);
    if (fit == KernelPlsFit::Orthogonal) {
        out.n_components_used = cfg.n_components;
        status = orthogonal_kernel_coefficients(ctx, K, Y_buf, n, q, a_req,
                                                static_cast<std::size_t>(orthogonal), out.alpha);
    } else if (fit == KernelPlsFit::GramSimpls) {
        status = simpls_kc_coefficients(ctx, K, Y_buf, n, q, a_req,
                                        k_floor * std::sqrt(squared_norm(Y_buf)) +
                                            y_floor * std::sqrt(squared_norm(K)),
                                        out.alpha, out.n_components_used);
    } else {
        status = rosipal_trejo_coefficients(ctx, K, Y_buf, n, q, out,
                                            fit == KernelPlsFit::ResponseOnly, k_floor, y_floor);
    }
    if (status != N4M_OK) return status;

    restore_units();
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t predict_kernel_pls(Context& ctx,
                                 const KernelPlsResult& model,
                                 const n4m_matrix_view_t& X,
                                 std::vector<double>& out_predictions) {
    out_predictions.clear();
    if (model.x_train.empty()) {
        ctx.set_error("kernel PLS model is not fitted");
        return N4M_ERR_NOT_FITTED;
    }
    if (X.cols != model.n_features) {
        ctx.set_error("X cols must match training n_features");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> X_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    const std::size_t n_test = static_cast<std::size_t>(X.rows);
    const std::size_t n_train = static_cast<std::size_t>(model.n_train);
    const std::size_t p = static_cast<std::size_t>(model.n_features);
    const std::size_t q = static_cast<std::size_t>(model.n_targets);

    std::vector<double> K_test;
    // Column centering must use the training offset on every query. A zero
    // offset reproduces earlier states whose means were computed on raw tanh.
    std::optional<int> fixed_level;
    double shift = model.K_train_global_mean;
    if (model.column_centered_only && model.kernel_type == KernelType::SIGMOID) {
        fixed_level = shift == -1.0 ? 1 : (shift == 1.0 ? -1 : 0);
        shift += *fixed_level;
    }
    compute_gram(model.kernel_type, model.gamma, model.coef0, model.degree,
                 X_buf, n_test, model.x_train, n_train, p, !model.column_centered_only,
                 fixed_level, K_test);
    // Center K_test using training means:
    //   K_c[i,j] = K_test[i,j] - row_mean_test[i] - col_mean_train[j] +
    //              global_mean_train
    // where row_mean_test[i] = mean_j K_test[i,j]. A constant added to test
    // row i cancels in its first two terms and a constant added to the
    // training Gram matrix cancels in the last two, so each side may store
    // its sigmoid entries relative to its own saturation level.
    std::vector<double> row_mean_test(n_test, 0.0);
    for (std::size_t i = 0; i < n_test; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < n_train; ++j) s += K_test[i * n_train + j];
        row_mean_test[i] = model.column_centered_only ? 0.0 : s / static_cast<double>(n_train);
    }
    for (std::size_t i = 0; i < n_test; ++i) {
        for (std::size_t j = 0; j < n_train; ++j) {
            K_test[i * n_train + j] =
                K_test[i * n_train + j] - row_mean_test[i] -
                model.K_train_row_means[j] + shift;
        }
    }
    // Predictions = K_test_c @ alpha + y_mean.
    out_predictions.assign(n_test * q, 0.0);
    for (std::size_t i = 0; i < n_test; ++i) {
        for (std::size_t target = 0; target < q; ++target) {
            double s = model.y_mean[target];
            for (std::size_t j = 0; j < n_train; ++j) {
                s += K_test[i * n_train + j] * model.alpha[j * q + target];
            }
            out_predictions[i * q + target] = s;
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

}  // namespace n4m::core
