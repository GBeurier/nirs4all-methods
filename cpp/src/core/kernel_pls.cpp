// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/kernel_pls.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <vector>

#include "core/common/linalg.h"
#include "core/common/linalg.hpp"
#include "core/common/matrix_view.hpp"
#include "core/common/svd.h"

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
// any constant added to the whole training Gram matrix (fit) or to one row of
// the test Gram matrix (prediction), so the entries are stored relative to
// the saturation level they approach:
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
void compute_gram(KernelType kernel, double gamma, double coef0,
                  std::int32_t degree,
                  const std::vector<double>& X1, std::size_t n1,
                  const std::vector<double>& X2, std::size_t n2,
                  std::size_t p, bool per_row_level,
                  bool raw_sigmoid,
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
        return;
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
    for (std::size_t block = 0; block < blocks; ++block) {
        double* z = K.data() + block * width;
        const int level = raw_sigmoid ? 0 : sigmoid_level(z, width);
        for (std::size_t i = 0; i < width; ++i) z[i] = sigmoid_entry(z[i], level);
    }
}

double squared_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return s;
}

// rchemo normalizes uniform observation weights before colSums(w * X).
std::vector<double> rchemo_center(std::vector<double>& matrix, std::size_t rows,
                                  std::size_t cols) {
    const double weight = 1.0 / static_cast<double>(rows);
    std::vector<double> means(cols);
    for (std::size_t j = 0; j < cols; ++j) {
        long double sum = 0.0L;
        for (std::size_t i = 0; i < rows; ++i) {
            const double weighted = weight * matrix[i * cols + j];
            sum += weighted;
        }
        means[j] = static_cast<double>(sum);
        for (std::size_t i = 0; i < rows; ++i) matrix[i * cols + j] -= means[j];
    }
    return means;
}

double rchemo_dot(const double* x, std::size_t x_stride, const double* y,
                  std::size_t y_stride, std::size_t count) {
    double product = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        product = std::fma(x[i * x_stride], y[i * y_stride], product);
    }
    return product;
}

// Keep the row-vector reduction separate from the query matrix product.
// The reference BLAS reduces pairs of binary64 products before adding the
// short tail in the two-target intercept product.
double rchemo_mean_product(const double* means, const double* coefficients,
                            std::size_t stride, std::size_t count) {
    const std::size_t bulk = count - count % 4;
    double even = 0.0, odd = 0.0;
    for (std::size_t i = 0; i < bulk; i += 2) {
        even += means[i] * coefficients[i * stride];
        odd += means[i + 1] * coefficients[(i + 1) * stride];
    }
    double tail = 0.0;
    for (std::size_t i = bulk; i < count; ++i) tail += means[i] * coefficients[i * stride];
    return (even + odd) + tail;
}

// rchemo::plskern deflates X'WY directly and keeps scores on the original
// centered design using the recursively orthogonalized rotations.
n4m_status_t rchemo_coefficients(Context& ctx, const std::vector<double>& gram,
                                  const std::vector<double>& response, std::size_t n,
                                  std::size_t q, std::size_t count,
                                  std::vector<double>& coefficients) {
    const double weight = 1.0 / static_cast<double>(n);
    auto weighted = gram;
    for (double& value : weighted) value *= weight;
    std::vector<double> covariance(n * q);
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < q; ++j) {
            const double entry = rchemo_dot(weighted.data() + i, n, response.data() + j, q, n);
            if (!std::isfinite(entry)) {
                ctx.set_error("rchemo kernel PLS cross-product overflow");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            covariance[i * q + j] = entry;
            scale = std::max(scale, std::abs(entry));
        }
    }
    const double resolution = scale * static_cast<double>(n) *
                              std::numeric_limits<double>::epsilon();

    std::vector<double> loadings(n * count), rotations(n * count), responses(q * count);
    std::vector<double> direction(n), score(n), target(q);
    const std::size_t rank = std::min(n, q);
    std::vector<double> transposed(n * q), left(q * rank), right(rank * n), singular(rank);
    for (std::size_t a = 0; a < count; ++a) {
        double remaining = 0.0;
        for (double entry : covariance) remaining = std::max(remaining, std::abs(entry));
        if (remaining <= resolution) break;
        if (q == 1) {
            direction = covariance;
        } else {
            for (std::size_t j = 0; j < q; ++j) {
                for (std::size_t i = 0; i < n; ++i) transposed[j * n + i] = covariance[i * q + j];
            }
            const auto status = n4m_svd_compact(transposed.data(), static_cast<std::int64_t>(q),
                                                static_cast<std::int64_t>(n), left.data(),
                                                singular.data(), right.data());
            if (status != N4M_OK) {
                ctx.set_error("rchemo kernel PLS covariance SVD failed");
                return status;
            }
            for (std::size_t i = 0; i < n; ++i) {
                direction[i] = rchemo_dot(covariance.data() + i * q, 1, left.data(), rank, q);
            }
        }
        long double norm_squared = 0.0L;
        for (double value : direction) {
            const double square = value * value;
            norm_squared += square;
        }
        const double norm_direction = std::sqrt(static_cast<double>(norm_squared));
        if (norm_direction == 0.0) break;
        for (double& value : direction) value /= norm_direction;
        auto rotation = direction;
        for (std::size_t j = 0; j < a; ++j) {
            long double product = 0.0L;
            for (std::size_t i = 0; i < n; ++i) {
                const double term = loadings[i * count + j] * direction[i];
                product += term;
            }
            const double projection = static_cast<double>(product);
            for (std::size_t i = 0; i < n; ++i) rotation[i] -= projection * rotations[i * count + j];
        }
        for (std::size_t i = 0; i < n; ++i) {
            score[i] = rchemo_dot(gram.data() + i * n, 1, rotation.data(), 1, n);
        }
        long double norm = 0.0L;
        for (double value : score) {
            const double term = (weight * value) * value;
            norm += term;
        }
        const double tt = static_cast<double>(norm);
        if (tt == 0.0) break;
        for (std::size_t j = 0; j < q; ++j) {
            target[j] = rchemo_dot(covariance.data() + j, q, rotation.data(), 1, n) / tt;
            responses[j * count + a] = target[j];
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double loading = rchemo_dot(weighted.data() + i, n, score.data(), 1, n) / tt;
            loadings[i * count + a] = loading;
            rotations[i * count + a] = rotation[i];
            for (std::size_t j = 0; j < q; ++j) {
                covariance[i * q + j] -= (loading * target[j]) * tt;
            }
        }
    }
    coefficients.assign(n * q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < q; ++j) {
            coefficients[i * q + j] =
                rchemo_dot(rotations.data() + i * count, 1, responses.data() + j * count, 1, count);
        }
    }
    ctx.clear_error();
    return N4M_OK;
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
// The implementation gracefully stops if the residual covariance, the X
// score, or the deflation basis collapses to (near) zero — relevant when
// K_c is rank-deficient (e.g. when the RBF kernel saturates to ~I for
// high-dimensional inputs).
[[nodiscard]] n4m_status_t simpls_kc_coefficients(
    Context& ctx,
    const std::vector<double>& K_c,   // n x n row-major
    const std::vector<double>& Y_c,   // n x q row-major (already y-centered)
    std::size_t n, std::size_t q,
    std::size_t a_requested,
    std::vector<double>& coefficients) {  // n x q row-major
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

    const double tiny = std::numeric_limits<double>::epsilon();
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
            if (rn <= tiny) break;  // residual covariance vanished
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
            if (best_norm <= tiny) break;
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
                if (rn <= tiny) { converged = false; break; }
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
                if (ln <= tiny) { converged = false; break; }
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
        if (t_norm <= tiny) break;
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
        if (v_norm <= tiny) break;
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
[[nodiscard]] n4m_status_t rosipal_trejo_coefficients(
    Context& ctx, std::vector<double>& gram, std::vector<double>& response,
    std::size_t n, std::size_t q, KernelPlsResult& out, bool response_only) {
    constexpr double tolerance = 1e-13;
    const int max_iter = response_only ? 1000 : 500;
    const auto requested = static_cast<std::size_t>(out.n_components);
    const auto limit = std::min(requested, n - 1);
    const auto original_gram = response_only ? std::vector<double>{} : gram;
    const auto original_response = response_only ? response : std::vector<double>{};
    double gram_scale = 0.0;
    for (double value : gram) gram_scale = std::max(gram_scale, std::abs(value));
    const double eps = std::numeric_limits<double>::epsilon();
    const double gram_floor = eps * gram_scale * static_cast<double>(n);

    std::vector<double> t(n), u(n), next_u(n), previous_t(n), dual(n), gram_t(n), loading(q);
    std::vector<std::vector<double>> scores, directions, original_gram_scores;
    double response_scale = 0.0;
    for (double value : response) response_scale = std::max(response_scale, std::abs(value));
    const double response_floor = eps * response_scale * std::sqrt(static_cast<double>(n));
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
    if (response_only) {
        const auto status = response_only_coefficients(scores, directions, original_response,
                                                       n, q, out.alpha);
        if (status != N4M_OK) ctx.set_error("could not solve response-only kernel PLS scores");
        return status;
    }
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
                             KernelPlsFit fit) {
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
    if (fit == KernelPlsFit::ColumnCenteredPls2 && cfg.n_components > X.rows) {
        ctx.set_error("rchemo kernel PLS n_components must not exceed the training row count");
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
    out.column_centered_only = fit == KernelPlsFit::ColumnCenteredPls2;

    // Center Y.
    out.y_mean.assign(q, 0.0);
    if (cfg.center_y != 0 && out.column_centered_only) {
        out.y_mean = rchemo_center(Y_buf, n, q);
    } else if (cfg.center_y != 0) {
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

    // Build Gram K_train.
    std::vector<double> K;
    compute_gram(kernel, gamma, coef0, degree, X_buf, n, X_buf, n, p, false,
                 out.column_centered_only, K);
    if (out.column_centered_only) {
        out.K_train_row_means = rchemo_center(K, n, n);
        return rchemo_coefficients(ctx, K, Y_buf, n, q,
                                   std::min(static_cast<std::size_t>(cfg.n_components), n - 1),
                                   out.alpha);
    }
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

    // SIMPLS on the centered Gram matrix — canonical kernel PLS reference
    // matching R `pls::plsr(method="simpls"|"kernelpls", scale=FALSE)` on
    // `kernlab::kernelMatrix(...)`. The returned coefficients are the
    // dual-space regression weights `alpha` (n x q) such that
    //   y_hat = K_test_c @ alpha + y_mean.
    out.alpha.assign(n * q, 0.0);
    const std::size_t a_req = static_cast<std::size_t>(cfg.n_components);
    status = fit == KernelPlsFit::GramSimpls
        ? simpls_kc_coefficients(ctx, K, Y_buf, n, q, a_req, out.alpha)
        : rosipal_trejo_coefficients(ctx, K, Y_buf, n, q, out, fit == KernelPlsFit::ResponseOnly);
    if (status != N4M_OK) return status;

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
    compute_gram(model.kernel_type, model.gamma, model.coef0, model.degree,
                 X_buf, n_test, model.x_train, n_train, p, true,
                 model.column_centered_only, K_test);
    if (model.column_centered_only) {
        // dkplsr predicts on the raw cross-Gram and adds the fitted intercept
        // after the matrix product. Centering first changes rounding.
        std::vector<double> intercept(q);
        for (std::size_t target = 0; target < q; ++target) {
            const double offset = rchemo_mean_product(model.K_train_row_means.data(),
                                                      model.alpha.data() + target, q, n_train);
            intercept[target] = model.y_mean[target] - offset;
        }
        out_predictions.assign(n_test * q, 0.0);
        for (std::size_t i = 0; i < n_test; ++i) {
            for (std::size_t target = 0; target < q; ++target) {
                const double prediction = rchemo_dot(K_test.data() + i * n_train, 1,
                                                     model.alpha.data() + target, q, n_train);
                out_predictions[i * q + target] = prediction + intercept[target];
            }
        }
        ctx.clear_error();
        return N4M_OK;
    }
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
        row_mean_test[i] = s / static_cast<double>(n_train);
    }
    for (std::size_t i = 0; i < n_test; ++i) {
        for (std::size_t j = 0; j < n_train; ++j) {
            K_test[i * n_train + j] =
                K_test[i * n_train + j] - row_mean_test[i] -
                model.K_train_row_means[j] + model.K_train_global_mean;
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
