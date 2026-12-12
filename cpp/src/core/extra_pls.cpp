// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/extra_pls.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <vector>

#include "core/common/column_stats.hpp"
#include "core/common/linalg.h"
#include "core/common/matrix_view.hpp"
#include "core/common/svd.h"
#include "core/model.hpp"

namespace n4m::core {

namespace {

// Portable draws from std::mt19937_64 (whose output sequence is standardized):
// std::uniform_int_distribution and std::shuffle are implementation-defined and
// give different samples under libstdc++, libc++ (macOS, Emscripten) and MSVC.
std::uint64_t portable_bounded(std::mt19937_64& rng, std::uint64_t n) {
    const std::uint64_t threshold = (std::uint64_t{0} - n) % n;
    for (;;) {
        const std::uint64_t x = rng();
        if (x >= threshold) return x % n;
    }
}

void portable_shuffle(std::vector<std::size_t>& values, std::mt19937_64& rng) {
    for (std::size_t i = values.size(); i > 1; --i) {
        std::swap(values[i - 1], values[static_cast<std::size_t>(portable_bounded(rng, i))]);
    }
}

constexpr double kEps = 1e-12;

[[maybe_unused]] inline std::size_t idx(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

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
            // We intentionally allow NaN here for missing-aware NIPALS;
            // callers that need strict finiteness should re-check.
            out[r * cols + c] = v;
        }
    }
    return N4M_OK;
}

double squared_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return s;
}

void column_means(const std::vector<double>& mat, std::size_t rows,
                  std::size_t cols, std::vector<double>& means) {
    means.assign(cols, 0.0);
    if (rows == 0) return;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double v = mat[r * cols + c];
            if (std::isfinite(v)) means[c] += v;
        }
    }
    const double inv = 1.0 / static_cast<double>(rows);
    for (double& m : means) m *= inv;
}

void subtract_means(std::vector<double>& mat, std::size_t rows,
                    std::size_t cols, const std::vector<double>& means) {
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            mat[r * cols + c] -= means[c];
        }
    }
}

// Centres and scales the columns of `values` (rows x cols, row-major) as
// the center_* / scale_* flags of the linear PLS variants declare. With row
// weights (nullptr means unit weights) the centre is the weighted mean and
// the scale the weighted standard deviation about that centre; without
// centring both use the origin. The scale carries the rows / (rows - 1)
// factor of the sample standard deviation, so unit weights reproduce the
// standardisation of the PLS regression model (center_scale_in_place). A
// factor common to all columns leaves PLS predictions unchanged.
void center_scale_columns(std::vector<double>& values, std::size_t rows,
                          std::size_t cols, const double* weights, bool center,
                          bool scale, std::vector<double>& mean,
                          std::vector<double>& spread) {
    mean.assign(cols, 0.0);
    spread.assign(cols, 1.0);
    double total = 0.0;
    for (std::size_t r = 0; r < rows; ++r) total += weights != nullptr ? weights[r] : 1.0;
    if (center) {
        for (std::size_t r = 0; r < rows; ++r) {
            const double w = weights != nullptr ? weights[r] : 1.0;
            for (std::size_t c = 0; c < cols; ++c) mean[c] += w * values[r * cols + c];
        }
        for (double& m : mean) m /= total;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) values[r * cols + c] -= mean[c];
        }
    }
    if (!scale || rows < 2) return;
    const double correction = static_cast<double>(rows) / static_cast<double>(rows - 1U);
    for (std::size_t c = 0; c < cols; ++c) {
        double ss = 0.0;
        for (std::size_t r = 0; r < rows; ++r) {
            const double v = values[r * cols + c];
            ss += (weights != nullptr ? weights[r] : 1.0) * v * v;
        }
        spread[c] = detail::guarded_scale(std::sqrt(ss / total * correction));
        for (std::size_t r = 0; r < rows; ++r) values[r * cols + c] /= spread[c];
    }
}

// Coefficients fitted on scaled columns, returned to the original units:
// y = y_mean + (x - x_mean) B with B[f, t] = B_s[f, t] y_scale[t] / x_scale[f].
void unscale_coefficients(std::vector<double>& coefficients, std::size_t p,
                          std::size_t q, const std::vector<double>& x_scale,
                          const std::vector<double>& y_scale) {
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t t = 0; t < q; ++t) {
            coefficients[f * q + t] *= y_scale[t] / x_scale[f];
        }
    }
}

void soft_threshold(std::vector<double>& w, double lambda) {
    for (double& v : w) {
        const double abs_v = std::fabs(v);
        v = (abs_v > lambda) ? std::copysign(abs_v - lambda, v) : 0.0;
    }
}

// Soft universal threshold of Chun & Keles (2010): `ust(b, eta) =
// sign(b) * max(|b| - eta * max(|b|), 0)`. Operates in-place. Replicates
// `model.cpp::chun_keles_ust` exactly — this duplicate keeps the
// sparse_pls_da path independent from the sparse_simpls kernel.
void splsda_ust(double* b, std::size_t len, double eta) noexcept {
    if (len == 0) return;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        const double v = std::fabs(b[i]);
        if (v > max_abs) max_abs = v;
    }
    if (eta >= 1.0 || max_abs == 0.0) {
        std::fill(b, b + len, 0.0);
        return;
    }
    const double threshold = eta * max_abs;
    for (std::size_t i = 0; i < len; ++i) {
        const double v = b[i];
        const double av = std::fabs(v);
        if (av > threshold) {
            b[i] = std::copysign(av - threshold, v);
        } else {
            b[i] = 0.0;
        }
    }
}

// Sparse direction vector from Z (p x q): median-normalize, then either
// apply `ust` (q == 1) or run the kappa=0.5 power iteration (q > 1).
// Mirrors `SparseSimplsPythonReference._spls_dv` exactly.
void splsda_spls_dv(const std::vector<double>& Z,
                     std::size_t p, std::size_t q,
                     double eta, double eps,
                     std::int32_t max_iter,
                     std::vector<double>& out) {
    out.assign(p, 0.0);
    if (p == 0 || q == 0) return;
    // Median of |Z| (R `median` averages two middle elements for even-length
    // inputs).
    std::vector<double> abs_z;
    abs_z.reserve(p * q);
    for (double v : Z) abs_z.push_back(std::fabs(v));
    std::sort(abs_z.begin(), abs_z.end());
    double median_abs;
    if (abs_z.empty()) {
        median_abs = 0.0;
    } else if ((abs_z.size() % 2U) == 1U) {
        median_abs = abs_z[abs_z.size() / 2U];
    } else {
        const std::size_t hi = abs_z.size() / 2U;
        median_abs = 0.5 * (abs_z[hi - 1U] + abs_z[hi]);
    }
    if (median_abs == 0.0 || !std::isfinite(median_abs)) {
        median_abs = 1.0;
    }
    std::vector<double> z_scaled(p * q, 0.0);
    for (std::size_t i = 0; i < p * q; ++i) {
        z_scaled[i] = Z[i] / median_abs;
    }

    if (q == 1U) {
        for (std::size_t i = 0; i < p; ++i) out[i] = z_scaled[i];
        splsda_ust(out.data(), p, eta);
        return;
    }

    // q > 1, kappa == 0.5 branch. M = z_scaled @ z_scaled^T (p x p).
    std::vector<double> M(p * p, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            double s = 0.0;
            for (std::size_t k = 0; k < q; ++k) {
                s += z_scaled[i * q + k] * z_scaled[j * q + k];
            }
            M[i * p + j] = s;
        }
    }

    std::vector<double> c(p, 10.0);
    std::vector<double> c_old = c;
    std::vector<double> mc(p, 0.0);
    std::vector<double> a_vec(p, 0.0);
    const std::int32_t step_cap = (max_iter > 0) ? max_iter : 100;
    for (std::int32_t step = 0; step < step_cap; ++step) {
        // mc = M @ c
        for (std::size_t i = 0; i < p; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < p; ++j) s += M[i * p + j] * c[j];
            mc[i] = s;
        }
        double mc_norm_sq = 0.0;
        for (double v : mc) mc_norm_sq += v * v;
        const double mc_norm = std::sqrt(mc_norm_sq);
        if (mc_norm <= std::numeric_limits<double>::epsilon()) {
            std::fill(c.begin(), c.end(), 0.0);
            break;
        }
        const double inv_norm = 1.0 / mc_norm;
        for (std::size_t i = 0; i < p; ++i) a_vec[i] = mc[i] * inv_norm;

        // c = ust(M @ a, eta)
        std::vector<double> ma(p, 0.0);
        for (std::size_t i = 0; i < p; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < p; ++j) s += M[i * p + j] * a_vec[j];
            ma[i] = s;
        }
        splsda_ust(ma.data(), p, eta);
        double dis = 0.0;
        for (std::size_t i = 0; i < p; ++i) {
            const double d = std::fabs(ma[i] - c_old[i]);
            if (d > dis) dis = d;
        }
        c = ma;
        c_old = c;
        if (dis < eps) break;
    }
    out = c;
}

// NIPALS-PLS (regression deflation) on centered data, mirroring sklearn's
// PLSRegression(algorithm="nipals") implementation in
// sklearn/cross_decomposition/_pls.py. Returns regression coefficients
// (p × q) for centered data: predictions = X_centered @ coef.
//
// Steps per component (k):
//   - find first singular vectors of X.T @ y via the power method:
//       w = X.T @ y_score / (y_score . y_score); w /= ||w||
//       t = X w
//       c = y.T @ t / (t . t)
//       y_score = y c / (c . c)
//   - svd-flip sign so the largest |w_i| is positive
//   - x_loadings p = (t . X) / (t . t)  ; X -= outer(t, p)
//   - y_loadings q = (t . y) / (t . t)  ; y -= outer(t, q)
//   - record W[:, k]=w, P[:, k]=p, Q[:, k]=q
// Then:
//   R = W (P.T W)^{-1}      (x_rotations_)
//   coef = R @ Q.T          (equivalent to W @ pinv(P.T W) @ Q.T in regression
//                            deflation, since y_loadings = Q.T)
[[nodiscard]] n4m_status_t simple_nipals(Context& ctx,
                                       std::vector<double> xk,
                                       std::vector<double> yk,
                                       std::size_t n, std::size_t p, std::size_t q,
                                       std::size_t a,
                                       std::vector<double>& coefficients) {
    coefficients.assign(p * q, 0.0);
    if (a == 0 || n == 0 || p == 0 || q == 0) return N4M_OK;

    const double eps = std::numeric_limits<double>::epsilon();
    const double y_eps = eps;  // matches np.finfo(yk.dtype).eps for float64
    const int max_iter = 500;
    const double tol = 1e-6;
    const bool norm_y_weights = false;  // regression mode

    std::vector<double> W(p * a, 0.0);
    std::vector<double> P_load(p * a, 0.0);
    std::vector<double> Q_load(q * a, 0.0);

    std::vector<double> y_score(n, 0.0);
    std::vector<double> x_weights(p, 0.0);
    std::vector<double> y_weights(q, 0.0);
    std::vector<double> x_score(n, 0.0);
    std::vector<double> x_weights_old(p, 0.0);
    std::vector<double> x_loadings(p, 0.0);
    std::vector<double> y_loadings(q, 0.0);

    for (std::size_t k = 0; k < a; ++k) {
        // Replace yk columns close to zero with exactly zero (sklearn).
        for (std::size_t c = 0; c < q; ++c) {
            bool all_close_zero = true;
            for (std::size_t r = 0; r < n; ++r) {
                if (std::fabs(yk[r * q + c]) >= 10.0 * y_eps) {
                    all_close_zero = false;
                    break;
                }
            }
            if (all_close_zero) {
                for (std::size_t r = 0; r < n; ++r) yk[r * q + c] = 0.0;
            }
        }

        // Initial y_score: first non-zero column of yk.
        bool found_init = false;
        for (std::size_t c = 0; c < q; ++c) {
            bool any_nonzero = false;
            for (std::size_t r = 0; r < n; ++r) {
                if (std::fabs(yk[r * q + c]) > eps) { any_nonzero = true; break; }
            }
            if (any_nonzero) {
                for (std::size_t r = 0; r < n; ++r) y_score[r] = yk[r * q + c];
                found_init = true;
                break;
            }
        }
        if (!found_init) break;  // y residual constant — sklearn warns and breaks

        if (q > 1) {
            // The NIPALS iteration converges to the dominant left singular
            // vector of X_k' Y_k; its step test (1e-6 on the squared weight
            // change) stops about 1e-3 away from it, so the converged
            // direction is computed directly.
            std::vector<double> covariance(p * q, 0.0);
            for (std::size_t f = 0; f < p; ++f) {
                for (std::size_t c = 0; c < q; ++c) {
                    double s = 0.0;
                    for (std::size_t r = 0; r < n; ++r) s += xk[r * p + f] * yk[r * q + c];
                    covariance[f * q + c] = s;
                }
            }
            if (!(squared_norm(covariance) > 0.0)) break;
            const n4m_status_t status =
                simpls_leading_direction(ctx, covariance, p, q, k, x_weights);
            if (status != N4M_OK) return status;
            double xw_n2 = 0.0;
            for (double v : x_weights) xw_n2 += v * v;
            const double xw_norm = std::sqrt(xw_n2);
            for (double& v : x_weights) v /= xw_norm;
        }
        std::fill(x_weights_old.begin(), x_weights_old.end(), 100.0);
        for (int it = 0; q == 1 && it < max_iter; ++it) {
            // x_weights = X.T @ y_score / (y_score . y_score)
            double ys_ss = 0.0;
            for (double v : y_score) ys_ss += v * v;
            for (std::size_t f = 0; f < p; ++f) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) s += xk[r * p + f] * y_score[r];
                x_weights[f] = s / ys_ss;
            }
            double xw_n2 = 0.0;
            for (double v : x_weights) xw_n2 += v * v;
            const double xw_norm = std::sqrt(xw_n2) + eps;
            for (double& v : x_weights) v /= xw_norm;

            // x_score = X @ x_weights
            for (std::size_t r = 0; r < n; ++r) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) s += xk[r * p + f] * x_weights[f];
                x_score[r] = s;
            }

            // y_weights = y.T @ x_score / (x_score . x_score)
            double xs_ss = 0.0;
            for (double v : x_score) xs_ss += v * v;
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) s += yk[r * q + c] * x_score[r];
                y_weights[c] = s / xs_ss;
            }
            if (norm_y_weights) {
                double yw_n2 = 0.0;
                for (double v : y_weights) yw_n2 += v * v;
                const double yw_norm = std::sqrt(yw_n2) + eps;
                for (double& v : y_weights) v /= yw_norm;
            }

            // y_score = y @ y_weights / (y_weights . y_weights)
            double yw_ss = 0.0;
            for (double v : y_weights) yw_ss += v * v;
            const double yw_denom = yw_ss + eps;
            for (std::size_t r = 0; r < n; ++r) {
                double s = 0.0;
                for (std::size_t c = 0; c < q; ++c) s += yk[r * q + c] * y_weights[c];
                y_score[r] = s / yw_denom;
            }

            // Convergence on x_weights or single-target shortcut.
            double diff2 = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                const double d = x_weights[f] - x_weights_old[f];
                diff2 += d * d;
            }
            if (diff2 < tol || q == 1) break;
            x_weights_old = x_weights;
        }

        // svd-flip: sign such that argmax(|x_weights|) is non-negative.
        std::size_t arg = 0;
        double best = std::fabs(x_weights[0]);
        for (std::size_t f = 1; f < p; ++f) {
            const double v = std::fabs(x_weights[f]);
            if (v > best) { best = v; arg = f; }
        }
        const double sgn = (x_weights[arg] < 0.0) ? -1.0 : 1.0;
        if (sgn < 0.0) {
            for (double& v : x_weights) v = -v;
            for (double& v : y_weights) v = -v;
        }
        // Recompute scores with flipped weights.
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += xk[r * p + f] * x_weights[f];
            x_score[r] = s;
        }

        double xs_ss = 0.0;
        for (double v : x_score) xs_ss += v * v;
        if (xs_ss < eps) break;

        // x_loadings = X.T @ x_score / xs_ss; deflate X.
        for (std::size_t f = 0; f < p; ++f) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += x_score[r] * xk[r * p + f];
            x_loadings[f] = s / xs_ss;
        }
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t f = 0; f < p; ++f) {
                xk[r * p + f] -= x_score[r] * x_loadings[f];
            }
        }
        // y_loadings (regression mode) = x_score.T @ y / xs_ss; deflate y.
        for (std::size_t c = 0; c < q; ++c) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += x_score[r] * yk[r * q + c];
            y_loadings[c] = s / xs_ss;
        }
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < q; ++c) {
                yk[r * q + c] -= x_score[r] * y_loadings[c];
            }
        }

        for (std::size_t f = 0; f < p; ++f) {
            W[f * a + k] = x_weights[f];
            P_load[f * a + k] = x_loadings[f];
        }
        for (std::size_t c = 0; c < q; ++c) {
            Q_load[c * a + k] = y_loadings[c];
        }
    }

    // R = W @ pinv(P.T @ W); coef = R @ Q.T
    // P.T @ W is (a × a). Invert via Gauss-Jordan (matches simple_simpls).
    std::vector<double> pw(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += P_load[f * a + i] * W[f * a + j];
            pw[i * a + j] = s;
        }
    }
    std::vector<double> inv(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) inv[i * a + i] = 1.0;
    std::vector<double> A = pw;
    for (std::size_t col = 0; col < a; ++col) {
        std::size_t pivot = col;
        double pivot_val = std::fabs(A[col * a + col]);
        for (std::size_t r = col + 1; r < a; ++r) {
            const double v = std::fabs(A[r * a + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < a; ++c) {
                std::swap(A[col * a + c], A[pivot * a + c]);
                std::swap(inv[col * a + c], inv[pivot * a + c]);
            }
        }
        const double diag = A[col * a + col];
        for (std::size_t c = 0; c < a; ++c) {
            A[col * a + c] /= diag;
            inv[col * a + c] /= diag;
        }
        for (std::size_t r = 0; r < a; ++r) {
            if (r == col) continue;
            const double factor = A[r * a + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < a; ++c) {
                A[r * a + c] -= factor * A[col * a + c];
                inv[r * a + c] -= factor * inv[col * a + c];
            }
        }
    }
    // R[p × a] = W @ inv
    std::vector<double> R(p * a, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < a; ++i) s += W[f * a + i] * inv[i * a + j];
            R[f * a + j] = s;
        }
    }
    // coef[p × q] = R @ Q.T
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t c = 0; c < q; ++c) {
            double s = 0.0;
            for (std::size_t k2 = 0; k2 < a; ++k2) s += R[f * a + k2] * Q_load[c * a + k2];
            coefficients[f * q + c] = s;
        }
    }
    return N4M_OK;
}

// SIMPLS in centered space. Builds the regression
// coefficients (p × q) only — no scores returned. n_components is in
// [1, min(n-1, p)].
template <bool LegacyDirection = false>
[[nodiscard]] n4m_status_t simple_simpls(Context& ctx,
                                       const std::vector<double>& xk,
                                       const std::vector<double>& yk,
                                       std::size_t n, std::size_t p, std::size_t q,
                                       std::size_t a,
                                       std::vector<double>& coefficients,
                                       std::vector<double>* weights_w = nullptr) {
    coefficients.assign(p * q, 0.0);
    if (weights_w != nullptr) weights_w->assign(p * a, 0.0);
    // A component is computed only while the deflated cross-covariance is
    // above the rounding of X'Y, (n + a) eps ||X||_F ||Y||_F (the resolution
    // of the qualified PLS solvers); the remaining tests are on exact zeros or
    // relative to the quantity they guard, so the fit is scale-equivariant.
    const double resolution = static_cast<double>(n + a) * std::numeric_limits<double>::epsilon() *
                              std::sqrt(squared_norm(xk)) * std::sqrt(squared_norm(yk));
    std::vector<double> covariance(p * q, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                s += xk[r * p + f] * yk[r * q + target];
            }
            covariance[f * q + target] = s;
        }
    }
    std::vector<double> basis_v(p * a, 0.0);
    std::vector<double> W(p * a, 0.0);
    std::vector<double> P_load(p * a, 0.0);
    std::vector<double> Q_load(q * a, 0.0);
    std::vector<double> B(a, 0.0);
    bool use_legacy_direction = q == 1;
    if constexpr (LegacyDirection) {
        use_legacy_direction = true;
    }
    for (std::size_t comp = 0; comp < a; ++comp) {
        std::vector<double> w(p, 0.0);
        if (use_legacy_direction) {
            // Keep the historical profiles and the single-target operation order.
            std::size_t best_col = 0;
            double best_col_norm = -1.0;
            double covariance_ss = 0.0;
            for (std::size_t c = 0; c < q; ++c) {
                double norm_sq = 0.0;
                for (std::size_t r = 0; r < p; ++r) {
                    const double value = covariance[r * q + c];
                    norm_sq += value * value;
                }
                covariance_ss += norm_sq;
                if (norm_sq > best_col_norm) {
                    best_col_norm = norm_sq;
                    best_col = c;
                }
            }
            if (!(std::sqrt(covariance_ss) > resolution)) break;
            for (std::size_t r = 0; r < p; ++r) w[r] = covariance[r * q + best_col];
            double w_norm = std::sqrt(squared_norm(w));
            for (double& v : w) v /= w_norm;
            for (int iter = 0; iter < 100; ++iter) {
                std::vector<double> tmp(q, 0.0);
                for (std::size_t c = 0; c < q; ++c) {
                    for (std::size_t r = 0; r < p; ++r) {
                        tmp[c] += covariance[r * q + c] * w[r];
                    }
                }
                std::vector<double> w_new(p, 0.0);
                for (std::size_t r = 0; r < p; ++r) {
                    for (std::size_t c = 0; c < q; ++c) {
                        w_new[r] += covariance[r * q + c] * tmp[c];
                    }
                }
                double n_new = std::sqrt(squared_norm(w_new));
                if (!(n_new > 0.0)) break;
                for (double& v : w_new) v /= n_new;
                double change = 0.0;
                for (std::size_t r = 0; r < p; ++r) {
                    const double d = w_new[r] - w[r];
                    change += d * d;
                }
                w = std::move(w_new);
                if (change < 1e-14) break;
            }
        } else {
            if (!(std::sqrt(squared_norm(covariance)) > resolution)) break;
            const auto status = simpls_leading_direction(ctx, covariance, p, q, comp, w);
            if (status != N4M_OK) return status;
        }
        // t = X w
        std::vector<double> t(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) {
                t[i] += xk[i * p + f] * w[f];
            }
        }
        const double t_norm = std::sqrt(squared_norm(t));
        if (!(t_norm > 0.0)) break;
        for (double& v : t) v /= t_norm;
        for (double& v : w) v /= t_norm;
        // x_loadings
        std::vector<double> p_load(p, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t i = 0; i < n; ++i) {
                p_load[f] += xk[i * p + f] * t[i];
            }
        }
        // y_loadings
        std::vector<double> q_load(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            for (std::size_t i = 0; i < n; ++i) {
                q_load[target] += yk[i * q + target] * t[i];
            }
        }
        // Gram-Schmidt for basis_v
        std::vector<double> v = p_load;
        for (std::size_t prev = 0; prev < comp; ++prev) {
            double proj = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                proj += basis_v[f * a + prev] * v[f];
            }
            for (std::size_t f = 0; f < p; ++f) {
                v[f] -= basis_v[f * a + prev] * proj;
            }
        }
        // w is orthogonal to the previous basis (it lies in the range of the
        // deflated covariance), so w'v = w'p = ||X w||^2 / t_norm > 0 and v is
        // nonzero whenever t is: only an exact zero is tested.
        const double v_norm = std::sqrt(squared_norm(v));
        if (!(v_norm > 0.0)) break;
        for (double& x : v) x /= v_norm;
        for (std::size_t f = 0; f < p; ++f) {
            W[f * a + comp] = w[f];
            P_load[f * a + comp] = p_load[f];
            basis_v[f * a + comp] = v[f];
        }
        for (std::size_t target = 0; target < q; ++target) {
            Q_load[target * a + comp] = q_load[target];
        }
        // b = u' t / t.t; using y_scores convention
        const double y_loading_ss = squared_norm(q_load);
        double b = 0.0;
        if (y_loading_ss > 0.0) {
            for (std::size_t i = 0; i < n; ++i) {
                double y_score = 0.0;
                for (std::size_t target = 0; target < q; ++target) {
                    y_score += yk[i * q + target] * q_load[target];
                }
                y_score /= y_loading_ss;
                b += y_score * t[i];
            }
        }
        B[comp] = b;
        // Deflate covariance
        std::vector<double> v_ts(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += v[f] * covariance[f * q + target];
            }
            v_ts[target] = s;
        }
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t target = 0; target < q; ++target) {
                covariance[f * q + target] -= v[f] * v_ts[target];
            }
        }
    }
    if (weights_w != nullptr) *weights_w = W;
    // R = W (P' W)^{-1}
    std::vector<double> pw(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += P_load[f * a + i] * W[f * a + j];
            }
            pw[i * a + j] = s;
        }
    }
    std::vector<double> inv(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) inv[i * a + i] = 1.0;
    std::vector<double> A = pw;
    for (std::size_t col = 0; col < a; ++col) {
        std::size_t pivot = col;
        double pivot_val = std::fabs(A[col * a + col]);
        for (std::size_t r = col + 1; r < a; ++r) {
            const double v = std::fabs(A[r * a + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < a; ++c) {
                std::swap(A[col * a + c], A[pivot * a + c]);
                std::swap(inv[col * a + c], inv[pivot * a + c]);
            }
        }
        const double diag = A[col * a + col];
        for (std::size_t c = 0; c < a; ++c) {
            A[col * a + c] /= diag;
            inv[col * a + c] /= diag;
        }
        for (std::size_t r = 0; r < a; ++r) {
            if (r == col) continue;
            const double factor = A[r * a + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < a; ++c) {
                A[r * a + c] -= factor * A[col * a + c];
                inv[r * a + c] -= factor * inv[col * a + c];
            }
        }
    }
    std::vector<double> R(p * a, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < a; ++i) {
                s += W[f * a + i] * inv[i * a + j];
            }
            R[f * a + j] = s;
        }
    }
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t t = 0; t < q; ++t) {
            double s = 0.0;
            for (std::size_t c = 0; c < a; ++c) {
                s += R[f * a + c] * B[c] * Q_load[t * a + c];
            }
            coefficients[f * q + t] = s;
        }
    }
    return N4M_OK;
}

}  // namespace

// ---- Sparse PLS-DA -----------------------------------------------------

// Default (cfg.sparse_simpls_legacy == 0): dummy-encode the class labels
// into Y, then run the Chun & Keles 2010 sparse SIMPLS (the same kernel
// used by `n4m_estimators_sparse_simpls_fit`) with `scale_x=1, scale_y=0`. This
// matches the R `spls::splsda` pipeline (modulo the LDA classifier head;
// the registry uses argmax of regression scores).
//
// Legacy (cfg.sparse_simpls_legacy == 1): the pre-0.97.x naive
// `simple_simpls` + soft-threshold-on-weights recipe, kept for
// reproducibility of older bundles.
n4m_status_t fit_sparse_pls_da(Context& ctx,
                                const Config& cfg,
                                const n4m_matrix_view_t& X,
                                const std::vector<std::int32_t>& y_labels,
                                SparsePlsDaResult& out) {
    out = SparsePlsDaResult{};
    if (y_labels.size() != static_cast<std::size_t>(X.rows)) {
        ctx.set_error("y_labels length must equal X.rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    std::int32_t max_label = 0;
    for (auto lbl : y_labels) {
        if (lbl < 0) {
            ctx.set_error("class labels must be non-negative");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (lbl > max_label) max_label = lbl;
    }
    const std::size_t q = static_cast<std::size_t>(max_label) + 1;
    if (q < 2) {
        ctx.set_error("sparse PLS-DA needs at least two classes");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> Yv(n * q, 0.0);
    out.class_priors.assign(q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lbl = static_cast<std::size_t>(y_labels[i]);
        Yv[i * q + lbl] = 1.0;
        out.class_priors[lbl] += 1.0;
    }
    for (double& v : out.class_priors)
        v /= static_cast<double>(n);

    if (cfg.sparse_simpls_legacy != 0) {
        std::vector<double> X_buf;
        n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
        if (status != N4M_OK) return status;
        column_means(X_buf, n, p, out.x_mean);
        subtract_means(X_buf, n, p, out.x_mean);
        column_means(Yv, n, q, out.y_mean);
        subtract_means(Yv, n, q, out.y_mean);
        const double lambda = cfg.sparsity_lambda;
        const std::size_t a = std::min<std::size_t>(
            static_cast<std::size_t>(cfg.n_components),
            std::min(n - 1, p));
        std::vector<double> coefs;
        std::vector<double> weights;
        status = simple_simpls<true>(ctx, X_buf, Yv, n, p, q, a, coefs, &weights);
        if (status != N4M_OK) return status;
        if (lambda > 0.0) {
            soft_threshold(weights, lambda);
        }
        out.n_classes = static_cast<std::int32_t>(q);
        out.coefficients = std::move(coefs);
        ctx.clear_error();
        return N4M_OK;
    }

    // Default path: the sparse PLS-DA of `spls::splsda` (Chun & Keles 2010
    // sparse PLS on the dummy-coded classes with select = "simpls",
    // fit = "simpls", kappa = 0.5, scale.x = TRUE, scale.y = FALSE): the
    // inner active-set regression is SIMPLS, as `pls::plsr(method =
    // "simpls")` in `spls`. cfg.tol and
    // cfg.max_iter are the direction-vector `eps` and `maxstep` (the role
    // sets the `spls` defaults 1e-4 and 100).
    std::vector<double> X_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;

    const double eta = cfg.sparsity_lambda;
    if (eta < 0.0 || eta >= 1.0 || !std::isfinite(eta)) {
        ctx.set_errorf(
            "sparse PLS-DA: sparsity_lambda must be in [0, 1) (got %g). "
            "For the legacy per-component absolute-threshold variant set "
            "cfg.sparse_simpls_legacy = 1.",
            eta);
        return N4M_ERR_INVALID_ARGUMENT;
    }

    // Center X, scale X by sqrt(sumsq/(n-1)) (matches R `spls`'s scale.x =
    // TRUE and `SparseSimplsPythonReference._normx`). Center Y (no scale).
    std::vector<double> x_mean(p, 0.0);
    std::vector<double> x_scale(p, 1.0);
    column_means(X_buf, n, p, x_mean);
    subtract_means(X_buf, n, p, x_mean);
    if (n > 1) {
        const double denom = static_cast<double>(n - 1U);
        for (std::size_t j = 0; j < p; ++j) {
            double ss = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double v = X_buf[i * p + j];
                ss += v * v;
            }
            const double sd = std::sqrt(ss / denom);
            if (sd < std::numeric_limits<double>::epsilon()) {
                ctx.set_error(
                    "sparse PLS-DA: zero-variance column in X cannot be "
                    "scaled.");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            x_scale[j] = sd;
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < p; ++j) {
                X_buf[i * p + j] /= x_scale[j];
            }
        }
    }
    std::vector<double> y_mean(q, 0.0);
    column_means(Yv, n, q, y_mean);
    subtract_means(Yv, n, q, y_mean);

    // spls::splsda fixes select = "simpls": every step searches the
    // direction on x1' yc, where x1 is the standardized X whose active
    // columns are projected off the span of the current SIMPLS projection;
    // the response is never deflated.
    const std::vector<double> yc = Yv;
    const std::vector<double>& y1 = yc;
    std::vector<double> x1 = X_buf;
    const std::size_t K = static_cast<std::size_t>(cfg.n_components);
    const double inner_eps = (cfg.tol > 0.0) ? cfg.tol : 1e-4;
    const std::int32_t inner_max_iter =
        (cfg.max_iter > 0) ? cfg.max_iter : 100;

    std::vector<double> betahat(p * q, 0.0);
    std::vector<bool> ever_active(p, false);
    std::vector<double> Z(p * q, 0.0);
    std::vector<double> what;

    for (std::size_t k = 1; k <= K; ++k) {
        // Z = x1^T @ y1  (p x q)
        for (std::size_t j = 0; j < p; ++j) {
            for (std::size_t t = 0; t < q; ++t) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    s += x1[i * p + j] * y1[i * q + t];
                }
                Z[j * q + t] = s;
            }
        }
        splsda_spls_dv(Z, p, q, eta, inner_eps, inner_max_iter, what);

        for (std::size_t j = 0; j < p; ++j) {
            if (what[j] != 0.0) ever_active[j] = true;
        }
        std::vector<std::size_t> active_indices;
        for (std::size_t j = 0; j < p; ++j) {
            if (ever_active[j]) active_indices.push_back(j);
        }
        if (active_indices.empty()) {
            continue;  // x1 is still X_buf; the loop is idempotent.
        }

        const std::size_t m = active_indices.size();
        std::vector<double> xA(n * m, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t r = 0; r < m; ++r) {
                xA[i * m + r] = X_buf[i * p + active_indices[r]];
            }
        }

        // Inner: SIMPLS regression on (xA, yc) with min(k, m) comps.
        const std::int32_t ncomp = static_cast<std::int32_t>(
            std::min(k, m));
        n4m_matrix_view_t xa_view{
            xA.data(),
            static_cast<std::int64_t>(n),
            static_cast<std::int64_t>(m),
            static_cast<std::int64_t>(m),
            1,
            N4M_DTYPE_F64,
            0};
        std::vector<double> yc_copy = yc;
        n4m_matrix_view_t yc_view{
            yc_copy.data(),
            static_cast<std::int64_t>(n),
            static_cast<std::int64_t>(q),
            static_cast<std::int64_t>(q),
            1,
            N4M_DTYPE_F64,
            0};

        Config inner = cfg;
        inner.algorithm = N4M_ALGO_PLS_REGRESSION;
        inner.solver = N4M_SOLVER_SIMPLS;
        inner.deflation = N4M_DEFLATION_REGRESSION;
        inner.n_components = ncomp;
        // xA/yc are already centered and scaled for the outer loop;
        // `pls::plsr(scale = FALSE)` centers again, which is idempotent.
        inner.center_x = 1;
        inner.scale_x = 0;
        inner.center_y = 1;
        inner.scale_y = 0;
        inner.store_scores = 0;
        inner.store_diagnostics = 0;
        inner.sparsity_lambda = 0.0;
        inner.sparse_simpls_legacy = 0;

        std::unique_ptr<Model> inner_model;
        status = fit_pls_regression_simpls(
            ctx, inner, xa_view, yc_view, inner_model);
        if (status != N4M_OK) return status;

        std::fill(betahat.begin(), betahat.end(), 0.0);
        for (std::size_t r = 0; r < m; ++r) {
            const std::size_t j = active_indices[r];
            for (std::size_t t = 0; t < q; ++t) {
                betahat[j * q + t] =
                    inner_model->coefficients[r * q + t];
            }
        }

        // select = "simpls": x1 = X_buf with its active columns replaced by
        // xA - xA R (R'R)^-1 R', R the SIMPLS projection of this step.
        const std::size_t c = static_cast<std::size_t>(ncomp);
        const std::vector<double>& R = inner_model->rotations_r;
        std::vector<double> gram(c * c, 0.0);
        for (std::size_t a = 0; a < c; ++a) {
            for (std::size_t b = 0; b < c; ++b) {
                double s = 0.0;
                for (std::size_t r = 0; r < m; ++r) s += R[r * c + a] * R[r * c + b];
                gram[a * c + b] = s;
            }
        }
        // Cholesky of the Gram matrix of the projection columns.
        for (std::size_t a = 0; a < c; ++a) {
            for (std::size_t b = 0; b <= a; ++b) {
                double s = gram[a * c + b];
                for (std::size_t d = 0; d < b; ++d) s -= gram[a * c + d] * gram[b * c + d];
                if (a == b) {
                    if (!(s > 0.0)) {
                        ctx.set_error("sparse PLS-DA: singular SIMPLS projection");
                        return N4M_ERR_NUMERICAL_FAILURE;
                    }
                    gram[a * c + a] = std::sqrt(s);
                } else {
                    gram[a * c + b] = s / gram[b * c + b];
                }
            }
        }
        x1 = X_buf;
        std::vector<double> h(c, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            // h = (R'R)^-1 R' xA_i, then xA_i -= R h.
            for (std::size_t a = 0; a < c; ++a) {
                double s = 0.0;
                for (std::size_t r = 0; r < m; ++r) s += R[r * c + a] * xA[i * m + r];
                h[a] = s;
            }
            for (std::size_t a = 0; a < c; ++a) {
                for (std::size_t d = 0; d < a; ++d) h[a] -= gram[a * c + d] * h[d];
                h[a] /= gram[a * c + a];
            }
            for (std::size_t a = c; a-- > 0;) {
                for (std::size_t d = a + 1; d < c; ++d) h[a] -= gram[d * c + a] * h[d];
                h[a] /= gram[a * c + a];
            }
            for (std::size_t r = 0; r < m; ++r) {
                double s = 0.0;
                for (std::size_t a = 0; a < c; ++a) s += R[r * c + a] * h[a];
                x1[i * p + active_indices[r]] -= s;
            }
        }
    }

    // Map standardized-X betahat back to raw-centered-X coefficients:
    // (newx - x_mean) / x_scale @ betahat + y_mean
    // = (newx - x_mean) @ (betahat / x_scale) + y_mean
    out.coefficients.assign(p * q, 0.0);
    for (std::size_t j = 0; j < p; ++j) {
        const double inv_scale = 1.0 / x_scale[j];
        for (std::size_t t = 0; t < q; ++t) {
            out.coefficients[j * q + t] = betahat[j * q + t] * inv_scale;
        }
    }
    out.x_mean = std::move(x_mean);
    out.y_mean = std::move(y_mean);
    out.n_classes = static_cast<std::int32_t>(q);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Group sparse PLS --------------------------------------------------

n4m_status_t fit_group_sparse_pls(Context& ctx,
                                   const Config& cfg,
                                   const n4m_matrix_view_t& X,
                                   const n4m_matrix_view_t& Y,
                                   const std::vector<std::int32_t>& group_assignment,
                                   double group_lambda,
                                   GroupSparsePlsResult& out) {
    out = GroupSparsePlsResult{};
    if (group_assignment.size() != static_cast<std::size_t>(X.cols)) {
        ctx.set_error("group_assignment must have one entry per feature");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (!std::isfinite(group_lambda) || group_lambda < 0.0) {
        ctx.set_error("group_lambda must be finite and non-negative");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (std::any_of(group_assignment.begin(), group_assignment.end(),
                    [](std::int32_t group) { return group < 0; })) {
        ctx.set_error("group_assignment must contain non-negative group ids");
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
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::vector<double> coefs;
    status = simple_simpls(ctx, X_buf, Y_buf, n, p, q, a, coefs, nullptr);
    if (status != N4M_OK) return status;
    std::vector<std::int32_t> group_ids = group_assignment;
    std::sort(group_ids.begin(), group_ids.end());
    group_ids.erase(std::unique(group_ids.begin(), group_ids.end()), group_ids.end());
    out.n_groups = static_cast<std::int32_t>(group_ids.size());
    if (group_lambda > 0.0) {
        // Proximal group-lasso shrinkage of the *predictive coefficients*.
        // This is a post-SIMPLS approximation, not a refit of the latent
        // directions and not the Liquet et al. sgPLS estimator. In contrast
        // to thresholding a discarded copy of W, it affects predictions and
        // sets complete groups of coefficient rows exactly to zero.
        std::vector<double> norm_sq(group_ids.size(), 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            const auto it = std::lower_bound(group_ids.begin(), group_ids.end(),
                                             group_assignment[f]);
            const std::size_t g = static_cast<std::size_t>(it - group_ids.begin());
            for (std::size_t target = 0; target < q; ++target) {
                const double coefficient = coefs[f * q + target];
                norm_sq[g] += coefficient * coefficient;
            }
        }
        std::vector<double> shrink(group_ids.size(), 0.0);
        for (std::size_t g = 0; g < group_ids.size(); ++g) {
            const double norm = std::sqrt(norm_sq[g]);
            if (norm > group_lambda) {
                shrink[g] = 1.0 - group_lambda / norm;
            }
        }
        for (std::size_t f = 0; f < p; ++f) {
            const auto it = std::lower_bound(group_ids.begin(), group_ids.end(),
                                             group_assignment[f]);
            const std::size_t g = static_cast<std::size_t>(it - group_ids.begin());
            for (std::size_t target = 0; target < q; ++target) {
                coefs[f * q + target] *= shrink[g];
            }
        }
    }
    out.n_features = static_cast<std::int32_t>(p);
    out.n_components = static_cast<std::int32_t>(a);
    out.n_targets = static_cast<std::int32_t>(q);
    out.coefficients = std::move(coefs);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Fused sparse PLS --------------------------------------------------

n4m_status_t fit_fused_sparse_pls(Context& ctx,
                                   const Config& cfg,
                                   const n4m_matrix_view_t& X,
                                   const n4m_matrix_view_t& Y,
                                   double l1_lambda,
                                   double fusion_lambda,
                                   GroupSparsePlsResult& out) {
    (void)fusion_lambda;  // applied during weight smoothing below
    std::vector<std::int32_t> trivial(static_cast<std::size_t>(X.cols), 0);
    n4m_status_t status = fit_group_sparse_pls(ctx, cfg, X, Y, trivial,
                                                l1_lambda, out);
    if (status != N4M_OK) return status;
    // Apply fusion: smooth consecutive coefficients toward each other.
    if (fusion_lambda > 0.0 && out.n_features > 1) {
        const std::size_t p = static_cast<std::size_t>(out.n_features);
        const std::size_t q = static_cast<std::size_t>(out.n_targets);
        for (std::size_t target = 0; target < q; ++target) {
            for (std::size_t iter = 0; iter < 4; ++iter) {
                for (std::size_t f = 1; f < p - 1; ++f) {
                    const double avg =
                        0.5 * (out.coefficients[(f - 1) * q + target] +
                               out.coefficients[(f + 1) * q + target]);
                    const double mix =
                        fusion_lambda / (1.0 + fusion_lambda);
                    out.coefficients[f * q + target] =
                        (1.0 - mix) * out.coefficients[f * q + target] +
                        mix * avg;
                }
            }
        }
    }
    return N4M_OK;
}

// ---- CPPLS -------------------------------------------------------------

// Canonical Powered PLS (Indahl, Liland & Næs 2009) — R `pls::cppls`
// recipe with default `lower=upper=0.5`. For q=1 this reduces to standard
// NIPALS PLS1 with X-only deflation; the inner cancorr step contributes
// only a (sign-irrelevant) scalar rescaling of w = X^T Y. Operates on
// already-centered X/Y and produces (p × q) regression coefficients in
// centered space.
static void cppls_nipals_pls1(std::vector<double> xk,
                       const std::vector<double>& yk_orig,
                       std::size_t n, std::size_t p, std::size_t q,
                       std::size_t a,
                       std::vector<double>& coefficients) {
    coefficients.assign(p * q, 0.0);
    if (a == 0 || n == 0 || p == 0 || q == 0) return;

    // R `pls::cppls.fit`: Yprim is the primary response and is **not**
    // deflated; only X is deflated each iteration. q-loadings are
    // therefore computed against the original (centered) Yprim.
    std::vector<double> W(p * a, 0.0);
    std::vector<double> P_load(p * a, 0.0);
    std::vector<double> Q_load(q * a, 0.0);

    for (std::size_t comp = 0; comp < a; ++comp) {
        // w = (deflated X)^T Y, then normalise.
        std::vector<double> w(p, 0.0);
        if (q == 1) {
            for (std::size_t f = 0; f < p; ++f) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += xk[r * p + f] * yk_orig[r];
                }
                w[f] = s;
            }
        } else {
            // For q>=2, R `pls::cppls` runs cancorr(X W0, Yprim) and sets
            // w = W0 %*% A[, 1]. We approximate the dominant direction
            // via power iteration on (X^T Y)(X^T Y)^T, which matches up
            // to sign for the common case.
            std::vector<double> XtY(p * q, 0.0);
            for (std::size_t f = 0; f < p; ++f) {
                for (std::size_t c = 0; c < q; ++c) {
                    double s = 0.0;
                    for (std::size_t r = 0; r < n; ++r) {
                        s += xk[r * p + f] * yk_orig[r * q + c];
                    }
                    XtY[f * q + c] = s;
                }
            }
            std::size_t best = 0;
            double best_norm = -1.0;
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) {
                    const double v = XtY[f * q + c];
                    s += v * v;
                }
                if (s > best_norm) { best_norm = s; best = c; }
            }
            for (std::size_t f = 0; f < p; ++f) w[f] = XtY[f * q + best];
            double wn = std::sqrt(squared_norm(w));
            if (wn < kEps) break;
            for (double& v : w) v /= wn;
            for (int it = 0; it < 100; ++it) {
                std::vector<double> tmp(q, 0.0);
                for (std::size_t c = 0; c < q; ++c) {
                    for (std::size_t f = 0; f < p; ++f) {
                        tmp[c] += XtY[f * q + c] * w[f];
                    }
                }
                std::vector<double> w_new(p, 0.0);
                for (std::size_t f = 0; f < p; ++f) {
                    for (std::size_t c = 0; c < q; ++c) {
                        w_new[f] += XtY[f * q + c] * tmp[c];
                    }
                }
                const double n2 = std::sqrt(squared_norm(w_new));
                if (n2 < kEps) break;
                for (double& v : w_new) v /= n2;
                double change = 0.0;
                for (std::size_t f = 0; f < p; ++f) {
                    const double d = w_new[f] - w[f];
                    change += d * d;
                }
                w = std::move(w_new);
                if (change < 1e-14) break;
            }
        }
        const double w_norm = std::sqrt(squared_norm(w));
        if (w_norm < kEps) break;
        for (double& v : w) v /= w_norm;

        // t = X w
        std::vector<double> t(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += xk[r * p + f] * w[f];
            t[r] = s;
        }
        const double tsq = squared_norm(t);
        if (tsq < kEps) break;

        // p_a = X^T t / (t' t); q_a = Yprim^T t / (t' t)
        std::vector<double> p_a(p, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += xk[r * p + f] * t[r];
            p_a[f] = s / tsq;
        }
        std::vector<double> q_a(q, 0.0);
        for (std::size_t c = 0; c < q; ++c) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += yk_orig[r * q + c] * t[r];
            q_a[c] = s / tsq;
        }
        // Deflate X only (Yprim stays untouched — matches pls::cppls.fit).
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t f = 0; f < p; ++f) {
                xk[r * p + f] -= t[r] * p_a[f];
            }
        }
        for (std::size_t f = 0; f < p; ++f) {
            W[f * a + comp] = w[f];
            P_load[f * a + comp] = p_a[f];
        }
        for (std::size_t c = 0; c < q; ++c) {
            Q_load[c * a + comp] = q_a[c];
        }
    }

    // B = W * (P' W)^{-1} * Q'    (the per-component reconstruction
    // pls::cppls.fit performs internally, collapsed here to the final k.)
    std::vector<double> pw(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += P_load[f * a + i] * W[f * a + j];
            pw[i * a + j] = s;
        }
    }
    std::vector<double> inv(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) inv[i * a + i] = 1.0;
    std::vector<double> A = pw;
    for (std::size_t col = 0; col < a; ++col) {
        std::size_t pivot = col;
        double pivot_val = std::fabs(A[col * a + col]);
        for (std::size_t r = col + 1; r < a; ++r) {
            const double v = std::fabs(A[r * a + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < a; ++c) {
                std::swap(A[col * a + c], A[pivot * a + c]);
                std::swap(inv[col * a + c], inv[pivot * a + c]);
            }
        }
        const double diag = A[col * a + col];
        for (std::size_t c = 0; c < a; ++c) {
            A[col * a + c] /= diag;
            inv[col * a + c] /= diag;
        }
        for (std::size_t r = 0; r < a; ++r) {
            if (r == col) continue;
            const double factor = A[r * a + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < a; ++c) {
                A[r * a + c] -= factor * A[col * a + c];
                inv[r * a + c] -= factor * inv[col * a + c];
            }
        }
    }
    // Rmat = W @ inv(P' W)  (p × a)
    std::vector<double> Rmat(p * a, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < a; ++i) s += W[f * a + i] * inv[i * a + j];
            Rmat[f * a + j] = s;
        }
    }
    // coef = Rmat @ Q'  (p × q)
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t c = 0; c < q; ++c) {
            double s = 0.0;
            for (std::size_t j = 0; j < a; ++j) s += Rmat[f * a + j] * Q_load[c * a + j];
            coefficients[f * q + c] = s;
        }
    }
}

n4m_status_t fit_cppls(Context& ctx,
                        const Config& cfg,
                        const n4m_matrix_view_t& X,
                        const n4m_matrix_view_t& Y,
                        double gamma,
                        CpplsResult& out) {
    out = CpplsResult{};
    if (!(gamma >= 0.0 && gamma <= 1.0)) {
        ctx.set_error("CPPLS gamma must be in [0, 1]");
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
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);

    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::vector<double> coefs;

    // Default solver matches R `pls::cppls` (Indahl, Liland & Næs 2009)
    // exactly: NIPALS PLS1 with X-only deflation, no column rescaling.
    // `gamma` is recorded for downstream inspection but has no effect in
    // this convention. Opt-in `cfg.solver = N4M_SOLVER_SIMPLS` selects
    // the legacy "column σ^γ rescale + SIMPLS" recipe.
    if (cfg.solver == N4M_SOLVER_SIMPLS) {
        std::vector<double> col_std(p, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                const double v = X_buf[r * p + f];
                s += v * v;
            }
            col_std[f] = std::sqrt(s / static_cast<double>(n));
        }
        std::vector<double> X_scaled = X_buf;
        for (std::size_t f = 0; f < p; ++f) {
            const double scale =
                (col_std[f] > kEps) ? std::pow(col_std[f], gamma) : 1.0;
            if (std::fabs(scale - 1.0) < kEps) continue;
            for (std::size_t r = 0; r < n; ++r) {
                X_scaled[r * p + f] /= scale;
            }
        }
        status = simple_simpls(ctx, X_scaled, Y_buf, n, p, q, a, coefs, nullptr);
        if (status != N4M_OK) return status;
        // Undo the scaling so coefficients are in original X space.
        for (std::size_t f = 0; f < p; ++f) {
            const double scale =
                (col_std[f] > kEps) ? std::pow(col_std[f], gamma) : 1.0;
            if (std::fabs(scale - 1.0) < kEps) continue;
            for (std::size_t target = 0; target < q; ++target) {
                coefs[f * q + target] /= scale;
            }
        }
    } else {
        cppls_nipals_pls1(X_buf, Y_buf, n, p, q, a, coefs);
    }

    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    out.gamma = gamma;
    out.coefficients = std::move(coefs);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Weighted PLS ------------------------------------------------------

n4m_status_t fit_weighted_pls(Context& ctx,
                               const Config& cfg,
                               const n4m_matrix_view_t& X,
                               const n4m_matrix_view_t& Y,
                               const std::vector<double>& sample_weights,
                               WeightedPlsResult& out) {
    out = WeightedPlsResult{};
    if (sample_weights.size() != static_cast<std::size_t>(X.rows)) {
        ctx.set_error("sample_weights length must equal X.rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    for (double w : sample_weights) {
        if (!(w > 0.0) || !std::isfinite(w)) {
            ctx.set_error("sample weights must be positive and finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    std::vector<double> X_buf, Y_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);

    // Weighted PLS: centre with the weighted means (center_* flags), scale
    // with the weighted standard deviations (scale_* flags), multiply each
    // row by sqrt(w) and fit PLS to that design with no further centring.
    // Predictions are y_mean + (x - x_mean) B. At full rank this is weighted
    // least squares, and unit weights give the PLS regression model.
    std::vector<double> x_scale, y_scale;
    center_scale_columns(X_buf, n, p, sample_weights.data(), cfg.center_x != 0,
                         cfg.scale_x != 0, out.x_mean, x_scale);
    center_scale_columns(Y_buf, n, q, sample_weights.data(), cfg.center_y != 0,
                         cfg.scale_y != 0, out.y_mean, y_scale);
    for (std::size_t r = 0; r < n; ++r) {
        const double sw = std::sqrt(sample_weights[r]);
        for (std::size_t f = 0; f < p; ++f) X_buf[r * p + f] *= sw;
        for (std::size_t target = 0; target < q; ++target) Y_buf[r * q + target] *= sw;
    }
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::vector<double> coefs;
    // NIPALS (default) and SIMPLS coincide for one response; for several,
    // NIPALS gives the exact NIPALS PLS2 directions.
    if (cfg.solver == N4M_SOLVER_SIMPLS) {
        status = simple_simpls(ctx, X_buf, Y_buf, n, p, q, a, coefs, nullptr);
    } else {
        status = simple_nipals(ctx, X_buf, Y_buf, n, p, q, a, coefs);
    }
    if (status != N4M_OK) return status;
    unscale_coefficients(coefs, p, q, x_scale, y_scale);
    out.coefficients = std::move(coefs);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Robust PLS --------------------------------------------------------

namespace {

// R-compatible scalar median: for an even-length vector returns the
// average of the two middle order statistics; for odd-length returns the
// middle element. Sorts a working copy in-place via std::nth_element.
inline double r_median(std::vector<double> values) {
    const std::size_t n = values.size();
    if (n == 0) return 0.0;
    const std::size_t mid = n / 2;
    std::nth_element(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    const double upper = values[mid];
    if ((n & 1u) == 1u) return upper;
    auto lower_it = std::max_element(
        values.begin(),
        values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*lower_it + upper);
}

// Univariate SIMPLS exactly mirroring chemometrics::prm's `Unisimpls`
// inner routine (Serneels et al. 2005). Operates on a single-y working
// matrix (`y_w` length n) already centered+weighted by the caller.
//
// Returns:
//   * `coef`  = regression coefficient vector for the final component
//     (length p), i.e. coef = R[:, :a] @ R[:, :a].T @ X.T @ y_w.
//   * `U`     = score matrix (n × a, row-major) used downstream to
//     compute the leverage weights and residuals.
//
// Variable names follow the R source for ease of cross-checking.
void unisimpls_univariate(const std::vector<double>& X,
                          const std::vector<double>& y_w,
                          std::size_t n, std::size_t p, std::size_t a,
                          std::vector<double>& coef,
                          std::vector<double>& U) {
    coef.assign(p, 0.0);
    U.assign(n * a, 0.0);
    if (a == 0 || p == 0 || n == 0) return;
    // s := X^T y  (length p)
    std::vector<double> s(p, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        double v = 0.0;
        for (std::size_t r = 0; r < n; ++r) v += X[r * p + f] * y_w[r];
        s[f] = v;
    }
    // Persistent X^T y for the B[:, j] cumulative formula. (`s` is
    // deflated inside the loop; the closed form needs the original.)
    const std::vector<double> XtY = s;
    std::vector<double> V(p * a, 0.0);
    std::vector<double> R(p * a, 0.0);
    std::vector<double> tmp_u(n, 0.0);
    std::vector<double> tmp_p(p, 0.0);
    for (std::size_t j = 0; j < a; ++j) {
        // r := s
        std::vector<double> r_vec = s;
        // u := X r
        std::fill(tmp_u.begin(), tmp_u.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double v = 0.0;
            for (std::size_t f = 0; f < p; ++f) v += X[i * p + f] * r_vec[f];
            tmp_u[i] = v;
        }
        // u := u - U[:, :j] (U[:, :j]^T u)
        for (std::size_t k = 0; k < j; ++k) {
            double proj = 0.0;
            for (std::size_t i = 0; i < n; ++i) proj += U[i * a + k] * tmp_u[i];
            for (std::size_t i = 0; i < n; ++i) tmp_u[i] -= U[i * a + k] * proj;
        }
        double normu = 0.0;
        for (double v : tmp_u) normu += v * v;
        normu = std::sqrt(normu);
        if (!(normu > 0.0)) break;
        for (double& v : tmp_u) v /= normu;
        for (double& v : r_vec) v /= normu;
        // p_load := X^T u
        std::fill(tmp_p.begin(), tmp_p.end(), 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            double v = 0.0;
            for (std::size_t i = 0; i < n; ++i) v += X[i * p + f] * tmp_u[i];
            tmp_p[f] = v;
        }
        // v := p - V[:, :j] (V[:, :j]^T p)
        std::vector<double> v_vec = tmp_p;
        for (std::size_t k = 0; k < j; ++k) {
            double proj = 0.0;
            for (std::size_t f = 0; f < p; ++f) proj += V[f * a + k] * tmp_p[f];
            for (std::size_t f = 0; f < p; ++f) v_vec[f] -= V[f * a + k] * proj;
        }
        double vnorm = 0.0;
        for (double v : v_vec) vnorm += v * v;
        vnorm = std::sqrt(vnorm);
        if (!(vnorm > 0.0)) break;
        for (double& v : v_vec) v /= vnorm;
        // s := s - v (v^T s)
        double vts = 0.0;
        for (std::size_t f = 0; f < p; ++f) vts += v_vec[f] * s[f];
        for (std::size_t f = 0; f < p; ++f) s[f] -= v_vec[f] * vts;
        for (std::size_t i = 0; i < n; ++i) U[i * a + j] = tmp_u[i];
        for (std::size_t f = 0; f < p; ++f) {
            R[f * a + j] = r_vec[f];
            V[f * a + j] = v_vec[f];
        }
        // B[:, j] = R[:, :j+1] R[:, :j+1]^T X^T y
        std::vector<double> rty(j + 1, 0.0);
        for (std::size_t k = 0; k <= j; ++k) {
            double v = 0.0;
            for (std::size_t f = 0; f < p; ++f) v += R[f * a + k] * XtY[f];
            rty[k] = v;
        }
        for (std::size_t f = 0; f < p; ++f) {
            double v = 0.0;
            for (std::size_t k = 0; k <= j; ++k) v += R[f * a + k] * rty[k];
            coef[f] = v;
        }
    }
}

// Partial Robust M-regression (Serneels et al. 2005, Chemom. Intell. Lab.
// Syst. 79:55-64) matching R `chemometrics::prm(..., opt='median',
// usesvd=FALSE)` bit-for-bit, including the R broadcast quirk in
// `dt <- T - mt` (mt is recycled element-wise in column-major order
// rather than per-column). Univariate y only.
n4m_status_t fit_partial_robust_m(Context& ctx,
                                   const Config& cfg,
                                   const n4m_matrix_view_t& X,
                                   const n4m_matrix_view_t& Y,
                                   double fairct,
                                   std::int32_t max_outer_iter,
                                   WeightedPlsResult& out) {
    out = WeightedPlsResult{};
    if (!(fairct > 0.0) || !std::isfinite(fairct)) {
        ctx.set_error("fairct must be > 0");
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
    if (q != 1) {
        ctx.set_error("partial robust M-regression requires a single y column");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n == 0 || p == 0) {
        ctx.set_error("X must be non-empty");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    if (a == 0) {
        ctx.set_error("n_components must yield at least one latent direction");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    // R's mad() always measures absolute deviations from the column median.
    // The centring flags only control the offsets applied to the data.
    auto mad = [](std::vector<double> values, double median) {
        for (double& value : values) value = std::fabs(value - median);
        return detail::guarded_scale(1.4826 * r_median(std::move(values)));
    };
    std::vector<double> mx(p, 0.0);
    std::vector<double> sx(p, 1.0);
    std::vector<double> column(n, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t r = 0; r < n; ++r) column[r] = X_buf[r * p + f];
        const double median = (cfg.center_x != 0 || cfg.scale_x != 0) ? r_median(column) : 0.0;
        if (cfg.center_x != 0) mx[f] = median;
        if (cfg.scale_x != 0) sx[f] = mad(column, median);
    }
    std::vector<double> y_vec(n);
    for (std::size_t r = 0; r < n; ++r) y_vec[r] = Y_buf[r];
    const double y_median = (cfg.center_y != 0 || cfg.scale_y != 0) ? r_median(y_vec) : 0.0;
    const double my = cfg.center_y != 0 ? y_median : 0.0;
    const double sy = cfg.scale_y != 0 ? mad(y_vec, y_median) : 1.0;
    for (double& v : y_vec) v -= my;
    // Xmc = (X - mx) / sx ; ymc = (y - my) / sy
    std::vector<double> Xmc(n * p, 0.0);
    std::vector<double> ymc(n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t f = 0; f < p; ++f) Xmc[r * p + f] = (X_buf[r * p + f] - mx[f]) / sx[f];
        ymc[r] = y_vec[r] / sy;
    }
    // Initial weights from leverage-on-Xmc and |ymc|.
    std::vector<double> wx(n, 0.0);
    std::vector<double> wy(n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        double s = 0.0;
        for (std::size_t f = 0; f < p; ++f) s += Xmc[r * p + f] * Xmc[r * p + f];
        wx[r] = std::sqrt(s);
    }
    {
        double med = r_median(wx);
        if (!(med > 0.0)) med = 1.0;
        for (double& v : wx) {
            const double u = v / med;
            const double t = 1.0 + std::fabs(u / fairct);
            v = 1.0 / (t * t);
        }
    }
    for (std::size_t r = 0; r < n; ++r) wy[r] = std::fabs(ymc[r]);
    {
        double med = r_median(wy);
        if (!(med > 0.0)) med = 1.0;
        for (double& v : wy) {
            const double u = v / med;
            const double t = 1.0 + std::fabs(u / fairct);
            v = 1.0 / (t * t);
        }
    }
    std::vector<double> w(n, 0.0);
    for (std::size_t r = 0; r < n; ++r) w[r] = wx[r] * wy[r];
    std::vector<double> sqw(n, 0.0);
    auto refresh_sqw = [&]() {
        for (std::size_t r = 0; r < n; ++r) sqw[r] = std::sqrt(w[r]);
    };
    refresh_sqw();
    std::vector<double> Xw(n * p, 0.0);
    std::vector<double> yw(n, 0.0);
    auto refresh_Xw_yw = [&]() {
        for (std::size_t r = 0; r < n; ++r) {
            const double s = sqw[r];
            for (std::size_t f = 0; f < p; ++f) Xw[r * p + f] = Xmc[r * p + f] * s;
            yw[r] = ymc[r] * s;
        }
    };
    refresh_Xw_yw();
    // IRLS outer loop.
    std::vector<double> coef(p, 0.0);
    std::vector<double> U;
    std::vector<double> T_scores(n * a, 0.0);
    std::vector<double> gamma(a, 0.0);
    std::vector<double> mt(a, 0.0);
    std::vector<double> r_resid(n, 0.0);
    std::vector<double> wt(n, 0.0);
    const std::int32_t cap_iter = max_outer_iter > 0 ? max_outer_iter : 30;
    double ngamma = 1e5;
    double diff = 1.0;
    std::int32_t loops = 1;
    while (diff > 0.01 && loops < cap_iter) {
        const double ngammaold = ngamma;
        unisimpls_univariate(Xw, yw, n, p, a, coef, U);
        // gamma := U^T yw
        for (std::size_t k = 0; k < a; ++k) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += U[r * a + k] * yw[r];
            gamma[k] = s;
        }
        // T := U / sqw[:, None]  (row-wise scaling)
        for (std::size_t r = 0; r < n; ++r) {
            const double inv_sqw = sqw[r] > 0.0 ? (1.0 / sqw[r]) : 0.0;
            for (std::size_t k = 0; k < a; ++k) {
                T_scores[r * a + k] = U[r * a + k] * inv_sqw;
            }
        }
        // r := ymc - T @ gamma
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t k = 0; k < a; ++k) s += T_scores[r * a + k] * gamma[k];
            r_resid[r] = ymc[r] - s;
        }
        // wy update: rc = r - median(r); rn = rc / median(|rc|)
        const double med_r = r_median(r_resid);
        std::vector<double> abs_rc(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) abs_rc[r] = std::fabs(r_resid[r] - med_r);
        const double denom_r = r_median(abs_rc);
        for (std::size_t r = 0; r < n; ++r) {
            const double rc = r_resid[r] - med_r;
            const double rn = denom_r != 0.0 ? rc / denom_r : 0.0;
            const double t = 1.0 + std::fabs(rn / fairct);
            wy[r] = 1.0 / (t * t);
        }
        // mt := per-column median of T
        for (std::size_t k = 0; k < a; ++k) {
            for (std::size_t r = 0; r < n; ++r) column[r] = T_scores[r * a + k];
            mt[k] = r_median(column);
        }
        // dt := T - mt with R's column-major recycling broadcast bug:
        //   dt[i, j] = T[i, j] - mt[((i + j*n) mod a)]
        // Then wt = sqrt(sum(dt^2, axis=1)).
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t k = 0; k < a; ++k) {
                const std::size_t flat = r + k * n;
                const double mt_recycled = mt[flat % a];
                const double d = T_scores[r * a + k] - mt_recycled;
                s += d * d;
            }
            wt[r] = std::sqrt(s);
        }
        {
            double med = r_median(wt);
            if (!(med > 0.0)) med = 1.0;
            for (double& v : wt) {
                const double u = v / med;
                const double t = 1.0 + std::fabs(u / fairct);
                v = 1.0 / (t * t);
            }
        }
        // ngamma := ||gamma||_2 ; diff := |ngamma - ngammaold| / ngamma
        double gnorm = 0.0;
        for (double g : gamma) gnorm += g * g;
        ngamma = std::sqrt(gnorm);
        diff = ngamma > 0.0 ? std::fabs(ngamma - ngammaold) / ngamma : 0.0;
        // w := wy * wt with zero-floor at 1e-6, then refresh sqw, Xw, yw.
        for (std::size_t r = 0; r < n; ++r) {
            double v = wy[r] * wt[r];
            if (v == 0.0) v = 1e-6;
            w[r] = v;
        }
        refresh_sqw();
        refresh_Xw_yw();
        ++loops;
    }
    // Fold the training scales into the coefficients for affine prediction.
    for (std::size_t f = 0; f < p; ++f) coef[f] *= sy / sx[f];
    // Pack results: predict_from_coefficients computes
    //   pred = y_mean + (X - x_mean) @ coef.
    // With a centred response PRM predicts `X @ coef + b0`, b0 =
    // median(y - X @ coef), so x_mean = 0 and y_mean = b0. Without one the
    // model has no intercept: pred = (X - mx) @ coef.
    out.x_mean.assign(p, 0.0);
    out.y_mean.assign(1, 0.0);
    if (cfg.center_y != 0) {
        std::vector<double> resid(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += X_buf[r * p + f] * coef[f];
            resid[r] = Y_buf[r] - s;
        }
        out.y_mean[0] = r_median(resid);
    } else {
        out.x_mean = mx;
    }
    out.coefficients = std::move(coef);
    out.x_scale = std::move(sx);
    out.y_scale = {sy};
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = 1;
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t fit_robust_pls_huber_irls(Context& ctx,
                                        const Config& cfg,
                                        const n4m_matrix_view_t& X,
                                        const n4m_matrix_view_t& Y,
                                        double huber_k,
                                        std::int32_t max_irls_iter,
                                        WeightedPlsResult& out) {
    if (!(huber_k > 0.0) || !std::isfinite(huber_k)) {
        ctx.set_error("huber_k must be > 0");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (max_irls_iter < 1) max_irls_iter = 5;
    const std::size_t n = static_cast<std::size_t>(X.rows);
    std::vector<double> weights(n, 1.0);
    n4m_status_t status = N4M_OK;
    for (std::int32_t iter = 0; iter < max_irls_iter; ++iter) {
        status = fit_weighted_pls(ctx, cfg, X, Y, weights, out);
        if (status != N4M_OK) return status;
        // Compute residual scale (median absolute deviation).
        std::vector<double> X_buf, Y_buf;
        const n4m_status_t cx = copy_matrix(ctx, X, "X", X_buf);
        const n4m_status_t cy = copy_matrix(ctx, Y, "Y", Y_buf);
        if (cx != N4M_OK) return cx;
        if (cy != N4M_OK) return cy;
        const std::size_t p = static_cast<std::size_t>(X.cols);
        const std::size_t q = static_cast<std::size_t>(Y.cols);
        std::vector<double> residual_norms(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            double sumsq = 0.0;
            for (std::size_t target = 0; target < q; ++target) {
                double pred = out.y_mean[target];
                for (std::size_t f = 0; f < p; ++f) {
                    pred += (X_buf[r * p + f] - out.x_mean[f]) *
                            out.coefficients[f * q + target];
                }
                const double d = Y_buf[r * q + target] - pred;
                sumsq += d * d;
            }
            residual_norms[r] = std::sqrt(sumsq);
        }
        std::vector<double> sorted = residual_norms;
        double mad = 1.0;
        if (!sorted.empty()) {
            auto nth = sorted.begin() +
                       static_cast<std::ptrdiff_t>(sorted.size() / 2);
            std::nth_element(sorted.begin(), nth, sorted.end());
            mad = *nth;
        }
        if (mad < kEps) mad = 1.0;
        const double scale = 1.4826 * mad;
        // Huber weights
        for (std::size_t r = 0; r < n; ++r) {
            const double u = residual_norms[r] / (scale * huber_k);
            weights[r] = (u <= 1.0) ? 1.0 : 1.0 / std::max(u, kEps);
        }
    }
    return status;
}

}  // namespace

n4m_status_t fit_robust_pls(Context& ctx,
                             const Config& cfg,
                             const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y,
                             double huber_k,
                             std::int32_t max_irls_iter,
                             WeightedPlsResult& out) {
    // Default: Partial Robust M-regression (Serneels et al. 2005) matching
    // R `chemometrics::prm(..., opt='median', usesvd=FALSE)` bit-for-bit.
    // The `huber_k` parameter is reinterpreted as PRM's Fair-weight tuning
    // constant (chemometrics default fairct=4); pass any positive scale.
    // Set `cfg.robust_pls_legacy = 1` to opt back into the pre-0.97.4
    // Huber-IRLS over weighted SIMPLS path (where `huber_k` is the Huber
    // breakdown constant, e.g. 1.345).
    if (cfg.robust_pls_legacy != 0) {
        return fit_robust_pls_huber_irls(ctx, cfg, X, Y, huber_k,
                                          max_irls_iter, out);
    }
    // PRM reuses `huber_k` as the Fair-weight tuning constant `fairct`.
    return fit_partial_robust_m(ctx, cfg, X, Y, /*fairct=*/huber_k,
                                 max_irls_iter, out);
}

// ---- Ridge PLS ---------------------------------------------------------

n4m_status_t fit_ridge_pls(Context& ctx,
                            const Config& cfg,
                            const n4m_matrix_view_t& X,
                            const n4m_matrix_view_t& Y,
                            double ridge_lambda,
                            WeightedPlsResult& out) {
    out = WeightedPlsResult{};
    if (!(ridge_lambda >= 0.0) || !std::isfinite(ridge_lambda)) {
        ctx.set_error("ridge_lambda must be >= 0");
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
    // Ridge PLS: centre and scale X and Y as the flags declare, append
    // sqrt(lambda) I_p rows to X and zero rows to Y, and fit PLS to that
    // augmented design as it stands (no further centring), so every solver
    // computes the same estimator for one response. The penalty acts on the
    // scaled predictors.
    std::vector<double> x_scale, y_scale;
    center_scale_columns(X_buf, n, p, nullptr, cfg.center_x != 0, cfg.scale_x != 0,
                         out.x_mean, x_scale);
    center_scale_columns(Y_buf, n, q, nullptr, cfg.center_y != 0, cfg.scale_y != 0,
                         out.y_mean, y_scale);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    const std::size_t rows = ridge_lambda > 0.0 ? n + p : n;
    if (ridge_lambda > 0.0) {
        X_buf.resize(rows * p, 0.0);
        Y_buf.resize(rows * q, 0.0);
        const double aug = std::sqrt(ridge_lambda);
        for (std::size_t f = 0; f < p; ++f) X_buf[(n + f) * p + f] = aug;
    }
    std::vector<double> coefs;
    if (cfg.solver == N4M_SOLVER_SIMPLS) {
        status = simple_simpls(ctx, X_buf, Y_buf, rows, p, q, a, coefs, nullptr);
    } else {
        status = simple_nipals(ctx, X_buf, Y_buf, rows, p, q, a, coefs);
    }
    if (status != N4M_OK) return status;
    unscale_coefficients(coefs, p, q, x_scale, y_scale);
    out.coefficients = std::move(coefs);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Continuum regression ---------------------------------------------

namespace continuum_helpers {

// Cyclic Jacobi diagonalization of a symmetric matrix A (size m × m, row-major).
// On return, A holds eigenvalues on its diagonal (off-diagonal ≈ 0) and
// eigvecs is the orthonormal eigenvector matrix V with A = V Λ V'.
// Convergence tolerance is relative to the largest |diag|; up to 64 sweeps.
// Returns true on success.
inline bool jacobi_eig_symmetric(std::vector<double>& A,
                                 std::size_t m,
                                 std::vector<double>& eigvecs,
                                 double stop_tol) {
    eigvecs.assign(m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) eigvecs[i * m + i] = 1.0;
    if (m <= 1U) return true;
    constexpr std::size_t kMaxSweeps = 64U;
    for (std::size_t sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_off = 0.0;
        double diag_scale = 1.0;
        for (std::size_t row = 0; row < m; ++row) {
            diag_scale = std::max(diag_scale, std::fabs(A[row * m + row]));
            for (std::size_t col = row + 1U; col < m; ++col) {
                max_off = std::max(max_off, std::fabs(A[row * m + col]));
            }
        }
        const double threshold = stop_tol * diag_scale;
        if (max_off <= threshold) return true;
        for (std::size_t pp = 0; pp < m; ++pp) {
            for (std::size_t qq = pp + 1U; qq < m; ++qq) {
                const double apq = A[pp * m + qq];
                if (std::fabs(apq) <= threshold) continue;
                const double app = A[pp * m + pp];
                const double aqq = A[qq * m + qq];
                const double tau_v = (aqq - app) / (2.0 * apq);
                const double tau_sign = tau_v >= 0.0 ? 1.0 : -1.0;
                const double t = tau_sign /
                                 (std::fabs(tau_v) + std::sqrt(1.0 + tau_v * tau_v));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[pp * m + pp] = app - t * apq;
                A[qq * m + qq] = aqq + t * apq;
                A[pp * m + qq] = 0.0;
                A[qq * m + pp] = 0.0;
                for (std::size_t k = 0; k < m; ++k) {
                    if (k == pp || k == qq) continue;
                    const double akp = A[k * m + pp];
                    const double akq = A[k * m + qq];
                    const double next_p = c * akp - s * akq;
                    const double next_q = s * akp + c * akq;
                    A[k * m + pp] = next_p;
                    A[pp * m + k] = next_p;
                    A[k * m + qq] = next_q;
                    A[qq * m + k] = next_q;
                }
                for (std::size_t row = 0; row < m; ++row) {
                    const double vip = eigvecs[row * m + pp];
                    const double viq = eigvecs[row * m + qq];
                    eigvecs[row * m + pp] = c * vip - s * viq;
                    eigvecs[row * m + qq] = s * vip + c * viq;
                }
            }
        }
    }
    return false;
}

// SIMPLS-style sequential extraction with a supplied initial cross-product
// matrix S (p × q, row-major). Behaves like simple_simpls() but the dominant-
// direction search uses S (deflated in place per component) instead of
// recomputing X'y from a deflated X. Scores and loadings are computed against
// the original centered X, y. Deflation operates on S via the SIMPLS basis-v
// Gram-Schmidt projection — identical to the textbook recipe when S = X'y.
inline void simpls_from_initial_S(const std::vector<double>& xk,
                                   const std::vector<double>& yk,
                                   std::vector<double> S,
                                   std::size_t n, std::size_t p, std::size_t q,
                                   std::size_t a,
                                   std::vector<double>& coefficients) {
    coefficients.assign(p * q, 0.0);
    std::vector<double> basis_v(p * a, 0.0);
    std::vector<double> W(p * a, 0.0);
    std::vector<double> P_load(p * a, 0.0);
    std::vector<double> Q_load(q * a, 0.0);
    std::vector<double> B(a, 0.0);
    std::size_t a_eff = 0;
    for (std::size_t comp = 0; comp < a; ++comp) {
        // Dominant left singular direction of S via power iteration on S S'.
        std::size_t best_col = 0;
        double best_col_norm = -1.0;
        for (std::size_t c = 0; c < q; ++c) {
            double s = 0.0;
            for (std::size_t r = 0; r < p; ++r) {
                const double v = S[r * q + c];
                s += v * v;
            }
            if (s > best_col_norm) { best_col_norm = s; best_col = c; }
        }
        if (!(best_col_norm > 0.0)) break;
        std::vector<double> w(p, 0.0);
        for (std::size_t r = 0; r < p; ++r) w[r] = S[r * q + best_col];
        double w_norm = std::sqrt(squared_norm(w));
        if (w_norm < kEps) break;
        for (double& v : w) v /= w_norm;
        for (int iter = 0; iter < 100; ++iter) {
            std::vector<double> tmp(q, 0.0);
            for (std::size_t c = 0; c < q; ++c) {
                for (std::size_t r = 0; r < p; ++r) {
                    tmp[c] += S[r * q + c] * w[r];
                }
            }
            std::vector<double> w_new(p, 0.0);
            for (std::size_t r = 0; r < p; ++r) {
                for (std::size_t c = 0; c < q; ++c) {
                    w_new[r] += S[r * q + c] * tmp[c];
                }
            }
            const double n_new = std::sqrt(squared_norm(w_new));
            if (n_new < kEps) break;
            for (double& v : w_new) v /= n_new;
            double change = 0.0;
            for (std::size_t r = 0; r < p; ++r) {
                const double d = w_new[r] - w[r];
                change += d * d;
            }
            w = std::move(w_new);
            if (change < 1e-14) break;
        }
        // t = X w against the centered X.
        std::vector<double> t_vec(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) {
                t_vec[i] += xk[i * p + f] * w[f];
            }
        }
        const double t_norm = std::sqrt(squared_norm(t_vec));
        if (t_norm < kEps) break;
        for (double& v : t_vec) v /= t_norm;
        for (double& v : w) v /= t_norm;
        // x_loadings = X' t
        std::vector<double> p_load(p, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t i = 0; i < n; ++i) {
                p_load[f] += xk[i * p + f] * t_vec[i];
            }
        }
        // y_loadings = y' t
        std::vector<double> q_load(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            for (std::size_t i = 0; i < n; ++i) {
                q_load[target] += yk[i * q + target] * t_vec[i];
            }
        }
        // Gram-Schmidt basis_v from p_load.
        std::vector<double> v_vec = p_load;
        for (std::size_t prev = 0; prev < comp; ++prev) {
            double proj = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                proj += basis_v[f * a + prev] * v_vec[f];
            }
            for (std::size_t f = 0; f < p; ++f) {
                v_vec[f] -= basis_v[f * a + prev] * proj;
            }
        }
        const double v_norm = std::sqrt(squared_norm(v_vec));
        if (v_norm < kEps) break;
        for (double& x : v_vec) x /= v_norm;
        for (std::size_t f = 0; f < p; ++f) {
            W[f * a + comp] = w[f];
            P_load[f * a + comp] = p_load[f];
            basis_v[f * a + comp] = v_vec[f];
        }
        for (std::size_t target = 0; target < q; ++target) {
            Q_load[target * a + comp] = q_load[target];
        }
        // b such that final coef = R diag(B) Q' (matches simple_simpls convention).
        const double y_loading_ss = squared_norm(q_load);
        double b = 0.0;
        if (y_loading_ss > kEps) {
            for (std::size_t i = 0; i < n; ++i) {
                double y_score = 0.0;
                for (std::size_t target = 0; target < q; ++target) {
                    y_score += yk[i * q + target] * q_load[target];
                }
                y_score /= y_loading_ss;
                b += y_score * t_vec[i];
            }
        }
        B[comp] = b;
        // Deflate S: S = S - v_vec (v_vec' S).
        std::vector<double> vS(q, 0.0);
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += v_vec[f] * S[f * q + target];
            }
            vS[target] = s;
        }
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t target = 0; target < q; ++target) {
                S[f * q + target] -= v_vec[f] * vS[target];
            }
        }
        a_eff = comp + 1;
    }
    if (a_eff == 0) return;
    // R = W (P' W)^-1, coef = R diag(B) Q'.
    std::vector<double> pw(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += P_load[f * a + i] * W[f * a + j];
            }
            pw[i * a + j] = s;
        }
    }
    std::vector<double> inv_mat(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) inv_mat[i * a + i] = 1.0;
    std::vector<double> A_gj = pw;
    for (std::size_t col = 0; col < a; ++col) {
        std::size_t pivot = col;
        double pivot_val = std::fabs(A_gj[col * a + col]);
        for (std::size_t r = col + 1; r < a; ++r) {
            const double v = std::fabs(A_gj[r * a + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < a; ++c) {
                std::swap(A_gj[col * a + c], A_gj[pivot * a + c]);
                std::swap(inv_mat[col * a + c], inv_mat[pivot * a + c]);
            }
        }
        const double diag = A_gj[col * a + col];
        for (std::size_t c = 0; c < a; ++c) {
            A_gj[col * a + c] /= diag;
            inv_mat[col * a + c] /= diag;
        }
        for (std::size_t r = 0; r < a; ++r) {
            if (r == col) continue;
            const double factor = A_gj[r * a + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < a; ++c) {
                A_gj[r * a + c] -= factor * A_gj[col * a + c];
                inv_mat[r * a + c] -= factor * inv_mat[col * a + c];
            }
        }
    }
    std::vector<double> R(p * a, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < a; ++i) {
                s += W[f * a + i] * inv_mat[i * a + j];
            }
            R[f * a + j] = s;
        }
    }
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t c = 0; c < a; ++c) {
                s += R[f * a + c] * B[c] * Q_load[target * a + c];
            }
            coefficients[f * q + target] = s;
        }
    }
}

}  // namespace continuum_helpers

n4m_status_t fit_continuum_regression(Context& ctx,
                                       const Config& cfg,
                                       const n4m_matrix_view_t& X,
                                       const n4m_matrix_view_t& Y,
                                       double tau,
                                       WeightedPlsResult& out) {
    if (!(tau >= 0.0 && tau <= 1.0)) {
        ctx.set_error("tau must be in [0, 1]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = WeightedPlsResult{};
    std::vector<double> X_buf, Y_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n > 0 ? n - 1 : 0, p));

    std::vector<double> coefs;

    // Opt-in legacy "rescale-hack" path: select via cfg.solver = N4M_SOLVER_NIPALS.
    // Rescales X columns by sigma_f^tau before standard SIMPLS, then unscales
    // the coefficients. This is the original non-canonical interpolation
    // between PLS (tau=0) and OLS (tau=1); it is kept here as an opt-in fast
    // approximation but does NOT match the Stone-Brooks textbook predictor.
    if (cfg.solver == N4M_SOLVER_NIPALS) {
        std::vector<double> col_std(p, 1.0);
        for (std::size_t f = 0; f < p; ++f) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                const double v = X_buf[r * p + f];
                s += v * v;
            }
            col_std[f] = std::sqrt(s / static_cast<double>(n > 0 ? n : 1));
        }
        std::vector<double> X_scaled = X_buf;
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t f = 0; f < p; ++f) {
                const double sigma = (col_std[f] > kEps) ? col_std[f] : 1.0;
                X_scaled[r * p + f] /= std::pow(sigma, tau);
            }
        }
        status = simple_simpls(ctx, X_scaled, Y_buf, n, p, q, a, coefs, nullptr);
        if (status != N4M_OK) return status;
        for (std::size_t f = 0; f < p; ++f) {
            const double sigma = (col_std[f] > kEps) ? col_std[f] : 1.0;
            const double factor = std::pow(sigma, tau);
            for (std::size_t target = 0; target < q; ++target) {
                coefs[f * q + target] /= factor;
            }
        }
        out.coefficients = std::move(coefs);
        out.n_features = static_cast<std::int32_t>(p);
        out.n_targets = static_cast<std::int32_t>(q);
        out.n_components = static_cast<std::int32_t>(a);
        ctx.clear_error();
        return N4M_OK;
    }

    // Default: canonical Stone & Brooks (1990) continuum regression.
    //   Maximise (cov(Xw, y))^2 * (var(Xw))^{-2*tau} s.t. ||w|| = 1.
    //   Closed-form first weight:
    //     w propto (X'X)^{-tau} X'y = V diag(sigma^{-2*tau}) V' X'y
    //   where X = U Sigma V' is the centered-X SVD.
    // We assemble the modified cross-product S_mod from the eigendecomposition
    // of the smaller Gram (primal X'X when p<=n, dual X X' when n<p) and feed
    // S_mod into a SIMPLS-style sequential extractor (basis-v deflation
    // identical to standard SIMPLS when tau = 0). tau=0 reproduces PLS,
    // tau=1 reproduces OLS (with k = rank(X)).
    if (n == 0 || p == 0 || q == 0 || a == 0) {
        out.coefficients.assign(p * q, 0.0);
        out.n_features = static_cast<std::int32_t>(p);
        out.n_targets = static_cast<std::int32_t>(q);
        out.n_components = static_cast<std::int32_t>(a);
        ctx.clear_error();
        return N4M_OK;
    }
    const double jacobi_tol = 1e-14;
    if (p <= n) {
        // Primal: Gram = X' X (p × p) → V Λ V' with sigma_i = sqrt(λ_i).
        std::vector<double> gram(p * p, 0.0);
        for (std::size_t i = 0; i < p; ++i) {
            for (std::size_t j = i; j < p; ++j) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += X_buf[r * p + i] * X_buf[r * p + j];
                }
                gram[i * p + j] = s;
                gram[j * p + i] = s;
            }
        }
        std::vector<double> eigvecs;
        if (!continuum_helpers::jacobi_eig_symmetric(gram, p, eigvecs,
                                                     jacobi_tol)) {
            ctx.set_error("continuum regression Jacobi diagonalization failed");
            return N4M_ERR_CONVERGENCE_FAILED;
        }
        std::vector<double> eigvals(p, 0.0);
        double max_eig = 0.0;
        for (std::size_t i = 0; i < p; ++i) {
            eigvals[i] = gram[i * p + i];
            max_eig = std::max(max_eig, eigvals[i]);
        }
        const double rank_cut = jacobi_tol * std::max(max_eig, 1.0);
        // XtY (p × q).
        std::vector<double> XtY(p * q, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += X_buf[r * p + f] * Y_buf[r * q + c];
                }
                XtY[f * q + c] = s;
            }
        }
        // VtXtY = V' XtY (p × q).
        std::vector<double> VtXtY(p * q, 0.0);
        for (std::size_t i = 0; i < p; ++i) {
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) {
                    s += eigvecs[f * p + i] * XtY[f * q + c];
                }
                VtXtY[i * q + c] = s;
            }
        }
        // Scale each eigen-row by lambda_i^{-tau}; drop kernel modes.
        for (std::size_t i = 0; i < p; ++i) {
            if (eigvals[i] <= rank_cut) {
                for (std::size_t c = 0; c < q; ++c) VtXtY[i * q + c] = 0.0;
                continue;
            }
            const double factor = std::pow(eigvals[i], -tau);
            for (std::size_t c = 0; c < q; ++c) VtXtY[i * q + c] *= factor;
        }
        // S_mod = V (VtXtY).
        std::vector<double> S_mod(p * q, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t i = 0; i < p; ++i) {
                    s += eigvecs[f * p + i] * VtXtY[i * q + c];
                }
                S_mod[f * q + c] = s;
            }
        }
        continuum_helpers::simpls_from_initial_S(
            X_buf, Y_buf, std::move(S_mod), n, p, q, a, coefs);
    } else {
        // Dual: Inner = X X' (n × n). X X' = U Λ U' with sigma_i = sqrt(λ_i).
        //   S_mod = X' U diag(λ^{-tau}) U' y.
        std::vector<double> inner(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i; j < n; ++j) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) {
                    s += X_buf[i * p + f] * X_buf[j * p + f];
                }
                inner[i * n + j] = s;
                inner[j * n + i] = s;
            }
        }
        std::vector<double> eigvecs;
        if (!continuum_helpers::jacobi_eig_symmetric(inner, n, eigvecs,
                                                     jacobi_tol)) {
            ctx.set_error("continuum regression Jacobi diagonalization failed");
            return N4M_ERR_CONVERGENCE_FAILED;
        }
        std::vector<double> eigvals(n, 0.0);
        double max_eig = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            eigvals[i] = inner[i * n + i];
            max_eig = std::max(max_eig, eigvals[i]);
        }
        const double rank_cut = jacobi_tol * std::max(max_eig, 1.0);
        // U' y (n × q).
        std::vector<double> Uty(n * q, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += eigvecs[r * n + i] * Y_buf[r * q + c];
                }
                Uty[i * q + c] = s;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (eigvals[i] <= rank_cut) {
                for (std::size_t c = 0; c < q; ++c) Uty[i * q + c] = 0.0;
                continue;
            }
            const double factor = std::pow(eigvals[i], -tau);
            for (std::size_t c = 0; c < q; ++c) Uty[i * q + c] *= factor;
        }
        // tmp = U (Uty) (n × q).
        std::vector<double> tmp(n * q, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    s += eigvecs[r * n + i] * Uty[i * q + c];
                }
                tmp[r * q + c] = s;
            }
        }
        // S_mod = X' tmp (p × q).
        std::vector<double> S_mod(p * q, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t c = 0; c < q; ++c) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += X_buf[r * p + f] * tmp[r * q + c];
                }
                S_mod[f * q + c] = s;
            }
        }
        continuum_helpers::simpls_from_initial_S(
            X_buf, Y_buf, std::move(S_mod), n, p, q, a, coefs);
    }

    out.coefficients = std::move(coefs);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

namespace {

// One Stone-Brooks direction in the eigenbasis of X'X (eigenvalues e, the
// cross-product d = V'X'y): z = M d / ||M d|| with A = diag(gam rho + (1 -
// gam) e), M = A^-1 - A^-1 B (B'A^-1 B)^-1 B'A^-1 and B = diag(e) Z_prev.
// Returns ||M d|| relative to ||A^-1 d|| (0 when the direction vanishes).
double stone_brooks_direction(const std::vector<double>& e,
                              const std::vector<double>& d,
                              const std::vector<double>& Z, std::size_t k,
                              double gam, double rho, std::vector<double>& z) {
    const std::size_t m = e.size();
    std::vector<double> ainv(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) ainv[i] = 1.0 / (gam * rho + (1.0 - gam) * e[i]);
    z.assign(m, 0.0);
    double base = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        z[i] = ainv[i] * d[i];
        base += z[i] * z[i];
    }
    if (k > 0) {
        // G = B'A^-1 B (k x k), r = B'A^-1 d, B = diag(e) Z.
        std::vector<double> G(k * k, 0.0), r(k, 0.0);
        for (std::size_t a = 0; a < k; ++a) {
            for (std::size_t i = 0; i < m; ++i) r[a] += e[i] * Z[i * k + a] * z[i];
            for (std::size_t b = 0; b <= a; ++b) {
                double sum = 0.0;
                for (std::size_t i = 0; i < m; ++i) {
                    sum += e[i] * Z[i * k + a] * ainv[i] * e[i] * Z[i * k + b];
                }
                G[a * k + b] = sum;
                G[b * k + a] = sum;
            }
        }
        // Solve G h = r by Gaussian elimination with partial pivoting.
        std::vector<double> h = r;
        for (std::size_t c = 0; c < k; ++c) {
            std::size_t piv = c;
            for (std::size_t row = c + 1; row < k; ++row) {
                if (std::fabs(G[row * k + c]) > std::fabs(G[piv * k + c])) piv = row;
            }
            if (piv != c) {
                for (std::size_t col = 0; col < k; ++col) std::swap(G[c * k + col], G[piv * k + col]);
                std::swap(h[c], h[piv]);
            }
            const double diag = G[c * k + c];
            if (diag == 0.0) return 0.0;
            for (std::size_t row = c + 1; row < k; ++row) {
                const double f = G[row * k + c] / diag;
                for (std::size_t col = c; col < k; ++col) G[row * k + col] -= f * G[c * k + col];
                h[row] -= f * h[c];
            }
        }
        for (std::size_t c = k; c-- > 0;) {
            for (std::size_t col = c + 1; col < k; ++col) h[c] -= G[c * k + col] * h[col];
            h[c] /= G[c * k + c];
        }
        for (std::size_t i = 0; i < m; ++i) {
            double bh = 0.0;
            for (std::size_t a = 0; a < k; ++a) bh += e[i] * Z[i * k + a] * h[a];
            z[i] -= ainv[i] * bh;
        }
    }
    double norm = 0.0;
    for (double v : z) norm += v * v;
    norm = std::sqrt(norm);
    if (!(norm > 0.0) || !std::isfinite(norm)) return 0.0;
    for (double& v : z) v /= norm;
    return base > 0.0 ? norm / std::sqrt(base) : 0.0;
}

// f(rho) = z(rho)' diag(e) z(rho) - rho, the fixed-point equation of JICO.
double stone_brooks_residual(const std::vector<double>& e, const std::vector<double>& d,
                             const std::vector<double>& Z, std::size_t k, double gam,
                             double rho) {
    std::vector<double> z;
    stone_brooks_direction(e, d, Z, k, gam, rho, z);
    double value = 0.0;
    for (std::size_t i = 0; i < e.size(); ++i) value += e[i] * z[i] * z[i];
    return value - rho;
}

}  // namespace

n4m_status_t fit_continuum_regression_stone_brooks(Context& ctx,
                                                    const Config& cfg,
                                                    const n4m_matrix_view_t& X,
                                                    const n4m_matrix_view_t& Y,
                                                    double alpha,
                                                    WeightedPlsResult& out) {
    if (!(alpha >= 0.0 && alpha < 1.0)) {
        ctx.set_error("continuum regression: alpha must be in [0, 1)");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = WeightedPlsResult{};
    std::vector<double> X_buf, Y_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    out.coefficients.assign(p * q, 0.0);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    const std::size_t requested = static_cast<std::size_t>(std::max(cfg.n_components, 0));
    if (n == 0 || p == 0 || q == 0 || requested == 0) {
        ctx.clear_error();
        return N4M_OK;
    }
    // Centred X = U diag(sv) V' (JICO initialize.UDVZ): rank by the
    // Matrix::rankMatrix rule sv > max(n, p) eps sv_max.
    const std::size_t kmin = std::min(n, p);
    std::vector<double> work = X_buf, U(n * kmin, 0.0), sv(kmin, 0.0), Vt(kmin * p, 0.0);
    status = n4m_svd_compact(work.data(), static_cast<std::int64_t>(n),
                             static_cast<std::int64_t>(p), U.data(), sv.data(), Vt.data());
    if (status != N4M_OK) {
        ctx.set_error("continuum regression: SVD of the centred X failed");
        return status;
    }
    const double cut = std::numeric_limits<double>::epsilon() *
                       static_cast<double>(std::max(n, p)) * sv[0];
    std::size_t m = 0;
    while (m < kmin && sv[m] > cut) ++m;
    if (m == 0) {
        ctx.clear_error();
        return N4M_OK;
    }
    std::vector<double> e(m);
    for (std::size_t i = 0; i < m; ++i) e[i] = sv[i] * sv[i];
    const double gam = alpha / (1.0 - alpha);
    const std::size_t a = std::min(requested, m);
    std::size_t fitted = 0;
    for (std::size_t target = 0; target < q; ++target) {
        // d = V'X'y = diag(sv) U'y.
        std::vector<double> d(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += U[r * kmin + i] * Y_buf[r * q + target];
            d[i] = sv[i] * s;
        }
        std::vector<double> Z;  // m x k, row-major, grown column by column
        std::size_t k = 0;
        double rho = e[0];
        std::vector<double> z;
        while (k < a) {
            // Newton on f(rho) from the previous root (the largest eigenvalue
            // first), as JICO's nleqslv(method = "Newton"), run to rounding.
            bool converged = false;
            for (int iter = 0; iter < 150; ++iter) {
                const double f = stone_brooks_residual(e, d, Z, k, gam, rho);
                if (f == 0.0) {
                    converged = true;
                    break;
                }
                const double h = 1e-7 * std::max(std::fabs(rho), 1.0);
                const double slope =
                    (stone_brooks_residual(e, d, Z, k, gam, rho + h) - f) / h;
                if (!(slope != 0.0) || !std::isfinite(slope)) break;
                const double step = f / slope;
                rho -= step;
                if (std::fabs(step) <= 1e-14 * std::fabs(rho)) {
                    converged = true;
                    break;
                }
            }
            if (!converged || !std::isfinite(rho)) {
                ctx.set_errorf("continuum regression: the Stone-Brooks root of component "
                               "%zu did not converge",
                               k + 1);
                return N4M_ERR_CONVERGENCE_FAILED;
            }
            const double kept = stone_brooks_direction(e, d, Z, k, gam, rho, z);
            if (!(kept > 1e-10)) break;  // no direction left (e.g. OLS reached)
            std::vector<double> grown(m * (k + 1), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t c = 0; c < k; ++c) grown[i * (k + 1) + c] = Z[i * k + c];
                grown[i * (k + 1) + k] = z[i];
            }
            Z = std::move(grown);
            ++k;
        }
        fitted = std::max(fitted, k);
        if (k == 0) continue;
        // beta = V Z (Z'EZ)^-1 Z'd (JICO C2beta with lambda = 0).
        std::vector<double> G(k * k, 0.0), r(k, 0.0);
        for (std::size_t c = 0; c < k; ++c) {
            for (std::size_t i = 0; i < m; ++i) r[c] += Z[i * k + c] * d[i];
            for (std::size_t b = 0; b < k; ++b) {
                double sum = 0.0;
                for (std::size_t i = 0; i < m; ++i) sum += Z[i * k + c] * e[i] * Z[i * k + b];
                G[c * k + b] = sum;
            }
        }
        // Cholesky solve of the symmetric positive definite G.
        for (std::size_t c = 0; c < k; ++c) {
            for (std::size_t b = 0; b <= c; ++b) {
                double sum = G[c * k + b];
                for (std::size_t j = 0; j < b; ++j) sum -= G[c * k + j] * G[b * k + j];
                if (c == b) {
                    if (!(sum > 0.0)) {
                        ctx.set_error("continuum regression: singular score Gram matrix");
                        return N4M_ERR_NUMERICAL_FAILURE;
                    }
                    G[c * k + c] = std::sqrt(sum);
                } else {
                    G[c * k + b] = sum / G[b * k + b];
                }
            }
        }
        for (std::size_t c = 0; c < k; ++c) {
            for (std::size_t j = 0; j < c; ++j) r[c] -= G[c * k + j] * r[j];
            r[c] /= G[c * k + c];
        }
        for (std::size_t c = k; c-- > 0;) {
            for (std::size_t j = c + 1; j < k; ++j) r[c] -= G[j * k + c] * r[j];
            r[c] /= G[c * k + c];
        }
        // coefficients[:, target] = V (Z r).
        std::vector<double> zr(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t c = 0; c < k; ++c) zr[i] += Z[i * k + c] * r[c];
        }
        for (std::size_t f = 0; f < p; ++f) {
            double sum = 0.0;
            for (std::size_t i = 0; i < m; ++i) sum += Vt[i * p + f] * zr[i];
            out.coefficients[f * q + target] = sum;
        }
    }
    out.n_components = static_cast<std::int32_t>(fitted);
    ctx.clear_error();
    return N4M_OK;
}


// ---- PLS-GLM ----------------------------------------------------------

namespace {

// min ||A b - y|| by Householder QR; A (n x m row-major, n >= m) and y are
// overwritten. False when A is numerically rank deficient.
bool least_squares(std::vector<double>& A, std::size_t n, std::size_t m,
                   std::vector<double>& y, std::vector<double>& beta) {
    const auto rows = static_cast<std::int64_t>(n);
    const auto cols = static_cast<std::int64_t>(m);
    std::vector<double> tau(m, 0.0);
    beta.assign(m, 0.0);
    return n4m_householder_qr(A.data(), rows, cols, tau.data()) == N4M_OK &&
           n4m_apply_qt(A.data(), rows, cols, tau.data(), y.data()) == N4M_OK &&
           n4m_back_solve_R(A.data(), rows, cols, y.data(), beta.data()) == N4M_OK;
}

// Solves the square system A x = b (A m x m, row-major).
bool solve_square(std::vector<double> A, std::vector<double> b, std::size_t m,
                  std::vector<double>& x) {
    return least_squares(A, m, m, b, x);
}

double glm_mean(GlmFamily family, double eta) {
    switch (family) {
        case GlmFamily::Poisson:
            return std::exp(eta);
        case GlmFamily::Binomial:
            return 1.0 / (1.0 + std::exp(-eta));
        case GlmFamily::Gaussian:
            break;
    }
    return eta;
}

// y log(y / mu), 0 at y = 0 (R's y_log_y).
double y_log_y(double y, double mu) {
    return y != 0.0 ? y * std::log(y / mu) : 0.0;
}

// Deviance of the Poisson / binomial mean `mu` (R's family dev.resids sum).
double glm_deviance(bool poisson, const double* y, const std::vector<double>& mu) {
    double dev = 0.0;
    for (std::size_t i = 0; i < mu.size(); ++i) {
        dev += poisson ? (y[i] > 0.0 ? y[i] * std::log(y[i] / mu[i]) - (y[i] - mu[i]) : mu[i])
                       : y_log_y(y[i], mu[i]) + y_log_y(1.0 - y[i], 1.0 - mu[i]);
    }
    return 2.0 * dev;
}

// Mean and d mu / d eta of the Poisson log and binomial logit links, with
// the bounds of R's poisson()$linkinv / mu.eta and the logit C helpers.
void glm_link(bool poisson, double eta, double& mu, double& mu_eta) {
    constexpr double kMachineEpsilon = std::numeric_limits<double>::epsilon();
    if (poisson) {
        mu = std::max(std::exp(eta), kMachineEpsilon);
        mu_eta = mu;
        return;
    }
    constexpr double kThresh = 30.0;
    if (eta < -kThresh) {
        mu = kMachineEpsilon;
        mu_eta = kMachineEpsilon;
    } else if (eta > kThresh) {
        mu = 1.0 - kMachineEpsilon;
        mu_eta = kMachineEpsilon;
    } else {
        const double e = std::exp(eta);
        const double ope = 1.0 + e;
        mu = e / ope;
        mu_eta = e / (ope * ope);
    }
}

// GLM coefficients of y on `design` (n x m row-major, intercept column
// first): one least-squares solve for the Gaussian identity link, IRLS for
// Poisson log and binomial logit as R stats::glm.fit runs it, the fit plsRglm
// uses: start mu = y + 0.1 (Poisson) or (y + 0.5) / 2 (binomial), at most
// `max_iter` steps (glm.control maxit), stopping once the deviance changes by
// less than `tol` relative to |deviance| + 0.1 (glm.control epsilon). False
// when a weighted design is rank deficient.
bool glm_fit(GlmFamily family, const std::vector<double>& design, std::size_t n, std::size_t m,
             const double* y, std::int32_t max_iter, double tol, std::vector<double>& beta) {
    if (family == GlmFamily::Gaussian) {
        std::vector<double> A = design;
        std::vector<double> b(y, y + n);
        return least_squares(A, n, m, b, beta);
    }
    const bool poisson = family == GlmFamily::Poisson;
    std::vector<double> mu(n), mu_eta(n), eta(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double start = poisson ? y[i] + 0.1 : (y[i] + 0.5) / 2.0;
        eta[i] = poisson ? std::log(start) : std::log(start / (1.0 - start));
        glm_link(poisson, eta[i], mu[i], mu_eta[i]);
    }
    double dev_old = glm_deviance(poisson, y, mu);
    std::vector<double> A(n * m), z(n);
    for (std::int32_t it = 0; it < max_iter; ++it) {
        for (std::size_t i = 0; i < n; ++i) {
            const double variance = poisson ? mu[i] : mu[i] * (1.0 - mu[i]);
            const double w = std::sqrt(mu_eta[i] * mu_eta[i] / variance);
            z[i] = (eta[i] + (y[i] - mu[i]) / mu_eta[i]) * w;
            for (std::size_t c = 0; c < m; ++c) A[i * m + c] = design[i * m + c] * w;
        }
        if (!least_squares(A, n, m, z, beta)) return false;
        for (std::size_t i = 0; i < n; ++i) {
            double e = 0.0;
            for (std::size_t c = 0; c < m; ++c) e += design[i * m + c] * beta[c];
            eta[i] = e;
            glm_link(poisson, e, mu[i], mu_eta[i]);
        }
        const double dev = glm_deviance(poisson, y, mu);
        if (std::fabs(dev - dev_old) / (std::fabs(dev) + 0.1) < tol) break;
        dev_old = dev;
    }
    return true;
}

// Weights of component k (after the scores T[0..k)) for the Gaussian family:
// the coefficient of each deflated column in the OLS of y on (1, T, X_j),
// by partial regression on an orthonormal basis of (1, T).
void gaussian_weights(const std::vector<double>& resid, std::size_t n, std::size_t p,
                      const std::vector<double>& T, std::size_t k, const std::vector<double>& y,
                      std::vector<double>& ww) {
    std::vector<std::vector<double>> basis;
    for (std::size_t c = 0; c <= k; ++c) {
        std::vector<double> b(n, 1.0);
        if (c > 0) b.assign(T.begin() + static_cast<std::ptrdiff_t>((c - 1) * n),
                            T.begin() + static_cast<std::ptrdiff_t>(c * n));
        for (const auto& q : basis) {
            double d = 0.0;
            for (std::size_t i = 0; i < n; ++i) d += q[i] * b[i];
            for (std::size_t i = 0; i < n; ++i) b[i] -= d * q[i];
        }
        const double norm = std::sqrt(squared_norm(b));
        if (norm <= 0.0) continue;
        for (double& v : b) v /= norm;
        basis.push_back(std::move(b));
    }
    auto project_out = [&](std::vector<double>& v) {
        for (const auto& q : basis) {
            double d = 0.0;
            for (std::size_t i = 0; i < n; ++i) d += q[i] * v[i];
            for (std::size_t i = 0; i < n; ++i) v[i] -= d * q[i];
        }
    };
    std::vector<double> y_perp = y;
    project_out(y_perp);
    std::vector<double> x(n);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) x[i] = resid[i * p + j];
        project_out(x);
        double numer = 0.0, denom = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            numer += x[i] * y_perp[i];
            denom += x[i] * x[i];
        }
        ww[j] = numer / (denom > 1e-30 ? denom : 1.0);
    }
}

// One plsRglm model of the response y: input-scale coefficients and
// intercept. The weight of a column whose GLM design is rank deficient is 0.
n4m_status_t fit_glm_response(Context& ctx, const std::vector<double>& X, std::size_t n,
                              std::size_t p, std::size_t nt, GlmFamily family,
                              std::int32_t max_iter, double tol, const std::vector<double>& y,
                              std::vector<double>& coef, double& intercept) {
    std::vector<double> resid = X;
    std::vector<double> W, P, T;  // component-major: W[k * p + f], T[k * n + i]
    std::vector<double> ww(p), design, beta, t(n), pl(p);
    std::size_t k = 0;
    for (; k < nt; ++k) {
        if (family == GlmFamily::Gaussian) {
            gaussian_weights(resid, n, p, T, k, y, ww);
        } else {
            const std::size_t m = k + 2;
            design.assign(n * m, 1.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t c = 0; c < k; ++c) design[i * m + 1 + c] = T[c * n + i];
            }
            for (std::size_t j = 0; j < p; ++j) {
                for (std::size_t i = 0; i < n; ++i) design[i * m + k + 1] = resid[i * p + j];
                ww[j] = glm_fit(family, design, n, m, y.data(), max_iter, tol, beta) ? beta[k + 1]
                                                                                       : 0.0;
            }
        }
        const double norm = std::sqrt(squared_norm(ww));
        if (norm < 1e-12) break;
        for (double& v : ww) v /= norm;
        double tt = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += resid[i * p + f] * ww[f];
            t[i] = s;
            tt += s * s;
        }
        if (tt < 1e-30) break;
        std::fill(pl.begin(), pl.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) pl[f] += resid[i * p + f] * t[i];
        }
        for (double& v : pl) v /= tt;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) resid[i * p + f] -= t[i] * pl[f];
        }
        W.insert(W.end(), ww.begin(), ww.end());
        P.insert(P.end(), pl.begin(), pl.end());
        T.insert(T.end(), t.begin(), t.end());
    }
    const std::size_t m = k + 1;
    design.assign(n * m, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < k; ++c) design[i * m + 1 + c] = T[c * n + i];
    }
    if (!glm_fit(family, design, n, m, y.data(), max_iter, tol, beta)) {
        ctx.set_error("PLS-GLM score model is rank deficient");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    intercept = beta[0];
    coef.assign(p, 0.0);
    if (k == 0) return N4M_OK;
    std::vector<double> PtW(k * k, 0.0), c(beta.begin() + 1, beta.end()), v;
    for (std::size_t a = 0; a < k; ++a) {
        for (std::size_t b = 0; b < k; ++b) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += P[a * p + f] * W[b * p + f];
            PtW[a * k + b] = s;
        }
    }
    if (!solve_square(PtW, c, k, v)) {
        ctx.set_error("PLS-GLM loadings are singular");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    for (std::size_t f = 0; f < p; ++f) {
        double s = 0.0;
        for (std::size_t a = 0; a < k; ++a) s += W[a * p + f] * v[a];
        coef[f] = s;
    }
    return N4M_OK;
}

}  // namespace

n4m_status_t fit_pls_glm(Context& ctx,
                         std::int32_t n_components,
                         GlmFamily family,
                         std::int32_t max_iter,
                         double tol,
                         const n4m_matrix_view_t& X,
                         const n4m_matrix_view_t& Y,
                         PlsGlmResult& out) {
    out = PlsGlmResult{};
    if (X.rows != Y.rows) {
        ctx.set_error("X and Y must have the same number of rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (X.rows < 2 || X.cols < 1 || Y.cols < 1 || n_components < 1 || max_iter < 1 ||
        !(tol >= 0.0)) {
        ctx.set_error("PLS-GLM needs 2+ rows, n_components >= 1, max_iter >= 1 and tol >= 0");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> X_buf, Y_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    for (double v : X_buf) {
        if (!std::isfinite(v)) {
            ctx.set_error("X must be finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    for (double v : Y_buf) {
        const bool ok = std::isfinite(v) &&
                        (family != GlmFamily::Poisson || v >= 0.0) &&
                        (family != GlmFamily::Binomial || (v >= 0.0 && v <= 1.0));
        if (!ok) {
            ctx.set_error(family == GlmFamily::Poisson    ? "Poisson PLS-GLM needs finite Y >= 0"
                          : family == GlmFamily::Binomial ? "binomial PLS-GLM needs Y in [0, 1]"
                                                          : "Y must be finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    const std::size_t nt =
        std::min(static_cast<std::size_t>(n_components), std::min(n - 1, p));
    out.coefficients.assign(p * q, 0.0);
    out.intercept.assign(q, 0.0);
    std::vector<double> y(n), coef;
    for (std::size_t j = 0; j < q; ++j) {
        for (std::size_t i = 0; i < n; ++i) y[i] = Y_buf[i * q + j];
        status = fit_glm_response(ctx, X_buf, n, p, nt, family, max_iter, tol, y, coef,
                                  out.intercept[j]);
        if (status != N4M_OK) return status;
        for (std::size_t f = 0; f < p; ++f) out.coefficients[f * q + j] = coef[f];
    }
    bool finite = true;
    for (double v : out.coefficients) finite = finite && std::isfinite(v);
    for (double v : out.intercept) finite = finite && std::isfinite(v);
    if (!finite) {
        out = PlsGlmResult{};
        ctx.set_error("PLS-GLM coefficients diverged");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    out.family = family;
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(nt);
    ctx.clear_error();
    return N4M_OK;
}

void predict_pls_glm(const PlsGlmResult& model, const n4m_matrix_view_t& X,
                     std::vector<double>& out) {
    const auto n = static_cast<std::size_t>(X.rows);
    const auto p = static_cast<std::size_t>(model.n_features);
    const auto q = static_cast<std::size_t>(model.n_targets);
    const auto* x = static_cast<const double*>(X.data);
    out.assign(n * q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = x + static_cast<std::int64_t>(i) * X.row_stride;
        for (std::size_t j = 0; j < q; ++j) {
            double eta = model.intercept[j];
            for (std::size_t f = 0; f < p; ++f) {
                eta += row[static_cast<std::int64_t>(f) * X.col_stride] *
                       model.coefficients[f * q + j];
            }
            out[i * q + j] = glm_mean(model.family, eta);
        }
    }
}

// ---- PLS-QDA -----------------------------------------------------------

namespace {

// The latent directions of a PLS-QDA model: the components whose rotation
// column is nonzero. A PLS-DA null component (flagged unresolved by the
// solver) has a zero rotation column and carries no direction.
std::vector<std::size_t> qda_directions(const PlsQdaResult& model, std::size_t p) {
    const auto a = static_cast<std::size_t>(model.n_components);
    std::vector<std::size_t> kept;
    for (std::size_t comp = 0; comp < a; ++comp) {
        for (std::size_t f = 0; f < p; ++f) {
            if (model.rotations_r[f * a + comp] != 0.0) {
                kept.push_back(comp);
                break;
            }
        }
    }
    return kept;
}

}  // namespace

n4m_status_t pls_qda_decision(Context& ctx,
                               const PlsQdaResult& model,
                               const n4m_matrix_view_t& X,
                               std::vector<double>& decision) {
    const auto n = static_cast<std::size_t>(X.rows);
    const auto p = static_cast<std::size_t>(X.cols);
    const auto a = static_cast<std::size_t>(model.n_components);
    const auto q = static_cast<std::size_t>(model.n_classes);
    if (p != model.x_mean.size() || model.rotations_r.size() != p * a) {
        ctx.set_error("X width does not match the PLS-QDA model");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    // Cholesky factor and log-determinant of every class covariance on the m
    // latent directions (the rows and columns of null components are zero
    // and left out).
    const std::vector<std::size_t> kept = qda_directions(model, p);
    const std::size_t m = kept.size();
    std::vector<double> chol(q * m * m, 0.0);
    std::vector<double> log_det(q, 0.0);
    for (std::size_t c = 0; c < q; ++c) {
        const double* cov = model.class_covariances.data() + c * a * a;
        double* L = chol.data() + c * m * m;
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t col = 0; col <= r; ++col) {
                double sum = cov[kept[r] * a + kept[col]];
                for (std::size_t t = 0; t < col; ++t) sum -= L[r * m + t] * L[col * m + t];
                if (r == col) {
                    if (!(sum > 0.0)) {
                        ctx.set_error("a PLS-QDA class covariance is not positive definite");
                        return N4M_ERR_NUMERICAL_FAILURE;
                    }
                    L[r * m + r] = std::sqrt(sum);
                    log_det[c] += 2.0 * std::log(L[r * m + r]);
                } else {
                    L[r * m + col] = sum / L[col * m + col];
                }
            }
        }
    }
    std::vector<double> X_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    decision.assign(n * q, 0.0);
    std::vector<double> scores(m, 0.0);
    std::vector<double> z(m, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t r = 0; r < m; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += (X_buf[i * p + f] - model.x_mean[f]) * model.rotations_r[f * a + kept[r]];
            }
            scores[r] = s;
        }
        for (std::size_t c = 0; c < q; ++c) {
            const double* L = chol.data() + c * m * m;
            // Forward substitution L z = s - mu_c; the Mahalanobis term is |z|^2.
            double norm2 = 0.0;
            for (std::size_t r = 0; r < m; ++r) {
                double v = scores[r] - model.class_means[c * a + kept[r]];
                for (std::size_t t = 0; t < r; ++t) v -= L[r * m + t] * z[t];
                z[r] = v / L[r * m + r];
                norm2 += z[r] * z[r];
            }
            decision[i * q + c] = -0.5 * (norm2 + log_det[c]) + model.log_class_priors[c];
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t fit_pls_qda(Context& ctx,
                          const Config& cfg,
                          const n4m_matrix_view_t& X,
                          const std::vector<std::int32_t>& y_labels,
                          PlsQdaResult& out) {
    out = PlsQdaResult{};
    if (y_labels.size() != static_cast<std::size_t>(X.rows)) {
        ctx.set_error("y_labels length must equal X.rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> X_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    std::int32_t max_label = 0;
    for (auto lbl : y_labels)
        if (lbl > max_label) max_label = lbl;
    const std::size_t n_classes = static_cast<std::size_t>(max_label) + 1;
    std::vector<double> Yv(n * n_classes, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        Yv[i * n_classes + static_cast<std::size_t>(y_labels[i])] = 1.0;
    }
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    // The latent space is that of the qualified PLS-DA SIMPLS solver on the
    // one-hot labels (centred X, unscaled): unit-norm scores t = (x - x_mean) R,
    // so the class covariances below do not depend on the units of X, and a
    // component whose X-Y cross-covariance is not resolved is a null
    // component (zero rotation column, flagged by the solver) that the QDA
    // head leaves out. Only n_components is taken from `cfg`.
    std::vector<double> rotations(p * a, 0.0);
    out.x_mean.assign(p, 0.0);
    column_means(X_buf, n, p, out.x_mean);
    if (a > 0) {
        Config pls_cfg;
        pls_cfg.algorithm = N4M_ALGO_PLS_DA;
        pls_cfg.solver = N4M_SOLVER_SIMPLS;
        pls_cfg.deflation = N4M_DEFLATION_REGRESSION;
        pls_cfg.n_components = static_cast<std::int32_t>(a);
        pls_cfg.center_x = 1;
        pls_cfg.scale_x = 0;
        pls_cfg.center_y = 1;
        pls_cfg.scale_y = 0;
        n4m_matrix_view_t Y{};
        Y.data = Yv.data();
        Y.rows = X.rows;
        Y.cols = static_cast<std::int64_t>(n_classes);
        Y.row_stride = Y.cols;
        Y.col_stride = 1;
        Y.dtype = N4M_DTYPE_F64;
        std::unique_ptr<Model> pls_model;
        status = fit_model(ctx, pls_cfg, X, Y, pls_model);
        if (status != N4M_OK) return status;
        rotations = pls_model->rotations_r;
        out.x_mean = pls_model->x_mean;
    }
    subtract_means(X_buf, n, p, out.x_mean);
    out.rotations_r = std::move(rotations);
    out.n_classes = static_cast<std::int32_t>(n_classes);
    out.n_components = static_cast<std::int32_t>(a);
    const std::vector<std::size_t> kept = qda_directions(out, p);
    // Scores on the latent directions; null components keep zero columns and
    // zero class means and covariance rows / columns.
    std::vector<double> scores(n * a, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (const std::size_t comp : kept) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += X_buf[i * p + f] * out.rotations_r[f * a + comp];
            }
            scores[i * a + comp] = s;
        }
    }
    out.class_means.assign(n_classes * a, 0.0);
    out.class_covariances.assign(n_classes * a * a, 0.0);
    out.log_class_priors.assign(n_classes, 0.0);
    std::vector<std::size_t> class_counts(n_classes, 0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lbl =
            static_cast<std::size_t>(y_labels[i]);
        for (std::size_t comp = 0; comp < a; ++comp) {
            out.class_means[lbl * a + comp] += scores[i * a + comp];
        }
        ++class_counts[lbl];
    }
    for (std::size_t c = 0; c < n_classes; ++c) {
        if (class_counts[c] == 0) continue;
        for (std::size_t comp = 0; comp < a; ++comp) {
            out.class_means[c * a + comp] /=
                static_cast<double>(class_counts[c]);
        }
        out.log_class_priors[c] = std::log(
            static_cast<double>(class_counts[c]) /
            static_cast<double>(n));
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lbl =
            static_cast<std::size_t>(y_labels[i]);
        std::vector<double> diff(a, 0.0);
        for (std::size_t comp = 0; comp < a; ++comp) {
            diff[comp] =
                scores[i * a + comp] - out.class_means[lbl * a + comp];
        }
        for (std::size_t r = 0; r < a; ++r) {
            for (std::size_t cc = 0; cc < a; ++cc) {
                out.class_covariances[lbl * a * a + r * a + cc] +=
                    diff[r] * diff[cc];
            }
        }
    }
    for (std::size_t c = 0; c < n_classes; ++c) {
        if (class_counts[c] <= 1) continue;
        const double denom =
            static_cast<double>(class_counts[c] - 1);
        for (std::size_t r = 0; r < a; ++r) {
            for (std::size_t cc = 0; cc < a; ++cc) {
                out.class_covariances[c * a * a + r * a + cc] /= denom;
            }
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

// ---- PLS-Cox ----------------------------------------------------------

namespace {

// End (exclusive) of the tie group starting at sorted position g.
std::size_t tie_end(const std::vector<double>& times, const std::vector<std::size_t>& order,
                    std::size_t g) {
    std::size_t end = g + 1;
    while (end < order.size() && times[order[end]] == times[order[g]]) ++end;
    return end;
}

// Deviance residuals of the null Cox model (Breslow cumulative hazard).
std::vector<double> cox_null_deviance(const std::vector<double>& times,
                                      const std::vector<std::int32_t>& events,
                                      const std::vector<std::size_t>& order) {
    const std::size_t n = order.size();
    std::vector<double> dev(n, 0.0);
    double hazard = 0.0;
    for (std::size_t g = 0; g < n;) {
        const std::size_t end = tie_end(times, order, g);
        double d = 0.0;
        for (std::size_t r = g; r < end; ++r) d += events[order[r]] != 0 ? 1.0 : 0.0;
        hazard += d / static_cast<double>(n - g);
        for (std::size_t r = g; r < end; ++r) {
            const std::size_t i = order[r];
            const double e = events[i] != 0 ? 1.0 : 0.0;
            const double m = e - hazard;
            const double inside = -2.0 * (m + (e > 0.0 ? std::log(e - m) : 0.0));
            dev[i] = (m > 0.0 ? 1.0 : (m < 0.0 ? -1.0 : 0.0)) * std::sqrt(std::max(inside, 0.0));
        }
        g = end;
    }
    return dev;
}

// Breslow partial-likelihood Newton-Raphson on the scores T (n x k,
// row-major); a step that fails or leaves finite values ends the iteration
// on the last finite coefficients.
std::vector<double> cox_newton(const std::vector<double>& T, std::size_t k,
                               const std::vector<double>& times,
                               const std::vector<std::int32_t>& events,
                               const std::vector<std::size_t>& order, std::int32_t max_iter,
                               double tol) {
    const std::size_t n = order.size();
    std::vector<double> beta(k, 0.0), risk(n), s1(k), s2(k * k), grad(k), info(k * k), delta;
    for (std::int32_t it = 0; it < max_iter; ++it) {
        bool finite = true;
        for (std::size_t i = 0; i < n; ++i) {
            double eta = 0.0;
            for (std::size_t a = 0; a < k; ++a) eta += T[i * k + a] * beta[a];
            risk[i] = std::exp(eta);
            finite = finite && std::isfinite(risk[i]);
        }
        if (!finite) break;
        double s0 = 0.0;
        std::fill(s1.begin(), s1.end(), 0.0);
        std::fill(s2.begin(), s2.end(), 0.0);
        std::fill(grad.begin(), grad.end(), 0.0);
        std::fill(info.begin(), info.end(), 0.0);
        // Risk sets are the rows with time >= t: accumulate the tie groups
        // from the latest time, then add the group's events.
        for (std::size_t end = n; end > 0;) {
            std::size_t start = end - 1;
            while (start > 0 && times[order[start - 1]] == times[order[end - 1]]) --start;
            for (std::size_t r = start; r < end; ++r) {
                const std::size_t i = order[r];
                s0 += risk[i];
                for (std::size_t a = 0; a < k; ++a) {
                    s1[a] += risk[i] * T[i * k + a];
                    for (std::size_t b = 0; b < k; ++b) {
                        s2[a * k + b] += risk[i] * T[i * k + a] * T[i * k + b];
                    }
                }
            }
            for (std::size_t r = start; r < end; ++r) {
                const std::size_t i = order[r];
                if (events[i] == 0) continue;
                for (std::size_t a = 0; a < k; ++a) {
                    grad[a] += T[i * k + a] - s1[a] / s0;
                    for (std::size_t b = 0; b < k; ++b) {
                        info[a * k + b] += s2[a * k + b] / s0 - (s1[a] / s0) * (s1[b] / s0);
                    }
                }
            }
            end = start;
        }
        for (double v : grad) finite = finite && std::isfinite(v);
        for (double v : info) finite = finite && std::isfinite(v);
        if (!finite || !solve_square(info, grad, k, delta)) break;
        double step = 0.0;
        for (std::size_t a = 0; a < k; ++a) {
            finite = finite && std::isfinite(beta[a] + delta[a]);
            step = std::max(step, std::fabs(delta[a]));
        }
        if (!finite) break;
        for (std::size_t a = 0; a < k; ++a) beta[a] += delta[a];
        if (step < tol) break;
    }
    return beta;
}

// A direction that gives every event a strictly larger score than the other
// members of its risk set makes the unpenalized Breslow objective monotone.
// Retain the two largest scores so each event can exclude itself.
bool cox_strictly_separated(const std::vector<double>& scores, std::size_t k,
                            const std::vector<double>& coefficients,
                            const std::vector<double>& times,
                            const std::vector<std::int32_t>& events,
                            const std::vector<std::size_t>& order) {
    const std::size_t n = order.size();
    std::vector<double> eta(n, 0.0);
    double magnitude = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double sum_abs = 0.0;
        for (std::size_t a = 0; a < k; ++a) {
            const double term = scores[i * k + a] * coefficients[a];
            eta[i] += term;
            sum_abs += std::fabs(term);
        }
        magnitude = std::max(magnitude, sum_abs);
    }
    const double rounding = 8.0 * std::numeric_limits<double>::epsilon() *
        static_cast<double>(k) * magnitude;
    double top = -std::numeric_limits<double>::infinity();
    double second = top;
    std::size_t leader = n;
    bool nontrivial = false;
    for (std::size_t end = n; end > 0;) {
        std::size_t start = end - 1;
        while (start > 0 && times[order[start - 1]] == times[order[end - 1]]) --start;
        for (std::size_t r = start; r < end; ++r) {
            const std::size_t i = order[r];
            if (eta[i] > top) {
                second = top;
                top = eta[i];
                leader = i;
            } else {
                second = std::max(second, eta[i]);
            }
        }
        if (n - start > 1) {
            for (std::size_t r = start; r < end; ++r) {
                const std::size_t i = order[r];
                if (events[i] == 0) continue;
                if (i != leader || !(eta[i] - second > rounding)) return false;
                nontrivial = true;
            }
        }
        end = start;
    }
    return nontrivial;
}

}  // namespace

n4m_status_t fit_pls_cox(Context& ctx,
                         std::int32_t n_components,
                         std::int32_t max_iter,
                         double tol,
                         const n4m_matrix_view_t& X,
                         const std::vector<double>& survival_times,
                         const std::vector<std::int32_t>& event_indicators,
                         PlsCoxResult& out) {
    out = PlsCoxResult{};
    const std::size_t n = static_cast<std::size_t>(X.rows);
    if (survival_times.size() != n || event_indicators.size() != n) {
        ctx.set_error("survival_times and event_indicators must match X.rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (n < 2 || X.cols < 1 || n_components < 1 || max_iter < 1 || !(tol >= 0.0)) {
        ctx.set_error("PLS-Cox needs 2+ rows, n_components >= 1, max_iter >= 1 and tol >= 0");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    bool any_event = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(survival_times[i])) {
            ctx.set_error("survival times must be finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        any_event = any_event || event_indicators[i] != 0;
    }
    if (!any_event) {
        ctx.set_error("PLS-Cox needs at least one observed event");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> Xs;
    n4m_status_t status = copy_matrix(ctx, X, "X", Xs);
    if (status != N4M_OK) return status;
    for (double v : Xs) {
        if (!std::isfinite(v)) {
            ctx.set_error("X must be finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    const std::size_t p = static_cast<std::size_t>(X.cols);
    std::vector<double> mean, sd(p, 0.0);
    column_means(Xs, n, p, mean);
    subtract_means(Xs, n, p, mean);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < p; ++f) sd[f] += Xs[i * p + f] * Xs[i * p + f];
    }
    for (double& s : sd) {
        s = std::sqrt(s / static_cast<double>(n));
        if (!(s > 0.0)) s = 1.0;
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < p; ++f) Xs[i * p + f] /= sd[f];
    }

    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return survival_times[a] < survival_times[b];
    });
    std::vector<double> y = cox_null_deviance(survival_times, event_indicators, order);
    double y_mean = 0.0;
    for (double v : y) y_mean += v;
    y_mean /= static_cast<double>(n);
    for (double& v : y) v -= y_mean;

    // NIPALS PLS1 of the deviance residuals on the standardized X.
    const std::size_t a_max = std::min(static_cast<std::size_t>(n_components), std::min(n - 1, p));
    std::vector<double> W, P, Tcols, w(p), t(n), pl(p);
    std::size_t k = 0;
    for (; k < a_max; ++k) {
        std::fill(w.begin(), w.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) w[f] += Xs[i * p + f] * y[i];
        }
        const double nw = std::sqrt(squared_norm(w));
        if (nw < 1e-12) break;
        for (double& v : w) v /= nw;
        double tt = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += Xs[i * p + f] * w[f];
            t[i] = s;
            tt += s * s;
        }
        if (tt < 1e-24) break;
        std::fill(pl.begin(), pl.end(), 0.0);
        double qa = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) pl[f] += Xs[i * p + f] * t[i];
            qa += y[i] * t[i];
        }
        for (double& v : pl) v /= tt;
        qa /= tt;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) Xs[i * p + f] -= t[i] * pl[f];
            y[i] -= qa * t[i];
        }
        W.insert(W.end(), w.begin(), w.end());
        P.insert(P.end(), pl.begin(), pl.end());
        Tcols.insert(Tcols.end(), t.begin(), t.end());
    }

    out.coefficients.assign(p, 0.0);
    if (k > 0) {
        std::vector<double> T(n * k);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t a = 0; a < k; ++a) T[i * k + a] = Tcols[a * n + i];
        }
        const std::vector<double> beta =
            cox_newton(T, k, survival_times, event_indicators, order, max_iter, tol);
        if (cox_strictly_separated(T, k, beta, survival_times, event_indicators, order)) {
            ctx.set_error("PLS-Cox risk sets are strictly separated and the likelihood has no finite optimum");
            return N4M_ERR_CONVERGENCE_FAILED;
        }
        // Scores of new rows are ((x - mean) / sd) W (P'W)^{-1}.
        std::vector<double> PtW(k * k, 0.0), v;
        for (std::size_t a = 0; a < k; ++a) {
            for (std::size_t b = 0; b < k; ++b) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) s += P[a * p + f] * W[b * p + f];
                PtW[a * k + b] = s;
            }
        }
        if (!solve_square(PtW, beta, k, v)) {
            ctx.set_error("PLS-Cox loadings are singular");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        for (std::size_t f = 0; f < p; ++f) {
            double s = 0.0;
            for (std::size_t a = 0; a < k; ++a) s += W[a * p + f] * v[a];
            out.coefficients[f] = s / sd[f];
        }
    }
    out.x_mean = std::move(mean);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_components = static_cast<std::int32_t>(k);

    std::vector<double> lp;
    predict_pls_cox(out, X, lp);
    std::vector<double> risk_after(n + 1, 0.0);  // sum of exp(lp) over sorted rows >= r
    for (std::size_t r = n; r > 0; --r) risk_after[r - 1] = risk_after[r] + std::exp(lp[order[r - 1]]);
    for (std::size_t g = 0; g < n;) {
        const std::size_t end = tie_end(survival_times, order, g);
        double d = 0.0;
        for (std::size_t r = g; r < end; ++r) d += event_indicators[order[r]] != 0 ? 1.0 : 0.0;
        if (d > 0.0) {
            out.event_times.push_back(survival_times[order[g]]);
            out.baseline_hazard.push_back(d / risk_after[g]);
        }
        g = end;
    }
    ctx.clear_error();
    return N4M_OK;
}

void predict_pls_cox(const PlsCoxResult& model, const n4m_matrix_view_t& X,
                     std::vector<double>& out) {
    const auto n = static_cast<std::size_t>(X.rows);
    const auto p = static_cast<std::size_t>(model.n_features);
    const auto* x = static_cast<const double*>(X.data);
    out.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = x + static_cast<std::int64_t>(i) * X.row_stride;
        double s = 0.0;
        for (std::size_t f = 0; f < p; ++f) {
            s += (row[static_cast<std::int64_t>(f) * X.col_stride] - model.x_mean[f]) *
                 model.coefficients[f];
        }
        out[i] = s;
    }
}

// ---- PDS / DS / MIR-PLS / missing-aware NIPALS -------------------------

n4m_status_t fit_pds(Context& ctx,
                      const n4m_matrix_view_t& X_source,
                      const n4m_matrix_view_t& X_target,
                      std::int32_t window_half_width,
                      PdsResult& out) {
    out = PdsResult{};
    if (X_source.rows != X_target.rows) {
        ctx.set_error("source and target rows must match");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (window_half_width < 0) {
        ctx.set_error("window_half_width must be >= 0");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> Xs, Xt;
    n4m_status_t status = copy_matrix(ctx, X_source, "X_source", Xs);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, X_target, "X_target", Xt);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X_source.rows);
    const std::size_t ps = static_cast<std::size_t>(X_source.cols);
    const std::size_t pt = static_cast<std::size_t>(X_target.cols);
    const std::size_t w = static_cast<std::size_t>(window_half_width);
    out.window_half_width = window_half_width;
    out.transformation.assign(pt * ps, 0.0);
    // For each target column j: select source columns in [j-w, j+w] within
    // bounds, solve least squares X_s_window * b = X_t_j.
    for (std::size_t j = 0; j < pt; ++j) {
        const std::size_t left =
            (j >= w) ? (j - w) : 0;
        const std::size_t right = std::min(ps - 1, j + w);
        const std::size_t window = right - left + 1;
        // Build the window design matrix (n × window).
        std::vector<double> X_win(n * window, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < window; ++c) {
                X_win[r * window + c] = Xs[r * ps + left + c];
            }
        }
        // Build target column.
        std::vector<double> t_col(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            t_col[r] = Xt[r * pt + j];
        }
        // Normal equations: solve (X_win' X_win) b = X_win' t_col.
        std::vector<double> A(window * window, 0.0);
        for (std::size_t a_row = 0; a_row < window; ++a_row) {
            for (std::size_t a_col = 0; a_col < window; ++a_col) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += X_win[r * window + a_row] * X_win[r * window + a_col];
                }
                A[a_row * window + a_col] = s;
            }
        }
        std::vector<double> rhs(window, 0.0);
        for (std::size_t a_row = 0; a_row < window; ++a_row) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                s += X_win[r * window + a_row] * t_col[r];
            }
            rhs[a_row] = s;
        }
        // Tikhonov-regularize to avoid singular matrices.
        for (std::size_t a_row = 0; a_row < window; ++a_row)
            A[a_row * window + a_row] += 1e-6;
        // Gauss-Jordan to solve A b = rhs.
        std::vector<double> aug(window * (window + 1), 0.0);
        for (std::size_t a_row = 0; a_row < window; ++a_row) {
            for (std::size_t a_col = 0; a_col < window; ++a_col) {
                aug[a_row * (window + 1) + a_col] = A[a_row * window + a_col];
            }
            aug[a_row * (window + 1) + window] = rhs[a_row];
        }
        for (std::size_t col = 0; col < window; ++col) {
            std::size_t pivot = col;
            double pivot_val = std::fabs(aug[col * (window + 1) + col]);
            for (std::size_t r = col + 1; r < window; ++r) {
                const double v = std::fabs(aug[r * (window + 1) + col]);
                if (v > pivot_val) { pivot = r; pivot_val = v; }
            }
            if (pivot_val < kEps) continue;
            if (pivot != col) {
                for (std::size_t c = 0; c <= window; ++c) {
                    std::swap(aug[col * (window + 1) + c],
                              aug[pivot * (window + 1) + c]);
                }
            }
            const double diag = aug[col * (window + 1) + col];
            for (std::size_t c = 0; c <= window; ++c) {
                aug[col * (window + 1) + c] /= diag;
            }
            for (std::size_t r = 0; r < window; ++r) {
                if (r == col) continue;
                const double factor = aug[r * (window + 1) + col];
                if (std::fabs(factor) < kEps) continue;
                for (std::size_t c = 0; c <= window; ++c) {
                    aug[r * (window + 1) + c] -=
                        factor * aug[col * (window + 1) + c];
                }
            }
        }
        for (std::size_t a_col = 0; a_col < window; ++a_col) {
            out.transformation[j * ps + left + a_col] =
                aug[a_col * (window + 1) + window];
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t apply_pds(const PdsResult& model,
                       const n4m_matrix_view_t& X,
                       std::vector<double>& out) {
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t ps = static_cast<std::size_t>(X.cols);
    if (ps == 0 || model.transformation.size() % ps != 0) return N4M_ERR_SHAPE_MISMATCH;
    const std::size_t pt = model.transformation.size() / ps;
    const auto* xs = static_cast<const double*>(X.data);
    const std::size_t rs = static_cast<std::size_t>(X.row_stride);
    const std::size_t cs = static_cast<std::size_t>(X.col_stride);
    out.assign(n * pt, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < pt; ++j) {
            double s = 0.0;
            for (std::size_t k = 0; k < ps; ++k) {
                s += xs[i * rs + k * cs] * model.transformation[j * ps + k];
            }
            out[i * pt + j] = s;
        }
    }
    return N4M_OK;
}

n4m_status_t fit_ds(Context& ctx,
                     const n4m_matrix_view_t& X_source,
                     const n4m_matrix_view_t& X_target,
                     DsResult& out) {
    out = DsResult{};
    if (X_source.rows != X_target.rows) {
        ctx.set_error("source and target rows must match");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> Xs, Xt;
    n4m_status_t status = copy_matrix(ctx, X_source, "X_source", Xs);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, X_target, "X_target", Xt);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X_source.rows);
    const std::size_t ps = static_cast<std::size_t>(X_source.cols);
    const std::size_t pt = static_cast<std::size_t>(X_target.cols);
    std::vector<double> source_mean, target_mean;
    column_means(Xs, n, ps, source_mean);
    column_means(Xt, n, pt, target_mean);
    subtract_means(Xs, n, ps, source_mean);
    subtract_means(Xt, n, pt, target_mean);
    // DS: solve X_s * F = X_t in least squares sense for F (ps × pt).
    // Normal: (Xs' Xs + eps I) F = Xs' Xt.
    std::vector<double> A(ps * ps, 0.0);
    for (std::size_t i = 0; i < ps; ++i) {
        for (std::size_t j = 0; j < ps; ++j) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                s += Xs[r * ps + i] * Xs[r * ps + j];
            }
            A[i * ps + j] = s;
        }
        A[i * ps + i] += 1e-6;
    }
    std::vector<double> B(ps * pt, 0.0);
    for (std::size_t i = 0; i < ps; ++i) {
        for (std::size_t j = 0; j < pt; ++j) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                s += Xs[r * ps + i] * Xt[r * pt + j];
            }
            B[i * pt + j] = s;
        }
    }
    std::vector<double> aug(ps * (ps + pt), 0.0);
    for (std::size_t i = 0; i < ps; ++i) {
        for (std::size_t j = 0; j < ps; ++j) {
            aug[i * (ps + pt) + j] = A[i * ps + j];
        }
        for (std::size_t j = 0; j < pt; ++j) {
            aug[i * (ps + pt) + ps + j] = B[i * pt + j];
        }
    }
    for (std::size_t col = 0; col < ps; ++col) {
        std::size_t pivot = col;
        double pivot_val = std::fabs(aug[col * (ps + pt) + col]);
        for (std::size_t r = col + 1; r < ps; ++r) {
            const double v = std::fabs(aug[r * (ps + pt) + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < ps + pt; ++c) {
                std::swap(aug[col * (ps + pt) + c],
                          aug[pivot * (ps + pt) + c]);
            }
        }
        const double diag = aug[col * (ps + pt) + col];
        for (std::size_t c = 0; c < ps + pt; ++c) {
            aug[col * (ps + pt) + c] /= diag;
        }
        for (std::size_t r = 0; r < ps; ++r) {
            if (r == col) continue;
            const double factor = aug[r * (ps + pt) + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < ps + pt; ++c) {
                aug[r * (ps + pt) + c] -=
                    factor * aug[col * (ps + pt) + c];
            }
        }
    }
    out.transformation.assign(ps * pt, 0.0);
    for (std::size_t i = 0; i < ps; ++i) {
        for (std::size_t j = 0; j < pt; ++j) {
            out.transformation[i * pt + j] =
                aug[i * (ps + pt) + ps + j];
        }
    }
    // Bias = target_mean - source_mean @ transformation
    out.bias.assign(pt, 0.0);
    for (std::size_t j = 0; j < pt; ++j) {
        double s = target_mean[j];
        for (std::size_t i = 0; i < ps; ++i) {
            s -= source_mean[i] * out.transformation[i * pt + j];
        }
        out.bias[j] = s;
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t apply_ds(const DsResult& model,
                      const n4m_matrix_view_t& X,
                      std::vector<double>& out) {
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t ps = static_cast<std::size_t>(X.cols);
    const std::size_t pt = model.bias.size();
    if (model.transformation.size() != ps * pt) return N4M_ERR_SHAPE_MISMATCH;
    const auto* xs = static_cast<const double*>(X.data);
    const std::size_t rs = static_cast<std::size_t>(X.row_stride);
    const std::size_t cs = static_cast<std::size_t>(X.col_stride);
    out.assign(n * pt, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < pt; ++j) {
            double s = model.bias[j];
            for (std::size_t k = 0; k < ps; ++k) {
                s += xs[i * rs + k * cs] * model.transformation[k * pt + j];
            }
            out[i * pt + j] = s;
        }
    }
    return N4M_OK;
}

n4m_status_t fit_mir_pls(Context& ctx,
                          const Config& cfg,
                          const n4m_matrix_view_t& X,
                          const n4m_matrix_view_t& Y,
                          MirPlsResult& out) {
    out = MirPlsResult{};
    // MIR-PLS: invert the X-Y relationship to obtain X = f(Y) regression
    // coefficients, then invert to predict Y from X. Minimal viable
    // implementation: run SIMPLS on the swapped (Y, X) pair and invert
    // the resulting coefficients.
    std::vector<double> X_buf, Y_buf;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_buf);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_buf);
    if (status != N4M_OK) return status;
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, q));
    // Forward SIMPLS: predict X from Y.
    std::vector<double> coefs_yx;
    status = simple_simpls(ctx, Y_buf, X_buf, n, q, p, a, coefs_yx, nullptr);
    if (status != N4M_OK) return status;
    // Invert (q × p) to (p × q) by least-squares pseudoinverse.
    // Build A = coefs_yx (q × p). We want B (p × q) such that B coefs_yx
    // approximates identity in some sense. For a minimum viable behaviour,
    // compute B = coefs_yx^T (coefs_yx coefs_yx^T + eps I)^{-1}.
    std::vector<double> AAT(q * q, 0.0);
    for (std::size_t i = 0; i < q; ++i) {
        for (std::size_t j = 0; j < q; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                s += coefs_yx[i * p + f] * coefs_yx[j * p + f];
            }
            AAT[i * q + j] = s;
        }
        AAT[i * q + i] += 1e-6;
    }
    // Invert AAT.
    std::vector<double> inv(q * q, 0.0);
    for (std::size_t i = 0; i < q; ++i) inv[i * q + i] = 1.0;
    std::vector<double> A_mat = AAT;
    for (std::size_t col = 0; col < q; ++col) {
        std::size_t pivot = col;
        double pivot_val = std::fabs(A_mat[col * q + col]);
        for (std::size_t r = col + 1; r < q; ++r) {
            const double v = std::fabs(A_mat[r * q + col]);
            if (v > pivot_val) { pivot = r; pivot_val = v; }
        }
        if (pivot_val < kEps) continue;
        if (pivot != col) {
            for (std::size_t c = 0; c < q; ++c) {
                std::swap(A_mat[col * q + c], A_mat[pivot * q + c]);
                std::swap(inv[col * q + c], inv[pivot * q + c]);
            }
        }
        const double diag = A_mat[col * q + col];
        for (std::size_t c = 0; c < q; ++c) {
            A_mat[col * q + c] /= diag;
            inv[col * q + c] /= diag;
        }
        for (std::size_t r = 0; r < q; ++r) {
            if (r == col) continue;
            const double factor = A_mat[r * q + col];
            if (std::fabs(factor) < kEps) continue;
            for (std::size_t c = 0; c < q; ++c) {
                A_mat[r * q + c] -= factor * A_mat[col * q + c];
                inv[r * q + c] -= factor * inv[col * q + c];
            }
        }
    }
    out.coefficients.assign(p * q, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t target = 0; target < q; ++target) {
            double s = 0.0;
            for (std::size_t k = 0; k < q; ++k) {
                s += coefs_yx[k * p + f] * inv[k * q + target];
            }
            out.coefficients[f * q + target] = s;
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

// Missing-aware NIPALS: PLS regression NIPALS (mixOmics `pls`, regression
// mode, unscaled) that skips missing X cells. The X block is centred with the
// means of its observed values and missing cells are set to zero; each X score
// is t_i = sum_obs x_ij a_j / sum_obs a_j^2 over the observed cells of row i;
// the X loadings divide by the observed sums of t_i^2 of each column. The
// latent pair starts from the dominant singular pair of X'Y and alternates
// a_x ~ X'u, a_y ~ Y't until both unit loadings change by less than
// kMissingNipalsTol (squared), the converged fixed point. Rows whose
// responses are incomplete are not training targets: they are dropped
// (complete-case responses). Coefficients are B = W (P'W)^-1 C' with
// P = X0'T and C = Y0'T on the zero-filled centred blocks, as mixOmics
// predicts; predictions treat a missing query value as its training mean.
n4m_status_t fit_missing_aware_nipals(Context& ctx,
                                       const Config& cfg,
                                       const n4m_matrix_view_t& X,
                                       const n4m_matrix_view_t& Y,
                                       WeightedPlsResult& out) {
    constexpr double kMissingNipalsTol = 1e-26;
    constexpr std::int32_t kMissingNipalsMaxIter = 10000;
    out = WeightedPlsResult{};
    std::vector<double> X_all, Y_all;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_all);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_all);
    if (status != N4M_OK) return status;
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    std::vector<std::size_t> kept;
    for (std::size_t r = 0; r < static_cast<std::size_t>(X.rows); ++r) {
        bool complete = true;
        for (std::size_t t = 0; t < q; ++t) complete = complete && std::isfinite(Y_all[r * q + t]);
        if (complete) kept.push_back(r);
    }
    const std::size_t n = kept.size();
    if (n < 2) {
        ctx.set_error("missing-aware NIPALS needs at least two rows with observed responses");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    // Centred blocks with missing X cells set to zero, and the X mask.
    std::vector<double> X0(n * p, 0.0), Y0(n * q, 0.0);
    std::vector<unsigned char> observed(n * p, 0);
    out.x_mean.assign(p, 0.0);
    out.y_mean.assign(q, 0.0);
    std::vector<std::size_t> x_count(p, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < p; ++f) {
            const double v = X_all[kept[i] * p + f];
            if (std::isfinite(v)) {
                observed[i * p + f] = 1;
                out.x_mean[f] += v;
                ++x_count[f];
            }
        }
        for (std::size_t t = 0; t < q; ++t) out.y_mean[t] += Y_all[kept[i] * q + t];
    }
    for (std::size_t f = 0; f < p; ++f) {
        if (x_count[f] > 0) out.x_mean[f] /= static_cast<double>(x_count[f]);
    }
    for (double& m : out.y_mean) m /= static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < p; ++f) {
            if (observed[i * p + f] != 0) X0[i * p + f] = X_all[kept[i] * p + f] - out.x_mean[f];
        }
        for (std::size_t t = 0; t < q; ++t) Y0[i * q + t] = Y_all[kept[i] * q + t] - out.y_mean[t];
    }
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components), std::min(n - 1, p));
    auto normalize = [](std::vector<double>& v) {
        const double norm = std::sqrt(squared_norm(v));
        if (norm > 0.0) {
            for (double& x : v) x /= norm;
        }
    };
    std::vector<double> RX = X0, RY = Y0;
    std::vector<double> W(p * a, 0.0), T(n * a, 0.0);
    std::vector<double> ax(p), ay(q), t(n), u(n), ax_old, ay_old;
    // t_i = sum_obs x_ij a_j / sum_obs a_j^2 (zero for a row with no weight).
    auto x_scores = [&]() {
        for (std::size_t i = 0; i < n; ++i) {
            double num = 0.0;
            double den = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                if (observed[i * p + f] == 0) continue;
                num += RX[i * p + f] * ax[f];
                den += ax[f] * ax[f];
            }
            t[i] = den > 0.0 ? num / den : 0.0;
        }
    };
    auto y_scores = [&]() {
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t k = 0; k < q; ++k) s += RY[i * q + k] * ay[k];
            u[i] = s;
        }
    };
    std::size_t resolved = 0;
    for (std::size_t comp = 0; comp < a; ++comp) {
        for (std::size_t c = 0; c < n * p; ++c) {
            if (observed[c] == 0) RX[c] = 0.0;
        }
        std::vector<double> covariance(p * q, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t k = 0; k < q; ++k) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) s += RX[i * p + f] * RY[i * q + k];
                covariance[f * q + k] = s;
            }
        }
        if (!(squared_norm(covariance) > 0.0)) break;
        status = simpls_leading_direction(ctx, covariance, p, q, comp, ax);
        if (status != N4M_OK) return status;
        normalize(ax);
        for (std::size_t k = 0; k < q; ++k) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += covariance[f * q + k] * ax[f];
            ay[k] = s;
        }
        normalize(ay);
        x_scores();
        y_scores();
        bool converged = false;
        for (std::int32_t iter = 0; iter < kMissingNipalsMaxIter; ++iter) {
            ax_old = ax;
            ay_old = ay;
            for (std::size_t f = 0; f < p; ++f) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) s += RX[i * p + f] * u[i];
                ax[f] = s;
            }
            normalize(ax);
            x_scores();
            for (std::size_t k = 0; k < q; ++k) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) s += RY[i * q + k] * t[i];
                ay[k] = s;
            }
            normalize(ay);
            y_scores();
            double dx = 0.0;
            double dy = 0.0;
            for (std::size_t f = 0; f < p; ++f) dx += (ax[f] - ax_old[f]) * (ax[f] - ax_old[f]);
            for (std::size_t k = 0; k < q; ++k) dy += (ay[k] - ay_old[k]) * (ay[k] - ay_old[k]);
            if (std::max(dx, dy) < kMissingNipalsTol) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            ctx.set_errorf("missing-aware NIPALS did not converge at component %zu", comp + 1);
            return N4M_ERR_CONVERGENCE_FAILED;
        }
        const double tt = squared_norm(t);
        if (!(tt > 0.0)) break;
        for (std::size_t f = 0; f < p; ++f) {
            W[f * a + comp] = ax[f];
            double num = 0.0;
            double den = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                num += RX[i * p + f] * t[i];
                if (observed[i * p + f] != 0) den += t[i] * t[i];
            }
            const double load = den > 0.0 ? num / den : 0.0;
            for (std::size_t i = 0; i < n; ++i) RX[i * p + f] -= t[i] * load;
        }
        for (std::size_t k = 0; k < q; ++k) {
            double num = 0.0;
            for (std::size_t i = 0; i < n; ++i) num += RY[i * q + k] * t[i];
            const double load = num / tt;
            for (std::size_t i = 0; i < n; ++i) RY[i * q + k] -= t[i] * load;
        }
        for (std::size_t i = 0; i < n; ++i) T[i * a + comp] = t[i];
        ++resolved;
    }
    // B = W (P'W)^-1 C', P = X0'T, C = Y0'T, over the resolved components.
    const std::size_t m = resolved;
    std::vector<double> PtW(m * m, 0.0), CtT(m * q, 0.0);
    for (std::size_t j = 0; j < m; ++j) {
        std::vector<double> pj(p, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t i = 0; i < n; ++i) pj[f] += X0[i * p + f] * T[i * a + j];
        }
        for (std::size_t l = 0; l < m; ++l) {
            for (std::size_t f = 0; f < p; ++f) PtW[j * m + l] += pj[f] * W[f * a + l];
        }
        for (std::size_t k = 0; k < q; ++k) {
            for (std::size_t i = 0; i < n; ++i) CtT[j * q + k] += Y0[i * q + k] * T[i * a + j];
        }
    }
    // Solve (P'W) Z = C' by Gaussian elimination with partial pivoting.
    for (std::size_t col = 0; col < m; ++col) {
        std::size_t pivot = col;
        for (std::size_t r = col + 1; r < m; ++r) {
            if (std::fabs(PtW[r * m + col]) > std::fabs(PtW[pivot * m + col])) pivot = r;
        }
        if (!(std::fabs(PtW[pivot * m + col]) > 0.0)) {
            ctx.set_error("missing-aware NIPALS: singular P'W");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        if (pivot != col) {
            for (std::size_t c = 0; c < m; ++c) std::swap(PtW[col * m + c], PtW[pivot * m + c]);
            for (std::size_t k = 0; k < q; ++k) std::swap(CtT[col * q + k], CtT[pivot * q + k]);
        }
        for (std::size_t r = 0; r < m; ++r) {
            if (r == col) continue;
            const double factor = PtW[r * m + col] / PtW[col * m + col];
            for (std::size_t c = col; c < m; ++c) PtW[r * m + c] -= factor * PtW[col * m + c];
            for (std::size_t k = 0; k < q; ++k) CtT[r * q + k] -= factor * CtT[col * q + k];
        }
    }
    out.coefficients.assign(p * q, 0.0);
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t k = 0; k < q; ++k) {
            double s = 0.0;
            for (std::size_t j = 0; j < m; ++j) {
                s += W[f * a + j] * CtT[j * q + k] / PtW[j * m + j];
            }
            out.coefficients[f * q + k] = s;
        }
    }
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(m);
    ctx.clear_error();
    return N4M_OK;
}

void predict_missing_aware_nipals(const WeightedPlsResult& model,
                                  const n4m_matrix_view_t& X,
                                  std::vector<double>& out) {
    const std::size_t n = static_cast<std::size_t>(X.rows);
    const std::size_t p = model.x_mean.size();
    const std::size_t q = model.y_mean.size();
    const auto* x = static_cast<const double*>(X.data);
    const std::size_t rs = static_cast<std::size_t>(X.row_stride);
    const std::size_t cs = static_cast<std::size_t>(X.col_stride);
    out.assign(n * q, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t t = 0; t < q; ++t) {
            double acc = model.y_mean[t];
            for (std::size_t f = 0; f < p; ++f) {
                const double v = x[i * rs + f * cs];
                if (std::isfinite(v)) acc += (v - model.x_mean[f]) * model.coefficients[f * q + t];
            }
            out[i * q + t] = acc;
        }
    }
}

// ---- approximate-PRESS -------------------------------------------------

n4m_status_t approximate_press(Context& ctx,
                                const Config& cfg,
                                const n4m_matrix_view_t& X,
                                const n4m_matrix_view_t& Y,
                                std::int32_t max_components,
                                ApproximatePressResult& out) {
    out = ApproximatePressResult{};
    if (max_components < 1) {
        ctx.set_error("max_components must be >= 1");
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
    out.n_components = max_components;
    out.press_per_component.assign(
        static_cast<std::size_t>(max_components), 0.0);
    out.rmse_per_component.assign(
        static_cast<std::size_t>(max_components), 0.0);
    if (cfg.approximate_press_legacy != 0) {
        // Pre-0.97.4 path: Eastment-Krzanowski leverage-inflated training
        // residuals on a single SIMPLS fit over all n rows.
        std::vector<double> x_mean_full, y_mean_full;
        column_means(X_buf, n, p, x_mean_full);
        subtract_means(X_buf, n, p, x_mean_full);
        column_means(Y_buf, n, q, y_mean_full);
        subtract_means(Y_buf, n, q, y_mean_full);
        double best_press_l = std::numeric_limits<double>::infinity();
        std::int32_t best_k_l = 1;
        for (std::int32_t k = 1; k <= max_components; ++k) {
            std::vector<double> coefs;
            status = simple_simpls<true>(ctx, X_buf, Y_buf, n, p, q,
                                        static_cast<std::size_t>(k), coefs, nullptr);
            if (status != N4M_OK) return status;
            double press = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t target = 0; target < q; ++target) {
                    double pred = 0.0;
                    for (std::size_t f = 0; f < p; ++f) {
                        pred += X_buf[r * p + f] * coefs[f * q + target];
                    }
                    const double d = Y_buf[r * q + target] - pred;
                    const double inflate =
                        1.0 / std::max(1.0 - static_cast<double>(k) /
                                              static_cast<double>(n),
                                       1.0 / static_cast<double>(n));
                    press += d * d * inflate * inflate;
                }
            }
            const double rmse = std::sqrt(press / static_cast<double>(n * q));
            out.press_per_component[static_cast<std::size_t>(k - 1)] = press;
            out.rmse_per_component[static_cast<std::size_t>(k - 1)] = rmse;
            if (press < best_press_l) {
                best_press_l = press;
                best_k_l = k;
            }
        }
        out.selected_n_components = best_k_l;
        ctx.clear_error();
        return N4M_OK;
    }
    // Default path: true leave-one-out PRESS. For each held-out row i we
    // recompute column means on the remaining n−1 rows, run SIMPLS with up
    // to `max_components` components on the centered matrix, and accumulate
    // the squared residual at every k ∈ [1, max_components].
    if (n < 2) {
        ctx.set_error("approximate_press requires n_samples >= 2");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> X_tr((n - 1) * p, 0.0);
    std::vector<double> Y_tr((n - 1) * q, 0.0);
    std::vector<double> x_mean(p, 0.0);
    std::vector<double> y_mean(q, 0.0);
    std::vector<double> coefs;
    for (std::size_t i = 0; i < n; ++i) {
        // Build training set (all rows except i).
        std::size_t out_row = 0;
        for (std::size_t r = 0; r < n; ++r) {
            if (r == i) continue;
            for (std::size_t f = 0; f < p; ++f) {
                X_tr[out_row * p + f] = X_buf[r * p + f];
            }
            for (std::size_t target = 0; target < q; ++target) {
                Y_tr[out_row * q + target] = Y_buf[r * q + target];
            }
            ++out_row;
        }
        // Center on the (n−1) training rows.
        column_means(X_tr, n - 1, p, x_mean);
        subtract_means(X_tr, n - 1, p, x_mean);
        column_means(Y_tr, n - 1, q, y_mean);
        subtract_means(Y_tr, n - 1, q, y_mean);
        // Refit SIMPLS for every k. Each fit reuses the centered training
        // buffers; `simple_simpls` takes its inputs by value so the buffers
        // are not mutated between iterations.
        const std::size_t a_max = std::min<std::size_t>(
            static_cast<std::size_t>(max_components),
            std::min<std::size_t>(n - 2, p));
        for (std::int32_t k = 1; k <= max_components; ++k) {
            const std::size_t a = std::min<std::size_t>(
                static_cast<std::size_t>(k), a_max);
            if (a > 0) {
                status = simple_simpls(ctx, X_tr, Y_tr, n - 1, p, q, a, coefs, nullptr);
                if (status != N4M_OK) return status;
            }
            for (std::size_t target = 0; target < q; ++target) {
                double pred = y_mean[target];
                for (std::size_t f = 0; a > 0 && f < p; ++f) {
                    pred += (X_buf[i * p + f] - x_mean[f]) *
                            coefs[f * q + target];
                }
                const double d = Y_buf[i * q + target] - pred;
                out.press_per_component[static_cast<std::size_t>(k - 1)] +=
                    d * d;
            }
        }
    }
    double best_press = std::numeric_limits<double>::infinity();
    std::int32_t best_k = 1;
    for (std::int32_t k = 1; k <= max_components; ++k) {
        const double press =
            out.press_per_component[static_cast<std::size_t>(k - 1)];
        out.rmse_per_component[static_cast<std::size_t>(k - 1)] =
            std::sqrt(press / static_cast<double>(n * q));
        if (press < best_press) {
            best_press = press;
            best_k = k;
        }
    }
    out.selected_n_components = best_k;
    ctx.clear_error();
    return N4M_OK;
}

// ---- Ensembles ---------------------------------------------------------

namespace {

void accumulate_coefficients(std::vector<double>& accumulator,
                              const std::vector<double>& addition,
                              double weight = 1.0) {
    for (std::size_t i = 0; i < accumulator.size(); ++i) {
        accumulator[i] += weight * addition[i];
    }
}

}  // namespace

n4m_status_t fit_bagging_pls(Context& ctx,
                              const Config& cfg,
                              const n4m_matrix_view_t& X,
                              const n4m_matrix_view_t& Y,
                              std::int32_t n_estimators,
                              std::uint64_t seed,
                              EnsemblePlsResult& out) {
    out = EnsemblePlsResult{};
    if (n_estimators < 1) {
        ctx.set_error("n_estimators must be >= 1");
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
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    out.coefficients.assign(p * q, 0.0);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::mt19937_64 rng(seed);
    std::vector<double> X_boot(n * p, 0.0);
    std::vector<double> Y_boot(n * q, 0.0);
    for (std::int32_t e = 0; e < n_estimators; ++e) {
        for (std::size_t r = 0; r < n; ++r) {
            const auto idx_row = static_cast<std::size_t>(portable_bounded(rng, n));
            for (std::size_t f = 0; f < p; ++f)
                X_boot[r * p + f] = X_buf[idx_row * p + f];
            for (std::size_t target = 0; target < q; ++target)
                Y_boot[r * q + target] = Y_buf[idx_row * q + target];
        }
        std::vector<double> coefs;
        status = simple_simpls(ctx, X_boot, Y_boot, n, p, q, a, coefs, nullptr);
        if (status != N4M_OK) return status;
        accumulate_coefficients(out.coefficients, coefs);
    }
    const double inv = 1.0 / static_cast<double>(n_estimators);
    for (double& c : out.coefficients) c *= inv;
    out.n_estimators = n_estimators;
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t fit_boosting_pls(Context& ctx,
                               const Config& cfg,
                               const n4m_matrix_view_t& X,
                               const n4m_matrix_view_t& Y,
                               std::int32_t n_estimators,
                               double learning_rate,
                               EnsemblePlsResult& out) {
    out = EnsemblePlsResult{};
    if (n_estimators < 1 || !(learning_rate > 0.0 && learning_rate <= 1.0)) {
        ctx.set_error("n_estimators >= 1 and learning_rate in (0, 1] required");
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
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    out.coefficients.assign(p * q, 0.0);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::vector<double> residual = Y_buf;
    for (std::int32_t e = 0; e < n_estimators; ++e) {
        std::vector<double> coefs;
        status = simple_simpls(ctx, X_buf, residual, n, p, q, a, coefs, nullptr);
        if (status != N4M_OK) return status;
        accumulate_coefficients(out.coefficients, coefs, learning_rate);
        // Subtract learning_rate * predictions from residual.
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t target = 0; target < q; ++target) {
                double pred = 0.0;
                for (std::size_t f = 0; f < p; ++f) {
                    pred += X_buf[r * p + f] * coefs[f * q + target];
                }
                residual[r * q + target] -= learning_rate * pred;
            }
        }
    }
    out.n_estimators = n_estimators;
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t fit_random_subspace_pls(Context& ctx,
                                      const Config& cfg,
                                      const n4m_matrix_view_t& X,
                                      const n4m_matrix_view_t& Y,
                                      std::int32_t n_estimators,
                                      std::int32_t features_per_subspace,
                                      std::uint64_t seed,
                                      EnsemblePlsResult& out) {
    out = EnsemblePlsResult{};
    if (n_estimators < 1 || features_per_subspace < 1) {
        ctx.set_error("n_estimators and features_per_subspace must be >= 1");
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
    if (static_cast<std::size_t>(features_per_subspace) > p) {
        ctx.set_error("features_per_subspace cannot exceed n_features");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    out.coefficients.assign(p * q, 0.0);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, static_cast<std::size_t>(features_per_subspace)));
    std::mt19937_64 rng(seed);
    std::vector<std::size_t> indices(p);
    for (std::size_t i = 0; i < p; ++i) indices[i] = i;
    for (std::int32_t e = 0; e < n_estimators; ++e) {
        portable_shuffle(indices, rng);
        const std::size_t sub_p = static_cast<std::size_t>(features_per_subspace);
        std::vector<double> X_sub(n * sub_p, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t fi = 0; fi < sub_p; ++fi) {
                X_sub[r * sub_p + fi] = X_buf[r * p + indices[fi]];
            }
        }
        std::vector<double> coefs;
        status = simple_simpls(ctx, X_sub, Y_buf, n, sub_p, q, a, coefs, nullptr);
        if (status != N4M_OK) return status;
        for (std::size_t fi = 0; fi < sub_p; ++fi) {
            for (std::size_t target = 0; target < q; ++target) {
                out.coefficients[indices[fi] * q + target] +=
                    coefs[fi * q + target];
            }
        }
    }
    const double inv = 1.0 / static_cast<double>(n_estimators);
    for (double& c : out.coefficients) c *= inv;
    out.n_estimators = n_estimators;
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Group PLS (gPLS, Liquet et al. 2016) ------------------------------

namespace {

// res_k = 2 ||v_k|| / sqrt(p_k) per group (sgPLS step1.group.spls.sparsity).
// The lambda keeping `keep` of the G groups is the (G - keep)-th smallest.
double gpls_lambda(const std::vector<double>& norms,
                   const std::vector<std::size_t>& sizes, std::size_t keep) {
    const std::size_t groups = norms.size();
    if (keep >= groups) return 0.0;
    std::vector<double> res(groups);
    for (std::size_t g = 0; g < groups; ++g) {
        res[g] = 2.0 * norms[g] / std::sqrt(static_cast<double>(sizes[g]));
    }
    std::nth_element(res.begin(), res.begin() + static_cast<std::ptrdiff_t>(groups - keep - 1),
                     res.end());
    return res[groups - keep - 1];
}

}  // namespace

n4m_status_t fit_gpls(Context& ctx,
                      const Config& cfg,
                      const n4m_matrix_view_t& X,
                      const n4m_matrix_view_t& Y,
                      const std::vector<std::int32_t>& group_assignment,
                      const std::vector<std::int32_t>& keep_groups,
                      bool canonical,
                      bool scale,
                      std::int32_t max_iter,
                      double tol,
                      GroupSparsePlsResult& out) {
    out = GroupSparsePlsResult{};
    if (group_assignment.size() != static_cast<std::size_t>(X.cols)) {
        ctx.set_error("gPLS: group_assignment must have one entry per feature");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (std::any_of(group_assignment.begin(), group_assignment.end(),
                    [](std::int32_t group) { return group < 0; })) {
        ctx.set_error("gPLS: group_assignment must contain non-negative group ids");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (max_iter < 1 || !std::isfinite(tol) || tol < 0.0) {
        ctx.set_error("gPLS: max_iter must be positive and tol finite and non-negative");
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
    if (n < 2 || p == 0 || q == 0) {
        ctx.set_error("gPLS: needs at least two rows, one feature and one response");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    // Groups in ascending id order; members keep the feature order (gPLS is
    // invariant to a column order that keeps each group together).
    std::vector<std::int32_t> group_ids = group_assignment;
    std::sort(group_ids.begin(), group_ids.end());
    group_ids.erase(std::unique(group_ids.begin(), group_ids.end()), group_ids.end());
    const std::size_t G = group_ids.size();
    std::vector<std::vector<std::size_t>> members(G);
    for (std::size_t f = 0; f < p; ++f) {
        const auto it = std::lower_bound(group_ids.begin(), group_ids.end(), group_assignment[f]);
        members[static_cast<std::size_t>(it - group_ids.begin())].push_back(f);
    }
    std::vector<std::size_t> sizes(G);
    for (std::size_t g = 0; g < G; ++g) sizes[g] = members[g].size();

    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(std::max(cfg.n_components, 0)), std::min(n - 1, p));
    // keep_groups: one value for every component, or one per requested
    // component; 0 keeps every group.
    const std::size_t requested = static_cast<std::size_t>(std::max(cfg.n_components, 0));
    if (keep_groups.empty() || (keep_groups.size() != 1 && keep_groups.size() != requested)) {
        ctx.set_error("gPLS: keep_groups needs one value or one per component");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<std::size_t> keep(a);
    for (std::size_t h = 0; h < a; ++h) {
        const std::int32_t k = keep_groups[keep_groups.size() == 1 ? 0 : h];
        if (k < 0 || static_cast<std::size_t>(k) > G) {
            ctx.set_error("gPLS: keep_groups values must be in [0, number of groups]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        keep[h] = k == 0 ? G : static_cast<std::size_t>(k);
    }

    // Centre, and divide by the column standard deviation (n - 1) when scale.
    column_means(X_buf, n, p, out.x_mean);
    subtract_means(X_buf, n, p, out.x_mean);
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);
    std::vector<double> sx(p, 1.0), sy(q, 1.0);
    if (scale) {
        const auto standardise = [&](std::vector<double>& M, std::size_t cols,
                                     std::vector<double>& sd, const char* message) {
            for (std::size_t c = 0; c < cols; ++c) {
                double ss = 0.0;
                for (std::size_t r = 0; r < n; ++r) ss += M[r * cols + c] * M[r * cols + c];
                sd[c] = std::sqrt(ss / static_cast<double>(n - 1));
                if (!(sd[c] > 0.0)) {
                    ctx.set_error(message);
                    return false;
                }
                for (std::size_t r = 0; r < n; ++r) M[r * cols + c] /= sd[c];
            }
            return true;
        };
        if (!standardise(X_buf, p, sx, "gPLS: constant X column cannot be scaled") ||
            !standardise(Y_buf, q, sy, "gPLS: constant Y column cannot be scaled")) {
            return N4M_ERR_NUMERICAL_FAILURE;
        }
    }
    const std::vector<double> Ys = Y_buf;
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_groups = static_cast<std::int32_t>(G);
    out.coefficients.assign(p * q, 0.0);
    if (a == 0) {
        ctx.clear_error();
        return N4M_OK;
    }

    const double sqrt_eps = std::sqrt(std::numeric_limits<double>::epsilon());
    std::vector<double> A(p * a, 0.0), C(p * a, 0.0), T(n * a, 0.0);
    std::vector<double> Z(p * q), Zw(p * q), U(p * std::min(p, q)), sv(std::min(p, q)),
        Vt(std::min(p, q) * q);
    for (std::size_t h = 0; h < a; ++h) {
        // Z = X_h' Y_h and its leading singular pair.
        std::fill(Z.begin(), Z.end(), 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t f = 0; f < p; ++f) {
                const double x = X_buf[r * p + f];
                for (std::size_t l = 0; l < q; ++l) Z[f * q + l] += x * Y_buf[r * q + l];
            }
        }
        Zw = Z;
        status = n4m_svd_compact(Zw.data(), static_cast<std::int64_t>(p),
                                 static_cast<std::int64_t>(q), U.data(), sv.data(), Vt.data());
        if (status != N4M_OK) {
            ctx.set_error("gPLS: SVD of X'Y failed");
            return status;
        }
        const std::size_t kz = std::min(p, q);
        std::vector<double> u_old(p), v_old(q), u_new(p, 0.0), v_new(q, 0.0), zv(p), zu(q);
        for (std::size_t f = 0; f < p; ++f) u_old[f] = U[f * kz];
        for (std::size_t l = 0; l < q; ++l) v_old[l] = Vt[l];
        std::vector<double> u_prev(p, 0.0);
        std::vector<double> norms(G);
        std::int32_t iter = 0;
        const auto distance = [&](const std::vector<double>& x, const std::vector<double>& y) {
            double s = 0.0;
            for (std::size_t i = 0; i < x.size(); ++i) s += (x[i] - y[i]) * (x[i] - y[i]);
            return std::sqrt(s);
        };
        // sgPLS step1.group.spls.sparsity: the convergence test is on the X
        // weight only, against the previous iterate.
        while (distance(u_old, u_prev) > tol && iter < max_iter) {
            for (std::size_t f = 0; f < p; ++f) {
                double s = 0.0;
                for (std::size_t l = 0; l < q; ++l) s += Z[f * q + l] * v_old[l];
                zv[f] = s;
            }
            for (std::size_t g = 0; g < G; ++g) {
                double s = 0.0;
                for (std::size_t f : members[g]) s += zv[f] * zv[f];
                norms[g] = std::sqrt(s);
            }
            const double lambda = gpls_lambda(norms, sizes, keep[h]);
            double unorm = 0.0;
            for (std::size_t g = 0; g < G; ++g) {
                // soft.thresholding.group: y < sqrt(eps) drops the group.
                double y = norms[g] > 0.0
                               ? 1.0 - 0.5 * lambda * std::sqrt(static_cast<double>(sizes[g])) /
                                           norms[g]
                               : 0.0;
                if (y < sqrt_eps) y = 0.0;
                for (std::size_t f : members[g]) {
                    u_new[f] = y * zv[f];
                    unorm += u_new[f] * u_new[f];
                }
            }
            unorm = std::sqrt(unorm);
            if (!(unorm > 0.0)) {
                ctx.set_error("gPLS: every group was thresholded (ties at the threshold)");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            for (double& x : u_new) x /= unorm;
            double vnorm = 0.0;
            for (std::size_t l = 0; l < q; ++l) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) s += Z[f * q + l] * u_new[f];
                v_new[l] = s;
                vnorm += s * s;
            }
            vnorm = std::sqrt(vnorm);
            if (!(vnorm > 0.0)) {
                ctx.set_error("gPLS: X'Y vanishes on the selected groups");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            for (double& x : v_new) x /= vnorm;
            u_prev = u_old;
            u_old = u_new;
            v_old = v_new;
            ++iter;
        }
        out.iterations.push_back(iter);
        // step2.spls: scores and deflation (u and v have unit norm).
        std::vector<double> t(n, 0.0), w(n, 0.0);
        double tt = 0.0, ww = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += X_buf[r * p + f] * u_new[f];
            t[r] = s;
            tt += s * s;
            double s2 = 0.0;
            for (std::size_t l = 0; l < q; ++l) s2 += Y_buf[r * q + l] * v_new[l];
            w[r] = s2;
            ww += s2 * s2;
        }
        if (!(tt > 0.0) || (canonical && !(ww > 0.0))) {
            ctx.set_error("gPLS: zero latent score");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        std::vector<double> c(p, 0.0), d(q, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t f = 0; f < p; ++f) c[f] += X_buf[r * p + f] * t[r];
        }
        for (double& x : c) x /= tt;
        const std::vector<double>& s_y = canonical ? w : t;
        const double ss_y = canonical ? ww : tt;
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t l = 0; l < q; ++l) d[l] += Y_buf[r * q + l] * s_y[r];
        }
        for (double& x : d) x /= ss_y;
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t f = 0; f < p; ++f) X_buf[r * p + f] -= t[r] * c[f];
            for (std::size_t l = 0; l < q; ++l) Y_buf[r * q + l] -= s_y[r] * d[l];
        }
        for (std::size_t f = 0; f < p; ++f) {
            A[f * a + h] = u_new[f];
            C[f * a + h] = c[f];
        }
        for (std::size_t r = 0; r < n; ++r) T[r * a + h] = t[r];
    }

    // predict.gPLS: betay = lm(Ys ~ T) without the intercept row (T and Ys
    // are centred), W = A (C'A)^-1, B = W betay in the standardised space.
    std::vector<double> K(a * q, 0.0);
    for (std::size_t l = 0; l < q; ++l) {
        std::vector<double> design = T, y(n), beta;
        for (std::size_t r = 0; r < n; ++r) y[r] = Ys[r * q + l];
        if (!least_squares(design, n, a, y, beta)) {
            ctx.set_error("gPLS: rank-deficient latent scores");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        // K = (C'A)^-1 betay.
        std::vector<double> M(a * a, 0.0), x;
        for (std::size_t i = 0; i < a; ++i) {
            for (std::size_t j = 0; j < a; ++j) {
                double s = 0.0;
                for (std::size_t f = 0; f < p; ++f) s += C[f * a + i] * A[f * a + j];
                M[i * a + j] = s;
            }
        }
        if (!solve_square(M, beta, a, x)) {
            ctx.set_error("gPLS: singular C'A");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        for (std::size_t i = 0; i < a; ++i) K[i * q + l] = x[i];
    }
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t l = 0; l < q; ++l) {
            double s = 0.0;
            for (std::size_t i = 0; i < a; ++i) s += A[f * a + i] * K[i * q + l];
            out.coefficients[f * q + l] = s * sy[l] / sx[f];
        }
    }
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

}  // namespace n4m::core
