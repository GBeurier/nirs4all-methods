// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/extra_pls.hpp"
#include "core/component_count.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <utility>
#include <vector>

#include "core/common/dense.h"
#include "core/common/centring.hpp"
#include "core/common/column_stats.hpp"
#include "core/common/linalg.h"
#include "core/common/linalg.hpp"
#include "core/common/matrix_view.hpp"
#include "core/common/svd.h"
#include "core/common/unit_magnitude.hpp"
#include "core/model.hpp"
#include "core/pls_lda.hpp"
#include "core/ridge.hpp"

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
                                        std::vector<double>& out,
                                        bool missing = false) {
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
    if (missing) {
        for (std::size_t r = 0; r < rows; ++r) copy_row(V, r, out.data() + r * cols);
    } else if (copy_finite(V, out.data()) != out.size()) {
        ctx.set_errorf("%s contains NaN or Inf", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

double squared_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return s;
}

// Rounding error of X'Y for centred (and scaled) x and y after `steps` operations. A
// component taken from a smaller X'Y is noise, and can spoil the coefficients.
double covariance_rounding(const std::vector<double>& x, const std::vector<double>& x_mean,
                           const std::vector<double>& x_scale, const std::vector<double>& y,
                           const std::vector<double>& y_mean, const std::vector<double>& y_scale,
                           std::size_t steps) {
    return rounding_error(x, x_mean, x_scale, steps) * std::sqrt(squared_norm(y)) +
           rounding_error(y, y_mean, y_scale, steps) * std::sqrt(squared_norm(x));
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
                          std::vector<double>& spread, double scale_correction = 0.0,
                          bool weighted_mean_scale = false) {
    mean.assign(cols, 0.0);
    spread.assign(cols, 1.0);
    double total = 0.0;
    for (std::size_t r = 0; r < rows; ++r) total += weights != nullptr ? weights[r] : 1.0;
    if (center || (weighted_mean_scale && scale)) {
        for (std::size_t r = 0; r < rows; ++r) {
            const double w = weights != nullptr ? weights[r] : 1.0;
            for (std::size_t c = 0; c < cols; ++c) mean[c] += w * values[r * cols + c];
        }
        for (double& m : mean) m /= total;
    }
    if (center) {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) values[r * cols + c] -= mean[c];
        }
    }
    if (!scale || (weights == nullptr && rows < 2)) return;
    const double correction = weights != nullptr ? scale_correction
        : static_cast<double>(rows) / static_cast<double>(rows - 1U);
    for (std::size_t c = 0; c < cols; ++c) {
        double ss = 0.0;
        for (std::size_t r = 0; r < rows; ++r) {
            const double v = values[r * cols + c] - (weighted_mean_scale && !center ? mean[c] : 0.0);
            ss += (weights != nullptr ? weights[r] : 1.0) * v * v;
        }
        const double sd = std::sqrt(ss / total * correction);
        spread[c] = detail::guarded_scale(sd, mean[c], rows);
        for (std::size_t r = 0; r < rows; ++r) values[r * cols + c] /= spread[c];
    }
    if (!center) std::fill(mean.begin(), mean.end(), 0.0);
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

// Coefficients of the first `a` of the `stride` NIPALS components.
void nipals_coefficients(const std::vector<double>& W, const std::vector<double>& P_load,
                         const std::vector<double>& Q_load, std::size_t stride, std::size_t a,
                         std::size_t p, std::size_t q, std::vector<double>& coefficients);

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
                                       std::vector<double>& coefficients,
                                       std::vector<std::vector<double>>* prefixes = nullptr,
                                       double covariance_floor = 0.0,
                                       std::int32_t* used = nullptr) {
    coefficients.assign(p * q, 0.0);
    if (a == 0 || n == 0 || p == 0 || q == 0) return N4M_OK;

    const auto rows = static_cast<std::int64_t>(n);
    const auto cols = static_cast<std::int64_t>(p);
    const double eps = std::numeric_limits<double>::epsilon();
    const int x_exponent = detail::scale_to_unit_magnitude(xk);
    const int y_exponent = detail::scale_to_unit_magnitude(yk);
    covariance_floor = std::ldexp(covariance_floor, -x_exponent - y_exponent);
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
            const auto targets = static_cast<std::int64_t>(q);
            const n4m_status_t product = n4m_multiply_add(
                cols, targets, rows, 1.0, {xk.data(), 1, cols}, {yk.data(), targets, 1},
                covariance.data(), targets, N4M_WHOLE);
            if (product != N4M_OK) return product;
            if (!(std::sqrt(squared_norm(covariance)) > covariance_floor)) break;
            const n4m_status_t status =
                simpls_leading_direction(ctx, covariance, p, q, k, x_weights);
            if (status != N4M_OK) return status;
            double xw_n2 = 0.0;
            for (double v : x_weights) xw_n2 += v * v;
            const double xw_norm = std::sqrt(xw_n2);
            for (double& v : x_weights) v /= xw_norm;
        }
        bool exhausted = false;
        std::fill(x_weights_old.begin(), x_weights_old.end(), 100.0);
        for (int it = 0; q == 1 && it < max_iter; ++it) {
            // x_weights = X.T @ y_score / (y_score . y_score)
            double ys_ss = 0.0;
            for (double v : y_score) ys_ss += v * v;
            n4m_multiply_transposed_vector(xk.data(), rows, cols, cols, y_score.data(),
                                           x_weights.data());
            for (double& v : x_weights) v /= ys_ss;
            double xw_n2 = 0.0;
            for (double v : x_weights) xw_n2 += v * v;
            exhausted = !(std::sqrt(xw_n2) * ys_ss > covariance_floor);
            if (exhausted) break;
            const double xw_norm = std::sqrt(xw_n2) + eps;
            for (double& v : x_weights) v /= xw_norm;

            // x_score = X @ x_weights
            n4m_multiply_vector(xk.data(), rows, cols, cols, x_weights.data(), x_score.data());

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

        if (exhausted) break;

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
        n4m_multiply_vector(xk.data(), rows, cols, cols, x_weights.data(), x_score.data());

        double xs_ss = 0.0;
        for (double v : x_score) xs_ss += v * v;
        if (xs_ss < eps) break;

        // x_loadings = X.T @ x_score / xs_ss; deflate X.
        n4m_multiply_transposed_vector(xk.data(), rows, cols, cols, x_score.data(),
                                       x_loadings.data());
        for (double& v : x_loadings) v /= xs_ss;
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

    for (std::size_t k = 1; prefixes != nullptr && k <= a; ++k) {
        prefixes->emplace_back(p * q);
        nipals_coefficients(W, P_load, Q_load, a, k, p, q, prefixes->back());
        detail::scale_by_power_of_two(prefixes->back(), y_exponent - x_exponent);
    }
    nipals_coefficients(W, P_load, Q_load, a, a, p, q, coefficients);
    detail::scale_by_power_of_two(coefficients, y_exponent - x_exponent);
    if (used != nullptr) *used = components_used(W, a);
    return N4M_OK;
}

void nipals_coefficients(const std::vector<double>& W, const std::vector<double>& P_load,
                         const std::vector<double>& Q_load, std::size_t stride, std::size_t a,
                         std::size_t p, std::size_t q, std::vector<double>& coefficients) {
    // R = W @ pinv(P.T @ W); coef = R @ Q.T
    // P.T @ W is (a × a). Invert via Gauss-Jordan (matches simple_simpls).
    std::vector<double> pw(a * a, 0.0);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < a; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += P_load[f * stride + i] * W[f * stride + j];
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
            for (std::size_t i = 0; i < a; ++i) s += W[f * stride + i] * inv[i * a + j];
            R[f * a + j] = s;
        }
    }
    // coef[p × q] = R @ Q.T
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t c = 0; c < q; ++c) {
            double s = 0.0;
            for (std::size_t k2 = 0; k2 < a; ++k2) s += R[f * a + k2] * Q_load[c * stride + k2];
            coefficients[f * q + c] = s;
        }
    }
}

// Coefficients (p x q) with the first a of the `stored` components of simple_simpls.
[[nodiscard]] n4m_status_t simpls_coefficients(const std::vector<double>& W,
                                               const std::vector<double>& P_load,
                                               const std::vector<double>& B,
                                               const std::vector<double>& Q_load, std::size_t p,
                                               std::size_t q, std::size_t stored, std::size_t a,
                                               std::vector<double>& coefficients) {
    coefficients.assign(p * q, 0.0);
    // R = W (P' W)^{-1}
    const auto wide = static_cast<std::int64_t>(stored), depth = static_cast<std::int64_t>(a);
    const auto features = static_cast<std::int64_t>(p);
    std::vector<double> pw(a * a, 0.0);
    n4m_status_t status = n4m_multiply_add(depth, depth, features, 1.0, {P_load.data(), 1, wide},
                                           {W.data(), wide, 1}, pw.data(), depth, N4M_WHOLE);
    if (status != N4M_OK) return status;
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
    status = n4m_multiply_add(features, depth, depth, 1.0, {W.data(), wide, 1},
                              {inv.data(), depth, 1}, R.data(), depth, N4M_WHOLE);
    if (status != N4M_OK) return status;
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t t = 0; t < q; ++t) {
            double s = 0.0;
            for (std::size_t c = 0; c < a; ++c) {
                s += R[f * a + c] * B[c] * Q_load[t * stored + c];
            }
            coefficients[f * q + t] = s;
        }
    }
    return N4M_OK;
}

// SIMPLS in centered space. Builds the regression
// coefficients (p × q) only — no scores returned. n_components is in
// [1, min(n-1, p)]. `path` receives the coefficients of every smaller number of
// components too.
template <bool LegacyDirection = false>
[[nodiscard]] n4m_status_t simple_simpls(Context& ctx,
                                       const std::vector<double>& xk,
                                       const std::vector<double>& yk,
                                       std::size_t n, std::size_t p, std::size_t q,
                                       std::size_t a,
                                       std::vector<double>& coefficients,
                                       std::vector<double>* weights_w = nullptr,
                                       std::int32_t* used = nullptr,
                                       std::vector<std::vector<double>>* path = nullptr) {
    coefficients.assign(p * q, 0.0);
    if (weights_w != nullptr) weights_w->assign(p * a, 0.0);
    // A component is computed only while the deflated cross-covariance is
    // above the rounding of X'Y, (n + a) eps ||X||_F ||Y||_F (the resolution
    // of the qualified PLS solvers); the remaining tests are on exact zeros or
    // relative to the quantity they guard, so the fit is scale-equivariant.
    const double resolution = static_cast<double>(n + a) * std::numeric_limits<double>::epsilon() *
                              std::sqrt(squared_norm(xk)) * std::sqrt(squared_norm(yk));
    const auto rows = static_cast<std::int64_t>(n), cols = static_cast<std::int64_t>(p);
    const auto outputs = static_cast<std::int64_t>(q);
    std::vector<double> covariance(p * q, 0.0);
    n4m_status_t product = n4m_multiply_add(cols, outputs, rows, 1.0, {xk.data(), 1, cols},
                                            {yk.data(), outputs, 1}, covariance.data(), outputs,
                                            N4M_WHOLE);
    if (product != N4M_OK) return product;
    std::vector<double> basis_v(p * a, 0.0);  // one component per row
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
        n4m_multiply_vector(xk.data(), rows, cols, cols, w.data(), t.data());
        const double t_norm = std::sqrt(squared_norm(t));
        if (!(t_norm > 0.0)) break;
        for (double& v : t) v /= t_norm;
        for (double& v : w) v /= t_norm;
        // x_loadings
        std::vector<double> p_load(p, 0.0);
        n4m_multiply_transposed_vector(xk.data(), rows, cols, cols, t.data(), p_load.data());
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
                proj += basis_v[prev * p + f] * v[f];
            }
            for (std::size_t f = 0; f < p; ++f) {
                v[f] -= basis_v[prev * p + f] * proj;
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
            basis_v[comp * p + f] = v[f];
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
    if (used != nullptr) *used = components_used(W, a);
    if (path != nullptr) {
        path->resize(a);
        for (std::size_t k = 1; k <= a; ++k) {
            product = simpls_coefficients(W, P_load, B, Q_load, p, q, a, k, (*path)[k - 1]);
            if (product != N4M_OK) return product;
        }
        coefficients = path->back();
        return N4M_OK;
    }
    return simpls_coefficients(W, P_load, B, Q_load, p, q, a, a, coefficients);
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
    const std::size_t classes = static_cast<std::size_t>(max_label) + 1;
    if (classes < 2) {
        ctx.set_error("sparse PLS-DA needs at least two classes");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const bool lda = cfg.sparse_pls_da_lda && cfg.sparse_simpls_legacy == 0;
    const bool binary_response = lda && classes == 2;
    const std::size_t q = binary_response ? 1 : classes;
    std::vector<double> Yv(n * q, 0.0);
    out.class_priors.assign(classes, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lbl = static_cast<std::size_t>(y_labels[i]);
        if (binary_response) {
            Yv[i] = static_cast<double>(lbl);
        } else {
            Yv[i * q + lbl] = 1.0;
        }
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

    // Sparse PLS on class indicators with kappa = 0.5, scale.x = TRUE,
    // and scale.y = FALSE. For the splsda LDA profile, use a single
    // 0/1 response in the binary case, as in the package. The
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
    std::vector<double> y1 = yc;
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

        if (lda && k == K) {
            for (std::size_t cls = 0; cls < classes; ++cls) {
                if (out.class_priors[cls] == 0.0) {
                    ctx.set_errorf("sparse PLS-DA LDA: class %llu has no labels",
                                   static_cast<unsigned long long>(cls));
                    return N4M_ERR_INVALID_ARGUMENT;
                }
            }
            if (m < K || n < classes + K) {
                ctx.set_error("sparse PLS-DA LDA requires K active columns and at least K "
                              "residual degrees of freedom");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            if (std::any_of(inner_model->unresolved_components.begin(),
                            inner_model->unresolved_components.end(),
                            [](double unresolved) { return unresolved != 0.0; })) {
                ctx.set_error("sparse PLS-DA LDA requires K resolved components");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            const auto& rotations = inner_model->rotations_r;
            std::vector<double> scores(n * K, 0.0);
            n4m::linalg::gemm(n4m::linalg::Trans_No, n4m::linalg::Trans_No, n, K, m,
                              1.0, xA.data(), m, rotations.data(), K, 0.0, scores.data(), K);
            PlsLdaHead head;
            status = fit_pls_lda_head(ctx, scores, y_labels, X.rows, ncomp,
                                      static_cast<std::int32_t>(classes), head);
            if (status != N4M_OK) return status;

            // Fold the sparse projection and LDA decision into the affine classifier state.
            out.coefficients.assign(p * classes, 0.0);
            for (std::size_t r = 0; r < m; ++r) {
                const std::size_t j = active_indices[r];
                for (std::size_t cls = 0; cls < classes; ++cls) {
                    double weight = 0.0;
                    for (std::size_t a = 0; a < K; ++a) {
                        weight += rotations[r * K + a] * head.inv_means[cls * K + a];
                    }
                    out.coefficients[j * classes + cls] = weight / x_scale[j];
                }
            }
            out.x_mean = std::move(x_mean);
            out.y_mean = std::move(head.constants);
            out.n_classes = static_cast<std::int32_t>(classes);
            ctx.clear_error();
            return N4M_OK;
        }

        std::fill(betahat.begin(), betahat.end(), 0.0);
        for (std::size_t r = 0; r < m; ++r) {
            const std::size_t j = active_indices[r];
            for (std::size_t t = 0; t < q; ++t) {
                betahat[j * q + t] =
                    inner_model->coefficients[r * q + t];
            }
        }

        if (cfg.sparse_pls_da_pls2) {
            // spls::spls(select="pls2") searches the next direction on the
            // residuals of the regression on the original active columns.
            y1 = yc;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t t = 0; t < q; ++t) {
                    double fitted = 0.0;
                    for (std::size_t j = 0; j < p; ++j) {
                        fitted += X_buf[i * p + j] * betahat[j * q + t];
                    }
                    y1[i * q + t] -= fitted;
                }
            }
            continue;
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

    if (lda) {
        ctx.set_error("sparse PLS-DA LDA selected no active columns");
        return N4M_ERR_INVALID_ARGUMENT;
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

// ---- Fused sparse PLS --------------------------------------------------

namespace {

n4m_status_t fit_simpls_with_group_shrinkage(Context& ctx,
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
    status = simple_simpls(ctx, X_buf, Y_buf, n, p, q, a, coefs, nullptr,
                           &out.n_components_used);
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

}  // namespace

n4m_status_t fit_fused_sparse_pls(Context& ctx,
                                   const Config& cfg,
                                   const n4m_matrix_view_t& X,
                                   const n4m_matrix_view_t& Y,
                                   double l1_lambda,
                                   double fusion_lambda,
                                   GroupSparsePlsResult& out) {
    std::vector<std::int32_t> trivial(static_cast<std::size_t>(X.cols), 0);
    n4m_status_t status = fit_simpls_with_group_shrinkage(ctx, cfg, X, Y, trivial,
                                                l1_lambda, out);
    if (status != N4M_OK) return status;
    // Smooth interior coefficients simultaneously on each pass.
    if (fusion_lambda > 0.0 && out.n_features > 2) {
        const std::size_t p = static_cast<std::size_t>(out.n_features);
        const std::size_t q = static_cast<std::size_t>(out.n_targets);
        const double mix = fusion_lambda / (1.0 + fusion_lambda);
        std::vector<double> next = out.coefficients;
        for (std::size_t iter = 0; iter < 4; ++iter) {
            for (std::size_t f = 1; f < p - 1; ++f) {
                for (std::size_t target = 0; target < q; ++target) {
                    const std::size_t i = f * q + target;
                    const double avg = 0.5 * (out.coefficients[i - q] + out.coefficients[i + q]);
                    next[i] = (1.0 - mix) * out.coefficients[i] + mix * avg;
                }
            }
            out.coefficients.swap(next);
        }
    }
    return N4M_OK;
}

// ---- CPPLS -------------------------------------------------------------

// First canonical weights a of the candidate scores Z (n x q) against Y (n x q);
// a is the least-norm solution when Z is rank deficient, zero when Z or Y is.
static n4m_status_t first_canonical_weights(std::vector<double> Z, std::vector<double> Y,
                                            std::size_t n, std::size_t q, std::vector<double>& a) {
    const std::size_t k = std::min(n, q);
    const auto rows = static_cast<std::int64_t>(n), cols = static_cast<std::int64_t>(q);
    const auto order = static_cast<std::int64_t>(k);
    std::vector<double> Uz(n * k), sz(k), Vz(k * q), Uy(n * k), sy(k), Vy(k * q);
    n4m_status_t st = n4m_svd_compact(Z.data(), rows, cols, Uz.data(), sz.data(), Vz.data());
    if (st == N4M_OK) st = n4m_svd_compact(Y.data(), rows, cols, Uy.data(), sy.data(), Vy.data());
    if (st != N4M_OK) return st;
    const double tol = std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(n, q));
    std::vector<double> cross(k * k, 0.0), U(k * k), s(k), V(k * k);
    for (std::size_t i = 0; i < k && sz[i] > tol * sz[0]; ++i) {
        for (std::size_t j = 0; j < k && sy[j] > tol * sy[0]; ++j) {
            for (std::size_t r = 0; r < n; ++r) cross[i * k + j] += Uz[r * k + i] * Uy[r * k + j];
        }
    }
    st = n4m_svd_compact(cross.data(), order, order, U.data(), s.data(), V.data());
    if (st != N4M_OK) return st;
    a.assign(q, 0.0);
    for (std::size_t i = 0; i < k && sz[i] > tol * sz[0]; ++i) {
        for (std::size_t c = 0; c < q; ++c) a[c] += U[i * k] * sz[0] / sz[i] * Vz[i * q + c];
    }
    return N4M_OK;
}

// Loading weights of R `pls:::RcalP` with lower = upper = gamma, for centred X
// and Yc. w stays zero when nothing is left to extract. The canonical step uses
// the targets Y.
static n4m_status_t cppls_powered_weights(const std::vector<double>& X,
                                          const std::vector<double>& Yc,
                                          const std::vector<double>& Y,
                                          std::size_t n, std::size_t p, std::size_t q,
                                          double gamma, std::vector<double>& w) {
    std::vector<double> S(p, 0.0), C(p * q, 0.0), sy(q, 0.0), a(q, 1.0);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < q; ++c) sy[c] += Yc[r * q + c] * Yc[r * q + c];
        for (std::size_t f = 0; f < p; ++f) {
            const double x = X[r * p + f];
            S[f] += x * x;
            for (std::size_t c = 0; c < q; ++c) C[f * q + c] += x * Yc[r * q + c];
        }
    }
    for (std::size_t f = 0; f < p; ++f) {
        S[f] = std::sqrt(S[f]);
        for (std::size_t c = 0; c < q; ++c) {
            const double scale = S[f] * std::sqrt(sy[c]);
            C[f * q + c] = scale > 0.0 ? C[f * q + c] / scale : 0.0;
        }
    }
    const double max_s = *std::max_element(S.begin(), S.end());
    double max_c = 0.0;
    for (double v : C) max_c = std::max(max_c, std::fabs(v));
    if (max_s == 0.0 || max_c == 0.0) return N4M_OK;
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t c = 0; c < q; ++c) {
            double& v = C[f * q + c];
            if (gamma == 0.0) {  // only the largest standard deviation
                v = S[f] == max_s ? 1.0 : 0.0;
            } else if (gamma == 1.0) {  // only the largest correlation
                v = std::fabs(v) == max_c ? 1.0 : 0.0;
            } else {
                v = std::copysign(std::pow(std::fabs(v) / max_c, gamma / (1.0 - gamma)), v) *
                    std::pow(S[f] / max_s, (1.0 - gamma) / gamma);
            }
        }
    }
    if (q > 1 && gamma != 0.0 && gamma != 1.0) {
        std::vector<double> Z(n * q, 0.0);
        linalg::gemm(linalg::Trans_No, linalg::Trans_No, n, q, p, 1.0, X.data(), p, C.data(), q,
                     0.0, Z.data(), q);
        const n4m_status_t status = first_canonical_weights(std::move(Z), Y, n, q, a);
        if (status != N4M_OK) return status;
    }
    for (std::size_t f = 0; f < p; ++f) {
        for (std::size_t c = 0; c < q; ++c) w[f] += C[f * q + c] * a[c];
    }
    return N4M_OK;
}

// Canonical Powered PLS (Indahl, Liland & Næs 2009) — R `pls::cppls` with
// `lower = upper = gamma`. One target at gamma = 0.5 is NIPALS PLS1. Operates on
// already-centered X/Y and produces (p × q) regression coefficients in centered
// space. y_canonical holds the targets of the canonical step: centered in the
// published method, as given in R.
static n4m_status_t cppls_nipals_pls1(std::vector<double> xk,
                       const std::vector<double>& yk_orig,
                       const std::vector<double>& y_canonical,
                       const std::vector<double>& x_mean,
                       const std::vector<double>& y_mean,
                       double gamma,
                       std::size_t n, std::size_t p, std::size_t q,
                       std::size_t a,
                       std::vector<double>& coefficients, std::int32_t& used) {
    coefficients.assign(p * q, 0.0);
    if (a == 0 || n == 0 || p == 0 || q == 0) return N4M_OK;

    // R `pls::cppls.fit`: Yprim is the primary response and is **not**
    // deflated; only X is deflated each iteration. q-loadings are
    // therefore computed against the original (centered) Yprim.
    std::vector<double> W(p * a, 0.0);
    std::vector<double> P_load(p * a, 0.0);
    std::vector<double> Q_load(q * a, 0.0);

    // A power of the correlation would amplify the rounding residue of a column
    // that is constant or fully deflated: such a column is set to zero.
    const auto absolute_sum = [&](std::size_t f) {
        double s = 0.0;
        for (std::size_t r = 0; r < n; ++r) s += std::fabs(xk[r * p + f]);
        return s;
    };
    const bool powered = q > 1 || gamma != 0.5;
    std::vector<double> spent(powered ? p : 0);
    for (std::size_t f = 0; f < spent.size(); ++f) {
        const double rounding = std::numeric_limits<double>::epsilon() * static_cast<double>(n * n);
        spent[f] = std::max(1e-12 * absolute_sum(f), rounding * std::fabs(x_mean[f]));
    }

    // The powered weights have no unit.
    const double floor =
        powered ? kEps : covariance_rounding(xk, x_mean, {}, yk_orig, y_mean, {}, n + a);
    const double score_floor = rounding_error(xk, x_mean, {}, n + a);

    for (std::size_t comp = 0; comp < a; ++comp) {
        // w = (deflated X)^T Y, then normalise.
        std::vector<double> w(p, 0.0);
        if (powered) {
            for (std::size_t f = 0; f < p; ++f) {
                if (absolute_sum(f) > spent[f]) continue;
                for (std::size_t r = 0; r < n; ++r) xk[r * p + f] = 0.0;
            }
            const n4m_status_t status =
                cppls_powered_weights(xk, yk_orig, y_canonical, n, p, q, gamma, w);
            if (status != N4M_OK) return status;
        } else {
            for (std::size_t f = 0; f < p; ++f) {
                double s = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    s += xk[r * p + f] * yk_orig[r];
                }
                w[f] = s;
            }
        }
        const double w_norm = std::sqrt(squared_norm(w));
        if (!(w_norm > floor)) break;
        for (double& v : w) v /= w_norm;

        // t = X w
        std::vector<double> t(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += xk[r * p + f] * w[f];
            t[r] = s;
        }
        const double tsq = squared_norm(t);
        if (!(std::sqrt(tsq) > score_floor)) break;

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

    used = components_used(W, a);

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
    return N4M_OK;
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
    const std::vector<double> Y_raw = Y_buf;
    column_means(Y_buf, n, q, out.y_mean);
    subtract_means(Y_buf, n, q, out.y_mean);

    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::vector<double> coefs;

    // The default solver is CPPLS as in R `pls::cppls(lower = upper = gamma)`.
    // Opt-in `cfg.solver = N4M_SOLVER_SIMPLS` selects the legacy
    // "column σ^γ rescale + SIMPLS" recipe.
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
        status = simple_simpls(ctx, X_scaled, Y_buf, n, p, q, a, coefs, nullptr,
                               &out.n_components_used);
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
        status = cppls_nipals_pls1(X_buf, Y_buf, cfg.cppls_responses_as_given ? Y_raw : Y_buf,
                                   out.x_mean, out.y_mean, gamma, n, p, q, a, coefs,
                                   out.n_components_used);
        if (status != N4M_OK) {
            ctx.set_error("CPPLS: the canonical correlation step failed");
            return status;
        }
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
                               WeightedPlsResult& out,
                               std::int64_t ddof, bool weighted_mean_scale) {
    out = WeightedPlsResult{};
    if (sample_weights.size() != static_cast<std::size_t>(X.rows)) {
        ctx.set_error("sample_weights length must equal X.rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::int64_t nonzero = 0;
    for (double w : sample_weights) {
        if (w < 0.0 || !std::isfinite(w)) {
            ctx.set_error("sample weights must be nonnegative and finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        nonzero += w > 0.0 ? 1 : 0;
    }
    const bool scale = cfg.scale_x != 0 || cfg.scale_y != 0;
    if (nonzero == 0 || (scale && nonzero <= ddof)) {
        ctx.set_error("weighted PLS: too few positive sample weights for ddof");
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

    // Weighted PLS: centre with the weighted means (center_* flags), scale
    // with the weighted standard deviations (scale_* flags), multiply each
    // row by sqrt(w) and fit PLS to that design with no further centring.
    // Predictions are y_mean + (x - x_mean) B. At full rank this is weighted
    // least squares, and unit weights give the PLS regression model.
    std::vector<double> x_scale, y_scale;
    const double correction = scale ? static_cast<double>(nonzero) /
        static_cast<double>(nonzero - ddof) : 1.0;
    center_scale_columns(X_buf, n, p, sample_weights.data(), cfg.center_x != 0,
                         cfg.scale_x != 0, out.x_mean, x_scale, correction, weighted_mean_scale);
    center_scale_columns(Y_buf, n, q, sample_weights.data(), cfg.center_y != 0,
                         cfg.scale_y != 0, out.y_mean, y_scale, correction, weighted_mean_scale);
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
        status = simple_simpls(ctx, X_buf, Y_buf, n, p, q, a, coefs, nullptr,
                               &out.n_components_used);
    } else {
        status = simple_nipals(ctx, X_buf, Y_buf, n, p, q, a, coefs, nullptr, 0.0,
                               &out.n_components_used);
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

// PRM has one response, so SIMPLS and PLS1 span the same ordered score
// directions. Deflate the weighted residuals explicitly: projecting X'y
// repeatedly loses the small directions on collinear spectra. The caller
// rebuilds both working arrays from the calibration data after each step.
void prm_pls1(std::vector<double>& x,
              std::vector<double>& y,
              std::size_t n, std::size_t p, std::size_t a,
              std::vector<double>& coef,
              std::vector<double>& scores,
              std::vector<double>& gamma, double covariance_floor) {
    coef.assign(p, 0.0);
    scores.assign(n * a, 0.0);
    gamma.assign(a, 0.0);
    std::vector<double> rotation(p * a), loading(p * a), w(p);
    for (std::size_t j = 0; j < a; ++j) {
        std::fill(w.begin(), w.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t f = 0; f < p; ++f)
                w[f] += x[i * p + f] * y[i];
        if (!(std::sqrt(squared_norm(w)) > covariance_floor)) break;
        double norm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double t = 0.0;
            for (std::size_t f = 0; f < p; ++f) t += x[i * p + f] * w[f];
            scores[i * a + j] = t;
            norm2 += t * t;
        }
        const double norm = std::sqrt(norm2);
        if (!(norm > 0.0)) break;
        // Express the new score in the original weighted predictor basis:
        // r_j = (w_j - R_previous P_previous' w_j) / ||X_residual w_j||.
        double* r = rotation.data() + j * p;
        std::copy(w.begin(), w.end(), r);
        for (std::size_t k = 0; k < j; ++k) {
            double projection = 0.0;
            for (std::size_t f = 0; f < p; ++f)
                projection += loading[k * p + f] * w[f];
            for (std::size_t f = 0; f < p; ++f)
                r[f] -= rotation[k * p + f] * projection;
        }
        for (std::size_t i = 0; i < n; ++i) {
            double& t = scores[i * a + j];
            t /= norm;
            gamma[j] += t * y[i];
            for (std::size_t f = 0; f < p; ++f)
                loading[j * p + f] += x[i * p + f] * t;
        }
        for (std::size_t f = 0; f < p; ++f) {
            r[f] /= norm;
            coef[f] += r[f] * gamma[j];
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double t = scores[i * a + j];
            y[i] -= t * gamma[j];
            for (std::size_t f = 0; f < p; ++f)
                x[i * p + f] -= t * loading[j * p + f];
        }
    }
}

// L1 (spatial) median: moves `centre` to the point with the least sum of
// distances to the n rows of `data`. Weiszfeld steps, with the correction of
// Vardi and Zhang (2000) for rows equal to the centre. The secant length makes
// them longer, because spectra close to a line need thousands of plain steps;
// when the sum of distances grows, the plain step is taken instead. The
// tolerance is relative to the median distance, so the unit has no effect.
void l1_median(const std::vector<double>& data, std::size_t n, std::size_t p,
               std::vector<double>& centre) {
    std::vector<double> distance(n), pull(p, 0.0), last_pull(p), move(p, 0.0), plain;
    double least = std::numeric_limits<double>::infinity();
    for (int iteration = 0; iteration < 1000; ++iteration) {
        double total = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) {
                const double d = data[r * p + f] - centre[f];
                s += d * d;
            }
            total += distance[r] = std::sqrt(s);
        }
        if (total > least && !plain.empty()) {
            centre.swap(plain);
            plain.clear();
            std::fill(move.begin(), move.end(), 0.0);
            continue;
        }
        least = total;
        // Zero when half of the rows equal the centre, which is then the median.
        const double tolerance = 1e-12 * r_median(distance);
        if (!(tolerance > 0.0)) return;
        pull.swap(last_pull);
        std::fill(pull.begin(), pull.end(), 0.0);
        double weight = 0.0, equal_rows = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            if (distance[r] <= tolerance) {
                ++equal_rows;
                continue;
            }
            weight += 1.0 / distance[r];
            for (std::size_t f = 0; f < p; ++f)
                pull[f] += (data[r * p + f] - centre[f]) / distance[r];
        }
        const double force = std::sqrt(squared_norm(pull));
        if (force <= equal_rows) return;
        const double weiszfeld = (1.0 - equal_rows / force) / weight;
        double curvature = 0.0;
        for (std::size_t f = 0; f < p; ++f) curvature += move[f] * (last_pull[f] - pull[f]);
        const double step =
            curvature > 0.0 ? std::max(weiszfeld, squared_norm(move) / curvature) : weiszfeld;
        plain = centre;
        for (std::size_t f = 0; f < p; ++f) {
            plain[f] += weiszfeld * pull[f];
            move[f] = step * pull[f];
            centre[f] += move[f];
        }
        if (step * force <= tolerance) return;
    }
}

// Partial Robust M-regression (Serneels et al. 2005, Chemom. Intell. Lab.
// Syst. 79:55-64). The spectra and the scores are centred by their L1 median,
// as in the paper and in R `chemometrics::prm(..., opt='l1m', usesvd=FALSE)`,
// or by the median of each column (cfg.prm_column_median, opt='median'). In
// `dt <- T - mt` R repeats the medians mt in column-major order instead of one
// per column, so its fit depends on the row order; cfg.prm_recycled_medians
// copies it. Univariate y only.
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
    // chemometrics counts from 1, so a limit of 1 stops before the first fit.
    const std::int32_t cap_iter = max_outer_iter > 0 ? max_outer_iter : 30;
    if (cap_iter < 2) {
        ctx.set_error("partial robust M-regression needs max_irls_iter >= 2: with 1 it makes no fit");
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
    auto mad = [n](std::vector<double> values, double median) {
        for (double& value : values) value = std::fabs(value - median);
        return detail::guarded_scale(1.4826 * r_median(std::move(values)), median, n);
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
    if (cfg.center_x != 0 && !cfg.prm_column_median) {
        std::vector<double> shift(p, 0.0);
        l1_median(Xmc, n, p, shift);
        subtract_means(Xmc, n, p, shift);
        for (std::size_t f = 0; f < p; ++f) mx[f] += sx[f] * shift[f];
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
    double ngamma = 1e5;
    double diff = 1.0;
    std::int32_t loops = 1;
    while (diff > 0.01 && loops < cap_iter) {
        const double ngammaold = ngamma;
        prm_pls1(Xw, yw, n, p, a, coef, U, gamma,
                 covariance_rounding(Xw, mx, sx, yw, {my}, {sy}, n + a));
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
        // mt := median of the scores
        for (std::size_t k = 0; k < a; ++k) {
            for (std::size_t r = 0; r < n; ++r) column[r] = T_scores[r * a + k];
            mt[k] = r_median(column);
        }
        if (!cfg.prm_column_median) l1_median(T_scores, n, a, mt);
        // dt := T - mt; the recycling of R is dt[i, j] = T[i, j] - mt[(i + j*n) mod a].
        // Then wt = sqrt(sum(dt^2, axis=1)).
        for (std::size_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (std::size_t k = 0; k < a; ++k) {
                const double median = mt[cfg.prm_recycled_medians ? (r + k * n) % a : k];
                const double d = T_scores[r * a + k] - median;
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
    out.y_scale.assign(1, sy);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = 1;
    out.n_components = static_cast<std::int32_t>(a);
    out.n_components_used = components_used(U, a);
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
        double mad = r_median(residual_norms);
        if (!(mad > 1e-12 * std::sqrt(squared_norm(Y_buf) / static_cast<double>(n)))) mad = 1.0;
        const double scale = 1.4826 * mad;
        double change = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            const double u = residual_norms[r] / (scale * huber_k);
            const double next = cfg.tukey_bisquare
                ? (u < 1.0 ? (1.0 - u * u) * (1.0 - u * u) : 0.0)
                : (u <= 1.0 ? 1.0 : 1.0 / std::max(u, kEps));
            change = std::max(change, std::abs(next - weights[r]));
            weights[r] = next;
        }
        if (cfg.weight_tol > 0.0 && change <= cfg.weight_tol) break;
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
    // Default: Partial Robust M-regression (Serneels et al. 2005).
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
                            WeightedPlsResult& out,
                            std::vector<std::vector<double>>* prefixes,
                            RowReduction* shared) {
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
    // With fewer rows than predictors, write X = R'Q'. The penalty is the same in
    // every direction and the weights stay in the span of the rows of X, so the fit
    // of the n columns of R' has the coefficients b, and Qb are those of X.
    const std::size_t width = ridge_lambda > 0.0 && p > n ? n : p;
    RowReduction own;
    auto& [qr, tau] = shared != nullptr ? *shared : own;
    if (width < p && qr.empty()) {
        qr.resize(p * n);
        tau.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) qr[f * n + i] = X_buf[i * p + f];
        }
        status = n4m_householder_qr(qr.data(), static_cast<std::int64_t>(p),
                                    static_cast<std::int64_t>(n), tau.data());
        if (status != N4M_OK) return status;
    }
    if (width < p) {
        X_buf.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c <= i; ++c) X_buf[i * n + c] = qr[c * n + i];
        }
    }
    const std::size_t rows = ridge_lambda > 0.0 ? n + width : n;
    if (ridge_lambda > 0.0) {
        X_buf.resize(rows * width, 0.0);
        Y_buf.resize(rows * q, 0.0);
        const double aug = std::sqrt(ridge_lambda);
        for (std::size_t f = 0; f < width; ++f) X_buf[(n + f) * width + f] = aug;
    }
    std::vector<double> coefs;
    if (cfg.solver == N4M_SOLVER_SIMPLS) {
        status = simple_simpls(ctx, X_buf, Y_buf, rows, width, q, a, coefs, nullptr,
                               &out.n_components_used);
    } else {
        // Once the fit equals the ridge solution, X'Y holds only rounding errors. A
        // component taken from them can spoil the coefficients.
        const double floor = std::numeric_limits<double>::epsilon() *
                             std::sqrt(squared_norm(X_buf)) * std::sqrt(squared_norm(Y_buf));
        status = simple_nipals(ctx, X_buf, Y_buf, rows, width, q, a, coefs, prefixes, floor,
                               &out.n_components_used);
    }
    if (status != N4M_OK) return status;
    std::vector<std::vector<double>*> fitted{&coefs};
    if (prefixes != nullptr) {
        for (auto& prefix : *prefixes) fitted.push_back(&prefix);
    }
    if (width < p) {
        // Q times every fit, side by side.
        const std::size_t count = fitted.size() * q;
        std::vector<double> all(p * count, 0.0), reflector(p), dot(count);
        for (std::size_t c = 0; c < count; ++c) {
            for (std::size_t f = 0; f < n; ++f) all[f * count + c] = (*fitted[c / q])[f * q + c % q];
        }
        for (std::size_t k = n; k-- > 0;) {
            reflector[k] = 1.0;
            for (std::size_t f = k + 1; f < p; ++f) reflector[f] = qr[f * n + k];
            const auto below = static_cast<std::int64_t>(p - k);
            const auto columns = static_cast<std::int64_t>(count);
            n4m_multiply_transposed_vector(all.data() + k * count, below, columns, columns,
                                           reflector.data() + k, dot.data());
            for (double& value : dot) value *= tau[k];
            for (std::size_t f = k; f < p; ++f) {
                for (std::size_t c = 0; c < count; ++c) all[f * count + c] -= dot[c] * reflector[f];
            }
        }
        for (std::size_t m = 0; m < fitted.size(); ++m) {
            fitted[m]->resize(p * q);
            for (std::size_t f = 0; f < p; ++f) {
                for (std::size_t t = 0; t < q; ++t) {
                    (*fitted[m])[f * q + t] = all[f * count + m * q + t];
                }
            }
        }
    }
    for (std::vector<double>* b : fitted) unscale_coefficients(*b, p, q, x_scale, y_scale);
    out.coefficients = std::move(coefs);
    out.n_features = static_cast<std::int32_t>(p);
    out.n_targets = static_cast<std::int32_t>(q);
    out.n_components = static_cast<std::int32_t>(a);
    ctx.clear_error();
    return N4M_OK;
}

// ---- Continuum regression ---------------------------------------------

namespace {

// Work in the orthogonal complement of B = diag(e) Z, not in the complement
// of Z. Each Householder step removes one score constraint. SVD of diag(s) Q
// keeps the small projected eigenvalues without forming a second Gram matrix.
n4m_status_t continuum_projection(const std::vector<double>& e, const std::vector<double>& Z,
                                  std::size_t k, std::vector<double>& lambda,
                                  std::vector<double>& basis) {
    const std::size_t m = e.size(), r = m - k;
    lambda = e;
    if (k == 0) return N4M_OK;
    std::vector<double> Q(m * m, 0.0), h(m);
    for (std::size_t i = 0; i < m; ++i) Q[i * m + i] = 1.0;
    for (std::size_t c = 0; c < k; ++c) {
        double norm = 0.0;
        for (std::size_t j = c; j < m; ++j) {
            h[j] = 0.0;
            for (std::size_t i = 0; i < m; ++i) h[j] += Q[i * m + j] * e[i] * Z[i * k + c];
            norm = std::hypot(norm, h[j]);
        }
        if (!(norm > 0.0)) return N4M_ERR_NUMERICAL_FAILURE;
        for (std::size_t j = c; j < m; ++j) h[j] /= norm;
        h[c] += std::copysign(1.0, h[c]);
        for (std::size_t i = 0; i < m; ++i) {
            double dot = 0.0;
            for (std::size_t j = c; j < m; ++j) dot += Q[i * m + j] * h[j];
            dot /= std::fabs(h[c]);
            for (std::size_t j = c + 1; j < m; ++j) Q[i * m + j] -= dot * h[j];
        }
    }
    std::vector<double> work(m * r), U(m * r), Vt(r * r);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < r; ++j) work[i * r + j] = std::sqrt(e[i]) * Q[i * m + k + j];
    }
    lambda.resize(r);
    const auto status = n4m_svd_compact(work.data(), static_cast<std::int64_t>(m),
                                       static_cast<std::int64_t>(r), U.data(), lambda.data(),
                                       Vt.data());
    if (status != N4M_OK) return status;
    basis.assign(m * r, 0.0);
    for (std::size_t j = 0; j < r; ++j) {
        lambda[j] *= lambda[j];
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t l = 0; l < r; ++l) {
                basis[i * r + j] += Q[i * m + k + l] * Vt[j * r + l];
            }
        }
    }
    return N4M_OK;
}

// In projected eigen-coordinates, u_i = b_i / (rho - p_i), with
// p_i = (1 - 1/gamma) lambda_i. The secular equation is
// F = sum (rho - lambda_i) u_i^2 = 0. Keep distances relative to a
// nearby pole so roots very close to a pole still yield accurate weights.
struct ContinuumSearch {
    const std::vector<double>& lambda;
    const std::vector<double>& b;
    double gamma;
    std::vector<double> best;
    double maximum = -std::numeric_limits<double>::infinity();

    double gap(std::size_t i, double anchor, double offset) const {
        if (gamma < 1.0) return gamma * offset + (1.0 - gamma) * lambda[i];
        return offset + ((gamma - 1.0) / gamma) * (anchor - lambda[i]);
    }

    double secular(double anchor, double offset, bool derivative) const {
        double value = 0.0;
        for (std::size_t i = 0; i < b.size(); ++i) {
            if (b[i] == 0.0) continue;
            const double g = gap(i, anchor, offset), u = b[i] / g;
            if (gamma < 1.0) {
                value += u * u * (offset - lambda[i]);
                continue;
            }
            value += u * u * (derivative ? 2.0 * (lambda[i] / gamma) / g - 1.0
                                         : g - lambda[i] / gamma);
        }
        return value;
    }

    void consider(double anchor, double offset, bool singular = false) {
        std::vector<double> u(b.size());
        double norm = 0.0, variance = 0.0, covariance = 0.0;
        std::size_t free = b.size();
        for (std::size_t i = 0; i < b.size(); ++i) {
            if (singular && lambda[i] == anchor) {
                if (b[i] != 0.0) return;
                free = i;
                continue;
            }
            if (b[i] == 0.0) continue;
            u[i] = b[i] / gap(i, anchor, offset);
            norm += u[i] * u[i];
            variance += lambda[i] * u[i] * u[i];
            covariance += b[i] * u[i];
        }
        if (singular) {
            // At a removable pole add the null-space component needed for
            // rho = u'Eu / u'u. Any unit vector in this eigenspace works.
            const double extra = ((anchor * norm - variance) * gamma / anchor) - norm;
            if (extra < 0.0) return;
            u[free] = std::sqrt(extra);
            variance += anchor * extra;
            norm += extra;
        }
        if (!(norm > 0.0 && variance > 0.0 && covariance > 0.0)) return;
        const double objective = 2.0 * std::log(covariance / std::sqrt(norm)) +
                                 (gamma - 1.0) * std::log(variance / norm);
        if (objective > maximum) {
            maximum = objective;
            for (double& value : u) value /= std::sqrt(norm);
            best = std::move(u);
        }
    }

    double bisect(double anchor, double lo, double hi, bool increasing,
                  bool derivative = false) const {
        for (;;) {
            const double mid = lo + (hi - lo) * 0.5;
            if (mid == lo || mid == hi) return mid;
            const double value = secular(anchor, mid, derivative);
            if (value == 0.0) return mid;
            if ((value < 0.0) == increasing) lo = mid;
            else hi = mid;
        }
    }

    void positive_poles() {
        // F tends to -infinity on both sides of each active pole. Every
        // critical point between poles is a strict maximum: with T_j =
        // sum b_i^2/(rho-p_i)^j, F'=0 gives 2 rho T3=(gamma+1) T2.
        // T4 T2 >= T3^2 then gives F'' < 0 for gamma > 1. Split at
        // that unique maximum, including a possible double root.
        double left = 0.0;
        for (std::size_t i = b.size(); i-- > 0;) {
            const double right = lambda[i];
            if (b[i] == 0.0) {
                consider(right, 0.0, true);
                continue;
            }
            if (left > 0.0 && right > left) {
                const double width = (right - left) * ((gamma - 1.0) / gamma);
                const double peak = bisect(left, 0.0, width, false, true);
                if (secular(left, peak, false) >= 0.0) {
                    consider(left, bisect(left, 0.0, peak, true));
                    consider(right, bisect(right, peak - width, 0.0, false));
                }
            }
            left = right;
        }
        // Below the smallest active pole all summands are negative.
        // Beyond the last pole F changes sign once, by rho=lambda_max.
        if (left > 0.0) consider(left, bisect(left, 0.0, left / gamma, true));
    }

    void ridge_interval(double lo, double hi) {
        // For 0 < gamma < 1 use gamma times the pole distance.
        // All finite poles are negative but
        // there can be several positive roots. Bound F' term by term: its sole turning
        // point is a minimum at (1 + 2/gamma) lambda_i.
        double lower = 0.0, upper = 0.0;
        for (std::size_t i = 0; i < b.size(); ++i) {
            const auto term = [&](double rho) {
                const double g = gap(i, 0.0, rho), u = b[i] / g;
                return u * u * (2.0 * lambda[i] / g - 1.0);
            };
            const double a = term(lo), c = term(hi);
            const double turn = lambda[i] + 2.0 * (lambda[i] / gamma);
            lower += lo < turn && turn < hi ? term(turn) : std::min(a, c);
            upper += std::max(a, c);
        }
        const double mid = lo + (hi - lo) * 0.5;
        if (lower >= 0.0 || upper <= 0.0 || mid == lo || mid == hi) {
            const double a = secular(0.0, lo, false), c = secular(0.0, hi, false);
            if (a == 0.0 || c == 0.0 || (a < 0.0) != (c < 0.0)) {
                consider(0.0, bisect(0.0, lo, hi, a <= 0.0));
            } else if (lower < 0.0 && upper > 0.0) {
                consider(0.0, mid);
            }
            return;
        }
        // Exclude intervals which cannot reach zero by the mean value theorem.
        if (std::fabs(secular(0.0, mid, false)) > (hi - lo) * std::max(-lower, upper)) return;
        ridge_interval(lo, mid);
        ridge_interval(mid, hi);
    }
};

// Preserve the old binary64 direction if Newton already found the
// maximizing branch. A failed Newton iteration supplies no candidate.
n4m_status_t maximize_continuum(const std::vector<double>& e, const std::vector<double>& d,
                                const std::vector<double>& Z, std::size_t k, double gamma,
                                bool have_newton, double& rho, std::vector<double>& z) {
    std::vector<double> lambda, basis;
    const auto status = continuum_projection(e, Z, k, lambda, basis);
    if (status != N4M_OK) return status;
    const std::size_t r = lambda.size();
    std::vector<double> b(r, 0.0);
    if (k == 0) b = d;
    else {
        for (std::size_t i = 0; i < e.size(); ++i) {
            for (std::size_t j = 0; j < r; ++j) b[j] += basis[i * r + j] * d[i];
        }
    }
    double norm = 0.0, total = 0.0;
    for (double v : b) norm = std::hypot(norm, v);
    for (double v : d) total = std::hypot(total, v);
    if (norm == 0.0 || (!have_newton && norm <= 1e-10 * total)) {
        z.clear();
        return N4M_OK;
    }
    const double scale = lambda.front();
    for (double& v : lambda) v /= scale;
    for (double& v : b) v /= norm;
    ContinuumSearch search{lambda, b, gamma, {}};
    // OLS has a single direction. Keep it outside the secular evaluator
    // so optimizing compilers cannot hoist a pole division by gamma.
    if (gamma == 0.0) {
        search.best = b;
        double squared = 0.0;
        for (std::size_t i = 0; i < r; ++i) {
            search.best[i] /= lambda[i];
            squared += search.best[i] * search.best[i];
        }
        const double length = std::sqrt(squared);
        for (double& value : search.best) value /= length;
    } else if (gamma > 1.0) search.positive_poles();
    else if (gamma < 1.0) search.ridge_interval(lambda.back(), lambda.front());
    else search.best = b;
    if (search.best.empty()) return N4M_ERR_NUMERICAL_FAILURE;
    std::vector<double> candidate(e.size(), 0.0);
    if (k == 0) candidate = search.best;
    else {
        for (std::size_t i = 0; i < e.size(); ++i) {
            for (std::size_t j = 0; j < r; ++j) candidate[i] += basis[i * r + j] * search.best[j];
        }
    }
    if (have_newton) {
        double distance = 0.0;
        for (std::size_t i = 0; i < e.size(); ++i) {
            distance = std::max(distance, std::fabs(candidate[i] - z[i]));
        }
        const double roundoff = 128.0 * std::numeric_limits<double>::epsilon();
        if (distance <= roundoff * static_cast<double>(e.size())) return N4M_OK;
    }
    z = std::move(candidate);
    rho = 0.0;
    for (std::size_t i = 0; i < e.size(); ++i) rho += e[i] * z[i] * z[i];
    return N4M_OK;
}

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
                                                    WeightedPlsResult& out,
                                                    ContinuumRootStop root_stop,
                                                    std::vector<double>* directions,
                                                    std::vector<std::int32_t>* direction_counts) {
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
    if (directions) directions->clear();
    if (direction_counts) direction_counts->assign(q, 0);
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
    const bool tolerance_stop = root_stop == ContinuumRootStop::tolerance;
    const std::size_t a = std::min(requested, m);
    // Retain the compact eigenbasis coordinates only for diagnostics.
    std::vector<std::vector<double>> bases(directions ? q : 0);
    std::size_t fitted = 0;
    for (std::size_t target = 0; target < q; ++target) {
        // d = V'X'y = diag(sv) U'y.
        std::vector<double> d(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double s = 0.0;
            for (std::size_t r = 0; r < n; ++r) s += U[r * kmin + i] * Y_buf[r * q + target];
            d[i] = sv[i] * s;
        }
        // A zero cross-product has no identifiable direction or root.
        if (std::all_of(d.begin(), d.end(), [](double v) { return v == 0.0; })) {
            continue;
        }
        std::vector<double> Z;  // m x k, row-major, grown column by column
        std::size_t k = 0;
        double rho = e[0];
        std::vector<double> z;
        while (k < a) {
            if (!cfg.continuum_newton_root && gam == 0.0 && k > 0) break;
            // Newton on f(rho) from the previous root (the largest eigenvalue
            // first), as JICO's nleqslv(method = "Newton"), run to rounding.
            bool converged = false;
            for (int iter = 0; iter < 150; ++iter) {
                const double f = stone_brooks_residual(e, d, Z, k, gam, rho);
                if (f == 0.0 || (tolerance_stop && std::fabs(f) <= 1e-8)) {
                    converged = true;
                    break;
                }
                const double perturbation = tolerance_stop
                    ? std::sqrt(std::numeric_limits<double>::epsilon()) * (1.0 + std::fabs(rho))
                    : 1e-7 * std::max(std::fabs(rho), 1.0);
                const double next = rho + perturbation;
                const double h = tolerance_stop ? next - rho : perturbation;
                const double slope =
                    (stone_brooks_residual(e, d, Z, k, gam, next) - f) / h;
                if (!(slope != 0.0) || !std::isfinite(slope)) break;
                const double step = f / slope;
                const double previous = rho;
                rho -= step;
                if (tolerance_stop ? std::fabs(rho - previous) <= 1e-8 * std::max(std::fabs(rho), 1.0)
                         : std::fabs(step) <= 1e-14 * std::fabs(rho)) {
                    converged = true;
                    break;
                }
            }
            if (tolerance_stop && (!converged ||
                std::fabs(stone_brooks_residual(e, d, Z, k, gam, rho)) > 1e-8)) {
                converged = false;
                // A failed undamped Newton solve near a pole has no valid
                // last iterate. The Rayleigh quotient lies in [0, e_max],
                // so the residual has opposite signs at those endpoints.
                // Bisect and require a small residual even at a narrow pole.
                double low = 0.0, high = e.front();
                for (int iter = 0; iter < 100; ++iter) {
                    rho = low + 0.5 * (high - low);
                    const double f = stone_brooks_residual(e, d, Z, k, gam, rho);
                    if (std::fabs(f) <= 8.0 * std::numeric_limits<double>::epsilon() * rho) {
                        converged = true;
                        break;
                    }
                    if (rho == low || rho == high) {
                        converged = std::fabs(f) <= 1e-8;
                        break;
                    }
                    if (f > 0.0) low = rho;
                    else high = rho;
                }
            }
            converged = converged && std::isfinite(rho);
            if (!converged && cfg.continuum_newton_root) {
                ctx.set_errorf("continuum regression: the Stone-Brooks root of component "
                               "%llu did not converge",
                               static_cast<unsigned long long>(k + 1));
                return N4M_ERR_CONVERGENCE_FAILED;
            }
            const double kept = converged ? stone_brooks_direction(e, d, Z, k, gam, rho, z) : 0.0;
            const bool identified = kept > (cfg.normalize_nonzero_direction ? 0.0 : 1e-10);
            if (cfg.continuum_newton_root) {
                if (!identified) break;
            } else {
                // A singular Newton system alone cannot establish exhaustion.
                status = maximize_continuum(e, d, Z, k, gam, identified, rho, z);
                if (status != N4M_OK) {
                    ctx.set_error("continuum regression: projected secular solve failed");
                    return status;
                }
                if (z.empty()) break;
            }
            std::vector<double> grown(m * (k + 1), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t c = 0; c < k; ++c) grown[i * (k + 1) + c] = Z[i * k + c];
                grown[i * (k + 1) + k] = z[i];
            }
            Z = std::move(grown);
            ++k;
        }
        fitted = std::max(fitted, k);
        if (direction_counts) (*direction_counts)[target] = static_cast<std::int32_t>(k);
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
        std::size_t solve_count = k;
        for (std::size_t c = 0; c < solve_count; ++c) {
            for (std::size_t b = 0; b <= c; ++b) {
                double sum = G[c * k + b];
                for (std::size_t j = 0; j < b; ++j) sum -= G[c * k + j] * G[b * k + j];
                if (c == b) {
                    if (!(sum > 0.0)) {
                        // At alpha zero the first score spans the entire OLS
                        // projection. JICO can normalize roundoff into duplicate
                        // columns. Keep them for diagnostics, but solve only on
                        // the identifiable score if their Gram loses rank.
                        if (cfg.continuum_newton_root && gam == 0.0 && c > 0 && std::isfinite(sum)) {
                            solve_count = 1;
                            break;
                        }
                        ctx.set_error("continuum regression: singular score Gram matrix");
                        return N4M_ERR_NUMERICAL_FAILURE;
                    }
                    G[c * k + c] = std::sqrt(sum);
                } else {
                    G[c * k + b] = sum / G[b * k + b];
                }
            }
        }
        for (std::size_t c = 0; c < solve_count; ++c) {
            for (std::size_t j = 0; j < c; ++j) r[c] -= G[c * k + j] * r[j];
            r[c] /= G[c * k + c];
        }
        for (std::size_t c = solve_count; c-- > 0;) {
            for (std::size_t j = c + 1; j < solve_count; ++j) r[c] -= G[j * k + c] * r[j];
            r[c] /= G[c * k + c];
        }
        // coefficients[:, target] = V (Z r).
        std::vector<double> zr(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t c = 0; c < solve_count; ++c) zr[i] += Z[i * k + c] * r[c];
        }
        for (std::size_t f = 0; f < p; ++f) {
            double sum = 0.0;
            for (std::size_t i = 0; i < m; ++i) sum += Vt[i * p + f] * zr[i];
            out.coefficients[f * q + target] = sum;
        }
        if (directions) bases[target] = std::move(Z);
    }
    if (directions && fitted > 0) {
        // C_t = V Z_t in consecutive target blocks. Keep unused columns
        // distinguishable from any fitted direction when targets stop early.
        const std::size_t stride = q * fitted;
        if (stride / q != fitted || p > directions->max_size() / stride) {
            ctx.set_error("continuum regression: direction matrix is too large");
            return N4M_ERR_OUT_OF_MEMORY;
        }
        directions->assign(p * stride, std::numeric_limits<double>::quiet_NaN());
        for (std::size_t target = 0; target < q; ++target) {
            const auto& basis = bases[target];
            const std::size_t k = basis.size() / m;
            for (std::size_t f = 0; f < p; ++f) {
                for (std::size_t c = 0; c < k; ++c) {
                    double sum = 0.0;
                    for (std::size_t i = 0; i < m; ++i) sum += Vt[i * p + f] * basis[i * k + c];
                    (*directions)[f * stride + target * fitted + c] = sum;
                }
            }
        }
    }
    out.n_components = static_cast<std::int32_t>(fitted);
    out.n_components_used = out.n_components;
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
// by partial regression on an orthonormal basis of (1, T). A column in the span of
// (1, T), up to the rounding errors `floor` of X and `t_error` of T, has weight 0.
void gaussian_weights(const std::vector<double>& resid, std::size_t n, std::size_t p,
                      const std::vector<double>& T, std::size_t k, const std::vector<double>& y,
                      const std::vector<double>& floor, const std::vector<double>& t_error,
                      std::vector<double>& ww) {
    std::vector<std::vector<double>> basis;
    std::vector<double> basis_error;
    // Removes the basis from v and returns the rounding error of what is left.
    auto project_out = [&](std::vector<double>& v, double error) {
        for (std::size_t c = 0; c < basis.size(); ++c) {
            const std::vector<double>& q = basis[c];
            double d = 0.0;
            for (std::size_t i = 0; i < n; ++i) d += q[i] * v[i];
            for (std::size_t i = 0; i < n; ++i) v[i] -= d * q[i];
            error = std::hypot(error, d * basis_error[c]);
        }
        return error;
    };
    for (std::size_t c = 0; c <= k; ++c) {
        std::vector<double> b(n, 1.0);
        if (c > 0) b.assign(T.begin() + static_cast<std::ptrdiff_t>((c - 1) * n),
                            T.begin() + static_cast<std::ptrdiff_t>(c * n));
        const double error = project_out(b, c > 0 ? t_error[c - 1] : 0.0);
        const double norm = std::sqrt(squared_norm(b));
        if (norm <= 0.0) continue;
        for (double& v : b) v /= norm;
        basis.push_back(std::move(b));
        basis_error.push_back(error / norm);
    }
    std::vector<double> y_perp = y;
    project_out(y_perp, 0.0);
    std::vector<double> x(n);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) x[i] = resid[i * p + j];
        const double error = project_out(x, floor[j]);
        double numer = 0.0, denom = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            numer += x[i] * y_perp[i];
            denom += x[i] * x[i];
        }
        ww[j] = std::sqrt(denom) > error ? numer / denom : 0.0;
    }
}

// One plsRglm model of the response y: input-scale coefficients and
// intercept. The weight of a column whose GLM design is rank deficient is 0.
n4m_status_t fit_glm_response(Context& ctx, const std::vector<double>& X, std::size_t n,
                              std::size_t p, std::size_t nt, GlmFamily family,
                              std::int32_t max_iter, double tol, const std::vector<double>& y,
                              std::vector<double>& coef, double& intercept, std::int32_t& used) {
    std::vector<double> resid = X;
    std::vector<double> W, P, T;  // component-major: W[k * p + f], T[k * n + i]
    std::vector<double> ww(p), design, beta, t(n), pl(p), floor(p, 0.0), t_error;
    for (std::size_t c = 0; c < n * p; ++c) floor[c % p] += X[c] * X[c];
    for (double& v : floor) {
        v = std::sqrt(v) * static_cast<double>(n + nt) * std::numeric_limits<double>::epsilon();
    }
    std::size_t k = 0;
    for (; k < nt; ++k) {
        gaussian_weights(resid, n, p, T, k, y, floor, t_error, ww);
        if (family != GlmFamily::Gaussian) {
            const std::size_t m = k + 2;
            design.assign(n * m, 1.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t c = 0; c < k; ++c) design[i * m + 1 + c] = T[c * n + i];
            }
            for (std::size_t j = 0; j < p; ++j) {
                if (ww[j] == 0.0) continue;
                for (std::size_t i = 0; i < n; ++i) design[i * m + k + 1] = resid[i * p + j];
                ww[j] = glm_fit(family, design, n, m, y.data(), max_iter, tol, beta) ? beta[k + 1]
                                                                                       : 0.0;
            }
        }
        const double norm = std::sqrt(squared_norm(ww));
        if (!(norm > 0.0)) break;
        for (double& v : ww) v /= norm;
        double tt = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t f = 0; f < p; ++f) s += resid[i * p + f] * ww[f];
            t[i] = s;
            tt += s * s;
        }
        if (!(tt > 0.0)) break;
        if (family == GlmFamily::Gaussian) {
            // Scores of length 1: a column of tiny values has a large weight, and the
            // score would be tiny beside the intercept of the design.
            const double size = std::sqrt(tt);
            for (double& v : ww) v /= size;
            for (double& v : t) v /= size;
            tt = 1.0;
        }
        std::fill(pl.begin(), pl.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) pl[f] += resid[i * p + f] * t[i];
        }
        for (double& v : pl) v /= tt;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t f = 0; f < p; ++f) resid[i * p + f] -= t[i] * pl[f];
        }
        t_error.push_back(0.0);
        for (std::size_t f = 0; f < p; ++f) t_error[k] = std::hypot(t_error[k], ww[f] * floor[f]);
        for (std::size_t f = 0; f < p; ++f) floor[f] = std::hypot(floor[f], pl[f] * t_error[k]);
        W.insert(W.end(), ww.begin(), ww.end());
        P.insert(P.end(), pl.begin(), pl.end());
        T.insert(T.end(), t.begin(), t.end());
    }
    used = std::max(used, static_cast<std::int32_t>(k));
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
                                  out.intercept[j], out.n_components_used);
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
        pls_cfg.solver = cfg.solver == N4M_SOLVER_SVD ? N4M_SOLVER_SVD : N4M_SOLVER_SIMPLS;
        pls_cfg.tol = cfg.tol;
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
                      PdsResult& out,
                      PdsOptions options) {
    out = PdsResult{};
    out.options = options;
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
    const bool local_pls = options.local_model == PdsLocalModel::Pls;
    if (local_pls && n < 2) {
        ctx.set_error("local PLS requires at least two rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out.window_half_width = window_half_width;
    out.transformation.assign(pt * ps, 0.0);
    if (local_pls) out.bias.assign(pt, 0.0);
    // For each target column j: select source columns in [j-w, j+w] within
    // bounds, solve least squares X_s_window * b = X_t_j.
    for (std::size_t j = 0; j < pt; ++j) {
        const std::size_t left =
            (j >= w) ? (j - w) : 0;
        const std::size_t right = std::min(ps - 1, j + w);
        if (left > right) continue;
        const std::size_t window = right - left + 1;
        n4m_matrix_view_t design{Xs.data() + left, X_source.rows,
                                 static_cast<std::int64_t>(window), X_source.cols, 1,
                                 N4M_DTYPE_F64, 0};
        n4m_matrix_view_t target{Xt.data() + j, X_target.rows, 1, X_target.cols, 1,
                                 N4M_DTYPE_F64, 0};
        auto row = out.transformation.begin() + static_cast<std::ptrdiff_t>(j * ps + left);
        Config config;
        if (!local_pls) {
            config.scale_x = false;
            RidgeResult local;
            status = fit_ridge(ctx, config, design, target, 0.0, RidgeSolver::kAuto, false, local);
            if (status != N4M_OK) return status;
            std::copy(local.coefficients.begin(), local.coefficients.end(), row);
        } else if (options.blend < 1.0) {
            config.scale_x = config.scale_y = options.scale;
            config.solver = N4M_SOLVER_SVD;
            config.n_components = static_cast<std::int32_t>(std::min(
                static_cast<std::size_t>(options.n_components), std::min(n - 1, window)));
            std::unique_ptr<Model> local;
            status = fit_model(ctx, config, design, target, local);
            if (status != N4M_OK) return status;
            const double share = 1.0 - options.blend;
            out.bias[j] = share * local->y_mean[0];
            for (std::size_t k = 0; k < window; ++k) {
                row[static_cast<std::ptrdiff_t>(k)] = share * local->coefficients[k];
                out.bias[j] -= row[static_cast<std::ptrdiff_t>(k)] * local->x_mean[k];
            }
        }
    }
    if (local_pls && options.blend > 0.0) {
        Config config;
        config.scale_x = config.scale_y = 0;
        config.solver = N4M_SOLVER_SIMPLS;
        config.n_components = static_cast<std::int32_t>(std::min(
            static_cast<std::size_t>(options.n_components), std::min(n - 1, ps)));
        std::unique_ptr<Model> global;
        status = fit_model(ctx, config, X_source, X_target, global);
        if (status != N4M_OK) return status;
        for (std::size_t j = 0; j < pt; ++j) {
            double intercept = global->y_mean[j];
            for (std::size_t k = 0; k < ps; ++k) {
                const double coefficient = global->coefficients[k * pt + j];
                out.transformation[j * ps + k] += options.blend * coefficient;
                intercept -= global->x_mean[k] * coefficient;
            }
            out.bias[j] += options.blend * intercept;
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

// out = bias + X F, with F seen through its strides (source x target).
static n4m_status_t apply_transfer(const n4m_matrix_view_t& X, n4m_strided_t F, std::size_t targets,
                                   const std::vector<double>& bias, std::vector<double>& out) {
    out.assign(static_cast<std::size_t>(X.rows) * targets, 0.0);
    for (std::size_t i = 0; !bias.empty() && i < out.size(); i += targets) {
        std::copy(bias.begin(), bias.end(), out.begin() + static_cast<std::ptrdiff_t>(i));
    }
    const auto pt = static_cast<std::int64_t>(targets);
    return n4m_multiply_add(X.rows, pt, X.cols, 1.0,
                            {static_cast<const double*>(X.data), X.row_stride, X.col_stride}, F,
                            out.data(), pt, N4M_WHOLE);
}

n4m_status_t apply_pds(const PdsResult& model,
                       const n4m_matrix_view_t& X,
                       std::vector<double>& out) {
    const auto ps = static_cast<std::size_t>(X.cols);
    if (ps == 0 || model.transformation.size() % ps != 0) return N4M_ERR_SHAPE_MISMATCH;
    return apply_transfer(X, {model.transformation.data(), 1, X.cols},
                          model.transformation.size() / ps, model.bias, out);
}

n4m_status_t apply_ds(const DsResult& model,
                      const n4m_matrix_view_t& X,
                      std::vector<double>& out) {
    const std::size_t pt = model.bias.size();
    if (model.transformation.size() != static_cast<std::size_t>(X.cols) * pt) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    return apply_transfer(X, {model.transformation.data(), static_cast<std::int64_t>(pt), 1}, pt,
                          model.bias, out);
}

n4m_status_t fit_ds_svd(Context& ctx, const n4m_matrix_view_t& X_source,
                         const n4m_matrix_view_t& X_target, bool center,
                         std::int32_t n_components, double tolerance, DsResult& out) {
    if (X_source.rows != X_target.rows) return N4M_ERR_SHAPE_MISMATCH;
    std::vector<double> source, target;
    n4m_status_t status = copy_matrix(ctx, X_source, "X_source", source);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, X_target, "X_target", target);
    if (status != N4M_OK) return status;
    const auto n = static_cast<std::size_t>(X_source.rows);
    const auto p = static_cast<std::size_t>(X_source.cols);
    const auto q = static_cast<std::size_t>(X_target.cols);
    const auto rank = std::min(n, p);
    std::vector<double> source_mean(p), target_mean(q), u(n * rank), s(rank), vt(rank * p);
    if (center) {
        column_means(source, n, p, source_mean);
        column_means(target, n, q, target_mean);
        subtract_means(source, n, p, source_mean);
        subtract_means(target, n, q, target_mean);
    }
    if (tolerance == 0.0) {
        tolerance = static_cast<double>(std::max(n, p)) * std::numeric_limits<double>::epsilon();
    }
    status = n4m_svd_compact(source.data(), X_source.rows, X_source.cols, u.data(), s.data(), vt.data());
    if (status != N4M_OK) return status;
    if (center && !(s[0] > tolerance * s[0])) {
        ctx.set_error("the secondary spectra have no resolved variation");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out.transformation.assign(p * q, 0.0);
    const auto limit = n_components == 0 ? rank : std::min(rank, static_cast<std::size_t>(n_components));
    std::size_t kept = 0;
    while (kept < limit && s[kept] > tolerance * s[0]) ++kept;
    // F = V_k S_k^-1 (U_k' Y).
    const auto cols = X_target.cols, depth = static_cast<std::int64_t>(kept);
    std::vector<double> projection(kept * q, 0.0);
    status = n4m_multiply_add(depth, cols, X_source.rows, 1.0,
                              {u.data(), 1, static_cast<std::int64_t>(rank)},
                              {target.data(), cols, 1}, projection.data(), cols, N4M_WHOLE);
    if (status != N4M_OK) return status;
    for (std::size_t h = 0; h < kept; ++h) {
        for (std::size_t j = 0; j < q; ++j) projection[h * q + j] /= s[h];
    }
    status = n4m_multiply_add(X_source.cols, cols, depth, 1.0, {vt.data(), 1, X_source.cols},
                              {projection.data(), cols, 1}, out.transformation.data(), cols,
                              N4M_WHOLE);
    if (status != N4M_OK) return status;
    out.bias = std::move(target_mean);
    if (center) {
        for (std::size_t k = 0; k < p; ++k) {
            for (std::size_t j = 0; j < q; ++j) {
                out.bias[j] -= source_mean[k] * out.transformation[k * q + j];
            }
        }
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t fit_mir_pls(Context& ctx,
                          const Config& cfg,
                          const n4m_matrix_view_t& X,
                          const n4m_matrix_view_t& Y,
                          MirPlsResult& out) {
    out = MirPlsResult{};
    // MIR-PLS: invert the X-Y relationship to obtain X = f(Y) regression
    // coefficients, then invert to predict Y from X: SIMPLS on the swapped
    // (Y, X) pair, and the pseudoinverse of the resulting coefficients.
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
    status = simple_simpls(ctx, Y_buf, X_buf, n, q, p, a, coefs_yx, nullptr,
                           &out.n_components_used);
    if (status != N4M_OK) return status;
    // B is the Moore-Penrose pseudoinverse of the (q × p) coefficients. Their
    // rank is below q with fewer components than targets, or when the centred
    // targets depend on each other, as fractions that sum to 100 do.
    const std::size_t rank = std::min(q, p);
    std::vector<double> u(q * rank), s(rank), vt(rank * p);
    status = n4m_svd_compact(coefs_yx.data(), Y.cols, X.cols, u.data(), s.data(), vt.data());
    if (status != N4M_OK) return status;
    const double tolerance = static_cast<double>(std::max(q, p)) * std::numeric_limits<double>::epsilon() * s[0];
    out.coefficients.assign(p * q, 0.0);
    for (std::size_t h = 0; h < rank && s[h] > tolerance; ++h) {
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t target = 0; target < q; ++target) {
                out.coefficients[f * q + target] += vt[h * p + f] * u[target * rank + h] / s[h];
            }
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
// the squared tolerance. By default, rows with incomplete responses are
// dropped. The observed-entries option can use observed entries of both blocks.
// Coefficients are B = W (P'W)^-1 C' with
// P = X0'T and C = Y0'T on the zero-filled centred blocks, as mixOmics
// predicts; predictions treat a missing query value as its training mean.
n4m_status_t fit_missing_aware_nipals(Context& ctx,
                                       const Config& cfg,
                                       const n4m_matrix_view_t& X,
                                       const n4m_matrix_view_t& Y,
                                       WeightedPlsResult& out,
                                       const MissingNipalsOptions& options) {
    if (!(options.tolerance > 0.0) || options.max_iterations < 1) {
        ctx.set_error("missing-aware NIPALS needs positive tolerance and iteration limits");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = WeightedPlsResult{};
    std::vector<double> X_all, Y_all;
    n4m_status_t status = copy_matrix(ctx, X, "X", X_all, true);
    if (status != N4M_OK) return status;
    status = copy_matrix(ctx, Y, "Y", Y_all, true);
    if (status != N4M_OK) return status;
    const std::size_t p = static_cast<std::size_t>(X.cols);
    const std::size_t q = static_cast<std::size_t>(Y.cols);
    std::vector<std::size_t> kept;
    for (std::size_t r = 0; r < static_cast<std::size_t>(X.rows); ++r) {
        bool complete = true;
        for (std::size_t t = 0; t < q; ++t) complete = complete && std::isfinite(Y_all[r * q + t]);
        if (complete || options.observed_responses) kept.push_back(r);
    }
    const std::size_t n = kept.size();
    if (n < 2) {
        ctx.set_error("missing-aware NIPALS needs at least two calibration rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    // Centred blocks with missing X cells set to zero, and the X mask.
    std::vector<double> X0(n * p, 0.0), Y0(n * q, 0.0);
    std::vector<unsigned char> observed(n * p, 0), observed_y(n * q, 1);
    out.x_mean.assign(p, 0.0);
    out.y_mean.assign(q, 0.0);
    std::vector<std::size_t> x_count(p, 0), y_count(q, 0);
    bool missing_y = false;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < p; ++f) {
            const double v = X_all[kept[i] * p + f];
            if (std::isfinite(v)) {
                observed[i * p + f] = 1;
                out.x_mean[f] += v;
                ++x_count[f];
            }
        }
        for (std::size_t t = 0; t < q; ++t) {
            const double value = Y_all[kept[i] * q + t];
            if (std::isfinite(value)) {
                out.y_mean[t] += value;
                ++y_count[t];
            } else {
                observed_y[i * q + t] = 0;
                missing_y = true;
            }
        }
    }
    for (std::size_t f = 0; f < p; ++f) {
        if (x_count[f] > 0) out.x_mean[f] /= static_cast<double>(x_count[f]);
    }
    for (std::size_t t = 0; t < q; ++t) {
        if (y_count[t] == 0) {
            ctx.set_error("missing-aware NIPALS requires observed entries in every response column");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        out.y_mean[t] /= static_cast<double>(y_count[t]);
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t f = 0; f < p; ++f) {
            if (observed[i * p + f] != 0) X0[i * p + f] = X_all[kept[i] * p + f] - out.x_mean[f];
        }
        for (std::size_t t = 0; t < q; ++t)
            if (observed_y[i * q + t]) Y0[i * q + t] = Y_all[kept[i] * q + t] - out.y_mean[t];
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
    std::vector<double> P(p * a, 0.0), C(q * a, 0.0);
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
            double s = 0.0, den = 0.0;
            for (std::size_t k = 0; k < q; ++k) {
                if (!observed_y[i * q + k]) continue;
                s += RY[i * q + k] * ay[k];
                den += ay[k] * ay[k];
            }
            u[i] = missing_y ? (den > 0.0 ? s / den : 0.0) : s;
        }
    };
    const auto iteration_limit =
        options.max_iterations;
    const double floor = covariance_rounding(X0, out.x_mean, {}, Y0, out.y_mean, {}, n + a);
    std::size_t resolved = 0;
    for (std::size_t comp = 0; comp < a; ++comp) {
        for (std::size_t c = 0; c < n * p; ++c) {
            if (observed[c] == 0) RX[c] = 0.0;
        }
        if (missing_y) {
            for (std::size_t c = 0; c < n * q; ++c)
                if (!observed_y[c]) RY[c] = 0.0;
        }
        std::vector<double> covariance(p * q, 0.0);
        for (std::size_t f = 0; f < p; ++f) {
            for (std::size_t k = 0; k < q; ++k) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) s += RX[i * p + f] * RY[i * q + k];
                covariance[f * q + k] = s;
            }
        }
        if (!(std::sqrt(squared_norm(covariance)) > floor)) break;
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
        for (std::int64_t iter = 0; iter < iteration_limit; ++iter) {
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
            if (std::max(dx, dy) < options.tolerance) {
                converged = true;
                break;
            }
        }
        if (!converged && !options.keep_last_on_exhaustion) {
            ctx.set_errorf("missing-aware NIPALS did not converge at component %llu",
                           static_cast<unsigned long long>(comp + 1));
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
            P[f * a + comp] = load;
            for (std::size_t i = 0; i < n; ++i) RX[i * p + f] -= t[i] * load;
        }
        for (std::size_t k = 0; k < q; ++k) {
            double num = 0.0;
            double den = missing_y ? 0.0 : tt;
            for (std::size_t i = 0; i < n; ++i) {
                num += RY[i * q + k] * t[i];
                if (missing_y && observed_y[i * q + k]) den += t[i] * t[i];
            }
            const double load = den > 0.0 ? num / den : 0.0;
            C[k * a + comp] = load;
            for (std::size_t i = 0; i < n; ++i) RY[i * q + k] -= t[i] * load;
        }
        for (std::size_t i = 0; i < n; ++i) T[i * a + comp] = t[i];
        ++resolved;
    }
    const std::size_t m = resolved;
    if (options.zero_filled_loadings) {
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t f = 0; f < p; ++f) {
                P[f * a + j] = 0.0;
                for (std::size_t i = 0; i < n; ++i) P[f * a + j] += X0[i * p + f] * T[i * a + j];
            }
            for (std::size_t k = 0; k < q; ++k) {
                C[k * a + j] = 0.0;
                for (std::size_t i = 0; i < n; ++i) C[k * a + j] += Y0[i * q + k] * T[i * a + j];
            }
        }
    }
    // B = W (P'W)^-1 C' over the resolved components.
    std::vector<double> PtW(m * m, 0.0), CtT(m * q, 0.0);
    for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t l = 0; l < m; ++l) {
            for (std::size_t f = 0; f < p; ++f) PtW[j * m + l] += P[f * a + j] * W[f * a + l];
        }
        for (std::size_t k = 0; k < q; ++k) CtT[j * q + k] = C[k * a + j];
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
    out.n_components_used = out.n_components;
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
        const std::size_t a_max = std::min<std::size_t>(
            static_cast<std::size_t>(max_components),
            std::min<std::size_t>(n - 2, p));
        std::vector<std::vector<double>> path;
        if (a_max > 0) {
            status = simple_simpls(ctx, X_tr, Y_tr, n - 1, p, q, a_max, coefs, nullptr, nullptr,
                                   &path);
            if (status != N4M_OK) return status;
        }
        for (std::int32_t k = 1; k <= max_components; ++k) {
            const std::size_t a = std::min<std::size_t>(
                static_cast<std::size_t>(k), a_max);
            if (a > 0) coefs = path[a - 1];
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

namespace {

// std::mt19937_64 with the portable bounded draw as a draw-facade engine: the
// seeded bagging stream, unchanged since the facade.
double mt64_unit(void* state) {
    return static_cast<double>((*static_cast<std::mt19937_64*>(state))() >> 11) *
           (1.0 / 9007199254740992.0);
}
std::uint64_t mt64_bounded(void* state, std::uint64_t n) {
    return portable_bounded(*static_cast<std::mt19937_64*>(state), n);
}
constexpr n4m_draws_engine kMt64Engine{mt64_unit, nullptr, mt64_bounded};

}  // namespace

n4m_status_t fit_bagging_pls(Context& ctx,
                              const Config& cfg,
                              const n4m_matrix_view_t& X,
                              const n4m_matrix_view_t& Y,
                              std::int32_t n_estimators,
                              std::uint64_t seed,
                              EnsemblePlsResult& out) {
    std::mt19937_64 rng(seed);
    DrawSource draws = DrawSource::custom(&kMt64Engine, &rng);
    return fit_bagging_pls(ctx, cfg, X, Y, n_estimators, draws, out);
}

n4m_status_t fit_bagging_pls(Context& ctx,
                              const Config& cfg,
                              const n4m_matrix_view_t& X,
                              const n4m_matrix_view_t& Y,
                              std::int32_t n_estimators,
                              DrawSource& draws,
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
    out.y_mean.assign(q, 0.0);
    out.coefficients.assign(p * q, 0.0);
    const std::size_t a = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.n_components),
        std::min(n - 1, p));
    std::vector<double> X_boot(n * p, 0.0);
    std::vector<double> Y_boot(n * q, 0.0);
    std::vector<std::int64_t> rows;
    std::vector<double> x_boot_mean, y_boot_mean, coefs;
    for (std::int32_t e = 0; e < n_estimators; ++e) {
        status = draws.choices(ctx, "bagging_pls.bootstrap", n, n, {}, rows);
        if (status != N4M_OK) return status;
        for (std::size_t r = 0; r < n; ++r) {
            const auto idx_row = static_cast<std::size_t>(rows[r]);
            for (std::size_t f = 0; f < p; ++f)
                X_boot[r * p + f] = X_buf[idx_row * p + f];
            for (std::size_t target = 0; target < q; ++target)
                Y_boot[r * q + target] = Y_buf[idx_row * q + target];
        }
        column_means(X_boot, n, p, x_boot_mean);
        column_means(Y_boot, n, q, y_boot_mean);
        subtract_means(X_boot, n, p, x_boot_mean);
        subtract_means(Y_boot, n, q, y_boot_mean);
        status = simple_simpls(ctx, X_boot, Y_boot, n, p, q, a, coefs, nullptr);
        if (status != N4M_OK) return status;
        accumulate_coefficients(out.coefficients, coefs);
        // Express each member's prediction at the common training X mean.
        for (std::size_t target = 0; target < q; ++target) {
            double at_mean = y_boot_mean[target];
            for (std::size_t f = 0; f < p; ++f)
                at_mean += (out.x_mean[f] - x_boot_mean[f]) * coefs[f * q + target];
            out.y_mean[target] += at_mean;
        }
    }
    const double inv = 1.0 / static_cast<double>(n_estimators);
    for (double& c : out.coefficients) c *= inv;
    for (double& y : out.y_mean) y *= inv;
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
    DrawSource draws(seed);
    return fit_random_subspace_pls(ctx, cfg, X, Y, n_estimators, features_per_subspace, seed,
                                   out, draws);
}

n4m_status_t fit_random_subspace_pls(Context& ctx,
                                      const Config& cfg,
                                      const n4m_matrix_view_t& X,
                                      const n4m_matrix_view_t& Y,
                                      std::int32_t n_estimators,
                                      std::int32_t features_per_subspace,
                                      std::uint64_t seed,
                                      EnsemblePlsResult& out,
                                      DrawSource& draws) {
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
    std::vector<std::int64_t> features;
    for (std::int32_t e = 0; e < n_estimators; ++e) {
        const std::size_t sub_p = static_cast<std::size_t>(features_per_subspace);
        if (draws.external()) {
            status = draws.distinct(ctx, "random_subspace_pls.features", sub_p, p, {}, features);
            if (status != N4M_OK) return status;
            std::copy(features.begin(), features.end(), indices.begin());
        } else {
            portable_shuffle(indices, rng);
        }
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

    std::size_t a = std::min<std::size_t>(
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
        // A constant X column is set to zero, its rounding error included.
        const auto standardise = [&](std::vector<double>& M, std::size_t cols,
                                     const std::vector<double>& mean, std::vector<double>& sd) {
            bool varies = true;
            for (std::size_t c = 0; c < cols; ++c) {
                double ss = 0.0;
                for (std::size_t r = 0; r < n; ++r) ss += M[r * cols + c] * M[r * cols + c];
                sd[c] = std::sqrt(ss / static_cast<double>(n - 1));
                if (!(sd[c] > static_cast<double>(n) * std::numeric_limits<double>::epsilon() *
                                  std::fabs(mean[c]))) {
                    varies = false;
                    sd[c] = 1.0;
                    for (std::size_t r = 0; r < n; ++r) M[r * cols + c] = 0.0;
                }
                for (std::size_t r = 0; r < n; ++r) M[r * cols + c] /= sd[c];
            }
            return varies;
        };
        standardise(X_buf, p, out.x_mean, sx);
        if (!standardise(Y_buf, q, out.y_mean, sy)) {
            ctx.set_error("gPLS: constant Y column cannot be scaled");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
    }
    const std::vector<double> Ys = Y_buf;
    const double floor =
        covariance_rounding(X_buf, out.x_mean, sx, Y_buf, out.y_mean, sy, n + a);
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
        if (!(sv[0] > floor)) {  // X or Y is used up: keep the h components found
            for (std::size_t r = 0; r < n; ++r) std::copy_n(&T[r * a], h, &T[r * h]);
            for (std::size_t f = 0; f < p; ++f) std::copy_n(&A[f * a], h, &A[f * h]);
            for (std::size_t f = 0; f < p; ++f) std::copy_n(&C[f * a], h, &C[f * h]);
            a = h;
            break;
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
    out.n_components_used = out.n_components;
    ctx.clear_error();
    return N4M_OK;
}

}  // namespace n4m::core
