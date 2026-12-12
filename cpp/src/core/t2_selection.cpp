// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Hotelling T2-PLS (Mehmood 2016) as implemented by R plsVarSel 0.10
// T2_pls(ytr, Xtr, yts, Xts, ncomp, alpha) for a numeric response:
//   1. plsr(ytr ~ Xtr, ncomp, validation = "CV"): kernel PLS, mvrCv over the
//      10 random segments of one permutation, ncomp reduced to
//      n - longest segment - 1; opt.comp = first PRESS minimum;
//   2. refit with opt.comp components; the p x opt.comp loading weights are
//      the "observations" of t2_calc: T2_j = (w_j - mean)' S^-1 (w_j - mean)
//      with the (p - 1)-denominator covariance S, and the phase-1 limit
//      (p - 1)^2 / p qbeta(1 - alpha, opt.comp / 2, (p - opt.comp - 1) / 2);
//      both are rounded to two decimals (R round) before the comparison;
//   3. for each alpha: the variables with T2 > limit, or the five largest
//      T2 (decreasing, ties by position) when fewer than five exceed it;
//      plsr on them with min(ncomp, size - 1) components and a new random
//      CV, refit at its first PRESS minimum, training and test RMSE;
//   4. the "min. error" set has the first minimum test RMSE (the returned
//      selection), the "min. set" set the first minimum size.

#include "core/t2_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>

#include "core/common/beta_quantile.h"
#include "core/selection_pls.hpp"

namespace n4m::core {

namespace {

using selpls::Matrix;

// solve(S) by Gaussian elimination with partial pivoting (as LAPACK dgesv).
bool inverse(Matrix A, Matrix& inv) {
    const std::int64_t n = A.rows;
    inv = Matrix(n, n);
    for (std::int64_t i = 0; i < n; ++i) inv.at(i, i) = 1.0;
    for (std::int64_t c = 0; c < n; ++c) {
        std::int64_t piv = c;
        for (std::int64_t r = c + 1; r < n; ++r) {
            if (std::fabs(A.at(r, c)) > std::fabs(A.at(piv, c))) piv = r;
        }
        if (A.at(piv, c) == 0.0) return false;
        if (piv != c) {
            for (std::int64_t k = 0; k < n; ++k) {
                std::swap(A.at(c, k), A.at(piv, k));
                std::swap(inv.at(c, k), inv.at(piv, k));
            }
        }
        for (std::int64_t r = c + 1; r < n; ++r) {
            const double f = A.at(r, c) / A.at(c, c);
            for (std::int64_t k = c; k < n; ++k) A.at(r, k) -= f * A.at(c, k);
            for (std::int64_t k = 0; k < n; ++k) inv.at(r, k) -= f * inv.at(c, k);
        }
    }
    for (std::int64_t c = n - 1; c >= 0; --c) {
        for (std::int64_t k = 0; k < n; ++k) {
            double s = inv.at(c, k);
            for (std::int64_t j = c + 1; j < n; ++j) s -= A.at(c, j) * inv.at(j, k);
            inv.at(c, k) = s / A.at(c, c);
        }
    }
    return true;
}

double rmse(const Matrix& y, const Matrix& pred) {
    double s = 0.0;
    for (std::int64_t i = 0; i < y.rows; ++i) {
        const double e = y.at(i, 0) - pred.at(i, 0);
        s += e * e;
    }
    return std::sqrt(s / static_cast<double>(y.rows));
}

// plsr(y ~ X, ncomp, validation = "CV") with fresh random segments; returns
// the first PRESS minimum (1-based).
n4m_status_t cv_components(Context& ctx, const Matrix& X, const Matrix& y, std::int64_t ncomp,
                           DrawSource& draws, const char* site, std::int64_t& opt) {
    std::vector<std::int64_t> perm;
    n4m_status_t st = draws.permutation(ctx, site, static_cast<std::size_t>(X.rows), perm);
    if (st != N4M_OK) return st;
    const selpls::MvrCv cv = selpls::mvr_cv(X, y, ncomp, selpls::random_segments(X.rows, 10, perm));
    if (cv.ncomp < 1) {
        ctx.set_error("too few calibration rows for the 10-segment cross-validation");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> press(static_cast<std::size_t>(cv.ncomp));
    for (std::int64_t a = 0; a < cv.ncomp; ++a) press[static_cast<std::size_t>(a)] = cv.press.at(0, a);
    opt = selpls::which_min(press) + 1;
    return N4M_OK;
}

}  // namespace

bool t2_beta_upper_quantile(double alpha, double a, double b, double& out) noexcept {
    double odds = 0.0;
    if (n4m_util_beta_small_tail_root(alpha, a, b, 1.0, &odds) == N4M_BETA_ROOT_TAIL_FAILURE) {
        return false;
    }
    out = odds / (1.0 + odds);
    return true;
}

double r_round2(double x) noexcept {
    if (!std::isfinite(x) || x == 0.0) return x;
    const double sgn = x < 0.0 ? -1.0 : 1.0;
    x = std::fabs(x);
    if (std::log10(x) + 2.0 > 15.0) return sgn * x;  // DBL_DIG: nothing to round
    const double x10 = 100.0 * x, i10 = std::floor(x10);
    const double xd = i10 / 100.0, xu = std::ceil(x10) / 100.0;
    const double du = xu - x, dd = x - xd;
    return sgn * ((du < dd || (du == dd && std::fmod(i10, 2.0) == 1.0)) ? xu : xd);
}

n4m_status_t select_by_t2(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                          const T2Params& params, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const std::int64_t n = X.rows, p = X.cols;
        if (Y.rows != n || Y.cols != 1) {
            ctx.set_error("T2-PLS needs one numeric response with as many rows as X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (params.alpha.empty()) {
            ctx.set_error("T2-PLS needs at least one alpha");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        for (double a : params.alpha) {
            if (!(a > 0.0 && a < 1.0)) {
                ctx.set_error("T2-PLS alpha values must be in (0, 1)");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        if (!(params.ratio > 0.0 && params.ratio < 1.0)) {
            ctx.set_error("ratio must be in (0, 1)");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto K = static_cast<std::int64_t>(std::floor(static_cast<double>(n) * params.ratio));
        if (K < 10 || n - K < 1) {
            ctx.set_error("T2-PLS needs at least 10 calibration rows (its 10-segment CV) and "
                          "one test row");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const std::int64_t ncomp = params.n_components;
        if (p < 5 || ncomp < 1 || ncomp > std::min(K - 1, p)) {
            ctx.set_error("T2-PLS needs at least 5 columns and n_components in "
                          "[1, min(calibration rows - 1, n_features)]");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        std::vector<std::int64_t> perm;
        st = draws.permutation(ctx, "calibration split (sample(n))", static_cast<std::size_t>(n), perm);
        if (st != N4M_OK) return st;
        std::vector<std::int64_t> cal(perm.begin(), perm.begin() + K), test;
        {
            std::vector<bool> in_cal(static_cast<std::size_t>(n), false);
            for (std::int64_t i : cal) in_cal[static_cast<std::size_t>(i)] = true;
            for (std::int64_t i = 0; i < n; ++i) {
                if (!in_cal[static_cast<std::size_t>(i)]) test.push_back(i);
            }
        }
        const Matrix Xtr = selpls::select_rows(X, cal), ytr = selpls::select_rows(Y, cal);
        const Matrix Xts = selpls::select_rows(X, test), yts = selpls::select_rows(Y, test);

        std::int64_t opt = 0;
        st = cv_components(ctx, Xtr, ytr, ncomp, draws, "initial CV segments (sample(n))", opt);
        if (st != N4M_OK) return st;
        const selpls::KernelPls fit = selpls::kernelpls_fit(Xtr, ytr, opt);

        // t2_calc on the p x opt loading weights.
        std::vector<double> mean(static_cast<std::size_t>(opt), 0.0);
        for (std::int64_t k = 0; k < opt; ++k) {
            double s = 0.0;
            for (std::int64_t j = 0; j < p; ++j) s += fit.loading_weights.at(j, k);
            mean[static_cast<std::size_t>(k)] = s / static_cast<double>(p);
        }
        Matrix S(opt, opt);
        for (std::int64_t j = 0; j < p; ++j) {
            for (std::int64_t a = 0; a < opt; ++a) {
                for (std::int64_t b = 0; b < opt; ++b) {
                    S.at(a, b) += (fit.loading_weights.at(j, a) - mean[static_cast<std::size_t>(a)]) *
                                  (fit.loading_weights.at(j, b) - mean[static_cast<std::size_t>(b)]);
                }
            }
        }
        for (double& v : S.v) v /= static_cast<double>(p - 1);
        Matrix Sinv;
        if (!inverse(S, Sinv)) {
            ctx.set_error("T2-PLS loading-weight covariance is singular");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        std::vector<double> t2(static_cast<std::size_t>(p));
        for (std::int64_t j = 0; j < p; ++j) {
            double total = 0.0;
            for (std::int64_t k = 0; k < opt; ++k) {
                double v = 0.0;
                for (std::int64_t l = 0; l < opt; ++l) {
                    v += (fit.loading_weights.at(j, l) - mean[static_cast<std::size_t>(l)]) * Sinv.at(l, k);
                }
                total += v * (fit.loading_weights.at(j, k) - mean[static_cast<std::size_t>(k)]);
            }
            t2[static_cast<std::size_t>(j)] = r_round2(total);
        }

        const auto na = static_cast<std::int64_t>(params.alpha.size());
        std::vector<double> ucl, rmse_train, rmse_test, comps, counts;
        std::vector<std::int64_t> mask(static_cast<std::size_t>(na * p), 0);
        std::vector<std::vector<std::int64_t>> sets;
        const double pd = static_cast<double>(p);
        for (std::int64_t k = 0; k < na; ++k) {
            // qbeta(., a, 0) is 1 in R: with opt = p - 1 the limit is (p - 1)^2 / p.
            double q = 1.0;
            if (opt + 1 < p && !t2_beta_upper_quantile(params.alpha[static_cast<std::size_t>(k)],
                                        static_cast<double>(opt) / 2.0,
                                        (pd - static_cast<double>(opt) - 1.0) / 2.0, q)) {
                ctx.set_error("T2-PLS beta quantile did not converge");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            const double limit = r_round2((pd - 1.0) * (pd - 1.0) / pd * q);
            ucl.push_back(limit);
            std::vector<std::int64_t> ind;
            for (std::int64_t j = 0; j < p; ++j) {
                if (t2[static_cast<std::size_t>(j)] > limit) ind.push_back(j);
            }
            if (ind.size() < 5) {
                std::vector<std::int64_t> order(static_cast<std::size_t>(p));
                std::iota(order.begin(), order.end(), std::int64_t{0});
                std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
                    return t2[static_cast<std::size_t>(a)] > t2[static_cast<std::size_t>(b)];
                });
                ind.assign(order.begin(), order.begin() + 5);
            }
            const auto size = static_cast<std::int64_t>(ind.size());
            const Matrix Xs = selpls::select_columns(Xtr, ind);
            std::int64_t opt2 = 0;
            st = cv_components(ctx, Xs, ytr, std::min(ncomp, size - 1), draws,
                               "subset CV segments (sample(n))", opt2);
            if (st != N4M_OK) return st;
            const selpls::KernelPls fit2 = selpls::kernelpls_fit(Xs, ytr, opt2);
            rmse_train.push_back(rmse(ytr, selpls::kernelpls_predict(fit2, Xs, opt2)));
            rmse_test.push_back(
                rmse(yts, selpls::kernelpls_predict(fit2, selpls::select_columns(Xts, ind), opt2)));
            comps.push_back(static_cast<double>(opt2));
            counts.push_back(static_cast<double>(size));
            for (std::int64_t j : ind) mask[static_cast<std::size_t>(k * p + j)] = 1;
            std::sort(ind.begin(), ind.end());
            sets.push_back(std::move(ind));
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        const std::int64_t best = selpls::which_min(rmse_test);
        const std::int64_t smallest = selpls::which_min(counts);

        out = MethodResult{};
        out.set_int64_vector("calibration_rows", cal);
        out.set_double_matrix("t2_scores", t2, 1, p);
        out.set_double_matrix("ucl_by_alpha", ucl, 1, na);
        out.set_double_matrix("rmse_train_by_alpha", rmse_train, 1, na);
        out.set_double_matrix("rmse_by_alpha", rmse_test, 1, na);
        out.set_double_matrix("components_by_alpha", comps, 1, na);
        out.set_double_matrix("selected_counts", counts, 1, na);
        out.set_int64_vector("selected_mask", std::move(mask));
        out.set_int64_vector("selected_indices", sets[static_cast<std::size_t>(best)]);
        out.set_int64_vector("selected_indices_min_set", sets[static_cast<std::size_t>(smallest)]);
        out.set_scalar("n_components_selected", static_cast<double>(opt));
        out.set_scalar("best_error_index", static_cast<double>(best));
        out.set_scalar("min_set_index", static_cast<double>(smallest));
        out.set_scalar("best_rmse", rmse_test[static_cast<std::size_t>(best)]);
        out.set_scalar("min_set_rmse", rmse_test[static_cast<std::size_t>(smallest)]);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_targets", 1.0);
        out.set_scalar("n_components", static_cast<double>(ncomp));
        out.set_scalar("n_alphas", static_cast<double>(na));
        out.set_scalar("ratio", params.ratio);
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running T2-PLS selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
