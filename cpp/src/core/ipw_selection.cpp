// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// plsVarSel 0.10 ipw_pls(y, X, ncomp, no.iter, IPW.threshold, filter = "RC",
// scale) for a numeric response:
//   s = column standard deviations of X; with scale, X and y are
//   standardized (R scale()); z = s / sum(s);
//   each iteration: fit plsr(y ~ X * z, ncomp, validation = "CV") (kernel
//   PLS, ten random segments from one sample(n) permutation, ncomp reduced
//   to n - longest segment - 1), a = first minimum of the CV PRESS of the
//   first response; z = |b_a| s / sum(|b_a| s) (non-finite b set to 0);
//   z_j < IPW.threshold is set to 0; when every z vanishes, only the
//   largest of the unthresholded z is kept and the loop stops;
//   the selection is {j : z_j >= IPW.threshold} (the largest z after an
//   early stop).

#include "core/ipw_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

#include "core/selection_pls.hpp"

namespace n4m::core {

namespace {

using selpls::Matrix;

std::vector<double> sd_columns(const Matrix& X) {
    std::vector<double> sd(static_cast<std::size_t>(X.cols));
    for (std::int64_t j = 0; j < X.cols; ++j) {
        double m = 0.0;
        for (std::int64_t i = 0; i < X.rows; ++i) m += X.at(i, j);
        m /= static_cast<double>(X.rows);
        double ss = 0.0;
        for (std::int64_t i = 0; i < X.rows; ++i) ss += (X.at(i, j) - m) * (X.at(i, j) - m);
        const double value = std::sqrt(ss / static_cast<double>(X.rows - 1));
        // A column that is constant up to the rounding of its mean does not vary.
        const double rounding = static_cast<double>(X.rows) *
                                std::numeric_limits<double>::epsilon() * std::fabs(m);
        sd[static_cast<std::size_t>(j)] = value > rounding ? value : 0.0;
    }
    return sd;
}

Matrix standardize(const Matrix& X, const std::vector<double>& sd) {
    Matrix out = X;
    for (std::int64_t j = 0; j < X.cols; ++j) {
        double m = 0.0;
        for (std::int64_t i = 0; i < X.rows; ++i) m += X.at(i, j);
        m /= static_cast<double>(X.rows);
        for (std::int64_t i = 0; i < X.rows; ++i) {
            out.at(i, j) = (X.at(i, j) - m) / sd[static_cast<std::size_t>(j)];
        }
    }
    return out;
}

}  // namespace

n4m_status_t select_by_ipw(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                           const IpwParams& params, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const std::int64_t n = X.rows, p = X.cols;
        if (Y.rows != n) {
            ctx.set_error("X and Y must have the same number of rows");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (Y.cols != 1) {
            ctx.set_error("IPW ranks the wavelengths for one response; select for each target");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (n < 10 || params.n_iterations < 1 || !(params.threshold >= 0.0 && params.threshold < 1.0) ||
            params.n_components < 1 || params.n_components > std::min(n - 1, p)) {
            ctx.set_error("IPW needs >= 10 rows, n_iterations >= 1, threshold in [0, 1) and "
                          "n_components in [1, min(n - 1, p)]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> s = sd_columns(X);
        for (double v : s) {
            if (!(v > 0.0)) {
                ctx.set_error("IPW needs every column of X to vary");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        const Matrix Xorig = params.scale ? standardize(X, s) : X;
        if (params.scale) {
            const std::vector<double> sy = sd_columns(Y);
            for (double v : sy) {
                if (!(v > 0.0)) {
                    ctx.set_error("IPW needs a varying response");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
            }
            Y = standardize(Y, sy);
        }
        // The importance is |b_j| s_j, with s_j the spread of the column the model reads.
        if (params.scale && !params.original_importance) std::fill(s.begin(), s.end(), 1.0);
        double ssum = 0.0;
        for (double v : s) ssum += v;
        std::vector<double> z(static_cast<std::size_t>(p));
        for (std::int64_t j = 0; j < p; ++j) z[static_cast<std::size_t>(j)] = s[static_cast<std::size_t>(j)] / ssum;
        bool early = false;
        std::vector<double> comps;
        for (std::int32_t it = 0; it < params.n_iterations; ++it) {
            Matrix Xi = Xorig;
            for (std::int64_t i = 0; i < n; ++i) {
                for (std::int64_t j = 0; j < p; ++j) Xi.at(i, j) *= z[static_cast<std::size_t>(j)];
            }
            std::vector<std::int64_t> perm;
            st = draws.permutation(ctx, "CV segments (cvsegments sample(1:n))",
                                   static_cast<std::size_t>(n), perm);
            if (st != N4M_OK) return st;
            const auto segs = selpls::random_segments(n, 10, perm);
            const selpls::MvrCv cv = selpls::mvr_cv(Xi, Y, params.n_components, segs);
            if (cv.ncomp < 1) {
                ctx.set_error("too few rows for ten-segment PLS cross-validation");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            std::vector<double> press(static_cast<std::size_t>(cv.ncomp));
            for (std::int64_t a = 0; a < cv.ncomp; ++a) press[static_cast<std::size_t>(a)] = cv.press.at(0, a);
            const std::int64_t opt = selpls::which_min(press) + 1;
            comps.push_back(static_cast<double>(opt));
            const selpls::KernelPls fit = selpls::kernelpls_fit(Xi, Y, cv.ncomp);
            const Matrix& B = fit.coefficients[static_cast<std::size_t>(opt - 1)];
            std::vector<double> z0(static_cast<std::size_t>(p));
            double total = 0.0;
            for (std::int64_t j = 0; j < p; ++j) {
                double w = std::abs(B.at(j, 0));
                if (!std::isfinite(w)) w = 0.0;
                z0[static_cast<std::size_t>(j)] = w * s[static_cast<std::size_t>(j)];
                total += z0[static_cast<std::size_t>(j)];
            }
            double kept = 0.0;
            double mx = 0.0;
            for (std::int64_t j = 0; j < p; ++j) {
                auto& zj = z0[static_cast<std::size_t>(j)];
                zj /= total;
                if (j == 0 || zj > mx) mx = zj;
                z[static_cast<std::size_t>(j)] = zj < params.threshold ? 0.0 : zj;
                kept += z[static_cast<std::size_t>(j)];
            }
            if (kept == 0.0) {
                for (std::int64_t j = 0; j < p; ++j) {
                    const double v = z0[static_cast<std::size_t>(j)];
                    z[static_cast<std::size_t>(j)] = v < mx ? 0.0 : v;
                }
                early = true;
                break;
            }
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        std::vector<std::int64_t> selected;
        if (early) {
            selected.push_back(static_cast<std::int64_t>(
                std::max_element(z.begin(), z.end()) - z.begin()));
        } else {
            for (std::int64_t j = 0; j < p; ++j) {
                if (z[static_cast<std::size_t>(j)] >= params.threshold) selected.push_back(j);
            }
        }
        out = MethodResult{};
        out.set_double_matrix("importance", z, 1, p);
        out.set_double_matrix("n_components_by_iteration", comps, 1,
                              static_cast<std::int64_t>(comps.size()));
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_scalar("early_stop", early ? 1.0 : 0.0);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_targets", static_cast<double>(Y.cols));
        out.set_scalar("n_components", static_cast<double>(params.n_components));
        out.set_scalar("n_iterations", static_cast<double>(params.n_iterations));
        out.set_scalar("threshold", params.threshold);
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running IPW selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
