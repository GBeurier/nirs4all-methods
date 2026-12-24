// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// plsVarSel 0.10 stpls(Y ~ X, ncomp, shrink, validation = "CV",
// segments = k): soft-threshold PLS. For each shrinkage s and component a,
// on the centred and deflated X and Y, w = X'u / max|X'u| is soft
// thresholded (|w_j| < s -> 0, else sign(w_j)(|w_j| - s)) and normalised,
// t = X w, q = Y't / t't; one response takes u = y, several iterate
// u = Y q / q'q from the response of largest sum of squares until
// sum |(t - t_old) / t| < sqrt(eps). The coefficients are
// W (P'W)^-1 tQ with the inverse by back substitution on the upper triangle
// of P'W (R backsolve). Cross-validation: k random segments from one
// sample(1:n) permutation (pls cvsegments), ncomp reduced to
// n - longest segment - 1, PRESS per (response, a, s).
// Selection (the ST-PLS variable selection): the pair (a, s) minimizing the
// PRESS summed over responses (first minimum with a varying fastest, R
// which.min over PRESS[, , ]), and the variables whose coefficient is
// nonzero for some response in the model fitted on all rows with (a, s).

#include "core/st_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

#include "core/selection_pls.hpp"

namespace n4m::core {

namespace {

using selpls::Matrix;
using Index = std::int64_t;

struct StFit {
    Index ncomp{0};
    std::vector<double> x_means, y_means;
    // coefficients[s][a]: p x q
    std::vector<std::vector<Matrix>> coefficients;
};

bool stpls_fit(const Matrix& Xin, const Matrix& Yin, Index ncomp, const std::vector<double>& shrink,
               StFit& out) {
    const Index n = Xin.rows, p = Xin.cols, q = Yin.cols;
    out.ncomp = ncomp;
    out.x_means.assign(static_cast<std::size_t>(p), 0.0);
    out.y_means.assign(static_cast<std::size_t>(q), 0.0);
    for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < p; ++j) out.x_means[static_cast<std::size_t>(j)] += Xin.at(i, j);
        for (Index r = 0; r < q; ++r) out.y_means[static_cast<std::size_t>(r)] += Yin.at(i, r);
    }
    for (double& v : out.x_means) v /= static_cast<double>(n);
    for (double& v : out.y_means) v /= static_cast<double>(n);
    Matrix gX = Xin, gY = Yin;
    for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < p; ++j) gX.at(i, j) -= out.x_means[static_cast<std::size_t>(j)];
        for (Index r = 0; r < q; ++r) gY.at(i, r) -= out.y_means[static_cast<std::size_t>(r)];
    }
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    out.coefficients.clear();
    for (double sh : shrink) {
        Matrix X = gX, Y = gY, W(p, ncomp), P(p, ncomp), tQ(ncomp, q);
        std::vector<double> u(static_cast<std::size_t>(n)), w(static_cast<std::size_t>(p)),
            t(static_cast<std::size_t>(n)), told(static_cast<std::size_t>(n), 0.0),
            qa(static_cast<std::size_t>(q)), pa(static_cast<std::size_t>(p));
        for (Index a = 0; a < ncomp; ++a) {
            Index col = 0;
            if (q > 1) {
                double best = -1.0;
                for (Index r = 0; r < q; ++r) {
                    double ss = 0.0;
                    for (Index i = 0; i < n; ++i) ss += Y.at(i, r) * Y.at(i, r);
                    if (ss > best) {
                        best = ss;
                        col = r;
                    }
                }
                std::fill(told.begin(), told.end(), 0.0);
            }
            for (Index i = 0; i < n; ++i) u[static_cast<std::size_t>(i)] = Y.at(i, col);
            for (int iter = 0;; ++iter) {
                double mx = 0.0;
                for (Index j = 0; j < p; ++j) {
                    double s = 0.0;
                    for (Index i = 0; i < n; ++i) s += X.at(i, j) * u[static_cast<std::size_t>(i)];
                    w[static_cast<std::size_t>(j)] = s;
                    mx = std::max(mx, std::abs(s));
                }
                double ss = 0.0;
                for (double& v : w) {
                    v /= mx;
                    const double av = std::abs(v);
                    v = av < sh ? 0.0 : (v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0)) * (av - sh);
                    ss += v * v;
                }
                const double nw = std::sqrt(ss);
                for (double& v : w) v /= nw;
                double tsq = 0.0;
                for (Index i = 0; i < n; ++i) {
                    double s = 0.0;
                    for (Index j = 0; j < p; ++j) s += X.at(i, j) * w[static_cast<std::size_t>(j)];
                    t[static_cast<std::size_t>(i)] = s;
                    tsq += s * s;
                }
                for (Index r = 0; r < q; ++r) {
                    double s = 0.0;
                    for (Index i = 0; i < n; ++i) s += Y.at(i, r) * (t[static_cast<std::size_t>(i)] / tsq);
                    qa[static_cast<std::size_t>(r)] = s;
                }
                if (q == 1) break;
                double change = 0.0;
                for (Index i = 0; i < n; ++i) {
                    const double v = (t[static_cast<std::size_t>(i)] - told[static_cast<std::size_t>(i)]) /
                                     t[static_cast<std::size_t>(i)];
                    if (!std::isnan(v)) change += std::abs(v);
                }
                if (change < tol) break;
                if (iter >= 10000) return false;
                double qq = 0.0;
                for (double v : qa) qq += v * v;
                for (Index i = 0; i < n; ++i) {
                    double s = 0.0;
                    for (Index r = 0; r < q; ++r) s += Y.at(i, r) * qa[static_cast<std::size_t>(r)];
                    u[static_cast<std::size_t>(i)] = s / qq;
                }
                told = t;
            }
            double tsq = 0.0;
            for (double v : t) tsq += v * v;
            for (Index j = 0; j < p; ++j) {
                double s = 0.0;
                for (Index i = 0; i < n; ++i) s += X.at(i, j) * (t[static_cast<std::size_t>(i)] / tsq);
                pa[static_cast<std::size_t>(j)] = s;
            }
            for (Index i = 0; i < n; ++i) {
                const double ti = t[static_cast<std::size_t>(i)];
                for (Index j = 0; j < p; ++j) X.at(i, j) -= ti * pa[static_cast<std::size_t>(j)];
                for (Index r = 0; r < q; ++r) Y.at(i, r) -= ti * qa[static_cast<std::size_t>(r)];
            }
            for (Index j = 0; j < p; ++j) {
                W.at(j, a) = w[static_cast<std::size_t>(j)];
                P.at(j, a) = pa[static_cast<std::size_t>(j)];
            }
            for (Index r = 0; r < q; ++r) tQ.at(a, r) = qa[static_cast<std::size_t>(r)];
        }
        // PWinv = backsolve(P'W, I): upper triangle of P'W only.
        Matrix PW(ncomp, ncomp), inv(ncomp, ncomp);
        for (Index a = 0; a < ncomp; ++a) {
            for (Index b = 0; b < ncomp; ++b) {
                double s = 0.0;
                for (Index j = 0; j < p; ++j) s += P.at(j, a) * W.at(j, b);
                PW.at(a, b) = s;
            }
        }
        for (Index c = 0; c < ncomp; ++c) {
            for (Index r = ncomp - 1; r >= 0; --r) {
                double s = r == c ? 1.0 : 0.0;
                for (Index k = r + 1; k < ncomp; ++k) s -= PW.at(r, k) * inv.at(k, c);
                inv.at(r, c) = s / PW.at(r, r);
            }
        }
        Matrix R(p, ncomp);
        for (Index j = 0; j < p; ++j) {
            for (Index b = 0; b < ncomp; ++b) {
                double s = 0.0;
                for (Index a = 0; a < ncomp; ++a) s += W.at(j, a) * inv.at(a, b);
                R.at(j, b) = s;
            }
        }
        std::vector<Matrix> by_comp;
        for (Index a = 0; a < ncomp; ++a) {
            Matrix B(p, q);
            for (Index j = 0; j < p; ++j) {
                for (Index r = 0; r < q; ++r) {
                    double s = 0.0;
                    for (Index k = 0; k <= a; ++k) s += R.at(j, k) * tQ.at(k, r);
                    B.at(j, r) = s;
                }
            }
            by_comp.push_back(std::move(B));
        }
        out.coefficients.push_back(std::move(by_comp));
    }
    return true;
}

}  // namespace

n4m_status_t select_by_st(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                          const StParams& params, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index n = X.rows, p = X.cols, q = Y.cols;
        if (Y.rows != n) {
            ctx.set_error("X and Y must have the same number of rows");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        // A constant response leaves PLS with no direction to rank variables.
        {
            bool constant = true;
            for (Index i = 1; i < Y.rows && constant; ++i) constant = Y.at(i, 0) == Y.at(0, 0);
            if (constant) {
                ctx.set_error("ST requires a response with nonzero variance");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        if (params.shrink.empty()) {
            ctx.set_error("shrink must hold at least one value");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        for (double s : params.shrink) {
            if (!(s >= 0.0 && s < 1.0)) {
                ctx.set_error("every shrink value must be in [0, 1)");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        if (params.n_segments < 2 || params.n_segments > n || params.n_components < 1 ||
            params.n_components > std::min(n - 1, p)) {
            ctx.set_error("n_segments must be in [2, n] and n_components in [1, min(n - 1, p)]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<std::int64_t> perm;
        st = draws.permutation(ctx, "CV segments (cvsegments sample(1:n))",
                               static_cast<std::size_t>(n), perm);
        if (st == N4M_OK) st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        const auto segs = selpls::random_segments(n, params.n_segments, perm);
        Index longest = 0;
        for (const auto& s : segs) longest = std::max<Index>(longest, static_cast<Index>(s.size()));
        const Index ncomp = std::min<Index>(params.n_components, n - longest - 1);
        if (ncomp < 1) {
            ctx.set_error("too few rows for the cross-validation segments");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto ns = static_cast<Index>(params.shrink.size());
        // PRESS[(s * ncomp + a) * q + r]
        std::vector<double> press(static_cast<std::size_t>(ns * ncomp * q), 0.0);
        for (const auto& seg : segs) {
            std::vector<bool> in_seg(static_cast<std::size_t>(n), false);
            for (Index i : seg) in_seg[static_cast<std::size_t>(i)] = true;
            std::vector<Index> train;
            for (Index i = 0; i < n; ++i) {
                if (!in_seg[static_cast<std::size_t>(i)]) train.push_back(i);
            }
            StFit fit;
            if (!stpls_fit(selpls::select_rows(X, train), selpls::training_response(Y, train),
                           ncomp, params.shrink, fit)) {
                ctx.set_error("ST-PLS: the multi-response score iteration did not converge");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            for (Index s = 0; s < ns; ++s) {
                for (Index a = 0; a < ncomp; ++a) {
                    const Matrix& B = fit.coefficients[static_cast<std::size_t>(s)][static_cast<std::size_t>(a)];
                    for (Index i : seg) {
                        for (Index r = 0; r < q; ++r) {
                            double v = 0.0;
                            for (Index j = 0; j < p; ++j) {
                                v += (X.at(i, j) - fit.x_means[static_cast<std::size_t>(j)]) * B.at(j, r);
                            }
                            const double e = v + fit.y_means[static_cast<std::size_t>(r)] - Y.at(i, r);
                            press[static_cast<std::size_t>((s * ncomp + a) * q + r)] += e * e;
                        }
                    }
                }
            }
        }
        std::vector<double> total(static_cast<std::size_t>(ns * ncomp), 0.0);
        for (Index k = 0; k < ns * ncomp; ++k) {
            for (Index r = 0; r < q; ++r) total[static_cast<std::size_t>(k)] += press[static_cast<std::size_t>(k * q + r)];
        }
        const Index best = selpls::which_min(total);
        const Index best_s = best / ncomp, best_a = best % ncomp;
        StFit full;
        if (!stpls_fit(X, Y, ncomp, params.shrink, full)) {
            ctx.set_error("ST-PLS: the multi-response score iteration did not converge");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        const Matrix& B = full.coefficients[static_cast<std::size_t>(best_s)][static_cast<std::size_t>(best_a)];
        std::vector<std::int64_t> selected;
        std::vector<double> coef(static_cast<std::size_t>(p * q));
        for (Index j = 0; j < p; ++j) {
            bool nonzero = false;
            for (Index r = 0; r < q; ++r) {
                coef[static_cast<std::size_t>(j * q + r)] = B.at(j, r);
                nonzero = nonzero || B.at(j, r) != 0.0;
            }
            if (nonzero) selected.push_back(j);
        }
        out = MethodResult{};
        // press: ns x (ncomp * q), row s, column a * q + r.
        out.set_double_matrix("cv_press", press, ns, ncomp * q);
        out.set_double_matrix("coefficients", coef, p, q);
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_scalar("best_n_components", static_cast<double>(best_a + 1));
        out.set_scalar("best_shrink", params.shrink[static_cast<std::size_t>(best_s)]);
        out.set_scalar("best_press", total[static_cast<std::size_t>(best)]);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_targets", static_cast<double>(q));
        out.set_scalar("n_components", static_cast<double>(ncomp));
        out.set_scalar("n_segments", static_cast<double>(params.n_segments));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running ST-PLS selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
