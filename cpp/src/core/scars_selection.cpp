// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Paper-derived SCARS on libPLS 1.95 primitives; see scars_selection.hpp
// for the algorithm, the choices the paper leaves open and the defaults.
// The Octave reference (scars_ref.m on libPLS pls.m / plscv.m and the
// statistics randsample) consumes the same draws in the same order.

#include "core/scars_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>
#include <vector>

namespace n4m::core {

using selpls::Matrix;
using Index = std::int64_t;

namespace {
std::size_t sz(Index v) { return static_cast<std::size_t>(v); }
}  // namespace

n4m_status_t select_by_scars(Context& ctx, const n4m_matrix_view_t& Xv,
                             const n4m_matrix_view_t& Yv, const ScarsParams& params,
                             DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index m = X.rows, p = X.cols;
        if (Y.rows != m || Y.cols != 1) {
            ctx.set_error("SCARS takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const auto n_sam =
            static_cast<Index>(std::floor(static_cast<double>(m) * params.sample_ratio));
        if (params.n_loops < 2 || params.n_monte_carlo < 2 || params.n_components < 1 ||
            params.n_folds < 2 || params.n_folds > m || params.order < 0 || params.order > 2 ||
            p < 2 || !(params.sample_ratio > 0.0) || n_sam < 3 || n_sam >= m) {
            ctx.set_error("SCARS needs n_loops >= 2, n_monte_carlo >= 2, n_components >= 1, "
                          "n_folds in [2, n], order in {0, 1, 2}, >= 2 variables and "
                          "3 <= floor(n sample_ratio) < n");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> y(sz(m));
        for (Index i = 0; i < m; ++i) y[sz(i)] = Y.at(i, 0);
        const Index A = std::min({m, p, static_cast<Index>(params.n_components)});
        const Index M = params.n_monte_carlo;
        const double b = std::log(1.0 / (2.0 / static_cast<double>(p))) / (params.n_loops - 1);
        const double a = std::exp(b);
        const auto loops = static_cast<std::size_t>(params.n_loops);
        std::vector<Index> vsel(sz(p));
        std::iota(vsel.begin(), vsel.end(), Index{0});
        std::vector<double> stability(loops * sz(p), 0.0), masks(loops * sz(p), 0.0);
        std::vector<double> ratio(loops), n_vars(loops);
        std::vector<std::vector<Index>> subsets(loops);
        std::vector<double> ycal(sz(n_sam));
        for (std::size_t it = 0; it < loops; ++it) {
            const std::size_t q = vsel.size();
            std::vector<double> B(sz(M) * q);  // M x q
            for (Index s = 0; s < M; ++s) {
                std::vector<Index> perm;
                st = draws.permutation(ctx, "Monte Carlo sampling (randperm(m))", sz(m), perm);
                if (st != N4M_OK) return st;
                const std::vector<Index> cal(perm.begin(), perm.begin() + n_sam);
                const Matrix Xcal = selpls::select_columns(selpls::select_rows(X, cal), vsel);
                for (Index i = 0; i < n_sam; ++i) ycal[sz(i)] = y[sz(cal[sz(i)])];
                const selpls::RmsecvPls fit = selpls::rmsecv_pls_fit(Xcal, ycal, A, params.pretreatment);
                std::copy_n(fit.regcoef_original.begin(), q, B.data() + sz(s) * q);
            }
            double* c = stability.data() + it * sz(p);
            for (std::size_t k = 0; k < q; ++k) {
                double sum = 0.0;
                for (Index s = 0; s < M; ++s) sum += B[sz(s) * q + k];
                const double mu = sum / static_cast<double>(M);
                double v = 0.0;
                for (Index s = 0; s < M; ++s) {
                    const double e = B[sz(s) * q + k] - mu;
                    v += e * e;
                }
                // A constant column has the coefficient 0 in every draw.
                c[vsel[k]] = mu == 0.0 && v == 0.0
                                 ? 0.0
                                 : std::abs(mu) / std::sqrt(v / static_cast<double>(M - 1));
            }
            std::vector<double> w(c, c + p);
            for (double v : w) {
                if (!std::isfinite(v)) {
                    ctx.set_error("SCARS: a regression coefficient has zero variance over the "
                                  "Monte Carlo draws (non-finite stability)");
                    return N4M_ERR_NUMERICAL_FAILURE;
                }
            }
            std::vector<Index> order(sz(p));
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index l, Index r) {
                return -w[sz(l)] < -w[sz(r)];
            });
            ratio[it] = a * std::exp(-b * static_cast<double>(it + 1));
            const auto K = static_cast<Index>(std::round(static_cast<double>(p) * ratio[it]));
            for (Index k = std::max<Index>(K, 0); k < p; ++k) w[sz(order[sz(k)])] = 0.0;
            double total = 0.0;
            for (double v : w) total += v;
            if (!(total > 0.0)) {
                ctx.set_error("SCARS: every retained variable has zero stability");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            std::vector<Index> picks;
            st = draws.choices(ctx, "adaptive reweighted sampling (randsample(p, p, true, w))",
                               sz(p), sz(p), w, picks);
            if (st != N4M_OK) return st;
            std::sort(picks.begin(), picks.end());
            picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
            vsel = std::move(picks);
            subsets[it] = vsel;
            n_vars[it] = static_cast<double>(vsel.size());
            for (Index j : vsel) masks[it * sz(p) + sz(j)] = 1.0;
        }
        std::vector<double> rmsecv(loops), lv(loops);
        for (std::size_t it = 0; it < loops; ++it) {
            std::vector<Index> perm;
            if (params.order == 1) {
                st = draws.permutation(ctx, "plscv row order (randperm(m))", sz(m), perm);
                if (st != N4M_OK) return st;
            }
            const selpls::RmsecvCv cv =
                selpls::rmsecv_cv(selpls::select_columns(X, subsets[it]), y, A, params.n_folds,
                                  params.pretreatment, params.order, perm);
            rmsecv[it] = params.one_sd_rule ? cv.rmsecv_min_1sd : cv.rmsecv_min;
            lv[it] = static_cast<double>(params.one_sd_rule ? cv.opt_lv_1sd : cv.opt_lv);
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        const Index best = selpls::which_min(rmsecv);
        std::vector<std::int64_t> selected(subsets[sz(best)].begin(), subsets[sz(best)].end());
        out = MethodResult{};
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_double_matrix("stability_by_loop", std::move(stability), params.n_loops, p);
        out.set_double_matrix("subset_mask_by_loop", std::move(masks), params.n_loops, p);
        out.set_double_matrix("n_variables_by_loop", std::move(n_vars), 1, params.n_loops);
        out.set_double_matrix("rmsecv_by_loop", rmsecv, 1, params.n_loops);
        out.set_double_matrix("n_components_by_loop", std::move(lv), 1, params.n_loops);
        out.set_double_matrix("ratio_by_loop", std::move(ratio), 1, params.n_loops);
        out.set_scalar("best_loop", static_cast<double>(best));
        out.set_scalar("best_rmsecv", rmsecv[sz(best)]);
        out.set_scalar("n_samples", static_cast<double>(n_sam));
        out.set_scalar("n_components", static_cast<double>(A));
        out.set_scalar("n_loops", static_cast<double>(params.n_loops));
        out.set_scalar("n_features", static_cast<double>(p));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running SCARS selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
