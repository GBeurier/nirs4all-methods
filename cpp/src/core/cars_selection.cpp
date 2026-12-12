// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// libPLS 1.95 carspls(X, y, A, fold, method, num, selectLV, 1, order):
//   A = min(m, p, A); Q = floor(0.9 m); b = log(p / 2) / (num - 1),
//   a = exp(b); Vsel = all variables. For run i = 1..num:
//     Monte Carlo sampling: perm = randperm(m), calibration rows perm(1:Q);
//     w = libPLS pls(X(cal, Vsel), y(cal), A, method) regression vector on
//     the original scale (zero outside Vsel), recorded as W(:, i);
//     exponentially decreasing function: K = round(p a exp(-b (i + 1)));
//     the variables outside the K largest |w| (stable descending order) get
//     weight 0; adaptive reweighted sampling:
//     Vsel = unique(randsample(p, p, true, |w|)).
//   Each recorded subset {j : W(j, i) != 0} is cross-validated with libPLS
//   plscv (fold, method, order); its RMSECV is the global minimum
//   (selectLV = 0) or the one-standard-deviation choice (selectLV = 1); the
//   selected subset is that of the first minimum over the runs.
// When K = 0 every weight vanishes; libPLS randsample then returns 1 for
// every draw and Vsel = {1}, which is reproduced (the draw is consumed).

#include "core/cars_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>

namespace n4m::core {

using selpls::Matrix;
using Index = std::int64_t;

n4m_status_t select_by_cars(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                            const CarsParams& params, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index m = X.rows, p = X.cols;
        if (Y.rows != m || Y.cols != 1) {
            ctx.set_error("CARS (libPLS carspls) takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const Index Q = static_cast<Index>(std::floor(static_cast<double>(m) * 0.9));
        if (params.n_runs < 2 || params.n_components < 1 || params.n_folds < 2 ||
            params.n_folds > m || params.order < 0 || params.order > 2 || p < 2 || Q < 3) {
            ctx.set_error("CARS needs n_runs >= 2, n_components >= 1, n_folds in [2, n], order "
                          "in {0, 1, 2}, >= 2 variables and >= 4 rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto n_rows = static_cast<std::size_t>(m);
        std::vector<double> y(n_rows);
        for (Index i = 0; i < m; ++i) y[static_cast<std::size_t>(i)] = Y.at(i, 0);
        const Index A = std::min({m, p, static_cast<Index>(params.n_components)});
        const double b = std::log(1.0 / (2.0 / static_cast<double>(p))) / (params.n_runs - 1);
        const double a = std::exp(b);
        std::vector<Index> vsel(static_cast<std::size_t>(p));
        std::iota(vsel.begin(), vsel.end(), Index{0});
        const auto runs = static_cast<std::size_t>(params.n_runs);
        std::vector<std::vector<double>> W(runs, std::vector<double>(static_cast<std::size_t>(p), 0.0));
        std::vector<double> ratio(runs);
        for (std::size_t it = 0; it < runs; ++it) {
            std::vector<Index> perm;
            st = draws.permutation(ctx, "Monte Carlo sampling (randperm(m))", n_rows, perm);
            if (st != N4M_OK) return st;
            std::vector<Index> cal(perm.begin(), perm.begin() + Q);
            const Matrix Xcal = selpls::select_columns(selpls::select_rows(X, cal), vsel);
            std::vector<double> ycal(static_cast<std::size_t>(Q));
            for (Index i = 0; i < Q; ++i) ycal[static_cast<std::size_t>(i)] = y[static_cast<std::size_t>(cal[static_cast<std::size_t>(i)])];
            const selpls::LibPls fit = selpls::libpls_fit(Xcal, ycal, A, params.pretreatment);
            std::vector<double>& w = W[it];
            for (std::size_t k = 0; k < vsel.size(); ++k) w[static_cast<std::size_t>(vsel[k])] = fit.regcoef_original[k];
            std::vector<double> aw(w.size());
            for (std::size_t j = 0; j < w.size(); ++j) aw[j] = std::abs(w[j]);
            std::vector<Index> order(static_cast<std::size_t>(p));
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index l, Index r) {
                return -aw[static_cast<std::size_t>(l)] < -aw[static_cast<std::size_t>(r)];
            });
            ratio[it] = a * std::exp(-b * static_cast<double>(it + 2));
            const auto K = static_cast<Index>(std::round(static_cast<double>(p) * ratio[it]));
            for (Index k = std::max<Index>(K, 0); k < p; ++k) aw[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] = 0.0;
            double total = 0.0;
            for (double v : aw) total += v;
            std::vector<Index> picks;
            if (total > 0.0) {
                st = draws.choices(ctx, "adaptive reweighted sampling (randsample(p, p, true, w))",
                                   static_cast<std::size_t>(p), static_cast<std::size_t>(p), aw, picks);
                if (st != N4M_OK) return st;
                std::sort(picks.begin(), picks.end());
                picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
            } else {
                st = draws.choices(ctx, "adaptive reweighted sampling (randsample(p, p, true, w))",
                                   static_cast<std::size_t>(p), static_cast<std::size_t>(p), {}, picks);
                if (st != N4M_OK) return st;
                picks.assign(1, 0);
            }
            vsel = std::move(picks);
        }
        std::vector<double> rmsecv(runs), lv(runs);
        for (std::size_t it = 0; it < runs; ++it) {
            std::vector<Index> cols;
            for (Index j = 0; j < p; ++j) {
                if (W[it][static_cast<std::size_t>(j)] != 0.0) cols.push_back(j);
            }
            std::vector<Index> perm;
            if (params.order == 1) {
                st = draws.permutation(ctx, "plscv row order (randperm(m))", n_rows, perm);
                if (st != N4M_OK) return st;
            }
            const selpls::LibPlsCv cv = selpls::libpls_cv(selpls::select_columns(X, cols), y, A,
                                                          params.n_folds, params.pretreatment,
                                                          params.order, perm);
            rmsecv[it] = params.one_sd_rule ? cv.rmsecv_min_1sd : cv.rmsecv_min;
            lv[it] = static_cast<double>(params.one_sd_rule ? cv.opt_lv_1sd : cv.opt_lv);
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        const Index best = selpls::which_min(rmsecv);
        std::vector<std::int64_t> selected;
        for (Index j = 0; j < p; ++j) {
            if (W[static_cast<std::size_t>(best)][static_cast<std::size_t>(j)] != 0.0) selected.push_back(j);
        }
        std::vector<double> wflat;
        for (const auto& w : W) wflat.insert(wflat.end(), w.begin(), w.end());
        out = MethodResult{};
        out.set_double_matrix("coefficients_by_run", wflat, params.n_runs, p);
        out.set_double_matrix("rmsecv_by_run", rmsecv, 1, params.n_runs);
        out.set_double_matrix("n_components_by_run", lv, 1, params.n_runs);
        out.set_double_matrix("ratio_by_run", ratio, 1, params.n_runs);
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_scalar("best_run", static_cast<double>(best));
        out.set_scalar("best_rmsecv", rmsecv[static_cast<std::size_t>(best)]);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_components", static_cast<double>(A));
        out.set_scalar("n_runs", static_cast<double>(params.n_runs));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running CARS selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
