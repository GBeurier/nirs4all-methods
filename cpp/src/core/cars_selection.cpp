// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Li et al. (2009), Fig. 3: fit on the incoming set and validate the draw.
// The separate compatibility path below follows libPLS 1.95 carspls(X, y, A, fold, method, num, selectLV, 1, order):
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

#include "core/mse_cv_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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
            ctx.set_error("CARS single chain takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const Index Q = static_cast<Index>(std::floor(static_cast<double>(m) * params.sample_ratio));
        if (params.n_runs < 2 || params.n_components < 1 || params.n_folds < 2 ||
            params.n_folds > m || params.order < 0 || params.order > 2 || p < 2 || Q < 3) {
            ctx.set_error("CARS needs n_runs >= 2, n_components >= 1, n_folds in [2, n], order "
                          "in {0, 1, 2}, >= 2 variables and >= 4 rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto n_rows = static_cast<std::size_t>(m);
        std::vector<double> y(n_rows);
        for (Index i = 0; i < m; ++i) y[static_cast<std::size_t>(i)] = Y.at(i, 0);
        // A constant response gives zero PLS coefficients, so CARS has no
        // variable to weight (libPLS randsample fails on all-zero weights).
        if (std::all_of(y.begin(), y.end(), [&](double v) { return v == y.front(); })) {
            ctx.set_error("CARS requires a response with nonzero variance");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const Index A = std::min({m, p, static_cast<Index>(params.n_components)});
        const bool endpoints = !params.libpls_chain || params.final_ratio != 0.0 || params.initial_ratio != 1.0;
        const double end = params.final_ratio > 0.0 ? params.final_ratio : 2.0 / static_cast<double>(p);
        if (end > params.initial_ratio || params.initial_ratio > 1.0) {
            ctx.set_error("CARS variable fractions require 0 < end <= start <= 1");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const double b = std::log(params.initial_ratio / end) / (params.n_runs - 1);
        const double a = std::exp(b);
        std::vector<Index> vsel(static_cast<std::size_t>(p));
        std::iota(vsel.begin(), vsel.end(), Index{0});
        const auto runs = static_cast<std::size_t>(params.n_runs);
        std::vector<std::vector<double>> W(runs, std::vector<double>(static_cast<std::size_t>(p), 0.0));
        std::vector<double> ratio(runs);
        std::vector<std::vector<Index>> subsets(runs);
        for (std::size_t it = 0; it < runs; ++it) {
            std::vector<Index> perm;
            st = draws.permutation(ctx, "Monte Carlo sampling (randperm(m))", n_rows, perm);
            if (st != N4M_OK) return st;
            std::vector<Index> cal(perm.begin(), perm.begin() + Q);
            const Matrix Xcal = selpls::select_columns(selpls::select_rows(X, cal), vsel);
            std::vector<double> ycal(static_cast<std::size_t>(Q));
            for (Index i = 0; i < Q; ++i) ycal[static_cast<std::size_t>(i)] = y[static_cast<std::size_t>(cal[static_cast<std::size_t>(i)])];
            const selpls::RmsecvPls fit = selpls::rmsecv_pls_fit(Xcal, ycal, A, params.pretreatment);
            const std::vector<double>& coefficients =
                params.original_coefficients ? fit.regcoef_original : fit.regcoef_pretreat;
            std::vector<double>& w = W[it];
            for (std::size_t k = 0; k < vsel.size(); ++k) w[static_cast<std::size_t>(vsel[k])] = coefficients[k];
            std::vector<double> aw(w.size());
            for (std::size_t j = 0; j < w.size(); ++j) aw[j] = std::abs(w[j]);
            std::vector<Index> order(static_cast<std::size_t>(p));
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index l, Index r) {
                return -aw[static_cast<std::size_t>(l)] < -aw[static_cast<std::size_t>(r)];
            });
            // The libPLS default evaluates the decay after each draw.
            // With explicit endpoints include both limits in the run grid.
            ratio[it] = endpoints
                ? (it + 1 == runs ? end : params.initial_ratio * std::exp(-b * static_cast<double>(it)))
                : a * std::exp(-b * static_cast<double>(it + 2));
            const auto rounded = static_cast<Index>(std::round(static_cast<double>(p) * ratio[it]));
            const auto K = endpoints ? std::max<Index>(1, rounded) : rounded;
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
            if (params.libpls_chain) {
                for (Index j = 0; j < p; ++j) {
                    if (w[static_cast<std::size_t>(j)] != 0.0) subsets[it].push_back(j);
                }
            } else {
                subsets[it] = vsel;
            }
        }
        std::vector<double> rmsecv(runs), lv(runs);
        for (std::size_t it = 0; it < runs; ++it) {
            const auto& cols = subsets[it];
            if (cols.empty()) {
                rmsecv[it] = std::numeric_limits<double>::infinity();
                lv[it] = 0.0;
                continue;
            }
            std::vector<Index> perm;
            if (params.order == 1) {
                st = draws.permutation(ctx, "plscv row order (randperm(m))", n_rows, perm);
                if (st != N4M_OK) return st;
            }
            const selpls::RmsecvCv cv = selpls::rmsecv_cv(selpls::select_columns(X, cols), y, A,
                                                          params.n_folds, params.pretreatment,
                                                          params.order, perm);
            rmsecv[it] = params.one_sd_rule ? cv.rmsecv_min_1sd : cv.rmsecv_min;
            lv[it] = static_cast<double>(params.one_sd_rule ? cv.opt_lv_1sd : cv.opt_lv);
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        const Index best = selpls::which_min(rmsecv);
        if (!std::isfinite(rmsecv[static_cast<std::size_t>(best)])) {
            ctx.set_error("CARS found no run with a nonzero PLS coefficient");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        auto selected = subsets[static_cast<std::size_t>(best)];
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

namespace n4m::core::mse_cv {

n4m_status_t cars(Context& ctx, const Matrix& X, const Matrix& Y, CarsOptions p,
                  DrawSource& draws, MethodResult& out) {
    const auto calibration = static_cast<Index>(static_cast<double>(X.rows) * p.fit_ratio);
    if (p.top_k < 1 || p.top_k >= X.cols || calibration < 2) {
        ctx.set_error("CARS fixed-size chains requires top_k in [1, p - 1] and at least two sampled rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    Indices seeds(size(p.cars_runs));
    auto st = n4m_draws_integers(draws.c(), "CARS fixed-size chains run seeds", 0, 1000001, seeds.data(),
                                seeds.size());
    if (st != N4M_OK) return st;

    std::vector<double> votes(size(X.cols), 0.0);
    std::vector<double> mse_by_run;
    Indices best;
    double best_mse = std::numeric_limits<double>::infinity();
    const double exponent = std::log(static_cast<double>(X.cols) / 2.0) /
                            static_cast<double>(p.sample_runs - 1);
    for (auto seed : seeds) {
        DrawSource own(static_cast<std::uint64_t>(seed));
        auto& stream = draws.external() ? draws : own;
        auto active = indices(X.cols);
        for (Index step = 0; step < p.sample_runs; ++step) {
            Indices rows;
            st = stream.distinct(ctx, "CARS fixed-size chains calibration choice", size(calibration),
                                 size(X.rows), {}, rows);
            if (st != N4M_OK) return st;
            const auto xcal = selpls::select_columns(selpls::select_rows(X, rows), active);
            std::unique_ptr<Model> model;
            st = fit_pls(ctx, xcal, selpls::select_rows(Y, rows), p.pls, model);
            if (st != N4M_OK) return st;

            std::vector<double> negative_weights(size(X.cols), 0.0);
            for (std::size_t j = 0; j < active.size(); ++j) {
                negative_weights[size(active[j])] = -absolute_coefficient(*model, j);
            }
            const auto scheduled = std::max(p.top_k, static_cast<Index>(
                std::exp(-exponent * static_cast<double>(step)) * static_cast<double>(X.cols)
                + 1e-10));
            auto candidates = ascending_rank(negative_weights);
            candidates.resize(size(scheduled));
            std::vector<double> weights;
            for (auto j : candidates) weights.push_back(-negative_weights[size(j)]);
            const auto positives = std::count_if(weights.begin(), weights.end(),
                                                 [](double w) { return w > 0.0; });
            if (positives < p.top_k) {
                ctx.set_error("CARS fixed-size chains has fewer positive PLS weights than top_k");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            Indices base, rest;
            st = stream.distinct(ctx, "CARS fixed-size chains fixed support choice", size(p.top_k),
                                 candidates.size(), weights, base);
            if (st != N4M_OK) return st;
            st = stream.choices(ctx, "CARS fixed-size chains additional wavelengths", size(scheduled - p.top_k),
                                candidates.size(), weights, rest);
            if (st != N4M_OK) return st;
            active.clear();
            for (auto pos : base) active.push_back(candidates[size(pos)]);
            for (auto pos : rest) active.push_back(candidates[size(pos)]);
            std::sort(active.begin(), active.end());
            active.erase(std::unique(active.begin(), active.end()), active.end());
            if (active.size() == size(p.top_k)) break;
        }
        double mse = 0.0;
        st = cross_validate(ctx, selpls::select_columns(X, active), Y, p.pls, mse);
        if (st != N4M_OK) return st;
        mse_by_run.push_back(mse);
        for (auto col : active) ++votes[size(col)];
        if (mse < best_mse) {
            best_mse = mse;
            best = std::move(active);
        }
    }
    st = draws.finish(ctx);
    if (st != N4M_OK) return st;
    if (best.empty()) {
        ctx.set_error("CARS fixed-size chains found no finite CV score");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    for (auto& vote : votes) vote /= static_cast<double>(p.cars_runs);
    out.set_int64_vector("selected_indices", std::move(best));
    out.set_double_matrix("feature_importance", std::move(votes), 1, X.cols);
    out.set_double_matrix("cv_mse_by_run", std::move(mse_by_run), 1, p.cars_runs);
    out.set_scalar("cv_mse", best_mse);
    return N4M_OK;
}

}  // namespace n4m::core::mse_cv

namespace n4m::core {
namespace {

double replicate_path_rmsecv(const Matrix& X, const Matrix& Y, Index components, Index folds,
                       const std::vector<Index>& fold_permutation) {
    double sse = 0.0;
    Index predicted = 0;
    for (Index fold = 0; fold < folds; ++fold) {
        std::vector<Index> train, test;
        for (Index row = 0; row < X.rows; ++row) {
            (fold_permutation[static_cast<std::size_t>(row)] % folds == fold ? test : train)
                .push_back(row);
        }
        // The R helper catches errors in plsr/predict and skips those folds.
        if (train.size() < 3 || test.empty() || components >= static_cast<Index>(train.size())) {
            continue;
        }
        const auto fit = selpls::kernelpls_fit(selpls::select_rows(X, train),
                                               selpls::select_rows(Y, train), components);
        const auto prediction = selpls::kernelpls_predict(fit, selpls::select_rows(X, test),
                                                           components);
        for (std::size_t j = 0; j < test.size(); ++j) {
            const double error = prediction.v[j] - Y.at(test[j], 0);
            sse += error * error;
        }
        predicted += static_cast<Index>(test.size());
    }
    return predicted == 0 ? std::numeric_limits<double>::infinity()
                          : std::sqrt(sse / static_cast<double>(predicted));
}

}  // namespace

n4m_status_t select_by_cars_replicate_path(Context& ctx, const n4m_matrix_view_t& Xv,
                                 const n4m_matrix_view_t& Yv, Index components, Index folds,
                                 Index max_iter, Index replicates, DrawSource& draws,
                                 MethodResult& out) {
    Matrix X, Y;
    auto st = selpls::read_dense(ctx, Xv, "X", X);
    if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
    if (st != N4M_OK) return st;
    if (Y.cols != 1 || Y.rows != X.rows || X.rows < 4 || X.cols < 5) {
        ctx.set_error("CARS replicate path needs at least four rows, five columns and one response");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    folds = std::min(folds, X.rows / 2);
    const Index calibration = std::min(X.rows, std::max<Index>(10, static_cast<Index>(
        0.8 * static_cast<double>(X.rows))));
    auto active = mse_cv::indices(X.cols);
    std::vector<Index> best, counts;
    std::vector<double> rmsecv;
    double best_score = std::numeric_limits<double>::infinity();

    for (Index step = 0; step < max_iter; ++step) {
        const auto budget = static_cast<Index>(std::ceil(static_cast<double>(X.cols) / 4.0 *
                                                  std::exp(-static_cast<double>(step) / 2.0)));
        if (budget < 2) break;
        std::vector<Index> step_best;
        double step_score = std::numeric_limits<double>::infinity();
        for (Index run = 0; run < replicates; ++run) {
            std::vector<Index> rows;
            st = draws.distinct(ctx, "CARS replicate path calibration sample",
                                mse_cv::size(calibration), mse_cv::size(X.rows), {}, rows);
            if (st != N4M_OK) return st;
            const auto used = std::min({calibration - 1, static_cast<Index>(active.size()),
                                        components});
            const auto fit = selpls::kernelpls_fit(
                selpls::select_columns(selpls::select_rows(X, rows), active),
                selpls::select_rows(Y, rows), used);
            auto candidate = active;
            if (static_cast<Index>(active.size()) > budget) {
                auto weights = fit.coefficients[mse_cv::size(used - 1)].v;
                for (auto& w : weights) w = std::abs(w);
                const auto positives =
                    std::count_if(weights.begin(), weights.end(), [](double w) { return w > 0.0; });
                if (positives == 0 || !std::all_of(weights.begin(), weights.end(),
                                                   [](double w) { return std::isfinite(w); })) {
                    weights.clear();
                } else if (positives < budget) {
                    // R's weighted sample throws when it lacks sufficient positive weights.
                    continue;
                }
                std::vector<Index> positions;
                st = draws.distinct(ctx, "CARS replicate path weighted wavelength sample",
                                    mse_cv::size(budget), active.size(), weights, positions);
                if (st != N4M_OK) return st;
                candidate.clear();
                for (auto pos : positions) candidate.push_back(active[mse_cv::size(pos)]);
            }
            std::vector<Index> partition;
            st = draws.permutation(ctx, "CARS replicate path CV fold assignment",
                                   mse_cv::size(X.rows), partition);
            if (st != N4M_OK) return st;
            const auto ncomp = std::min({X.rows - 1, static_cast<Index>(candidate.size()),
                                         components});
            const double score = replicate_path_rmsecv(selpls::select_columns(X, candidate), Y, ncomp,
                                                 folds, partition);
            if (step_best.empty() || score < step_score) {
                step_score = score;
                step_best = std::move(candidate);
            }
        }
        if (step_best.empty()) break;
        counts.push_back(static_cast<Index>(step_best.size()));
        rmsecv.push_back(step_score);
        if (step_score < best_score) {
            best_score = step_score;
            best = step_best;
        }
        active = std::move(step_best);
    }
    st = draws.finish(ctx);
    if (st != N4M_OK) return st;
    if (best.empty()) {
        ctx.set_error("CARS replicate path found no finite CV score");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    std::sort(best.begin(), best.end());
    out.set_int64_vector("selected_indices", std::move(best));
    const auto steps = static_cast<Index>(counts.size());
    out.set_int64_vector("num_features_history", std::move(counts));
    out.set_double_matrix("rmsecv_history", std::move(rmsecv), 1, steps);
    out.set_scalar("best_rmsecv", best_score);
    return N4M_OK;
}

}  // namespace n4m::core
