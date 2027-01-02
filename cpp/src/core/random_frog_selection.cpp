// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// libPLS 1.95 randomfrog_pls(X, y, A, method, N, Q, 'regcoef'):
//   Q = max(Q, 2); V0 = the first Q entries of randperm(p);
//   iteration i = 1..N:
//     nV* = min(p, max(round(randn 0.3 Q + Q), 2));
//     B = |regression vector of libPLS pls(X(:, V0), y, A, method)| on the
//     pretreated scale;
//     proposal V*: when nV* > |V0|, d = nV* - |V0| candidates
//       min(3d, k) = first entries of randperm(k) over the k variables
//       outside V0 are appended to V0, PLS is refitted on that union and
//       the nV* largest |b| (stable descending) are kept; when nV* < |V0|,
//       the nV* largest of B in V0; otherwise V* = V0;
//     RMSECV of V0 and V* by libPLS plscv (3 folds, rows sorted by y);
//     accept with probability 1 when RMSECV* < RMSECV0, otherwise
//     0.1 RMSECV0 / RMSECV*, against u = rand: accepted when p_accept > u;
//     every variable of the resulting V0 is counted once.
//   probability = counts / N; ranking by decreasing probability (stable);
//   the selection is the first top_k variables of the ranking.

#include "core/random_frog_selection.hpp"

#include "core/mse_cv_selection.hpp"
#include "core/irf_selection.hpp"

#include <iterator>

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>

namespace n4m::core {

using selpls::Matrix;
using Index = std::int64_t;

namespace {

std::vector<Index> top_by_abs(const std::vector<Index>& vars, const std::vector<double>& coef,
                              Index keep) {
    std::vector<Index> order(vars.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
        return -std::abs(coef[static_cast<std::size_t>(a)]) < -std::abs(coef[static_cast<std::size_t>(b)]);
    });
    std::vector<Index> out;
    for (Index k = 0; k < keep; ++k) out.push_back(vars[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])]);
    return out;
}

}  // namespace

n4m_status_t select_by_random_frog(Context& ctx, const n4m_matrix_view_t& Xv,
                                   const n4m_matrix_view_t& Yv, const RandomFrogParams& params,
                                   DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index n = X.rows, p = X.cols;
        if (Y.rows != n || Y.cols != 1) {
            ctx.set_error("Random Frog RMSECV chain takes one response with one value "
                          "per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const Index Q0 = std::max<Index>(params.initial_size, 2);
        if (params.n_iterations < 1 || params.n_components < 1 || Q0 > p || n < 4 ||
            params.top_k < 1 || params.top_k > p) {
            ctx.set_error("Random Frog needs n_iterations >= 1, n_components >= 1, initial_size "
                          "<= p, top_k in [1, p] and >= 4 rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> y(static_cast<std::size_t>(n));
        for (Index i = 0; i < n; ++i) y[static_cast<std::size_t>(i)] = Y.at(i, 0);
        const Index A = params.n_components;
        std::vector<Index> perm;
        st = draws.permutation(ctx, "initial subset (randperm(p))", static_cast<std::size_t>(p),
                               perm);
        if (st != N4M_OK) return st;
        std::vector<Index> v0(perm.begin(), perm.begin() + Q0);
        Index Q = Q0;
        std::vector<double> counts(static_cast<std::size_t>(p), 0.0), rmsep, nvar;
        const std::vector<Index> no_perm;
        for (std::int32_t it = 0; it < params.n_iterations; ++it) {
            double z = 0.0;
            st = draws.normal(ctx, "proposal size (randn(1))", z);
            if (st != N4M_OK) return st;
            const Index nvstar = std::min<Index>(
                p, std::max<Index>(static_cast<Index>(std::round(z * params.variance_factor * static_cast<double>(Q) +
                                                                  static_cast<double>(Q))),
                                   2));
            const selpls::RmsecvPls fit0 =
                selpls::rmsecv_pls_fit(selpls::select_columns(X, v0), y, A, params.pretreatment);
            const auto nv0 = static_cast<Index>(v0.size());
            const Index d = nvstar - nv0;
            std::vector<Index> vstar;
            if (d > 0) {
                std::vector<bool> in_v0(static_cast<std::size_t>(p), false);
                for (Index j : v0) in_v0[static_cast<std::size_t>(j)] = true;
                std::vector<Index> outside;
                for (Index j = 0; j < p; ++j) {
                    if (!in_v0[static_cast<std::size_t>(j)]) outside.push_back(j);
                }
                const auto k = static_cast<Index>(outside.size());
                std::vector<Index> kperm;
                st = draws.permutation(ctx, "candidate variables (randperm(k))", outside.size(),
                                       kperm);
                if (st != N4M_OK) return st;
                std::vector<Index> temp = v0;
                for (Index c = 0; c < std::min<Index>(params.subset_expansion_factor * d, k); ++c) temp.push_back(outside[static_cast<std::size_t>(kperm[static_cast<std::size_t>(c)])]);
                const selpls::RmsecvPls fitt =
                    selpls::rmsecv_pls_fit(selpls::select_columns(X, temp), y, A, params.pretreatment);
                vstar = top_by_abs(temp, fitt.regcoef_pretreat, nvstar);
            } else if (d < 0) {
                vstar = top_by_abs(v0, fit0.regcoef_pretreat, nvstar);
            } else {
                vstar = v0;
            }
            const double r0 = selpls::rmsecv_cv(selpls::select_columns(X, v0), y, A, params.cv,
                                                params.pretreatment, 0, no_perm).rmsecv_min;
            selpls::which_min({r0});  // a NaN here would reject every later proposal
            const double rs = selpls::rmsecv_cv(selpls::select_columns(X, vstar), y, A, params.cv,
                                                params.pretreatment, 0, no_perm).rmsecv_min;
            const double accept = rs < r0 ? 1.0 : params.acceptance_factor * r0 / rs;
            double u = 0.0;
            st = draws.uniform(ctx, "acceptance (rand(1))", u);
            if (st != N4M_OK) return st;
            if (accept > u) {
                v0 = vstar;
                rmsep.push_back(rs);
                nvar.push_back(static_cast<double>(nvstar));
            } else {
                rmsep.push_back(r0);
                nvar.push_back(static_cast<double>(Q));
            }
            for (Index j : v0) counts[static_cast<std::size_t>(j)] += 1.0;
            Q = static_cast<Index>(v0.size());
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        std::vector<double> probability(counts.size());
        for (std::size_t j = 0; j < counts.size(); ++j) probability[j] = counts[j] / params.n_iterations;
        std::vector<Index> rank(static_cast<std::size_t>(p));
        std::iota(rank.begin(), rank.end(), Index{0});
        std::stable_sort(rank.begin(), rank.end(), [&](Index a, Index b) {
            return -probability[static_cast<std::size_t>(a)] < -probability[static_cast<std::size_t>(b)];
        });
        std::vector<std::int64_t> selected(rank.begin(), rank.begin() + params.top_k);
        out = MethodResult{};
        out.set_double_matrix("probability", probability, 1, p);
        out.set_double_matrix("rmsecv_by_iteration", rmsep, 1, params.n_iterations);
        out.set_double_matrix("n_variables_by_iteration", nvar, 1, params.n_iterations);
        out.set_int64_vector("variable_rank", rank);
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_components", static_cast<double>(A));
        out.set_scalar("n_iterations", static_cast<double>(params.n_iterations));
        out.set_scalar("initial_size", static_cast<double>(Q0));
        out.set_scalar("top_k", static_cast<double>(params.top_k));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running Random Frog selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core

namespace n4m::core::mse_cv {
namespace {

std::vector<double> frog_weights(const Model& model, const Indices& columns,
                                 const Indices& explore, const FrogOptions& p) {
    if (!p.interval && p.positional_coefficients) {
        std::vector<double> weights(explore.size());
        for (std::size_t j = 0; j < weights.size(); ++j) {
            weights[j] = absolute_coefficient(model, j);
        }
        return weights;
    }
    std::vector<double> weights;
    weights.reserve(explore.size());
    for (auto start : explore) {
        auto pos = std::lower_bound(columns.begin(), columns.end(), start) - columns.begin();
        double total = 0.0;
        for (Index j = 0; j < p.window_width; ++j) {
            total += absolute_coefficient(model, size(pos + j));
        }
        weights.push_back(total);
    }
    return weights;
}

}  // namespace

n4m_status_t frog(Context& ctx, const Matrix& X, const Matrix& Y, FrogOptions p,
                  DrawSource& draws, MethodResult& out) {
    const auto windows = X.cols - p.window_width + 1;
    if (p.window_width < 1 || p.window_width >= X.cols || p.initial < 1 ||
        p.initial > windows ||
        p.pls.components > windows || p.top_k < 1 || p.top_k > (X.cols - 1) / p.window_width) {
        ctx.set_error("Random Frog MSE chain needs valid initial and final support sizes and window width");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    auto all = indices(windows);
    Indices active;
    auto st = draws.distinct(ctx, "Random Frog MSE chain initial choice", size(p.initial), all.size(), {},
                             active);
    if (st != N4M_OK) return st;

    std::vector<double> visits(all.size(), 0.0);
    const auto lower = p.pls.components;
    auto fit = p.pls;
    // The accepted support retains its fold score until the component cap changes.
    Index scored_components = -1;
    double current_mse = 0.0;
    for (Index iteration = 0; iteration < p.iterations; ++iteration) {
        const auto count = static_cast<Index>(active.size());
        const auto count_f = static_cast<double>(count);
        double draw = 0.0;
        st = n4m_draws_normal(draws.c(), "Random Frog MSE chain proposal size", count_f,
                              count_f * p.variance, &draw, 1);
        if (st != N4M_OK) return st;
        // Python round ties to even, independent of the ambient FP rounding mode.
        const double integer = std::floor(draw);
        const double fraction = draw - integer;
        const double rounded = integer + ((fraction > 0.5 ||
                                           (fraction == 0.5 && std::fmod(integer, 2.0) != 0.0))
                                              ? 1.0 : 0.0);
        const auto proposed = static_cast<Index>(std::clamp(
            rounded, static_cast<double>(lower), static_cast<double>(windows)));
        if (proposed != count) {
            auto explore = active;
            if (proposed > count) {
                std::sort(explore.begin(), explore.end());
                Indices remaining, positions;
                std::set_difference(all.begin(), all.end(), explore.begin(), explore.end(),
                                    std::back_inserter(remaining));
                const auto available = static_cast<Index>(remaining.size());
                const auto increase = proposed - count;
                const auto sample = p.expansion > available / increase
                                        ? available
                                        : p.expansion * increase;
                st = draws.distinct(ctx, "Random Frog MSE chain expansion choice", size(sample),
                                    remaining.size(), {}, positions);
                if (st != N4M_OK) return st;
                for (auto pos : positions) explore.push_back(remaining[size(pos)]);
                std::sort(explore.begin(), explore.end());
            }
            const auto columns = window_union(explore, p.window_width, X.cols);
            const auto candidate_data = selpls::select_columns(X, columns);
            double ignored = 0.0;
            st = cross_validate(ctx, candidate_data, Y, fit, ignored);
            if (st != N4M_OK) return st;
            std::unique_ptr<Model> model;
            st = fit_pls(ctx, candidate_data, Y, fit, model);
            if (st != N4M_OK) return st;
            fit.components = model->n_components;
            const auto ranking = top(frog_weights(*model, columns, explore, p), proposed, p.package_order && !p.interval);
            Indices candidate;
            for (auto pos : ranking) candidate.push_back(explore[size(pos)]);

            double candidate_mse = 0.0;
            fit.components = std::min(fit.components, count);
            if (scored_components != fit.components) {
                const auto current_columns = window_union(active, p.window_width, X.cols);
                st = cross_validate(ctx, selpls::select_columns(X, current_columns), Y, fit,
                                    current_mse);
                if (st != N4M_OK) return st;
                scored_components = fit.components;
            }
            fit.components = std::min(fit.components, proposed);
            const auto next_columns = window_union(candidate, p.window_width, X.cols);
            st = cross_validate(ctx, selpls::select_columns(X, next_columns), Y, fit,
                                candidate_mse);
            if (st != N4M_OK) return st;
            bool accept = candidate_mse <= current_mse;
            if (!accept) {
                double uniform = 0.0;
                st = draws.uniform(ctx, "Random Frog MSE chain worse proposal acceptance", uniform);
                if (st != N4M_OK) return st;
                accept = uniform < p.acceptance * current_mse / candidate_mse;
            }
            if (accept) {
                active = std::move(candidate);
                current_mse = candidate_mse;
                scored_components = fit.components;
            }
        }
        for (auto j : active) ++visits[size(j)];
    }
    st = draws.finish(ctx);
    if (st != N4M_OK) return st;

    Indices chosen;
    if (p.interval) {
        auto available = visits;
        for (Index pick = 0; pick < p.top_k; ++pick) {
            auto best = std::max_element(available.begin(), available.end());
            if (*best < 0.0 && !p.package_order) {
                ctx.set_error("IRF MSE chain ran out of disjoint windows");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            const Index start = best - available.begin();
            chosen.push_back(start);
            std::fill(available.begin() + std::max<Index>(0, start - p.window_width + 1),
                      available.begin() + std::min(windows, start + p.window_width), -1.0);
        }
        out.set_int64_vector("selected_window_starts", chosen);
    } else {
        chosen = top(visits, p.top_k, p.package_order);
    }
    out.set_int64_vector("selected_indices", window_union(chosen, p.window_width, X.cols));
    out.set_double_matrix("frequencies", std::move(visits), 1, windows);
    return N4M_OK;
}

}  // namespace n4m::core::mse_cv
