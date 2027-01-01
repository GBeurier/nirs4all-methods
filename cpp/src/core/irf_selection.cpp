// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// libPLS 1.95 irf(X, y, N, w, Q, A, method):
//   intervals: the p = n_features - w + 1 windows j..j+w-1 (one per start);
//   V0 = the first Q entries of randperm(p);
//   iteration i = 1..N:
//     nV* = min(p, max(round(randn 0.3 Q + Q), 2));
//     U0 = the sorted union of the columns of V0; B = |regression vector of
//     libPLS pls(X(:, U0), y, A, method)| on the original scale; the score of
//     an interval of V0 is the sum of B over its columns;
//     proposal V*: when nV* > |V0|, d = nV* - |V0|: the first min(3d, k)
//       entries of randperm(k) over the k intervals outside V0 (ascending)
//       are appended to V0, PLS is refitted on their union and the nV*
//       intervals with the largest mean of B (stable descending) are kept;
//       when nV* < |V0|, the nV* largest scores of V0; otherwise V* = V0;
//     RMSECV_min of the unions of V0 and V* by libPLS plscv (10 folds, rows
//     sorted by y, components 1..A);
//     accept with probability 1 when RMSECV* < RMSECV0, otherwise
//     0.1 RMSECV0 / RMSECV*, against u = rand: accepted when p_accept > u;
//     every interval of the resulting V0 is counted once; Q = |V0|.
//   probability = counts / N; ranking by decreasing probability (stable);
//   for j = 1..p, RMSECV_min (plscv, 10 folds, 'center' whatever the
//   pretreatment, as irf.m) of the union of the first j ranked intervals;
//   the selection is the union with the first minimum RMSECV.
// irf.m also reports the first ten ranked intervals (top10), which fails
// below ten intervals; the ranking itself is returned here.

#include "core/irf_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>
#include <vector>

namespace n4m::core {

using selpls::Matrix;
using Index = std::int64_t;

namespace {


std::size_t sz(Index i) { return static_cast<std::size_t>(i); }

}  // namespace

// Sorted union of the windows `ids` (window j covers columns j..j+w-1).
std::vector<Index> window_union(const std::vector<Index>& ids, Index w, Index n_features) {
    std::vector<bool> on(sz(n_features), false);
    for (Index id : ids) {
        for (Index c = id; c < id + w; ++c) on[sz(c)] = true;
    }
    std::vector<Index> cols;
    for (Index c = 0; c < n_features; ++c) {
        if (on[sz(c)]) cols.push_back(c);
    }
    return cols;
}

namespace {

// Sum of |b| of the libPLS fit on `cols` over the columns of each window of
// `ids` (`cols` is their sorted union), summed in ascending column order.
std::vector<double> window_sums(const Matrix& X, const std::vector<double>& y,
                                const std::vector<Index>& ids, const std::vector<Index>& cols,
                                Index w, Index A, const IrfParams& params) {
    const selpls::RmsecvPls fit = selpls::rmsecv_pls_fit(selpls::select_columns(X, cols), y, A, params.pretreatment);
    const std::vector<double>& b =
        params.libpls_units ? fit.regcoef_original : fit.regcoef_pretreat;
    std::vector<double> sums;
    sums.reserve(ids.size());
    for (Index id : ids) {
        const auto first = std::lower_bound(cols.begin(), cols.end(), id) - cols.begin();
        double s = 0.0;
        for (Index k = 0; k < w; ++k) s += std::abs(b[sz(first + k)]);
        sums.push_back(s);
    }
    return sums;
}

// The `keep` entries of `ids` with the largest scores (stable descending).
std::vector<Index> top_by_score(const std::vector<Index>& ids, const std::vector<double>& score,
                                Index keep) {
    std::vector<Index> order(ids.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](Index a, Index b) { return -score[sz(a)] < -score[sz(b)]; });
    std::vector<Index> out;
    for (Index k = 0; k < keep; ++k) out.push_back(ids[sz(order[sz(k)])]);
    return out;
}

double cv_min(const Matrix& X, const std::vector<double>& y, const std::vector<Index>& cols,
              Index A, selpls::Pretreat method, Index folds) {
    static const std::vector<Index> no_perm;
    return selpls::rmsecv_cv(selpls::select_columns(X, cols), y, A, folds, method, 0, no_perm)
        .rmsecv_min;
}

}  // namespace

n4m_status_t select_by_irf(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                           const IrfParams& params, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index n = X.rows, n_features = X.cols;
        if (Y.rows != n || Y.cols != 1) {
            ctx.set_error("IRF RMSECV chain takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const Index w = params.window_size;
        if (params.n_iterations < 1 || params.n_components < 1 || w < 1 || w > n_features ||
            params.initial_intervals < 1 || params.initial_intervals > n_features - w + 1 ||
            n < 2) {
            ctx.set_error("IRF needs n_iterations >= 1, n_components >= 1, window_size in [1, "
                          "n_features], initial_intervals in [1, n_features - window_size + 1] "
                          "and at least 2 rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> y(sz(n));
        for (Index i = 0; i < n; ++i) y[sz(i)] = Y.at(i, 0);
        const Index A = params.n_components;
        const Index p = n_features - w + 1;  // number of windows
        std::vector<Index> perm;
        st = draws.permutation(ctx, "initial intervals (randperm(p))", sz(p), perm);
        if (st != N4M_OK) return st;
        std::vector<Index> v0(perm.begin(), perm.begin() + params.initial_intervals);
        Index Q = params.initial_intervals;
        std::vector<double> counts(sz(p), 0.0), rmsep, n_int;
        for (std::int32_t it = 0; it < params.n_iterations; ++it) {
            double z = 0.0;
            st = draws.normal(ctx, "proposal size (randn(1))", z);
            if (st != N4M_OK) return st;
            const double q = static_cast<double>(Q);
            const Index nvstar =
                std::min<Index>(p, std::max<Index>(static_cast<Index>(std::round(z * params.variance_factor * q + q)), 2));
            const std::vector<Index> u0 = window_union(v0, w, n_features);
            const std::vector<double> sums0 =
                window_sums(X, y, v0, u0, w, A, params);
            const auto nv0 = static_cast<Index>(v0.size());
            const Index d = nvstar - nv0;
            std::vector<Index> vstar;
            if (d > 0) {
                std::vector<bool> in_v0(sz(p), false);
                for (Index j : v0) in_v0[sz(j)] = true;
                std::vector<Index> outside;
                for (Index j = 0; j < p; ++j) {
                    if (!in_v0[sz(j)]) outside.push_back(j);
                }
                const auto k = static_cast<Index>(outside.size());
                std::vector<Index> kperm;
                st = draws.permutation(ctx, "candidate intervals (randperm(k))", sz(k), kperm);
                if (st != N4M_OK) return st;
                std::vector<Index> temp = v0;
                for (Index c = 0; c < std::min<Index>(params.subset_expansion_factor * d, k); ++c) {
                    temp.push_back(outside[sz(kperm[sz(c)])]);
                }
                std::vector<double> means = window_sums(
                    X, y, temp, window_union(temp, w, n_features), w, A, params);
                for (double& m : means) m /= static_cast<double>(w);
                vstar = top_by_score(temp, means, nvstar);
            } else if (d < 0) {
                vstar = top_by_score(v0, sums0, nvstar);
            } else {
                vstar = v0;
            }
            const double r0 = cv_min(X, y, u0, A, params.pretreatment, params.cv);
            const double rs =
                cv_min(X, y, window_union(vstar, w, n_features), A, params.pretreatment, params.cv);
            const double accept = rs < r0 ? 1.0 : params.acceptance_factor * r0 / rs;
            double u = 0.0;
            st = draws.uniform(ctx, "acceptance (rand(1))", u);
            if (st != N4M_OK) return st;
            if (accept > u) {
                v0 = vstar;
                rmsep.push_back(rs);
                n_int.push_back(static_cast<double>(nvstar));
            } else {
                rmsep.push_back(r0);
                n_int.push_back(static_cast<double>(Q));
            }
            for (Index j : v0) counts[sz(j)] += 1.0;
            Q = static_cast<Index>(v0.size());
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        std::vector<double> probability(counts.size());
        for (std::size_t j = 0; j < counts.size(); ++j) {
            probability[j] = counts[j] / params.n_iterations;
        }
        std::vector<Index> rank(sz(p));
        std::iota(rank.begin(), rank.end(), Index{0});
        std::stable_sort(rank.begin(), rank.end(), [&](Index a, Index b) {
            return -probability[sz(a)] < -probability[sz(b)];
        });
        std::vector<double> rmsecv(sz(p));
        std::vector<Index> prefix;
        for (Index j = 0; j < p; ++j) {
            prefix.push_back(rank[sz(j)]);
            rmsecv[sz(j)] = cv_min(X, y, window_union(prefix, w, n_features), A,
                                   params.libpls_units ? selpls::Pretreat::center
                                                       : params.pretreatment,
                                   params.cv);
        }
        const Index best = selpls::which_min(rmsecv);
        const std::vector<Index> selected(prefix.begin(), prefix.begin() + best + 1);
        out = MethodResult{};
        out.set_double_matrix("probability", probability, 1, p);
        out.set_double_matrix("rmsecv_by_iteration", rmsep, 1, params.n_iterations);
        out.set_double_matrix("n_intervals_by_iteration", n_int, 1, params.n_iterations);
        out.set_int64_vector("interval_rank", rank);
        out.set_double_matrix("rmsecv_by_size", rmsecv, 1, p);
        out.set_int64_vector("selected_intervals", selected);
        out.set_int64_vector("selected_indices", window_union(selected, w, n_features));
        out.set_scalar("n_features", static_cast<double>(n_features));
        out.set_scalar("n_intervals", static_cast<double>(p));
        out.set_scalar("n_components", static_cast<double>(A));
        out.set_scalar("n_iterations", static_cast<double>(params.n_iterations));
        out.set_scalar("window_size", static_cast<double>(w));
        out.set_scalar("initial_intervals", static_cast<double>(params.initial_intervals));
        out.set_scalar("best_size", static_cast<double>(best + 1));
        out.set_scalar("best_rmse", rmsecv[sz(best)]);
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running IRF selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
