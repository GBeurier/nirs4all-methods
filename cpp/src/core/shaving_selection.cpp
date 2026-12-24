// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Repeated shaving (Mehmood et al. 2012; Mehmood, Saebo & Liland 2020) as
// implemented by R plsVarSel 0.10 shaving for a numeric response:
//   1. min.left < 1 is a fraction: max(1, round(min.left p)); the path
//      sizes are p, then left - max(1, round(prop left)) until no more than
//      min.left remain (R round: half to even);
//   2. at every size: comp = min(n - 1, size, ncomp); kernel PLS (the
//      default plsr algorithm) with mvrCv over the CV segments, comp reduced
//      to n - longest segment - 1 as pls::mvr does; the number of
//      components is the first PRESS minimum (comp.type "CV") or comp
//      ("max"); the error is the CV RMSEP sqrt(PRESS / n) at it;
//   3. the filter (SR on the uncentred X, VIP, LW or |RC|) of the full-row
//      fit with that number of components orders the variables; the
//      smallest ones (R order: ties by position) are removed;
//   4. the returned set is the one of the last error minimum.
// The segments are one permutation of the rows arranged as pls::cvsegments
// "random", or explicit folds.

#include "core/shaving_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>
#include <string>

#include "core/selection_pls.hpp"

namespace n4m::core {

namespace {

using selpls::Matrix;

// plsVarSel::SR(pls, opt.comp, X) with the uncentred X shaving passes.
std::vector<double> selectivity_ratio(const Matrix& X, const std::vector<double>& b) {
    const std::int64_t n = X.rows, p = X.cols;
    double nb = 0.0;
    for (double v : b) nb += v * v;
    nb = std::sqrt(nb);
    std::vector<double> t(static_cast<std::size_t>(n), 0.0);
    for (std::int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (std::int64_t j = 0; j < p; ++j) s += X.at(i, j) * (b[static_cast<std::size_t>(j)] / nb);
        t[static_cast<std::size_t>(i)] = s;
    }
    double tt = 0.0;
    for (double v : t) tt += v * v;
    std::vector<double> out(static_cast<std::size_t>(p), 0.0);
    for (std::int64_t j = 0; j < p; ++j) {
        double s = 0.0;
        for (std::int64_t i = 0; i < n; ++i) s += X.at(i, j) * t[static_cast<std::size_t>(i)];
        const double pj = s / tt;
        double explained = 0.0, residual = 0.0;
        for (std::int64_t i = 0; i < n; ++i) {
            const double xt = t[static_cast<std::size_t>(i)] * pj;
            const double r = X.at(i, j) - xt;
            explained += xt * xt;
            residual += r * r;
        }
        out[static_cast<std::size_t>(j)] = explained / residual;
    }
    return out;
}

std::vector<double> filter_scores(const Matrix& X, const selpls::KernelPls& fit, std::int64_t opt,
                                  std::int32_t filter) {
    const std::int64_t p = X.cols;
    std::vector<double> out(static_cast<std::size_t>(p), 0.0);
    const Matrix& B = fit.coefficients[static_cast<std::size_t>(opt - 1)];
    switch (filter) {
        case kShavingSR: {
            std::vector<double> b(static_cast<std::size_t>(p));
            for (std::int64_t j = 0; j < p; ++j) b[static_cast<std::size_t>(j)] = B.at(j, 0);
            return selectivity_ratio(X, b);
        }
        case kShavingVIP:
            return selpls::vip_scores(fit, opt);
        case kShavingLW:
            for (std::int64_t j = 0; j < p; ++j) {
                out[static_cast<std::size_t>(j)] = std::fabs(fit.loading_weights.at(j, opt - 1));
            }
            return out;
        default:  // kShavingRC
            for (std::int64_t j = 0; j < p; ++j) out[static_cast<std::size_t>(j)] = std::fabs(B.at(j, 0));
            return out;
    }
}

}  // namespace

n4m_status_t select_by_shaving(Context& ctx, const n4m_matrix_view_t& Xv,
                               const n4m_matrix_view_t& Yv, const ShavingParams& params,
                               const std::int64_t* fold_ids, DrawSource& draws,
                               MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const std::int64_t n = X.rows, p = X.cols;
        if (Y.rows != n || Y.cols != 1) {
            ctx.set_error("shaving needs one numeric response with as many rows as X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        // A constant response leaves PLS with no direction to rank variables.
        {
            bool constant = true;
            for (decltype(Y.rows) i = 1; i < Y.rows && constant; ++i) constant = Y.at(i, 0) == Y.at(0, 0);
            if (constant) {
                ctx.set_error("Shaving requires a response with nonzero variance");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        if (params.filter == kShavingSMC) {
            ctx.set_error("shaving filter sMC is not implemented; use SR, VIP, LW or RC");
            return N4M_ERR_UNSUPPORTED;
        }
        if (params.filter < kShavingSR || params.filter > kShavingRC) {
            ctx.set_error("shaving method must be 0 (SR), 1 (VIP), 3 (LW) or 4 (RC)");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (params.n_components < 1 || !(params.prop > 0.0 && params.prop < 1.0) ||
            !(params.min_left > 0.0) || !std::isfinite(params.min_left) ||
            (params.comp_type != 0 && params.comp_type != 1)) {
            ctx.set_error("shaving needs n_components >= 1, prop in (0, 1), min_left > 0 "
                          "and comp_type 0 (CV) or 1 (max)");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        double min_left = params.min_left;
        if (min_left < 1.0) {
            min_left = std::max(1.0, std::nearbyint(min_left * static_cast<double>(p)));
        }
        if (!(static_cast<double>(p) > min_left)) {
            ctx.set_error("shaving needs more columns than min_left");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        // Path sizes (plsVarSel nrep / rems).
        std::vector<std::int64_t> sizes{p};
        for (std::int64_t left = p; static_cast<double>(left) > min_left;) {
            left -= std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::nearbyint(params.prop * static_cast<double>(left))));
            sizes.push_back(left);
        }
        if (sizes.back() < 1) {
            ctx.set_error("the shaving path removes every column; raise min_left");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        std::vector<std::vector<std::int64_t>> segments;
        if (fold_ids != nullptr) {
            std::int64_t k = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                if (fold_ids[i] < 0) {
                    ctx.set_error("fold_ids must be non-negative");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                k = std::max(k, fold_ids[i] + 1);
            }
            segments.assign(static_cast<std::size_t>(k), {});
            for (std::int64_t i = 0; i < n; ++i) {
                segments[static_cast<std::size_t>(fold_ids[i])].push_back(i);
            }
            for (const auto& s : segments) {
                if (s.empty()) {
                    ctx.set_error("every fold id in [0, max] must hold rows");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
            }
        } else {
            if (params.n_segments < 2 || params.n_segments > n) {
                ctx.set_error("n_segments must be in [2, n_samples]");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            std::vector<std::int64_t> perm;
            st = draws.permutation(ctx, "CV segments (cvsegments sample(n))",
                                   static_cast<std::size_t>(n), perm);
            if (st != N4M_OK) return st;
            segments = selpls::random_segments(n, params.n_segments, perm);
        }

        const auto nrep = static_cast<std::int64_t>(sizes.size());
        std::vector<double> error, comps, nvar, scores_matrix(static_cast<std::size_t>(nrep * p), 0.0);
        std::vector<std::vector<std::int64_t>> variables;
        std::vector<std::int64_t> left_vec(static_cast<std::size_t>(p));
        std::iota(left_vec.begin(), left_vec.end(), std::int64_t{0});
        for (std::int64_t i = 0; i < nrep; ++i) {
            const auto size = static_cast<std::int64_t>(left_vec.size());
            const Matrix Xs = selpls::select_columns(X, left_vec);
            const std::int64_t comp = std::min({n - 1, size, std::int64_t{params.n_components}});
            const selpls::MvrCv cv = selpls::mvr_cv(Xs, Y, comp, segments);
            if (comp < 1 || cv.ncomp < 1) {
                ctx.set_error("too few rows outside the largest CV segment for a PLS component");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            std::int64_t opt = comp;
            if (params.comp_type == 0) {
                std::vector<double> press(static_cast<std::size_t>(cv.ncomp));
                for (std::int64_t a = 0; a < cv.ncomp; ++a) press[static_cast<std::size_t>(a)] = cv.press.at(0, a);
                opt = selpls::which_min(press) + 1;
            } else if (cv.ncomp < comp) {
                ctx.set_errorf("comp.type max needs %lld components, but the CV segments allow %lld",
                               static_cast<long long>(comp), static_cast<long long>(cv.ncomp));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            const selpls::KernelPls fit = selpls::kernelpls_fit(Xs, Y, std::min(comp, cv.ncomp));
            error.push_back(std::sqrt(cv.press.at(0, opt - 1) / static_cast<double>(n)));
            comps.push_back(static_cast<double>(opt));
            nvar.push_back(static_cast<double>(size));
            variables.push_back(left_vec);
            const std::vector<double> w = filter_scores(Xs, fit, opt, params.filter);
            for (std::int64_t j = 0; j < size; ++j) {
                scores_matrix[static_cast<std::size_t>(i * p + left_vec[static_cast<std::size_t>(j)])] =
                    w[static_cast<std::size_t>(j)];
            }
            if (i + 1 < nrep) {
                const std::int64_t rem = sizes[static_cast<std::size_t>(i)] -
                                         sizes[static_cast<std::size_t>(i + 1)];
                std::vector<std::int64_t> order(static_cast<std::size_t>(size));
                std::iota(order.begin(), order.end(), std::int64_t{0});
                std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
                    return w[static_cast<std::size_t>(a)] < w[static_cast<std::size_t>(b)];
                });
                std::vector<std::int64_t> keep(order.begin() + rem, order.end());
                std::sort(keep.begin(), keep.end());
                std::vector<std::int64_t> next;
                next.reserve(keep.size());
                for (std::int64_t k : keep) next.push_back(left_vec[static_cast<std::size_t>(k)]);
                left_vec = std::move(next);
            }
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        selpls::which_min(error);  // refuses when no error is a number
        // min.red: the last minimum of the error path.
        std::int64_t best = 0;
        for (std::int64_t i = 1; i < nrep; ++i) {
            if (error[static_cast<std::size_t>(i)] <= error[static_cast<std::size_t>(best)]) best = i;
        }
        out = MethodResult{};
        out.set_double_matrix("rmse_by_step", error, 1, nrep);
        out.set_double_matrix("components_by_step", comps, 1, nrep);
        out.set_double_matrix("retained_counts", nvar, 1, nrep);
        out.set_double_matrix("filter_scores", std::move(scores_matrix), nrep, p);
        out.set_int64_vector("selected_indices", variables[static_cast<std::size_t>(best)]);
        out.set_scalar("best_step", static_cast<double>(best));
        out.set_scalar("best_rmse", error[static_cast<std::size_t>(best)]);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_targets", 1.0);
        out.set_scalar("n_components", static_cast<double>(params.n_components));
        out.set_scalar("method", static_cast<double>(params.filter));
        out.set_scalar("prop", params.prop);
        out.set_scalar("min_left", min_left);
        out.set_scalar("comp_type", static_cast<double>(params.comp_type));
        out.set_scalar("n_segments", static_cast<double>(segments.size()));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running shaving selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
