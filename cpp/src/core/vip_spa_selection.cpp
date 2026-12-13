// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/vip_spa_selection.hpp"

#include "core/auswahl_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "core/config.hpp"
#include "core/model.hpp"
#include "core/variable_importance.hpp"

namespace n4m::core {

n4m_status_t select_by_vip_spa(Context& ctx,
                               const n4m_matrix_view_t& Xcal,
                               const n4m_matrix_view_t& ycal,
                               const n4m_matrix_view_t* Xval,
                               const n4m_matrix_view_t* yval,
                               std::int32_t n_components,
                               double vip_threshold,
                               const SpaParams& params,
                               MethodResult& out) {
    try {
        if (!std::isfinite(vip_threshold) || vip_threshold < 0.0) {
            ctx.set_errorf("VIP-SPA vip_threshold must be finite and >= 0; got %g", vip_threshold);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (n_components < 1 || n_components > Xcal.cols || n_components >= Xcal.rows) {
            ctx.set_errorf("VIP-SPA n_components must be in [1, min(p, n - 1)]; got %d",
                           static_cast<int>(n_components));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        Config cfg;
        cfg.algorithm = N4M_ALGO_PLS_REGRESSION;
        cfg.solver = N4M_SOLVER_SIMPLS;
        cfg.deflation = N4M_DEFLATION_REGRESSION;
        cfg.n_components = n_components;
        cfg.center_x = 1;
        cfg.scale_x = 0;
        cfg.center_y = 1;
        cfg.scale_y = 0;
        cfg.store_scores = 1;
        std::unique_ptr<Model> model;
        n4m_status_t st = fit_model(ctx, cfg, Xcal, ycal, model);
        if (st != N4M_OK) return st;
        std::vector<double> vip;
        st = compute_vip_scores(ctx, *model, vip);
        if (st != N4M_OK) return st;
        const auto p = static_cast<std::size_t>(Xcal.cols);
        if (vip.size() != p) {
            ctx.set_error("VIP-SPA: VIP score length does not match the feature count");
            return N4M_ERR_INTERNAL;
        }
        std::vector<std::int64_t> columns;
        std::size_t best = 0;
        for (std::size_t j = 0; j < p; ++j) {
            if (vip[j] > vip_threshold) columns.push_back(static_cast<std::int64_t>(j));
            if (vip[j] > vip[best]) best = j;
        }
        if (columns.empty()) columns.push_back(static_cast<std::int64_t>(best));
        std::vector<double> mask(p, 0.0);
        for (const std::int64_t j : columns) mask[static_cast<std::size_t>(j)] = 1.0;
        // The candidate count depends on the data: cap m_max (0 already means
        // min(N - 2 or N - 1, K)) at the SPA limit on the candidates. m_min is
        // a floor on the selection and is not capped (select_by_spa refuses it
        // above the limit).
        SpaParams spa = params;
        const std::int64_t limit = std::min<std::int64_t>(
            Xcal.rows - (Xval == nullptr ? 2 : 1), static_cast<std::int64_t>(columns.size()));
        if (limit >= 1 && spa.m_max > limit) spa.m_max = static_cast<std::int32_t>(limit);
        st = select_by_spa(ctx, Xcal, ycal, Xval, yval, columns, spa, out);
        if (st != N4M_OK) return st;
        out.set_double_matrix("vip_scores", std::move(vip), 1, Xcal.cols);
        out.set_double_matrix("vip_mask", std::move(mask), 1, Xcal.cols);
        out.set_scalar("n_candidates", static_cast<double>(columns.size()));
        out.set_scalar("n_components", static_cast<double>(n_components));
        out.set_scalar("vip_threshold", vip_threshold);
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running VIP-SPA selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core

namespace n4m::core::auswahl {

n4m_status_t vip_spa(Context& ctx, const Matrix& X, const Matrix& Y, Index top_k,
                     PlsOptions options, MethodResult& out) {
    constexpr double threshold = 0.3;
    std::unique_ptr<Model> model;
    auto status = fit_pls(ctx, X, Y, options, model, true);
    if (status != N4M_OK) return status;
    std::vector<double> vip;
    status = compute_vip_scores(ctx, *model, vip);
    if (status != N4M_OK) return status;
    Indices columns;
    std::vector<double> mask(size(X.cols), 0.0);
    for (Index j = 0; j < X.cols; ++j) {
        if (vip[size(j)] > threshold) {
            columns.push_back(j);
            mask[size(j)] = 1.0;
        }
    }
    // When the package receives a null cardinality, its inner SPA re-resolves
    // it on the screened matrix.
    status = spa(ctx, X, Y, columns, cardinality(top_k, static_cast<Index>(columns.size())),
                 options, out);
    if (status != N4M_OK) return status;
    out.set_double_matrix("vip_scores", std::move(vip), 1, X.cols);
    out.set_double_matrix("vip_mask", std::move(mask), 1, X.cols);
    out.set_scalar("n_candidates", static_cast<double>(columns.size()));
    out.set_scalar("vip_threshold", threshold);
    return N4M_OK;
}

}  // namespace n4m::core::auswahl
