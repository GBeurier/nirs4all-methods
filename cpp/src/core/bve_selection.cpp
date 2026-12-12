// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// BVE-PLS (Fernández Pierna et al. 2009) as implemented by R plsVarSel 0.10
// bve_pls for a numeric response:
//   1. split the rows by one permutation (R sample(n)): the first
//      floor(n ratio) rows of the permutation calibrate, the others test;
//   2. repeat: co = min(ncomp, columns - 1); leave-one-out kernel PLS on the
//      calibration rows; a = first minimum of the PRESS of the first
//      response; refit with a components; record the test error
//      sqrt(sum (y_test - yhat)^2) of the current set; remove the variables
//      with VIP < VIP.threshold, or the ncomp smallest VIPs when no more than
//      ncomp + 1 fall under it; drop calibration columns of zero variance;
//      record the remaining set; stop when no more than ncomp + 1 remain;
//   3. return the set recorded at the iteration whose test error is the
//      first minimum. As in plsVarSel, the error of iteration i is measured
//      before its removal and the set returned is the one after it.

#include "core/bve_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <utility>

#include "core/rep_selection.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

namespace {

using selpls::Matrix;

bool constant_column(const Matrix& X, std::int64_t j) {
    for (std::int64_t i = 1; i < X.rows; ++i) {
        if (X.at(i, j) != X.at(0, j)) return false;
    }
    return true;
}

Matrix drop_columns(const Matrix& X, const std::vector<std::int64_t>& positions) {
    std::vector<bool> drop(static_cast<std::size_t>(X.cols), false);
    for (std::int64_t j : positions) drop[static_cast<std::size_t>(j)] = true;
    std::vector<std::int64_t> keep;
    for (std::int64_t j = 0; j < X.cols; ++j) {
        if (!drop[static_cast<std::size_t>(j)]) keep.push_back(j);
    }
    return selpls::select_columns(X, keep);
}

std::vector<std::int64_t> drop_positions(const std::vector<std::int64_t>& values,
                                         const std::vector<std::int64_t>& positions) {
    std::vector<bool> drop(values.size(), false);
    for (std::int64_t j : positions) drop[static_cast<std::size_t>(j)] = true;
    std::vector<std::int64_t> out;
    for (std::size_t j = 0; j < values.size(); ++j) {
        if (!drop[j]) out.push_back(values[j]);
    }
    return out;
}

}  // namespace

n4m_status_t vip_elimination_path(Context& ctx, const selpls::Matrix& X, const selpls::Matrix& Y,
                                  const VipEliminationParams& params, DrawSource& draws,
                                  VipEliminationPath& out) {
    const std::int64_t n = X.rows, p = X.cols, ncomp = params.n_components;
    const auto K = static_cast<std::int64_t>(std::floor(static_cast<double>(n) * params.ratio));
    if (ncomp < 1 || p < ncomp + 2) {
        ctx.set_errorf("n_components must be in [1, n_features - 2]; got %d",
                       static_cast<int>(ncomp));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n - K < 2 || std::min(ncomp, p - 1) > K - 1) {
        ctx.set_error("ratio must leave at least two test rows and n_components + 1 "
                      "calibration rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<std::int64_t> perm;
    n4m_status_t st =
        draws.permutation(ctx, "calibration split (sample(n))", static_cast<std::size_t>(n), perm);
    if (st != N4M_OK) return st;
    std::vector<std::int64_t> cal(perm.begin(), perm.begin() + K), test;
    {
        std::vector<bool> in_cal(static_cast<std::size_t>(n), false);
        for (std::int64_t i : cal) in_cal[static_cast<std::size_t>(i)] = true;
        for (std::int64_t i = 0; i < n; ++i) {
            if (!in_cal[static_cast<std::size_t>(i)]) test.push_back(i);
        }
    }
    Matrix Zcal = selpls::select_rows(X, cal), Ztest = selpls::select_rows(X, test);
    const Matrix ycal = selpls::select_rows(Y, cal), ytest = selpls::select_rows(Y, test);
    out = VipEliminationPath{};
    out.calibration_rows = cal;
    std::vector<std::int64_t> variables(static_cast<std::size_t>(p));
    std::iota(variables.begin(), variables.end(), std::int64_t{0});
    const auto loo = selpls::loo_segments(K);
    for (;;) {
        const std::int64_t co = std::min(ncomp, Zcal.cols - 1);
        if (co < 1 || co > K - 1) {
            ctx.set_error("the elimination left too few calibration columns for the PLS fit");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        const selpls::MvrCv cv = selpls::mvr_cv(Zcal, ycal, co, loo);
        if (cv.ncomp < 1) {
            ctx.set_error("too few calibration rows for leave-one-out PLS");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> press(static_cast<std::size_t>(cv.ncomp));
        for (std::int64_t a = 0; a < cv.ncomp; ++a) press[static_cast<std::size_t>(a)] = cv.press.at(0, a);
        const std::int64_t opt = selpls::which_min(press) + 1;
        const selpls::KernelPls fit = selpls::kernelpls_fit(Zcal, ycal, opt);
        const Matrix pred = selpls::kernelpls_predict(fit, Ztest, opt);
        double sse = 0.0;
        std::vector<double> flat;
        flat.reserve(static_cast<std::size_t>(pred.rows * pred.cols));
        for (std::int64_t r = 0; r < pred.cols; ++r) {
            for (std::int64_t i = 0; i < pred.rows; ++i) {
                const double e = ytest.at(i, r) - pred.at(i, r);
                sse += e * e;
                flat.push_back(pred.at(i, r));
            }
        }
        out.test_error.push_back(std::sqrt(sse));
        out.test_predictions.push_back(std::move(flat));
        out.n_components.push_back(opt);
        const std::vector<double> vip = selpls::plsvarsel_vip(fit, opt);
        std::vector<std::int64_t> removal;
        for (std::size_t j = 0; j < vip.size(); ++j) {
            if (vip[j] < params.vip_threshold) removal.push_back(static_cast<std::int64_t>(j));
        }
        if (static_cast<std::int64_t>(removal.size()) <= ncomp + 1) {
            std::vector<std::int64_t> order(vip.size());
            std::iota(order.begin(), order.end(), std::int64_t{0});
            std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
                return vip[static_cast<std::size_t>(a)] < vip[static_cast<std::size_t>(b)];
            });
            removal.assign(order.begin(), order.begin() + ncomp);
        }
        variables = drop_positions(variables, removal);
        Zcal = drop_columns(Zcal, removal);
        Ztest = drop_columns(Ztest, removal);
        std::vector<std::int64_t> constant;
        for (std::int64_t j = 0; j < Zcal.cols; ++j) {
            if (constant_column(Zcal, j)) constant.push_back(j);
        }
        if (!constant.empty()) {
            variables = drop_positions(variables, constant);
            Zcal = drop_columns(Zcal, constant);
            Ztest = drop_columns(Ztest, constant);
        }
        out.variables.push_back(variables);
        if (Zcal.cols <= ncomp + 1) break;
    }
    out.best = selpls::which_min(out.test_error);
    return N4M_OK;
}

void publish_path(const VipEliminationPath& path, const std::string& prefix, MethodResult& out) {
    const auto iters = static_cast<std::int64_t>(path.test_error.size());
    out.set_double_matrix(prefix + "test_error_by_iteration", path.test_error, 1, iters);
    std::vector<double> counts, comps;
    for (const auto& v : path.variables) counts.push_back(static_cast<double>(v.size()));
    for (std::int64_t a : path.n_components) comps.push_back(static_cast<double>(a));
    out.set_double_matrix(prefix + "retained_by_iteration", counts, 1, iters);
    out.set_double_matrix(prefix + "n_components_by_iteration", comps, 1, iters);
}

n4m_status_t select_by_bve(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                           const VipEliminationParams& params, DrawSource& draws,
                           MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        if (X.rows != Y.rows) {
            ctx.set_error("X and Y must have the same number of rows");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (!(params.ratio > 0.0 && params.ratio < 1.0) || !std::isfinite(params.vip_threshold)) {
            ctx.set_error("ratio must be in (0, 1) and vip_threshold finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        VipEliminationPath path;
        st = vip_elimination_path(ctx, X, Y, params, draws, path);
        if (st == N4M_OK) st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        out = MethodResult{};
        publish_path(path, "", out);
        out.set_int64_vector("calibration_rows", path.calibration_rows);
        out.set_int64_vector("selected_indices", path.variables[static_cast<std::size_t>(path.best)]);
        out.set_scalar("best_iteration", static_cast<double>(path.best));
        out.set_scalar("best_test_error", path.test_error[static_cast<std::size_t>(path.best)]);
        out.set_scalar("n_features", static_cast<double>(X.cols));
        out.set_scalar("n_targets", static_cast<double>(Y.cols));
        out.set_scalar("n_components", static_cast<double>(params.n_components));
        out.set_scalar("ratio", params.ratio);
        out.set_scalar("vip_threshold", params.vip_threshold);
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running BVE selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
