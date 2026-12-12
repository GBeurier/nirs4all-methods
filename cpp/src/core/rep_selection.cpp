// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// REP-PLS as implemented by R plsVarSel 0.10 rep_pls (numeric response):
// N independent calibration/test splits (one R sample(n) permutation each),
// on each the bve_pls VIP elimination path; on a split the selected step
// starts at the first minimum of the test error and moves to every later
// step whose test predictions a paired one-sided t test (alternative
// "greater", the minimum's predictions against the later step's) does not
// separate at p > 0.1 (the last such step wins). A variable is kept when
// its selection frequency over the N splits exceeds
// mean(frequency) + sd(frequency) / p.

#include "core/rep_selection.hpp"

#include <cmath>
#include <new>

#include "core/common/distributions.hpp"

namespace n4m::core {

namespace {

// p value of t.test(x, y, paired = TRUE, alternative = "greater").
bool paired_greater_p(const std::vector<double>& x, const std::vector<double>& y, double& p) {
    const auto n = static_cast<double>(x.size());
    double mean = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) mean += x[i] - y[i];
    mean /= n;
    double ss = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double d = x[i] - y[i] - mean;
        ss += d * d;
    }
    const double se = std::sqrt(ss / (n - 1.0)) / std::sqrt(n);
    // R refuses "data are essentially constant" when se < 10 eps |mean|.
    if (!(se >= 10.0 * 2.220446049250313e-16 * std::abs(mean)) || se == 0.0) return false;
    p = distributions::student_t_upper(mean / se, n - 1.0);
    return true;
}

}  // namespace

n4m_status_t select_by_rep(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                           const VipEliminationParams& params, std::int32_t n_repeats,
                           DrawSource& draws, MethodResult& out) {
    try {
        selpls::Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        if (X.rows != Y.rows) {
            ctx.set_error("X and Y must have the same number of rows");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (!(params.ratio > 0.0 && params.ratio < 1.0) || !std::isfinite(params.vip_threshold) ||
            n_repeats < 1) {
            ctx.set_error("ratio must be in (0, 1), vip_threshold finite and n_repeats >= 1");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const std::int64_t p = X.cols;
        std::vector<double> frequency(static_cast<std::size_t>(p), 0.0);
        std::vector<double> chosen_step, best_step;
        for (std::int32_t rep = 0; rep < n_repeats; ++rep) {
            VipEliminationPath path;
            st = vip_elimination_path(ctx, X, Y, params, draws, path);
            if (st != N4M_OK) return st;
            const auto iters = static_cast<std::int64_t>(path.test_error.size());
            std::int64_t sel = path.best;
            for (std::int64_t ii = path.best + 1; ii < iters; ++ii) {
                double pval = 0.0;
                if (!paired_greater_p(path.test_predictions[static_cast<std::size_t>(path.best)],
                                      path.test_predictions[static_cast<std::size_t>(ii)], pval)) {
                    ctx.set_error("REP t test: the paired prediction differences are constant");
                    return N4M_ERR_NUMERICAL_FAILURE;
                }
                if (pval > 0.1) sel = ii;
            }
            for (std::int64_t j : path.variables[static_cast<std::size_t>(sel)]) {
                frequency[static_cast<std::size_t>(j)] += 1.0;
            }
            best_step.push_back(static_cast<double>(path.best));
            chosen_step.push_back(static_cast<double>(sel));
            if (rep == 0) publish_path(path, "first_split_", out);
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;
        double mean = 0.0;
        for (double& f : frequency) {
            f /= static_cast<double>(n_repeats);
            mean += f;
        }
        mean /= static_cast<double>(p);
        double ss = 0.0;
        for (double f : frequency) ss += (f - mean) * (f - mean);
        const double cut = mean + std::sqrt(ss / static_cast<double>(p - 1)) / static_cast<double>(p);
        std::vector<std::int64_t> selected;
        for (std::int64_t j = 0; j < p; ++j) {
            if (frequency[static_cast<std::size_t>(j)] > cut) selected.push_back(j);
        }
        if (selected.empty()) {
            ctx.set_error("REP selected no variable (every selection frequency is equal)");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        out.set_double_matrix("selection_frequency", frequency, 1, p);
        out.set_double_matrix("best_iteration_by_split", best_step, 1, n_repeats);
        out.set_double_matrix("selected_iteration_by_split", chosen_step, 1, n_repeats);
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_scalar("frequency_cut", cut);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_targets", static_cast<double>(Y.cols));
        out.set_scalar("n_components", static_cast<double>(params.n_components));
        out.set_scalar("ratio", params.ratio);
        out.set_scalar("vip_threshold", params.vip_threshold);
        out.set_scalar("n_repeats", static_cast<double>(n_repeats));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running REP selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
