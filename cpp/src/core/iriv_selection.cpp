// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// libPLS 1.95 iriv(X, y, A_max, fold, method) (Yun et al. 2014):
//   A = plscv(X, y, A_max, fold, method, 0).optLV (global RMSECV minimum).
//   Round loop over the retained variables (Nx of them):
//     row = 500, 300, 200, 100, 50 or 20 for Nx >= 500, 300, 100, 50, 10
//     or below; the binary matrix (row x Nx) takes, per variable,
//     randperm(row) and sets 0 where the value is <= row / 2, and is drawn
//     again until every row holds at least two variables;
//     RMSECV(m) = plscv(X(:, row m), y, A, fold, 'center', 0).RMSECV_min
//     and RMSECV_replace(m, i) the same with variable i of row m flipped;
//     per variable, the exclude / include columns take the RMSECV of the
//     models without / with it; P = ranksum(exclude, include, 'alpha',
//     0.05) (Octave statistics 1.7.7: normal approximation with tie and
//     continuity corrections) plus 1 when mean(exclude) < mean(include);
//     the variables with P >= 1 are removed; the loop ends when none is.
//   Backward elimination of the retained variables with plscv(.., A, fold,
//   method, 0).RMSECV_min: while more than one variable remains, the
//   variable whose removal gives the least RMSECV (first minimum) is removed
//   if that RMSECV is <= the current one.
// iriv.m draws its binary matrix until every row holds two variables, which
// cannot happen with 3 or fewer retained variables and has probability
// 2.2e-8 per draw with 4: such a round is refused, as is a round removing
// every variable (iriv.m then fails).

#include "core/iriv_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>
#include <vector>

namespace n4m::core {

namespace {

using selpls::Matrix;
using Index = std::int64_t;

std::size_t sz(Index v) { return static_cast<std::size_t>(v); }

Index binary_rows(Index nx) {
    if (nx >= 500) return 500;
    if (nx >= 300) return 300;
    if (nx >= 100) return 200;
    if (nx >= 50) return 100;
    if (nx >= 10) return 50;
    return 20;
}

double rmsecv_min(const Matrix& X, const std::vector<double>& y, Index A, Index K,
                  selpls::Pretreat method) {
    return selpls::rmsecv_cv(X, y, A, K, method, 0, {}).rmsecv_min;
}

// Octave statistics 1.7.7 ranksum(x, y, 'alpha', 0.05) for equal sizes of at
// least 10: tiedrank of [x; y], normal approximation with the tie and
// continuity corrections, two-sided p = 2 normcdf(-|z|), h = p <= 0.05.
void ranksum(const std::vector<double>& x, const std::vector<double>& yv, double& p, bool& h) {
    const std::size_t nx = x.size(), ny = yv.size(), n = nx + ny;
    std::vector<double> all(x);
    all.insert(all.end(), yv.begin(), yv.end());
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return all[a] < all[b]; });
    std::vector<double> ranks(n);
    double tieadj = 0.0;
    for (std::size_t i = 0; i < n;) {
        std::size_t j = i + 1;
        while (j < n && all[idx[j]] == all[idx[i]]) ++j;
        const auto ntied = static_cast<double>(j - i);
        double sum = 0.0;
        for (std::size_t k = i; k < j; ++k) sum += static_cast<double>(k + 1);
        if (j - i > 1) tieadj += ntied * (ntied - 1.0) * (ntied + 1.0) / 2.0;
        for (std::size_t k = i; k < j; ++k) ranks[idx[k]] = j - i > 1 ? sum / ntied : sum;
        i = j;
    }
    double stat = 0.0;
    for (std::size_t k = 0; k < std::min(nx, ny); ++k) stat += ranks[k];
    const auto dn = static_cast<double>(n), dx = static_cast<double>(nx), dy = static_cast<double>(ny);
    const double wmean = static_cast<double>(std::min(nx, ny)) * (dn + 1.0) / 2.0;
    const double tiescores = 2.0 * tieadj / (dn * (dn - 1.0));
    const double wvar = dx * dy * ((dn + 1.0) - tiescores) / 12.0;
    const double wc = stat - wmean;
    const double sign = wc > 0.0 ? 1.0 : (wc < 0.0 ? -1.0 : 0.0);
    const double z = (wc - 0.5 * sign) / std::sqrt(wvar);
    p = 2.0 * (0.5 * std::erfc(std::abs(z) / std::sqrt(2.0)));
    h = p <= 0.05;
}

}  // namespace

n4m_status_t select_by_iriv(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                            const IrivParams& params, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index m = X.rows, p = X.cols;
        if (Y.rows != m || Y.cols != 1) {
            ctx.set_error("IRIV takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        // A constant response leaves PLS with no direction to rank variables.
        {
            bool constant = true;
            for (Index i = 1; i < Y.rows && constant; ++i) constant = Y.at(i, 0) == Y.at(0, 0);
            if (constant) {
                ctx.set_error("IRIV requires a response with nonzero variance");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        if (params.max_components < 1 || params.n_folds < 2 || params.n_folds > m) {
            ctx.set_error("IRIV needs max_components >= 1 and n_folds in [2, n]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const Index K = params.n_folds;
        if (m - (m + K - 1) / K < 2) {
            ctx.set_error("IRIV needs at least two calibration rows in every cross-validation fold");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<double> y(sz(m));
        for (Index i = 0; i < m; ++i) y[sz(i)] = Y.at(i, 0);

        const selpls::RmsecvCv cv0 = selpls::rmsecv_cv(X, y, params.max_components, K,
                                                       params.pretreatment, 0, {});
        selpls::which_min(cv0.rmsecv);  // refuses when no RMSECV is a number
        const Index A = cv0.opt_lv;

        std::vector<Index> varnumber(sz(p));
        std::iota(varnumber.begin(), varnumber.end(), Index{0});
        std::vector<double> remaining{static_cast<double>(p)};
        std::vector<double> round_vars, pvalues, dmeans, significant, rows_by_round, attempts;
        std::vector<double> rmsecv_origin, rmsecv_replace;
        for (;;) {
            const Index nx = static_cast<Index>(varnumber.size());
            if (params.report_infeasible && nx <= 3) {
                ctx.set_error("libPLS 1.95 IRIV would loop indefinitely with at most three variables");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            // No binary matrix exists for so few variables: the rounds end here.
            if (nx < 5 && !round_vars.empty() && !params.report_infeasible) break;
            if (nx < 5) {
                ctx.set_errorf("IRIV round with %lld retained variables: IRIV draws its binary "
                               "matrix until every row holds at least two variables, which cannot "
                               "happen with 3 or fewer and has probability 2.2e-8 per draw with 4",
                               static_cast<long long>(nx));
                return N4M_ERR_INVALID_ARGUMENT;
            }
            const Index row = binary_rows(nx);
            const Matrix Xr = selpls::select_columns(X, varnumber);
            std::vector<unsigned char> B(sz(row * nx));  // row-major row x nx
            double tries = 0.0;
            for (bool accepted = false; !accepted;) {
                tries += 1.0;
                for (Index n = 0; n < nx; ++n) {
                    std::vector<Index> perm;
                    st = draws.permutation(ctx, "IRIV binary matrix column (randperm(row))", sz(row), perm);
                    if (st != N4M_OK) return st;
                    for (Index i = 0; i < row; ++i) {
                        B[sz(i * nx + n)] = static_cast<double>(perm[sz(i)] + 1) <=
                                                    static_cast<double>(row) / 2.0
                                                ? 0
                                                : 1;
                    }
                }
                accepted = true;
                for (Index i = 0; i < row && accepted; ++i) {
                    Index ones = 0;
                    for (Index n = 0; n < nx; ++n) ones += B[sz(i * nx + n)];
                    accepted = ones > 1;
                }
            }
            auto row_rmsecv = [&](Index i, Index flip) {
                std::vector<Index> cols;
                for (Index n = 0; n < nx; ++n) {
                    const bool on = (B[sz(i * nx + n)] != 0) != (n == flip);
                    if (on) cols.push_back(n);
                }
                const double error =
                    rmsecv_min(selpls::select_columns(Xr, cols), y, A, K,
                               params.centered_rounds ? selpls::Pretreat::center : params.pretreatment);
                selpls::which_min({error});  // the rank-sum test cannot order NaN
                return error;
            };
            std::vector<double> origin(sz(row));
            for (Index i = 0; i < row; ++i) origin[sz(i)] = row_rmsecv(i, -1);
            std::vector<double> replace(sz(row * nx));  // column-major, as RMSECV_replace(:)
            for (Index n = 0; n < nx; ++n) {
                for (Index i = 0; i < row; ++i) replace[sz(n * row + i)] = row_rmsecv(i, n);
            }
            std::vector<double> P(sz(nx));
            std::vector<Index> kept;
            for (Index n = 0; n < nx; ++n) {
                std::vector<double> exclude(sz(row)), include(sz(row));
                for (Index i = 0; i < row; ++i) {
                    const bool on = B[sz(i * nx + n)] != 0;
                    exclude[sz(i)] = on ? replace[sz(n * row + i)] : origin[sz(i)];
                    include[sz(i)] = on ? origin[sz(i)] : replace[sz(n * row + i)];
                }
                double pv = 0.0;
                bool h = false;
                ranksum(exclude, include, pv, h);
                double se = 0.0, si = 0.0;
                for (Index i = 0; i < row; ++i) {
                    se += exclude[sz(i)];
                    si += include[sz(i)];
                }
                const double dmean = se / static_cast<double>(row) - si / static_cast<double>(row);
                if (dmean < 0.0) pv += 1.0;
                P[sz(n)] = pv;
                if (pv < 1.0) kept.push_back(varnumber[sz(n)]);
                round_vars.push_back(static_cast<double>(varnumber[sz(n)]));
                pvalues.push_back(pv);
                dmeans.push_back(dmean);
                significant.push_back(h ? 1.0 : 0.0);
            }
            rows_by_round.push_back(static_cast<double>(row));
            attempts.push_back(tries);
            rmsecv_origin.insert(rmsecv_origin.end(), origin.begin(), origin.end());
            rmsecv_replace.insert(rmsecv_replace.end(), replace.begin(), replace.end());
            remaining.push_back(static_cast<double>(kept.size()));
            if (static_cast<Index>(kept.size()) == nx) break;
            if (kept.empty()) {
                ctx.set_error("IRIV removed every variable in a round");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            varnumber = std::move(kept);
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;

        // Backward elimination of the retained variables.
        Matrix Xb = selpls::select_columns(X, varnumber);
        double rmsecv0 = rmsecv_min(Xb, y, A, K, params.pretreatment);
        std::vector<double> backward{rmsecv0}, removed;
        while (Xb.cols > 1) {
            const Index parc = Xb.cols;
            std::vector<double> temp(sz(parc));
            for (Index k = 0; k < parc; ++k) {
                std::vector<Index> cols;
                for (Index j = 0; j < parc; ++j) {
                    if (j != k) cols.push_back(j);
                }
                temp[sz(k)] = rmsecv_min(selpls::select_columns(Xb, cols), y, A, K, params.pretreatment);
            }
            const Index best = selpls::which_min(temp);
            if (!(temp[sz(best)] <= rmsecv0)) break;
            removed.push_back(static_cast<double>(varnumber[sz(best)]));
            varnumber.erase(varnumber.begin() + best);
            std::vector<Index> cols;
            for (Index j = 0; j < parc; ++j) {
                if (j != best) cols.push_back(j);
            }
            Xb = selpls::select_columns(Xb, cols);
            rmsecv0 = temp[sz(best)];
            backward.push_back(rmsecv0);
        }

        const auto n_rounds = static_cast<std::int64_t>(rows_by_round.size());
        const auto total = static_cast<std::int64_t>(round_vars.size());
        out = MethodResult{};
        out.set_int64_vector("selected_indices", std::vector<std::int64_t>(varnumber.begin(), varnumber.end()));
        out.set_double_matrix("initial_rmsecv", cv0.rmsecv, 1, static_cast<std::int64_t>(cv0.rmsecv.size()));
        out.set_double_matrix("remaining_per_round", remaining, 1, n_rounds + 1);
        out.set_double_matrix("binary_matrix_rows", rows_by_round, 1, n_rounds);
        out.set_double_matrix("binary_matrix_attempts", attempts, 1, n_rounds);
        out.set_double_matrix("round_variables", round_vars, 1, total);
        out.set_double_matrix("p_values", pvalues, 1, total);
        out.set_double_matrix("dmean", dmeans, 1, total);
        out.set_double_matrix("significant", significant, 1, total);
        out.set_double_matrix("rmsecv_origin", rmsecv_origin, 1,
                              static_cast<std::int64_t>(rmsecv_origin.size()));
        out.set_double_matrix("rmsecv_replace", rmsecv_replace, 1,
                              static_cast<std::int64_t>(rmsecv_replace.size()));
        out.set_double_matrix("backward_rmsecv", backward, 1, static_cast<std::int64_t>(backward.size()));
        out.set_double_matrix("backward_removed", removed, 1, static_cast<std::int64_t>(removed.size()));
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_components", static_cast<double>(A));
        out.set_scalar("n_rounds", static_cast<double>(n_rounds));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running IRIV selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
