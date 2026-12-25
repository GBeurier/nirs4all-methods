// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The authors' VISSA (SourceForge 2014 code), step by step:
//
// vissa(Xcal, ycal, nLV_max, fold, method, num_bms, ratio):
//   Variable_index = all variables; for round k = 1..100:
//     run vissa_round on the current space; append its minRMSECV;
//     stop if k > 1 and it is >= the previous round's value (that round's
//     space is discarded, its draws are consumed);
//     otherwise the new space is the round's best sub-model.
//   The selection is the last kept space; minRMSECV is the LAST appended
//   value, i.e. that of the non-improving round when the loop stopped.
//
// vissa_round on n variables: K = num_bms ratio (not rounded); weights 0.5;
// for step i = 1..200:
//   weighted binary matrix sampling: for each variable k in order, a column
//   with round(w_k num_bms) ones (round half away from zero) on top of
//   zeros, permuted by randperm(num_bms); an all-zero row becomes all ones;
//   every row is scored by plscvfold(X(:, row), y, nLV_max, fold, method,
//   0, 0).RMSECV; rows are sorted by RMSECV (stable, NaN last);
//   meanRMSECV(i) = mean of the first 1:K scores; the new weights are the
//   column sums of the first 1:K rows divided by K; stop when i > 1 and
//   meanRMSECV(i) >= meanRMSECV(i - 1).
//   The round returns the best row of the LAST (non-improving) step and
//   minRMSECV = meanRMSECV(end), that step's mean.
// `1:K` follows the Octave/MATLAB colon (floor with a 3 eps tolerance)
// while the division uses K itself, as in the code. K must give at least 2
// rows: with one row, MATLAB's sum of a row vector collapses to a scalar and
// the authors' code fails.
//
// plscvfold (H.D. Li's plscv as shipped with VISSA) is not libPLS 1.95
// plscv: it uses the direct one-pass NIPALS of ChemoAC pls_nipals (w =
// X'y / ||X'y||) instead of libPLS's iterated plsnipals, pretreats y with
// `method` (autoscaling scales y) instead of always centering it, and
// returns the minimum RMSECV over 1..min(m, n, nLV_max) components. It is
// implemented here: rows are sorted by y (stable), fold g holds the sorted
// rows with position = g (mod fold), X and y are pretreated on each
// calibration fold, Wstar = W (P'W)^-1 and the prediction with j
// components uses Wstar(:, 1:j) Q(1:j) on the original scale.

#include "core/vissa_selection.hpp"

#include "core/mse_cv_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <vector>

namespace n4m::core {

namespace {

using selpls::Matrix;
using selpls::Pretreat;
using Index = std::int64_t;

std::size_t sz(Index v) { return static_cast<std::size_t>(v); }

// numel(1:K) under the Octave colon rule (tolerant floor, 3 eps).
Index colon_count(double K) {
    double n = std::floor(K);
    const double next = n + 1.0;
    if (std::abs(next - K) <= 3.0 * std::numeric_limits<double>::epsilon() *
                                  std::max(std::abs(K), std::abs(next))) {
        n = next;
    }
    return n < 0.0 ? 0 : static_cast<Index>(n);
}

// Gauss-Jordan inverse with partial pivoting (inv of a small A x A matrix).
Matrix inverse(Matrix a) {
    const Index n = a.rows;
    Matrix inv(n, n);
    for (Index i = 0; i < n; ++i) inv.at(i, i) = 1.0;
    for (Index c = 0; c < n; ++c) {
        Index piv = c;
        for (Index r = c + 1; r < n; ++r) {
            if (std::abs(a.at(r, c)) > std::abs(a.at(piv, c))) piv = r;
        }
        if (piv != c) {
            for (Index j = 0; j < n; ++j) {
                std::swap(a.at(c, j), a.at(piv, j));
                std::swap(inv.at(c, j), inv.at(piv, j));
            }
        }
        const double d = a.at(c, c);
        for (Index j = 0; j < n; ++j) {
            a.at(c, j) /= d;
            inv.at(c, j) /= d;
        }
        for (Index r = 0; r < n; ++r) {
            if (r == c) continue;
            const double f = a.at(r, c);
            if (f == 0.0) continue;
            for (Index j = 0; j < n; ++j) {
                a.at(r, j) -= f * a.at(c, j);
                inv.at(r, j) -= f * inv.at(c, j);
            }
        }
    }
    return inv;
}

// Rows of X and y sorted by y (stable), shared by every plscvfold call.
struct SortedData {
    Matrix X;               // m x p, sorted rows
    std::vector<double> y;  // sorted
    std::vector<Index> pos; // pos[i]: sorted position of original row i
};

// plscvfold(X(:, cols), y, A, K, method, 0, 0).RMSECV.
double plscvfold_rmsecv(const SortedData& d, const std::vector<Index>& cols, Index A_max,
                        Index K, Pretreat method) {
    const Index m = d.X.rows;
    const auto q = static_cast<Index>(cols.size());
    const Index A = std::min({m, q, A_max});
    Matrix yr(m, A);
    std::vector<Index> cal, test;
    for (Index g = 0; g < K; ++g) {
        cal.clear();
        test.clear();
        for (Index i = 0; i < m; ++i) (i % K == g ? test : cal).push_back(i);
        const auto nc = static_cast<Index>(cal.size());
        Matrix Xs(nc, q);
        for (Index i = 0; i < nc; ++i) {
            for (Index k = 0; k < q; ++k) Xs.at(i, k) = d.X.at(cal[sz(i)], cols[sz(k)]);
        }
        std::vector<double> xm(sz(q), 0.0), xsd(sz(q), 1.0);
        for (Index k = 0; k < q; ++k) {
            double s = 0.0;
            for (Index i = 0; i < nc; ++i) s += Xs.at(i, k);
            xm[sz(k)] = s / static_cast<double>(nc);
            if (method == Pretreat::autoscaling) {
                double v = 0.0;
                for (Index i = 0; i < nc; ++i) {
                    const double e = Xs.at(i, k) - xm[sz(k)];
                    v += e * e;
                }
                xsd[sz(k)] = std::sqrt(v / static_cast<double>(nc - 1));
            }
            for (Index i = 0; i < nc; ++i) Xs.at(i, k) = (Xs.at(i, k) - xm[sz(k)]) / xsd[sz(k)];
        }
        std::vector<double> ys(sz(nc));
        for (Index i = 0; i < nc; ++i) ys[sz(i)] = d.y[sz(cal[sz(i)])];
        ys = selpls::training_response(std::move(ys));
        double ym = 0.0, ysd = 1.0;
        for (Index i = 0; i < nc; ++i) ym += ys[sz(i)];
        ym /= static_cast<double>(nc);
        if (method == Pretreat::autoscaling) {
            double v = 0.0;
            for (Index i = 0; i < nc; ++i) {
                const double e = ys[sz(i)] - ym;
                v += e * e;
            }
            ysd = std::sqrt(v / static_cast<double>(nc - 1));
        }
        for (Index i = 0; i < nc; ++i) ys[sz(i)] = (ys[sz(i)] - ym) / ysd;

        // ChemoAC pls_nipals (one response).
        Matrix W(q, A), P(q, A);
        std::vector<double> Q(sz(A)), w(sz(q)), t(sz(nc)), pv(sz(q));
        for (Index a = 0; a < A; ++a) {
            for (Index k = 0; k < q; ++k) {
                double s = 0.0;
                for (Index i = 0; i < nc; ++i) s += Xs.at(i, k) * ys[sz(i)];
                w[sz(k)] = s;
            }
            double nw = 0.0;
            for (double v : w) nw += v * v;
            nw = std::sqrt(nw);
            for (double& v : w) v /= nw;
            double tt = 0.0, yt = 0.0;
            for (Index i = 0; i < nc; ++i) {
                double s = 0.0;
                for (Index k = 0; k < q; ++k) s += Xs.at(i, k) * w[sz(k)];
                t[sz(i)] = s;
                tt += s * s;
            }
            for (Index i = 0; i < nc; ++i) yt += ys[sz(i)] * t[sz(i)];
            for (Index k = 0; k < q; ++k) {
                double s = 0.0;
                for (Index i = 0; i < nc; ++i) s += Xs.at(i, k) * t[sz(i)];
                pv[sz(k)] = s / tt;
            }
            const double qa = yt / tt;
            for (Index i = 0; i < nc; ++i) {
                for (Index k = 0; k < q; ++k) Xs.at(i, k) -= t[sz(i)] * pv[sz(k)];
                ys[sz(i)] -= t[sz(i)] * qa;
            }
            for (Index k = 0; k < q; ++k) {
                W.at(k, a) = w[sz(k)];
                P.at(k, a) = pv[sz(k)];
            }
            Q[sz(a)] = qa;
        }
        Matrix PW(A, A);
        for (Index a = 0; a < A; ++a) {
            for (Index b = 0; b < A; ++b) {
                double s = 0.0;
                for (Index k = 0; k < q; ++k) s += P.at(k, a) * W.at(k, b);
                PW.at(a, b) = s;
            }
        }
        const Matrix inv = inverse(PW);
        Matrix Ws(q, A);
        for (Index k = 0; k < q; ++k) {
            for (Index b = 0; b < A; ++b) {
                double s = 0.0;
                for (Index a = 0; a < A; ++a) s += W.at(k, a) * inv.at(a, b);
                Ws.at(k, b) = s;
            }
        }
        std::vector<double> C(sz(q));
        for (Index j = 1; j <= A; ++j) {
            double icpt = 0.0;
            for (Index k = 0; k < q; ++k) {
                double b = 0.0;
                for (Index a = 0; a < j; ++a) b += Ws.at(k, a) * Q[sz(a)];
                C[sz(k)] = ysd * b / xsd[sz(k)];
                icpt += xm[sz(k)] * C[sz(k)];
            }
            icpt = ym - icpt;
            for (Index r : test) {
                double s = 0.0;
                for (Index k = 0; k < q; ++k) s += d.X.at(r, cols[sz(k)]) * C[sz(k)];
                yr.at(r, j - 1) = s + icpt;
            }
        }
    }
    // RMSECV per component in the original row order; min ignores NaN.
    double best = std::numeric_limits<double>::quiet_NaN();
    for (Index j = 0; j < A; ++j) {
        double press = 0.0;
        for (Index i = 0; i < m; ++i) {
            const Index r = d.pos[sz(i)];
            const double e = yr.at(r, j) - d.y[sz(r)];
            press += e * e;
        }
        const double cv = std::sqrt(press / static_cast<double>(m));
        if (!std::isnan(cv) && (std::isnan(best) || cv < best)) best = cv;
    }
    return best;
}

struct RoundTrace {
    std::vector<double> mean_rmsecv;              // per step
    std::vector<std::vector<double>> weights;     // per step, n values
    std::vector<unsigned char> best_row;          // n values
};

n4m_status_t vissa_round(Context& ctx, const SortedData& d, const std::vector<Index>& space,
                         const VissaParams& params, DrawSource& draws, RoundTrace& out) {
    const auto n = static_cast<Index>(space.size());
    const Index nb = params.n_submodels;
    const double K = static_cast<double>(nb) * params.ratio;
    const Index count = colon_count(K);
    std::vector<double> weight(sz(n), 0.5);
    std::vector<unsigned char> bm(sz(nb * n));
    std::vector<double> rm(sz(nb));
    std::vector<Index> order(sz(nb)), perm, cols;
    for (int step = 0; step < 200; ++step) {
        for (Index k = 0; k < n; ++k) {
            const auto ones =
                static_cast<Index>(std::round(weight[sz(k)] * static_cast<double>(nb)));
            const n4m_status_t st = draws.permutation(
                ctx, "weighted binary matrix sampling (randperm(num_bms))", sz(nb), perm);
            if (st != N4M_OK) return st;
            for (Index r = 0; r < nb; ++r) bm[sz(r * n + k)] = perm[sz(r)] < ones ? 1 : 0;
        }
        for (Index r = 0; r < nb; ++r) {
            bool any = false;
            for (Index k = 0; k < n && !any; ++k) any = bm[sz(r * n + k)] != 0;
            if (!any) std::fill_n(bm.begin() + r * n, n, static_cast<unsigned char>(1));
        }
        for (Index r = 0; r < nb; ++r) {
            cols.clear();
            for (Index k = 0; k < n; ++k) {
                if (bm[sz(r * n + k)] != 0) cols.push_back(space[sz(k)]);
            }
            rm[sz(r)] = plscvfold_rmsecv(d, cols, params.n_components, params.n_folds,
                                         params.pretreatment);
        }
        selpls::which_min(rm);  // refuses a step without any valid RMSECV
        std::iota(order.begin(), order.end(), Index{0});
        std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
            const double x = rm[sz(a)], y = rm[sz(b)];
            if (std::isnan(y)) return !std::isnan(x);
            return x < y;
        });
        double s = 0.0;
        for (Index t = 0; t < count; ++t) s += rm[sz(order[sz(t)])];
        out.mean_rmsecv.push_back(s / static_cast<double>(count));
        for (Index k = 0; k < n; ++k) {
            double c = 0.0;
            for (Index t = 0; t < count; ++t) c += bm[sz(order[sz(t)] * n + k)];
            weight[sz(k)] = c / K;
        }
        out.weights.push_back(weight);
        const std::size_t i = out.mean_rmsecv.size() - 1;
        if (i > 0 && out.mean_rmsecv[i] >= out.mean_rmsecv[i - 1]) break;
    }
    out.best_row.assign(bm.begin() + order[0] * n, bm.begin() + (order[0] + 1) * n);
    return N4M_OK;
}

}  // namespace

n4m_status_t select_by_vissa(Context& ctx, const n4m_matrix_view_t& Xv,
                             const n4m_matrix_view_t& Yv, const VissaParams& params,
                             DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index m = X.rows, p = X.cols;
        if (Y.rows != m || Y.cols != 1) {
            ctx.set_error("VISSA takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const double K = static_cast<double>(params.n_submodels) * params.ratio;
        const Index count = colon_count(K);
        if (params.n_components < 1 || params.n_folds < 2 || params.n_folds > m ||
            params.n_submodels < 2 || !(params.ratio > 0.0) || count < 2 ||
            count > params.n_submodels || m < 3) {
            ctx.set_error("VISSA needs n_components >= 1, n_folds in [2, n], n_submodels >= 2, "
                          "ratio > 0 with 2 <= floor(n_submodels ratio) <= n_submodels and "
                          ">= 3 rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        SortedData d;
        std::vector<Index> idx(sz(m));
        std::iota(idx.begin(), idx.end(), Index{0});
        std::stable_sort(idx.begin(), idx.end(),
                         [&](Index a, Index b) { return Y.at(a, 0) < Y.at(b, 0); });
        d.X = selpls::select_rows(X, idx);
        d.y.resize(sz(m));
        d.pos.resize(sz(m));
        for (Index i = 0; i < m; ++i) {
            d.y[sz(i)] = Y.at(idx[sz(i)], 0);
            d.pos[sz(idx[sz(i)])] = i;
        }

        std::vector<std::vector<Index>> spaces(1, std::vector<Index>(sz(p)));
        std::iota(spaces[0].begin(), spaces[0].end(), Index{0});
        std::vector<double> rmsecv_by_round, steps_by_round, mean_by_step, weights_by_step;
        for (int k = 0; k < 100; ++k) {
            const std::vector<Index>& space = spaces.back();
            RoundTrace tr;
            st = vissa_round(ctx, d, space, params, draws, tr);
            if (st != N4M_OK) return st;
            rmsecv_by_round.push_back(tr.mean_rmsecv.back());
            steps_by_round.push_back(static_cast<double>(tr.mean_rmsecv.size()));
            mean_by_step.insert(mean_by_step.end(), tr.mean_rmsecv.begin(), tr.mean_rmsecv.end());
            for (const auto& w : tr.weights) {
                std::vector<double> row(sz(p), 0.0);
                for (std::size_t c = 0; c < space.size(); ++c) row[sz(space[c])] = w[c];
                weights_by_step.insert(weights_by_step.end(), row.begin(), row.end());
            }
            const std::size_t r = rmsecv_by_round.size() - 1;
            if (r > 0 && rmsecv_by_round[r] >= rmsecv_by_round[r - 1]) break;
            std::vector<Index> next;
            for (std::size_t c = 0; c < space.size(); ++c) {
                if (tr.best_row[c] != 0) next.push_back(space[c]);
            }
            spaces.push_back(std::move(next));
        }
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;

        std::vector<double> masks;
        for (const auto& s : spaces) {
            std::vector<double> row(sz(p), 0.0);
            for (Index j : s) row[sz(j)] = 1.0;
            masks.insert(masks.end(), row.begin(), row.end());
        }
        const auto n_rounds = static_cast<Index>(rmsecv_by_round.size());
        const auto n_steps = static_cast<Index>(mean_by_step.size());
        const double final_rmsecv = rmsecv_by_round.back();
        std::vector<std::int64_t> selected(spaces.back().begin(), spaces.back().end());
        out = MethodResult{};
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_double_matrix("rmsecv_by_round", std::move(rmsecv_by_round), 1, n_rounds);
        out.set_double_matrix("variable_mask_by_round", std::move(masks),
                              static_cast<Index>(spaces.size()), p);
        out.set_double_matrix("steps_by_round", std::move(steps_by_round), 1, n_rounds);
        out.set_double_matrix("mean_rmsecv_by_step", std::move(mean_by_step), 1, n_steps);
        out.set_double_matrix("weights_by_step", std::move(weights_by_step), n_steps, p);
        out.set_scalar("final_rmsecv", final_rmsecv);
        out.set_scalar("n_rounds", static_cast<double>(n_rounds));
        out.set_scalar("n_steps", static_cast<double>(n_steps));
        out.set_scalar("n_selected_submodels", K);
        out.set_scalar("n_features", static_cast<double>(p));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running VISSA selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core

namespace n4m::core::mse_cv {

n4m_status_t vissa(Context& ctx, const Matrix& X, const Matrix& Y, PlsOptions pls, Index top_k,
                   Index n_submodels, double ratio, Index max_iter, DrawSource& draws,
                   MethodResult& out, bool partition) {
    if (top_k < 1 || top_k >= X.cols || ratio <= 0.0) {
        ctx.set_error("VISSA frequency top-k needs top_k in [1, p - 1] and positive ratio");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const double models = static_cast<double>(n_submodels);
    const auto elite = std::clamp(static_cast<Index>(ratio * models), Index{2}, n_submodels);
    std::vector<double> frequency(size(X.cols), static_cast<double>(n_submodels / 2));
    std::vector<double> round_mse;
    std::vector<Indices> masks(size(n_submodels));
    std::vector<double> scores(size(n_submodels));
    double previous = std::numeric_limits<double>::infinity();
    for (Index iteration = 0; iteration < max_iter; ++iteration) {
        for (auto& mask : masks) mask.clear();
        for (Index col = 0; col < X.cols; ++col) {
            Indices perm;
            const auto st =
                draws.permutation(ctx, "VISSA frequency top-k column permutation", size(n_submodels), perm);
            if (st != N4M_OK) return st;
            const auto ones = static_cast<Index>(frequency[size(col)]);
            for (std::size_t row = 0; row < perm.size(); ++row) {
                if (perm[row] < ones) masks[row].push_back(col);
            }
        }
        for (std::size_t row = 0; row < masks.size(); ++row) {
            if (masks[row].empty()) {
                scores[row] = -std::numeric_limits<double>::infinity();
                continue;
            }
            double mse = 0.0;
            const auto st = cross_validate(ctx, selpls::select_columns(X, masks[row]), Y, pls, mse);
            if (st != N4M_OK) return st;
            scores[row] = -mse;
        }
        auto best = top(scores, elite, partition);
        std::vector<double> next(size(X.cols), 0.0);
        double mse = 0.0;
        for (auto row : best) {
            mse -= scores[size(row)];
            for (auto col : masks[size(row)]) ++next[size(col)];
        }
        const auto best_count = static_cast<double>(elite);
        for (auto& count : next) count = std::trunc((count / best_count) * models);
        const auto n_positive =
            std::count_if(next.begin(), next.end(), [](double v) { return v > 0.0; });
        mse /= best_count;
        round_mse.push_back(mse);
        // NumPy isclose(previous, mse) uses the current score as its scale.
        const bool converged = previous == mse ||
            (std::isfinite(mse) && std::abs(previous - mse) <= 1e-8 + 1e-5 * std::abs(mse));
        if (converged || n_positive < top_k) {
            break;
        }
        frequency = std::move(next);
        previous = mse;
    }
    const auto st = draws.finish(ctx);
    if (st != N4M_OK) return st;
    auto selected = top(frequency, top_k, partition);
    std::sort(selected.begin(), selected.end());
    out.set_int64_vector("selected_indices", std::move(selected));
    out.set_double_matrix("frequencies", std::move(frequency), 1, X.cols);
    out.set_scalar("n_iter", static_cast<double>(round_mse.size() - 1));
    const auto steps = static_cast<Index>(round_mse.size());
    out.set_double_matrix("cv_mse_by_iteration", std::move(round_mse), 1, steps);
    return N4M_OK;
}

}  // namespace n4m::core::mse_cv
