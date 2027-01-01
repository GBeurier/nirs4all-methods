// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/enpls_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "core/selection_pls.hpp"

namespace n4m::core {
namespace {

using Index = std::int64_t;
using selpls::Matrix;

std::size_t size(Index value) { return static_cast<std::size_t>(value); }

Index round_sample_size(double n) {
    // Match R's round-to-even at exact half integers, independent of fenv.
    const auto floor = static_cast<Index>(n);
    const double fraction = n - static_cast<double>(floor);
    return floor + (fraction > 0.5 || (fraction == 0.5 && floor % 2 != 0));
}

bool standardize(Matrix& x) {
    for (Index j = 0; j < x.cols; ++j) {
        double sum = 0.0;
        for (Index i = 0; i < x.rows; ++i) sum += x.at(i, j);
        const double mean = sum / static_cast<double>(x.rows);
        double squares = 0.0;
        for (Index i = 0; i < x.rows; ++i) {
            x.at(i, j) -= mean;
            squares += x.at(i, j) * x.at(i, j);
        }
        const double sd = std::sqrt(squares / static_cast<double>(x.rows - 1));
        const double rounding = static_cast<double>(x.rows) *
                                std::numeric_limits<double>::epsilon() * std::fabs(mean);
        if (!(sd > rounding) || !std::isfinite(sd)) return false;
        for (Index i = 0; i < x.rows; ++i) x.at(i, j) /= sd;
    }
    return true;
}

std::vector<double> coefficient_stability(const Matrix& coefficients) {
    std::vector<double> scores(size(coefficients.cols));
    for (Index j = 0; j < coefficients.cols; ++j) {
        double mean = 0.0;
        for (Index i = 0; i < coefficients.rows; ++i) mean += coefficients.at(i, j);
        mean /= static_cast<double>(coefficients.rows);
        double squares = 0.0;
        for (Index i = 0; i < coefficients.rows; ++i) {
            const double centered = coefficients.at(i, j) - mean;
            squares += centered * centered;
        }
        const double sd = std::sqrt(squares / static_cast<double>(coefficients.rows - 1));
        scores[size(j)] = mean == 0.0 && sd == 0.0 ? 0.0 : std::abs(mean) / sd;
    }
    return scores;
}

}  // namespace

n4m_status_t select_by_enpls(Context& ctx, const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y, const EnplsParams& params,
                             DrawSource& draws, MethodResult& out) {
    Matrix x, y;
    auto status = selpls::read_dense(ctx, X, "X", x);
    if (status == N4M_OK) status = selpls::read_dense(ctx, Y, "Y", y);
    if (status != N4M_OK) return status;
    if (y.rows != x.rows || y.cols != 1) {
        ctx.set_error("enPLS feature importance needs one response per calibration row");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const Index n = params.bootstrap ? x.rows
        : round_sample_size(static_cast<double>(x.rows) * params.ratio);
    if (params.top_k > x.cols || params.cv_folds > n ||
        n - (n + params.cv_folds - 1) / params.cv_folds < 2) {
        ctx.set_error("enPLS requires top_k <= p and at least two training rows per CV split");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const Index max_components = params.max_components == 0
        ? x.cols : std::min(params.max_components, x.cols);

    std::vector<std::vector<Index>> samples(size(params.n_runs));
    for (auto& sample : samples) {
        status = params.bootstrap
            ? draws.choices(ctx, "enpls.bootstrap_rows", size(n), size(x.rows), {}, sample)
            : draws.distinct(ctx, "enpls.monte_carlo_rows", size(n), size(x.rows), {}, sample);
        if (status != N4M_OK) return status;
    }

    Matrix coefficients(params.n_runs, x.cols);
    std::vector<double> components(size(params.n_runs));
    std::vector<Index> perm;
    for (Index k = 0; k < params.n_runs; ++k) {
        Matrix xs = selpls::select_rows(x, samples[size(k)]);
        const Matrix ys = selpls::select_rows(y, samples[size(k)]);
        if (!standardize(xs)) {
            ctx.set_error("enPLS cannot standardize a constant or nonfinite resampled column");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        status = draws.permutation(ctx, "enpls.cv_segments", size(n), perm);
        if (status != N4M_OK) return status;
        const auto segments = selpls::random_segments(n, params.cv_folds, perm);
        const auto cv = selpls::mvr_cv(xs, ys, max_components, segments, true);
        Index best = -1;
        double best_msep = std::numeric_limits<double>::infinity();
        for (Index a = 0; a < cv.ncomp; ++a) {
            const double msep = cv.adjusted_msep.at(0, a);
            // R's sqrt(MSEP) is NaN for negative estimates.
            if (msep >= 0.0 && msep < best_msep) {
                best = a;
                best_msep = msep;
            }
        }
        if (best < 0) {
            ctx.set_error("enPLS adjusted CV did not produce a finite component score");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        components[size(k)] = static_cast<double>(best + 1);
        const auto fit = selpls::kernelpls_fit(xs, ys, best + 1);
        for (Index j = 0; j < x.cols; ++j) {
            coefficients.at(k, j) = fit.coefficients[size(best)].at(j, 0);
        }
    }
    status = draws.finish(ctx);
    if (status != N4M_OK) return status;

    auto importance = coefficient_stability(coefficients);
    if (std::any_of(importance.begin(), importance.end(), [](double v) { return std::isnan(v); })) {
        ctx.set_error("enPLS coefficient stability is undefined");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    std::vector<Index> ranking(size(x.cols));
    std::iota(ranking.begin(), ranking.end(), Index{0});
    std::stable_sort(ranking.begin(), ranking.end(), [&](Index a, Index b) {
        return importance[size(a)] > importance[size(b)];
    });
    std::vector<Index> selected(ranking.begin(), ranking.begin() + params.top_k);
    out.set_int64_vector("selected_indices", std::move(selected));
    out.set_int64_vector("variable_order", std::move(ranking));
    out.set_double_matrix("variable_importance", std::move(importance), 1, x.cols);
    out.set_double_matrix("coefficients_by_run", std::move(coefficients.v), params.n_runs, x.cols);
    out.set_double_matrix("n_components_by_run", std::move(components), 1, params.n_runs);
    return N4M_OK;
}

}  // namespace n4m::core
