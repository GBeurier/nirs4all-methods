// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/swpa_selection.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

#include "core/selection_pls.hpp"

namespace n4m::core {
namespace {

using Index = std::int64_t;
using selpls::Matrix;

std::size_t size(Index value) { return static_cast<std::size_t>(value); }

double error_sum(const Matrix& y, const Matrix& predicted) {
    double sum = 0.0;
    for (Index i = 0; i < y.rows; ++i) {
        const double residual = y.at(i, 0) - predicted.at(i, 0);
        sum += residual * residual;
    }
    return sum;
}

struct Ranks {
    double positive_sum{0.0};
    double tie_correction{0.0};
};

Ranks rank_sum(std::vector<std::pair<double, bool>>& values) {
    std::sort(values.begin(), values.end());
    Ranks result;
    for (std::size_t first = 0; first < values.size();) {
        std::size_t last = first + 1;
        while (last < values.size() && values[last].first == values[first].first) ++last;
        const double rank = 0.5 * static_cast<double>(first + 1 + last);
        for (auto j = first; j < last; ++j) {
            if (values[j].second) result.positive_sum += rank;
        }
        const auto count = static_cast<double>(last - first);
        result.tie_correction += count * count * count - count;
        first = last;
    }
    return result;
}

double exact_signed_upper(std::size_t n, double statistic) {
    const std::size_t total = n * (n + 1) / 2;
    std::vector<double> probabilities(total + 1, 0.0);
    probabilities[0] = 1.0;
    std::size_t last = 0;
    for (std::size_t rank = 1; rank <= n; ++rank) {
        last += rank;
        for (std::size_t score = last + 1; score-- > 0;) {
            probabilities[score] *= 0.5;
            if (score >= rank) probabilities[score] += 0.5 * probabilities[score - rank];
        }
    }
    return std::accumulate(probabilities.begin() + static_cast<Index>(statistic),
                           probabilities.end(), 0.0);
}

double paired_upper(const std::vector<double>& baseline, const std::vector<double>& permuted,
                    bool cumulative) {
    std::vector<std::pair<double, bool>> ranks;
    bool has_zero = false;
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        const double delta = cumulative ? baseline[i] - permuted[i] : permuted[i] - baseline[i];
        if (delta != 0.0) ranks.emplace_back(std::abs(delta), delta > 0.0);
        else has_zero = true;
    }
    if (ranks.empty()) return 1.0;
    const auto score = rank_sum(ranks);
    const auto n = static_cast<double>(ranks.size());
    if (ranks.size() < 50 && !has_zero && score.tie_correction == 0.0) {
        return exact_signed_upper(ranks.size(), score.positive_sum);
    }
    const double mean = n * (n + 1) / 4;
    const double sd = std::sqrt(n * (n + 1) * (2 * n + 1) / 24 - score.tie_correction / 48);
    return 0.5 * std::erfc((score.positive_sum - mean - 0.5) / (std::sqrt(2.0) * sd));
}

double mann_whitney(const std::vector<double>& baseline, const std::vector<double>& permuted) {
    const auto n = static_cast<double>(baseline.size());
    if (n < 2.0) return 1.0;
    std::vector<std::pair<double, bool>> ranks;
    for (const double v : baseline) ranks.emplace_back(v, false);
    for (const double v : permuted) ranks.emplace_back(v, true);
    const auto score = rank_sum(ranks);
    const double mean = n * (2 * n + 1) / 2;
    const double sd = std::sqrt(n * n / 12 *
        (2 * n + 1 - score.tie_correction / (2 * n * (2 * n - 1))));
    if (sd == 0.0) return 1.0;
    return std::erfc(std::max(0.0, std::abs(score.positive_sum - mean) - 0.5) /
                     (std::sqrt(2.0) * sd));
}

}  // namespace

n4m_status_t select_by_swpa(Context& ctx, const n4m_matrix_view_t& X,
                            const n4m_matrix_view_t& Y, const SwpaParams& params,
                            DrawSource& draws, MethodResult& out) {
    Matrix x, y;
    auto status = selpls::read_dense(ctx, X, "X", x);
    if (status == N4M_OK) status = selpls::read_dense(ctx, Y, "Y", y);
    if (status != N4M_OK) return status;
    if (y.rows != x.rows || y.cols != 1) {
        ctx.set_error("SwPA-PLS needs one response per calibration row");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const Index calibration = static_cast<Index>(std::floor(static_cast<double>(x.rows) * params.ratio));
    const Index validation = x.rows - calibration;
    const Index window = params.window_size == 0 ? std::min<Index>(10, x.cols) : params.window_size;
    const bool cumulative = params.cumulative_prefixes;
    if (calibration < 3 || validation < 2 || window < 2 || window > x.cols ||
        (cumulative && (!params.signed_rank || params.n_components > x.cols))) {
        ctx.set_error("SwPA-PLS requires >= 3 calibration rows, >= 2 validation rows and a "
                      "window in [2, p]; cumulative_prefixes requires signed_rank and n_components <= p");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto max_components = std::min(params.n_components, window - 1);
    std::vector<double> original(size(params.n_runs));
    std::vector<double> components(size(params.n_runs));
    Matrix perturbed(params.n_runs, x.cols);
    Matrix membership(params.n_runs, x.cols);
    std::vector<Index> rows, features, permutation;
    for (Index k = 0; k < params.n_runs; ++k) {
        status = draws.permutation(ctx, "swpa.calibration_rows", size(x.rows), rows);
        if (status == N4M_OK) {
            status = draws.permutation(ctx, "swpa.feature_window", size(x.cols), features);
        }
        if (status != N4M_OK) return status;
        features.resize(size(window));
        const std::vector<Index> train(rows.begin(), rows.begin() + calibration);
        const std::vector<Index> test(rows.begin() + calibration, rows.end());
        const Matrix x_window = selpls::select_columns(x, features);
        const Matrix x_train = selpls::select_rows(x_window, train);
        const Matrix y_train = selpls::select_rows(y, train);
        const Matrix x_test = selpls::select_rows(x_window, test);
        const Matrix y_test = selpls::select_rows(y, test);
        const auto cv = selpls::mvr_cv(x_train, y_train, max_components,
                                      selpls::loo_segments(calibration));
        if (std::any_of(cv.press.v.begin(), cv.press.v.end(),
                        [](double v) { return !std::isfinite(v); })) {
            ctx.set_error("SwPA-PLS cross-validation could not fit the sampled window");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        const Index best = selpls::which_min(cv.press.v) + 1;
        components[size(k)] = static_cast<double>(best);
        const auto fit = selpls::kernelpls_fit(x_train, y_train, best);
        const double divisor = cumulative ? 1.0 : static_cast<double>(validation);
        original[size(k)] = std::sqrt(error_sum(y_test, selpls::kernelpls_predict(fit, x_test, best)) /
                                      divisor);
        for (Index j = 0; j < window; ++j) {
            status = draws.permutation(ctx, "swpa.permuted_validation_column", size(validation),
                                       permutation);
            if (status != N4M_OK) return status;
            Matrix changed = x_test;
            for (Index i = 0; i < validation; ++i) {
                changed.at(i, j) = x_test.at(permutation[size(i)], j);
            }
            double sum = 0.0;
            for (Index a = cumulative ? 1 : best; a <= best; ++a) {
                sum += error_sum(y_test, selpls::kernelpls_predict(fit, changed, a));
            }
            const Index feature = features[size(j)];
            perturbed.at(k, feature) = std::sqrt(sum / divisor);
            membership.at(k, feature) = 1.0;
        }
    }
    status = draws.finish(ctx);
    if (status != N4M_OK) return status;

    std::vector<double> p_values(size(x.cols), cumulative ? 0.0 : 1.0);
    std::vector<double> changes(size(x.cols), 0.0);
    std::vector<Index> selected;
    for (Index j = 0; j < x.cols; ++j) {
        std::vector<double> base, changed;
        double delta = 0.0;
        for (Index k = 0; k < params.n_runs; ++k) {
            if (membership.at(k, j) == 0.0) continue;
            base.push_back(original[size(k)]);
            changed.push_back(perturbed.at(k, j));
            delta += changed.back() - base.back();
        }
        if (!base.empty()) {
            changes[size(j)] = delta / static_cast<double>(base.size());
            p_values[size(j)] = params.signed_rank ? paired_upper(base, changed, cumulative)
                                                : mann_whitney(base, changed);
        }
        if (p_values[size(j)] < params.alpha && (cumulative || changes[size(j)] > 0.0)) {
            selected.push_back(j);
        }
    }
    if (cumulative && selected.size() <= size(params.n_components + 1)) {
        selected.resize(size(x.cols));
        std::iota(selected.begin(), selected.end(), Index{0});
        std::stable_sort(selected.begin(), selected.end(), [&](Index a, Index b) {
            return p_values[size(a)] > p_values[size(b)];
        });
        selected.resize(size(params.n_components));
    }
    out.set_int64_vector("selected_indices", std::move(selected));
    out.set_double_matrix("p_values", std::move(p_values), 1, x.cols);
    out.set_double_matrix("mean_error_increase", std::move(changes), 1, x.cols);
    out.set_double_matrix("baseline_errors", std::move(original), params.n_runs, 1);
    out.set_double_matrix("permuted_errors", std::move(perturbed.v), params.n_runs, x.cols);
    out.set_double_matrix("window_membership", std::move(membership.v), params.n_runs, x.cols);
    out.set_double_matrix("n_components_by_run", std::move(components), 1, params.n_runs);
    return N4M_OK;
}

}  // namespace n4m::core
