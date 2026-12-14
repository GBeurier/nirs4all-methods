// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/mse_cv_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace n4m::core::mse_cv {
namespace {

n4m_matrix_view_t view(const Matrix& matrix) {
    return {const_cast<double*>(matrix.v.data()), matrix.rows, matrix.cols, matrix.cols, 1,
            N4M_DTYPE_F64, 0};
}

}  // namespace

std::size_t size(Index value) {
    return static_cast<std::size_t>(value);
}

Indices indices(Index count) {
    Indices out(size(count));
    std::iota(out.begin(), out.end(), 0);
    return out;
}

double absolute_coefficient(const Model& model, std::size_t column) {
    // sklearn 1.4.2 exposes its single-target coef_ on the standardized X
    // scale. Its predict method divides the inputs by x_std before multiplying.
    return std::abs(model.coefficients[column] * model.x_scale[column]);
}

Indices ascending_rank(const std::vector<double>& values) {
    auto order = indices(static_cast<Index>(values.size()));
    // NumPy's default argsort leaves ties implementation-dependent. Use index order
    // for ties in the native profile, including when a tie straddles the cutoff.
    std::stable_sort(order.begin(), order.end(),
                     [&](Index a, Index b) { return values[size(a)] < values[size(b)]; });
    return order;
}

// Scalar indirect quicksort used in the NumPy 1.26 qualification runtime.
// Median-of-three, equal-key swaps and insertion leaves determine cutoff ties.
static void partition_rank(Indices& order, Index lo, Index hi, int depth,
                           const std::vector<double>& values) {
    auto less = [&](Index a, Index b) { return values[size(a)] < values[size(b)]; };
    auto at = [&](Index i) -> Index& { return order[size(i)]; };
    if (hi - lo <= 15) {
        std::stable_sort(order.begin() + lo, order.begin() + hi + 1, less);
        return;
    }
    if (depth < 0) {
        std::partial_sort(order.begin() + lo, order.begin() + hi + 1, order.begin() + hi + 1, less);
        return;
    }
    const auto mid = lo + (hi - lo) / 2;
    if (less(at(mid), at(lo))) std::swap(at(mid), at(lo));
    if (less(at(hi), at(mid))) std::swap(at(hi), at(mid));
    if (less(at(mid), at(lo))) std::swap(at(mid), at(lo));
    const auto pivot = at(mid);
    std::swap(at(mid), at(hi - 1));
    Index left = lo, right = hi - 1;
    for (;;) {
        do { ++left; } while (less(at(left), pivot));
        do { --right; } while (less(pivot, at(right)));
        if (left >= right) break;
        std::swap(at(left), at(right));
    }
    std::swap(at(left), at(hi - 1));
    partition_rank(order, lo, left - 1, depth - 1, values);
    partition_rank(order, left + 1, hi, depth - 1, values);
}

Indices top(const std::vector<double>& values, Index count, bool partition) {
    auto order = partition ? indices(static_cast<Index>(values.size())) : ascending_rank(values);
    if (partition && !order.empty()) {
        int depth = 0;
        for (auto n = order.size(); n > 1; n /= 2) depth += 2;
        partition_rank(order, 0, static_cast<Index>(order.size()) - 1, depth, values);
    }
    order.erase(order.begin(), order.end() - count);
    return order;
}

Index cardinality(Index requested, Index width) {
    return requested == 0 ? width / 2 : requested;
}

n4m_status_t read_data(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                       Matrix& X, Matrix& Y) {
    auto st = selpls::read_dense(ctx, Xv, "X", X);
    if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
    if (st != N4M_OK) return st;
    if (X.rows != Y.rows || Y.cols != 1 || X.cols < 2 || X.rows < 2) {
        ctx.set_error("Mean fold MSE selection needs at least two rows and columns and one response");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    return N4M_OK;
}

n4m_status_t fit_pls(Context& ctx, const Matrix& X, const Matrix& Y, PlsOptions options,
                     std::unique_ptr<Model>& model, bool store_scores) {
    const auto components = std::min(options.components, X.cols);
    if (components < 1 || components >= X.rows ||
        components > std::numeric_limits<std::int32_t>::max()) {
        ctx.set_error("Mean fold MSE PLS needs fewer components than calibration rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    Config cfg;
    cfg.algorithm = N4M_ALGO_PLS_REGRESSION;
    cfg.solver = N4M_SOLVER_NIPALS;
    cfg.deflation = N4M_DEFLATION_REGRESSION;
    cfg.n_components = static_cast<std::int32_t>(components);
    cfg.scale_x = options.scale ? 1 : 0;
    cfg.scale_y = cfg.scale_x;
    cfg.store_scores = store_scores ? 1 : 0;
    return fit_model(ctx, cfg, view(X), view(Y), model);
}

n4m_status_t cross_validate(Context& ctx, const Matrix& X, const Matrix& Y, PlsOptions options,
                            double& mse) {
    if (options.folds < 2 || options.folds > X.rows) {
        ctx.set_error("Mean fold MSE CV needs n_folds in [2, n_samples]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    // sklearn's unshuffled KFold gives the first n % k folds one extra row.
    mse = 0.0;
    Index first = 0;
    for (Index fold = 0; fold < options.folds; ++fold) {
        const Index count = X.rows / options.folds + (fold < X.rows % options.folds ? 1 : 0);
        const Index end = first + count;
        Indices train, test;
        train.reserve(size(X.rows - count));
        test.reserve(size(count));
        for (Index row = 0; row < X.rows; ++row) {
            (row < first || row >= end ? train : test).push_back(row);
        }
        std::unique_ptr<Model> model;
        auto st = fit_pls(ctx, selpls::select_rows(X, train), selpls::select_rows(Y, train),
                          options, model);
        if (st != N4M_OK) return st;
        const auto Xtest = selpls::select_rows(X, test);
        Matrix prediction(count, 1);
        auto result = view(prediction);
        st = predict_into(ctx, *model, view(Xtest), result);
        if (st != N4M_OK) return st;
        double sse = 0.0;
        for (Index row = 0; row < count; ++row) {
            const double error = prediction.at(row, 0) - Y.at(first + row, 0);
            sse += error * error;
        }
        mse += sse / static_cast<double>(count);
        first = end;
    }
    mse /= static_cast<double>(options.folds);
    return N4M_OK;
}

}  // namespace n4m::core::mse_cv
