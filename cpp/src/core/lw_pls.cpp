// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/common/column_stats.hpp"
#include "core/lw_pls.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include "core/common/centring.hpp"
#include "core/common/dense.h"
#include "core/common/pairwise.h"
#include "core/common/matrix_view.hpp"
#include "core/model.hpp"
#include "core/common/status.hpp"

namespace {

[[nodiscard]] std::size_t idx(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

[[nodiscard]] bool checked_mul_size(std::size_t a,
                                    std::size_t b,
                                    std::size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] double read_float(const n4m_matrix_view_t& view,
                                std::size_t row,
                                std::size_t col) noexcept {
    const std::int64_t off =
        static_cast<std::int64_t>(row) * view.row_stride +
        static_cast<std::int64_t>(col) * view.col_stride;
    const auto uoff = static_cast<std::size_t>(off);
    if (view.dtype == N4M_DTYPE_F64) {
        const auto* ptr = static_cast<const double*>(view.data);
        return ptr[uoff];
    }
    const auto* ptr = static_cast<const float*>(view.data);
    return static_cast<double>(ptr[uoff]);
}

void resize_fill(std::vector<double>& values, std::size_t n, double fill) {
    values.clear();
    values.resize(n);
    std::fill(values.begin(), values.end(), fill);
}

[[nodiscard]] n4m_matrix_view_t rowmajor_f64_view(std::vector<double>& values,
                                                  std::int64_t rows,
                                                  std::int64_t cols) noexcept {
    n4m_matrix_view_t view{};
    view.data = values.data();
    view.rows = rows;
    view.cols = cols;
    view.row_stride = cols > 0 ? cols : 1;
    view.col_stride = 1;
    view.dtype = N4M_DTYPE_F64;
    return view;
}

[[nodiscard]] n4m_status_t validate_float_view(::n4m::core::Context& ctx,
                                               const n4m_matrix_view_t& view,
                                               const char* name) noexcept {
    const n4m_status_t status = ::n4m::core::validate_nonnull_view(view);
    if (status != N4M_OK) {
        ctx.set_errorf("%s matrix view is invalid: %s",
                       name,
                       ::n4m::core::status_to_string(status));
        return status;
    }
    if (view.dtype != N4M_DTYPE_F64 && view.dtype != N4M_DTYPE_F32) {
        ctx.set_errorf("%s dtype must be f64 or f32", name);
        return N4M_ERR_DTYPE_MISMATCH;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t copy_float_matrix(::n4m::core::Context& ctx,
                                             const n4m_matrix_view_t& view,
                                             const char* name,
                                             std::vector<double>& out) {
    const auto rows = static_cast<std::size_t>(view.rows);
    const auto cols = static_cast<std::size_t>(view.cols);
    std::size_t total = 0;
    if (!checked_mul_size(rows, cols, total)) {
        ctx.set_errorf("%s matrix size overflows size_t", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    resize_fill(out, total, 0.0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double value = read_float(view, row, col);
            if (!std::isfinite(value)) {
                ctx.set_errorf("%s contains NaN or Inf", name);
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[idx(row, cols, col)] = value;
        }
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t standardize_for_distance(::n4m::core::Context& ctx,
                                                    const std::vector<double>& X,
                                                    std::size_t rows,
                                                    std::size_t cols,
                                                    std::vector<double>& Xs,
                                                    std::vector<double>& mean,
                                                    std::vector<double>& scale) {
    std::size_t total = 0;
    if (!checked_mul_size(rows, cols, total)) {
        ctx.set_error("LW-PLS distance matrix size overflows size_t");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    resize_fill(Xs, total, 0.0);
    mean.assign(cols, 0.0);
    scale.assign(cols, 1.0);
    for (std::size_t col = 0; col < cols; ++col) {
        double sum = 0.0;
        for (std::size_t row = 0; row < rows; ++row) {
            sum += X[idx(row, cols, col)];
        }
        mean[col] = sum / static_cast<double>(rows);
        double sumsq = 0.0;
        for (std::size_t row = 0; row < rows; ++row) {
            const double delta = X[idx(row, cols, col)] - mean[col];
            sumsq += delta * delta;
        }
        const double stddev = ::n4m::core::detail::guarded_scale(
            std::sqrt(sumsq / static_cast<double>(rows - 1U)), mean[col], rows);
        scale[col] = stddev;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            Xs[idx(row, cols, col)] = (X[idx(row, cols, col)] - mean[col]) / scale[col];
        }
    }
    return N4M_OK;
}

// ---------------------------------------------------------------------------
// Gaussian-weighted local PLS (default mode).
//
// This follows the former nirs4all implementation
// (operators/models/sklearn/lwpls.py::_lwpls_predict), except for a query far from all
// training rows: the nearest distance is subtracted first, so the weights never underflow.
//   - Euclidean distances are computed on the *raw* training rows (the caller
//     is expected to standardize X / y upstream, just like sklearn's
//     StandardScaler does in the reference). pls4all does not apply an
//     internal autoscaling here because the reference uses scale=False.
//   - The kernel bandwidth `lambda` is derived from the caller-supplied
//     `n_neighbors` parameter the same way the registry adapter does it:
//     `lambda = max(1.0, 0.5 * n_neighbors)`.
//   - Per query row: weights = exp(-d_i / std(d, ddof=1) / lambda), and a
//     weighted PLS regression is fit using all training points. The
//     prediction is then the accumulated `t_q * q_a` contribution after
//     `n_components` components.
// ---------------------------------------------------------------------------
void predict_lw_pls_weighted(const ::n4m::core::Config& cfg,
                             const std::vector<double>& x_values,
                             const std::vector<double>& y_values,
                             std::size_t rows,
                             std::size_t cols,
                             std::size_t targets,
                             const std::vector<double>& queries,
                             std::size_t n_queries,
                             std::int32_t n_neighbors,
                             std::vector<double>& predictions) {
    const auto n_components = static_cast<std::size_t>(cfg.n_components);
    const double lambda = cfg.lw_localization > 0.0 ? cfg.lw_localization : std::max(
        1.0, 0.5 * static_cast<double>(n_neighbors));

    // X centred once, so that its columns have small values. Each local model then
    // works on these rows: X_w w = X w - m_w'w and X_w'(D r) = X'(D r) - m_w sum(D r),
    // with the local mean m_w and the weights D. The score of the deflated X is the
    // score of X, minus its part along the former scores.
    const auto n64 = static_cast<std::int64_t>(rows), p64 = static_cast<std::int64_t>(cols);
    std::vector<double> x_mean(cols, 0.0), x = x_values, squares(cols, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t c = 0; c < cols; ++c) x_mean[c] += x[idx(i, cols, c)];
    }
    for (double& value : x_mean) value /= static_cast<double>(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t c = 0; c < cols; ++c) {
            x[idx(i, cols, c)] -= x_mean[c];
            squares[c] += x[idx(i, cols, c)] * x[idx(i, cols, c)];
        }
    }
    const double eps = std::numeric_limits<double>::epsilon();
    n4m_packed_rows_t packed{};
    if (n4m_pack_rows(x_values.data(), n64, p64, &packed) != N4M_OK) throw std::bad_alloc();
    const std::unique_ptr<n4m_packed_rows_t, void (*)(n4m_packed_rows_t*)> release(
        &packed, n4m_packed_rows_free);
    std::vector<double> distances(rows + N4M_PACK, 0.0);
    std::vector<double> weights(rows, 0.0);
    std::vector<double> centered_y(rows, 0.0);
    std::vector<double> weighted(rows, 0.0);
    const auto norm = [](const std::vector<double>& v) {
        return std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.0));
    };
    const auto dot = [](const double* a, const double* b, std::size_t n) {
        return std::inner_product(a, a + n, b, 0.0);
    };
    std::vector<double> centered_query(cols, 0.0);
    std::vector<double> x_w(cols, 0.0);
    std::vector<double> w_a(cols, 0.0);
    std::vector<double> t_a(rows, 0.0);
    std::vector<double> scores(rows * n_components);
    std::vector<double> denominators(n_components);
    std::vector<double> query_scores(n_components);

    for (std::size_t row = 0; row < n_queries; ++row) {
        // 1. Distances and Gaussian weights based on the query queries[row].
        for (std::int64_t block = 0; block < packed.count; ++block) {
            n4m_block_squared_distances(&packed, block, queries.data() + row * cols,
                                        distances.data() + block * N4M_PACK);
        }
        for (std::size_t other = 0; other < rows; ++other) {
            distances[other] = std::sqrt(distances[other]);
        }

        double dmean = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            dmean += distances[i];
        }
        dmean /= static_cast<double>(rows);
        double dvar = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            const double delta = distances[i] - dmean;
            dvar += delta * delta;
        }
        double dstd = (rows > 1U)
                          ? std::sqrt(dvar / static_cast<double>(rows - 1U))
                          : 0.0;
        if (!(dstd > 0.0) || !std::isfinite(dstd)) {
            dstd = 1.0;
        }

        double w_sum = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            weights[i] = std::exp(-distances[i] / dstd / lambda);
            w_sum += weights[i];
        }
        if (!(w_sum > 1e-10)) {
            // A query far from every row. A factor common to all weights cancels in the
            // local model, so measure the distances from the nearest row.
            const double nearest = 
                *std::min_element(distances.begin(), distances.begin() + n64);
            w_sum = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                weights[i] = std::exp(-(distances[i] - nearest) / dstd / lambda);
                w_sum += weights[i];
            }
        }
        if (!std::isfinite(w_sum)) {
            // The distances overflow.
            const double uniform = 1.0 / static_cast<double>(rows);
            for (std::size_t i = 0; i < rows; ++i) {
                weights[i] = uniform;
            }
            w_sum = 1.0;
        }

        // Local mean of the centred x, and the centred query.
        n4m_multiply_transposed_vector(x.data(), n64, p64, p64, weights.data(), x_w.data());
        double total = 0.0, raw = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            x_w[c] /= w_sum;
            centered_query[c] = queries[idx(row, cols, c)] - x_mean[c] - x_w[c];
            const double mean = x_mean[c] + x_w[c], count = static_cast<double>(rows);
            const double ss = squares[c] + count * x_w[c] * x_w[c];
            total += ss;
            raw += std::min(count * mean * mean, ss / eps);
        }
        const double x_norm = std::sqrt(total);
        const double heaviest = *std::max_element(weights.begin(), weights.end());

        // 2. Per-target weighted PLS regression.
        for (std::size_t tcol = 0; tcol < targets; ++tcol) {
            double y_w = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                y_w += weights[i] * y_values[idx(i, targets, tcol)];
            }
            y_w /= w_sum;
            for (std::size_t i = 0; i < rows; ++i) {
                centered_y[i] = y_values[idx(i, targets, tcol)] - y_w;
                weighted[i] = weights[i] * centered_y[i];
            }

            // Rounding error of X'(w y), as rounding_error gives it.
            const auto steps = static_cast<double>(rows + std::min(n_components, rows));
            const double floor =
                eps * (steps * x_norm + 2.0 * std::sqrt(raw)) * norm(weighted) +
                ::n4m::core::rounding_error(centered_y, {y_w}, {}, rows + std::min(n_components, rows)) *
                    x_norm * heaviest;

            double prediction = y_w;
            for (std::size_t comp = 0; comp < n_components; ++comp) {
                double weighted_sum = 0.0;
                for (std::size_t i = 0; i < rows; ++i) {
                    weighted[i] = weights[i] * centered_y[i];
                    weighted_sum += weighted[i];
                }
                n4m_multiply_transposed_vector(x.data(), n64, p64, p64, weighted.data(), w_a.data());
                for (std::size_t c = 0; c < cols; ++c) w_a[c] -= weighted_sum * x_w[c];
                const double norm_val = norm(w_a);
                if (!(norm_val > floor) || !std::isfinite(norm_val)) {
                    break;
                }
                for (double& value : w_a) value /= norm_val;

                n4m_multiply_vector(x.data(), n64, p64, p64, w_a.data(), t_a.data());
                const double shift = dot(x_w.data(), w_a.data(), cols);
                for (double& value : t_a) value -= shift;
                double t_q = dot(centered_query.data(), w_a.data(), cols);
                for (std::size_t prev = 0; prev < comp; ++prev) {
                    const double* former = scores.data() + prev * rows;
                    double along = 0.0;
                    for (std::size_t i = 0; i < rows; ++i) along += weights[i] * former[i] * t_a[i];
                    along /= denominators[prev];
                    for (std::size_t i = 0; i < rows; ++i) t_a[i] -= along * former[i];
                    t_q -= along * query_scores[prev];
                }

                double denom = 0.0, q_a = 0.0;
                for (std::size_t i = 0; i < rows; ++i) {
                    denom += weights[i] * t_a[i] * t_a[i];
                    q_a += centered_y[i] * weights[i] * t_a[i];
                }
                if (!(denom > 0.0) || !std::isfinite(denom)) {
                    break;
                }
                q_a /= denom;
                prediction += t_q * q_a;

                std::copy(t_a.begin(), t_a.end(),
                          scores.begin() + static_cast<std::ptrdiff_t>(comp * rows));
                denominators[comp] = denom;
                query_scores[comp] = t_q;
                for (std::size_t i = 0; i < rows; ++i) centered_y[i] -= t_a[i] * q_a;
            }

            predictions[idx(row, targets, tcol)] = prediction;
        }
    }
}

// ---------------------------------------------------------------------------
// Legacy k-NN cutoff variant (opt-in via cfg.solver == N4M_SOLVER_NIPALS-with
// flag set elsewhere — we keep the implementation guard-free here and let the
// caller request it explicitly through the new dispatch logic).
// ---------------------------------------------------------------------------
[[nodiscard]] n4m_status_t predict_lw_pls_knn(::n4m::core::Context& ctx,
                                              const ::n4m::core::Config& cfg,
                                              const std::vector<double>& x_values,
                                              const std::vector<double>& y_values,
                                              std::size_t rows,
                                              std::size_t cols,
                                              std::size_t targets,
                                              const std::vector<double>& queries,
                                              std::size_t n_queries,
                                              std::int32_t n_neighbors,
                                              std::vector<double>& predictions,
                                              std::vector<std::int64_t>* neighbor_indices) {
    const auto neighbors = static_cast<std::size_t>(n_neighbors);
    std::vector<double> standardized, mean, scale;
    const n4m_status_t status =
        standardize_for_distance(ctx, x_values, rows, cols, standardized, mean, scale);
    if (status != N4M_OK) {
        return status;
    }
    std::vector<double> standardized_query(cols, 0.0);

    std::vector<std::pair<double, std::int64_t>> order(rows);
    std::vector<double> local_x(neighbors * cols, 0.0);
    std::vector<double> local_y(neighbors * targets, 0.0);
    std::vector<double> query(cols, 0.0);
    std::vector<double> query_pred(targets, 0.0);

    ::n4m::core::Config local_cfg = cfg;
    local_cfg.algorithm = N4M_ALGO_PLS_REGRESSION;
    local_cfg.deflation = N4M_DEFLATION_REGRESSION;
    local_cfg.center_x = 1;
    local_cfg.scale_x = 1;
    local_cfg.center_y = 1;
    local_cfg.scale_y = 1;

    for (std::size_t row = 0; row < n_queries; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            standardized_query[col] = (queries[idx(row, cols, col)] - mean[col]) / scale[col];
        }
        for (std::size_t other = 0; other < rows; ++other) {
            double distance = 0.0;
            for (std::size_t col = 0; col < cols; ++col) {
                const double delta =
                    standardized[idx(other, cols, col)] - standardized_query[col];
                distance += delta * delta;
            }
            order[other] = {distance, static_cast<std::int64_t>(other)};
        }
        std::sort(order.begin(), order.end());
        for (std::size_t nidx = 0; nidx < neighbors; ++nidx) {
            const auto selected = static_cast<std::size_t>(order[nidx].second);
            if (neighbor_indices != nullptr) {
                (*neighbor_indices)[idx(row, neighbors, nidx)] = order[nidx].second;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                local_x[idx(nidx, cols, col)] = x_values[idx(selected, cols, col)];
            }
            for (std::size_t target = 0; target < targets; ++target) {
                local_y[idx(nidx, targets, target)] =
                    y_values[idx(selected, targets, target)];
            }
        }
        for (std::size_t col = 0; col < cols; ++col) {
            query[col] = queries[idx(row, cols, col)];
        }

        const auto p = static_cast<std::int64_t>(cols);
        const auto q = static_cast<std::int64_t>(targets);
        n4m_matrix_view_t local_x_view =
            rowmajor_f64_view(local_x, static_cast<std::int64_t>(neighbors), p);
        n4m_matrix_view_t local_y_view =
            rowmajor_f64_view(local_y, static_cast<std::int64_t>(neighbors), q);
        std::unique_ptr<::n4m::core::Model> model;
        n4m_status_t fit_status = ::n4m::core::fit_model(ctx, local_cfg, local_x_view, local_y_view, model);
        if (fit_status != N4M_OK) {
            return fit_status;
        }
        n4m_matrix_view_t query_view = rowmajor_f64_view(query, 1, p);
        n4m_matrix_view_t pred_view = rowmajor_f64_view(query_pred, 1, q);
        fit_status = ::n4m::core::predict_into(ctx, *model, query_view, pred_view);
        if (fit_status != N4M_OK) {
            return fit_status;
        }
        for (std::size_t target = 0; target < targets; ++target) {
            predictions[idx(row, targets, target)] = query_pred[target];
        }
    }
    return N4M_OK;
}

// Both modes on query rows; the k-NN cutoff variant is selected with
// cfg.solver == N4M_SOLVER_SIMPLS (see fit_predict_lw_pls).
[[nodiscard]] n4m_status_t predict_queries(::n4m::core::Context& ctx,
                                           const ::n4m::core::Config& cfg,
                                           const std::vector<double>& x_values,
                                           const std::vector<double>& y_values,
                                           std::size_t rows,
                                           std::size_t cols,
                                           std::size_t targets,
                                           const std::vector<double>& queries,
                                           std::size_t n_queries,
                                           std::int32_t n_neighbors,
                                           std::vector<double>& predictions,
                                           std::vector<std::int64_t>* neighbor_indices) {
    predictions.assign(n_queries * targets, 0.0);
    if (cfg.solver == N4M_SOLVER_SIMPLS) {
        return predict_lw_pls_knn(ctx, cfg, x_values, y_values, rows, cols, targets, queries,
                                  n_queries, n_neighbors, predictions, neighbor_indices);
    }
    predict_lw_pls_weighted(cfg, x_values, y_values, rows, cols, targets, queries, n_queries,
                            n_neighbors, predictions);
    return N4M_OK;
}

}  // namespace

namespace n4m::core {

n4m_status_t fit_predict_lw_pls(Context& ctx,
                               const Config& cfg,
                               const n4m_matrix_view_t& X,
                               const n4m_matrix_view_t& Y,
                               std::int32_t n_neighbors,
                               LwPlsResult& out) {
    try {
        out = LwPlsResult{};
        n4m_status_t status = validate_float_view(ctx, X, "X");
        if (status != N4M_OK) {
            return status;
        }
        status = validate_float_view(ctx, Y, "Y");
        if (status != N4M_OK) {
            return status;
        }
        if (X.rows != Y.rows) {
            ctx.set_error("X and Y row counts must match");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (X.rows < 2 || X.cols < 1 || Y.cols < 1) {
            ctx.set_error("LW-PLS requires at least 2 rows, 1 X column and 1 Y column");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (cfg.n_components < 1) {
            ctx.set_error("LW-PLS requires at least one PLS component");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (n_neighbors < cfg.n_components + 1 || n_neighbors > X.rows) {
            ctx.set_error("LW-PLS n_neighbors must be in [n_components + 1, n_samples]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (X.cols > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) ||
            Y.cols > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
            ctx.set_error("LW-PLS dimensions exceed ABI limits");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        const auto rows = static_cast<std::size_t>(X.rows);
        const auto cols = static_cast<std::size_t>(X.cols);
        const auto targets = static_cast<std::size_t>(Y.cols);
        const auto neighbors = static_cast<std::size_t>(n_neighbors);
        std::size_t pred_size = 0;
        std::size_t neighbor_size = 0;
        if (!checked_mul_size(rows, targets, pred_size) ||
            !checked_mul_size(rows, neighbors, neighbor_size)) {
            ctx.set_error("LW-PLS output size overflows size_t");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        std::vector<double> x_values;
        std::vector<double> y_values;
        status = copy_float_matrix(ctx, X, "X", x_values);
        if (status != N4M_OK) {
            return status;
        }
        status = copy_float_matrix(ctx, Y, "Y", y_values);
        if (status != N4M_OK) {
            return status;
        }

        out.neighbor_indices.assign(neighbor_size, 0);

        // Default to the Gaussian-weighted local PLS that matches the nirs4all
        // reference. The legacy k-NN cutoff variant remains available as an
        // opt-in via cfg.solver == N4M_SOLVER_SIMPLS (the reference uses a
        // NIPALS-style weighted recurrence, so SIMPLS is the only solver flag
        // we can repurpose without growing the C ABI surface).
        const bool use_knn = (cfg.solver == N4M_SOLVER_SIMPLS);
        if (!use_knn) {
            // In the weighted mode we still expose the requested neighbor
            // count via the result so downstream code (and the C ABI handle)
            // keeps a stable shape; the indices are simply the rows sorted by
            // raw Euclidean distance to the query, which preserves the
            // documented contract.
            n4m_packed_rows_t packed{};
            status = n4m_pack_rows(x_values.data(), X.rows, X.cols, &packed);
            if (status != N4M_OK) return status;
            const std::unique_ptr<n4m_packed_rows_t, void (*)(n4m_packed_rows_t*)> release(
                &packed, n4m_packed_rows_free);
            std::vector<double> distances(rows + N4M_PACK);
            std::vector<std::pair<double, std::int64_t>> order(rows);
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::int64_t block = 0; block < packed.count; ++block) {
                    n4m_block_squared_distances(&packed, block, x_values.data() + row * cols,
                                                distances.data() + block * N4M_PACK);
                }
                for (std::size_t other = 0; other < rows; ++other) {
                    order[other] = {distances[other], static_cast<std::int64_t>(other)};
                }
                std::partial_sort(order.begin(),
                                  order.begin() + static_cast<std::ptrdiff_t>(neighbors),
                                  order.end());
                for (std::size_t nidx = 0; nidx < neighbors; ++nidx) {
                    out.neighbor_indices[idx(row, neighbors, nidx)] =
                        order[nidx].second;
                }
            }
        }
        status = predict_queries(ctx, cfg, x_values, y_values, rows, cols, targets, x_values,
                                 rows, n_neighbors, out.predictions,
                                 use_knn ? &out.neighbor_indices : nullptr);
        if (status != N4M_OK) {
            out = LwPlsResult{};
            return status;
        }

        out.n_samples = X.rows;
        out.n_features = static_cast<std::int32_t>(X.cols);
        out.n_targets = static_cast<std::int32_t>(Y.cols);
        out.n_components = cfg.n_components;
        out.n_neighbors = n_neighbors;
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while fitting LW-PLS");
        out = LwPlsResult{};
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while fitting LW-PLS");
        out = LwPlsResult{};
        return N4M_ERR_INTERNAL;
    }
}

n4m_status_t predict_lw_pls(Context& ctx,
                           const Config& cfg,
                           const std::vector<double>& x_train,
                           const std::vector<double>& y_train,
                           std::int64_t n_train,
                           std::int32_t n_neighbors,
                           const n4m_matrix_view_t& X,
                           std::vector<double>& predictions) {
    try {
        n4m_status_t status = validate_float_view(ctx, X, "X");
        if (status != N4M_OK) {
            return status;
        }
        const auto rows = static_cast<std::size_t>(n_train);
        const auto cols = static_cast<std::size_t>(X.cols);
        if (rows == 0 || x_train.size() != rows * cols || y_train.size() % rows != 0) {
            ctx.set_error("X width does not match the LW-PLS training set");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        std::vector<double> queries;
        status = copy_float_matrix(ctx, X, "X", queries);
        if (status != N4M_OK) {
            return status;
        }
        return predict_queries(ctx, cfg, x_train, y_train, rows, cols, y_train.size() / rows,
                               queries, static_cast<std::size_t>(X.rows), n_neighbors,
                               predictions, nullptr);
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while predicting LW-PLS");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
