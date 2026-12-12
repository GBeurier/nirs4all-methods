// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/variable_importance.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#include "core/common/matrix_view.hpp"
#include "core/common/status.hpp"

namespace {

[[nodiscard]] std::size_t idx(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

[[nodiscard]] unsigned long long ull(std::size_t value) noexcept {
    return static_cast<unsigned long long>(value);
}

[[nodiscard]] double read_value(const n4m_matrix_view_t& view,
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

[[nodiscard]] n4m_status_t validate_scores_available(::n4m::core::Context& ctx,
                                                     const ::n4m::core::Model& model) {
    if (model.store_scores == 0 || model.scores_t.empty()) {
        ctx.set_error("variable-importance metrics require store_scores=1 at fit time");
        return N4M_ERR_UNSUPPORTED;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t validate_model_arrays(::n4m::core::Context& ctx,
                                                 const ::n4m::core::Model& model) {
    if (model.n_samples <= 0 || model.n_features <= 0 ||
        model.n_targets <= 0 || model.n_components <= 0) {
        ctx.set_error("fitted model dimensions are invalid for variable importance");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto n = static_cast<std::size_t>(model.n_samples);
    const auto p = static_cast<std::size_t>(model.n_features);
    const auto q = static_cast<std::size_t>(model.n_targets);
    const auto a = static_cast<std::size_t>(model.n_components);
    if (model.weights_w.size() != p * a ||
        model.loadings_p.size() != p * a ||
        model.y_loadings_q.size() != q * a ||
        model.scores_t.size() != n * a ||
        model.x_mean.size() != p ||
        model.x_scale.size() != p) {
        ctx.set_error("fitted model arrays are inconsistent for variable importance");
        return N4M_ERR_INTERNAL;
    }
    return N4M_OK;
}

[[nodiscard]] n4m_status_t validate_x(::n4m::core::Context& ctx,
                                      const ::n4m::core::Model& model,
                                      const n4m_matrix_view_t& X) noexcept {
    const n4m_status_t status = ::n4m::core::validate_nonnull_view(X);
    if (status != N4M_OK) {
        ctx.set_errorf("X matrix view is invalid: %s",
                       ::n4m::core::status_to_string(status));
        return status;
    }
    if (X.dtype != N4M_DTYPE_F64 && X.dtype != N4M_DTYPE_F32) {
        ctx.set_error("X dtype must be f64 or f32");
        return N4M_ERR_DTYPE_MISMATCH;
    }
    if (X.rows != model.n_samples || X.cols != model.n_features) {
        ctx.set_errorf("X shape (%lld, %lld) must match fitted training shape (%lld, %d)",
                       static_cast<long long>(X.rows),
                       static_cast<long long>(X.cols),
                       static_cast<long long>(model.n_samples),
                       static_cast<int>(model.n_features));
        return N4M_ERR_SHAPE_MISMATCH;
    }
    return N4M_OK;
}

// Euclidean norm of a strided sequence, accumulated on values divided by
// their largest magnitude, so that it neither underflows nor overflows for
// any finite input whose norm is representable. 0 exactly for an all-zero
// sequence.
template <typename Value>
[[nodiscard]] double scaled_norm(std::size_t count, Value value) {
    double largest = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        largest = std::max(largest, std::fabs(value(i)));
    }
    if (!(largest > 0.0)) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double scaled = value(i) / largest;
        sum += scaled * scaled;
    }
    return largest * std::sqrt(sum);
}

// A component flagged in N4M_MODEL_UNRESOLVED_COMPONENTS: a PLS null
// component, or a PCR component whose Y side is not resolved.
[[nodiscard]] bool flagged_unresolved(const ::n4m::core::Model& model, std::size_t comp) {
    return comp < model.unresolved_components.size() &&
           model.unresolved_components[comp] != 0.0;
}

}  // namespace

namespace n4m::core {

n4m_status_t compute_vip_from_scores(Context& ctx,
                                     const Model& model,
                                     const std::vector<double>& scores,
                                     std::size_t n,
                                     std::vector<double>& out) {
    try {
        out.clear();
        const auto p = static_cast<std::size_t>(model.n_features);
        const auto q = static_cast<std::size_t>(model.n_targets);
        const auto a = static_cast<std::size_t>(model.n_components);
        if (p == 0 || q == 0 || a == 0 || n == 0 || scores.size() != n * a ||
            model.weights_w.size() != p * a || model.y_loadings_q.size() != q * a) {
            ctx.set_error("fitted model arrays are inconsistent for variable importance");
            return N4M_ERR_INTERNAL;
        }

        // Wold VIP (Wold, Sjostrom & Eriksson 2001; R plsVarSel::VIP, libPLS
        // vip): VIP_j = sqrt(p sum_a SSY_a w_ja^2 / sum_a SSY_a) with the
        // orthonormal NIPALS loading weights w_a and SSY_a = ||t_a||^2
        // ||q_a||^2. The weights are the modified Gram-Schmidt
        // orthonormalisation of the stored weight columns in component
        // order: NIPALS weights are orthonormal already, and for one
        // response the rotations R of any solver (SIMPLS stores R) span the
        // same nested Krylov spaces, R = W U with U upper triangular, so the
        // orthonormalisation recovers W up to signs (and the scores, hence
        // SSY_a, up to scale). Only the ratios SSY_a / sum SSY matter, so
        // they are formed from scaled norms: s_a = ||t_a|| ||q_a|| and
        // SSY_a / sum SSY = (s_a / s_max)^2 / sum (s_b / s_max)^2. No
        // magnitude threshold is applied; a null component (flagged
        // unresolved, or with an exactly zero weight, score or Y-loading
        // column, or a weight column inside the span of the previous ones)
        // does not contribute.
        std::vector<double> explained(a, 0.0);
        std::vector<double> basis(p * a, 0.0);
        std::vector<double> column(p, 0.0);
        double largest = 0.0;
        for (std::size_t comp = 0; comp < a; ++comp) {
            const double weight_norm = scaled_norm(
                p, [&](std::size_t f) { return model.weights_w[idx(f, a, comp)]; });
            if (flagged_unresolved(model, comp) || weight_norm == 0.0) {
                continue;
            }
            for (std::size_t f = 0; f < p; ++f) {
                column[f] = model.weights_w[idx(f, a, comp)] / weight_norm;
            }
            // Two passes of modified Gram-Schmidt against the previous
            // orthonormal columns (re-orthogonalisation keeps the basis
            // orthonormal to rounding).
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t prev = 0; prev < comp; ++prev) {
                    double dot = 0.0;
                    for (std::size_t f = 0; f < p; ++f) {
                        dot += basis[idx(f, a, prev)] * column[f];
                    }
                    for (std::size_t f = 0; f < p; ++f) {
                        column[f] -= dot * basis[idx(f, a, prev)];
                    }
                }
            }
            const double residual_norm = scaled_norm(p, [&](std::size_t f) { return column[f]; });
            // A column that the previous ones span to rounding carries no new
            // direction.
            if (!(residual_norm > 64.0 * std::numeric_limits<double>::epsilon())) {
                continue;
            }
            for (std::size_t f = 0; f < p; ++f) {
                basis[idx(f, a, comp)] = column[f] / residual_norm;
            }
            const double t_norm = scaled_norm(
                n, [&](std::size_t row) { return scores[idx(row, a, comp)]; });
            const double q_norm = scaled_norm(
                q, [&](std::size_t target) { return model.y_loadings_q[idx(target, a, comp)]; });
            explained[comp] = t_norm * q_norm;
            largest = std::max(largest, explained[comp]);
        }
        if (!(largest > 0.0)) {
            ctx.set_error("no resolved component explains Y: VIP is undefined");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        double total = 0.0;
        for (std::size_t comp = 0; comp < a; ++comp) {
            explained[comp] /= largest;
            explained[comp] *= explained[comp];
            total += explained[comp];
        }

        out.assign(p, 0.0);
        for (std::size_t feature = 0; feature < p; ++feature) {
            double weighted = 0.0;
            for (std::size_t comp = 0; comp < a; ++comp) {
                if (explained[comp] == 0.0) {
                    continue;
                }
                const double w = basis[idx(feature, a, comp)];
                weighted += explained[comp] * (w * w);
            }
            out[feature] = std::sqrt(static_cast<double>(p) * weighted / total);
        }

        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while computing VIP scores");
        out.clear();
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while computing VIP scores");
        out.clear();
        return N4M_ERR_INTERNAL;
    }
}

n4m_status_t compute_vip_scores(Context& ctx,
                                const Model& model,
                                std::vector<double>& out) {
    out.clear();
    n4m_status_t status = validate_scores_available(ctx, model);
    if (status != N4M_OK) {
        return status;
    }
    status = validate_model_arrays(ctx, model);
    if (status != N4M_OK) {
        return status;
    }
    return compute_vip_from_scores(ctx, model, model.scores_t,
                                   static_cast<std::size_t>(model.n_samples), out);
}

n4m_status_t selectivity_ratio_from_reconstruction(Context& ctx,
                                                   const std::vector<double>& z,
                                                   std::size_t n,
                                                   std::size_t p,
                                                   const std::vector<double>& scores,
                                                   const std::vector<double>& loadings,
                                                   std::size_t a,
                                                   std::vector<double>& out) {
    try {
        out.clear();
        if (z.size() != n * p || scores.size() != n * a || loadings.size() != p * a) {
            ctx.set_error("selectivity ratio arrays are inconsistent");
            return N4M_ERR_INTERNAL;
        }
        // SR_j = ||T P_j'||^2 / ||z_j - T P_j'||^2 on the model-space column
        // z_j. The ratio does not depend on the units of z_j: both sums are
        // accumulated on the column divided by the exact power of two of its
        // largest magnitude, then divided, with no floor on the residual. A
        // column reconstructed exactly (residual 0) has SR = +inf when it
        // carries explained variation and SR = 0 when it is identically zero
        // in model space (nothing to explain).
        std::vector<double> column_max(p, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t feature = 0; feature < p; ++feature) {
                column_max[feature] =
                    std::max(column_max[feature], std::fabs(z[idx(row, p, feature)]));
            }
        }
        std::vector<int> column_exponent(p, 0);
        for (std::size_t feature = 0; feature < p; ++feature) {
            if (column_max[feature] > 0.0) {
                column_exponent[feature] = std::ilogb(column_max[feature]);
            }
        }

        std::vector<double> explained(p, 0.0);
        std::vector<double> residual(p, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t feature = 0; feature < p; ++feature) {
                double reconstructed = 0.0;
                for (std::size_t comp = 0; comp < a; ++comp) {
                    reconstructed += scores[idx(row, a, comp)] * loadings[idx(feature, a, comp)];
                }
                const int e = column_exponent[feature];
                const double fitted = std::ldexp(reconstructed, -e);
                const double error = std::ldexp(z[idx(row, p, feature)] - reconstructed, -e);
                explained[feature] += fitted * fitted;
                residual[feature] += error * error;
            }
        }

        out.assign(p, 0.0);
        for (std::size_t feature = 0; feature < p; ++feature) {
            if (residual[feature] > 0.0) {
                out[feature] = explained[feature] / residual[feature];
            } else {
                out[feature] = explained[feature] > 0.0
                                   ? std::numeric_limits<double>::infinity()
                                   : 0.0;
            }
        }
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while computing selectivity ratio");
        out.clear();
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while computing selectivity ratio");
        out.clear();
        return N4M_ERR_INTERNAL;
    }
}

n4m_status_t compute_selectivity_ratio(Context& ctx,
                                       const Model& model,
                                       const n4m_matrix_view_t& X,
                                       std::vector<double>& out) {
    try {
        out.clear();
        if (model.n_samples <= 0 || model.n_features <= 0 || model.n_targets <= 0) {
            ctx.set_error("fitted model dimensions are invalid for variable importance");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto n = static_cast<std::size_t>(model.n_samples);
        const auto p = static_cast<std::size_t>(model.n_features);
        const auto q = static_cast<std::size_t>(model.n_targets);
        if (model.coefficients.size() != p * q || model.x_mean.size() != p ||
            model.x_scale.size() != p) {
            ctx.set_error("fitted model arrays are inconsistent for variable importance");
            return N4M_ERR_INTERNAL;
        }
        n4m_status_t status = validate_x(ctx, model, X);
        if (status != N4M_OK) {
            return status;
        }

        // Model-space column z_j = (X_j - x_mean_j) / x_scale_j.
        std::vector<double> z(n * p, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t feature = 0; feature < p; ++feature) {
                const double value = read_value(X, row, feature);
                if (!std::isfinite(value)) {
                    ctx.set_errorf("X contains NaN or Inf at row %llu col %llu",
                                   ull(row),
                                   ull(feature));
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                z[idx(row, p, feature)] =
                    (value - model.x_mean[feature]) / model.x_scale[feature];
            }
        }

        // Target projection (Rajalahti et al. 2009; R plsVarSel::SR, libPLS
        // tp): w_tp = b / ||b|| with b the model-space regression vector of
        // the response (x_scale times the coefficients; the response scale
        // does not change the direction), t = Z w_tp, p_tp = Z' t / t't and
        // SR_j = ||t p_tp,j||^2 / ||z_j - t p_tp,j||^2. With several
        // responses the score of a variable is its largest SR over the
        // responses whose regression vector is not zero.
        std::vector<double> w(p, 0.0), t(n, 0.0), loading(p, 0.0), ratio;
        bool any = false;
        for (std::size_t target = 0; target < q; ++target) {
            for (std::size_t feature = 0; feature < p; ++feature) {
                w[feature] = model.coefficients[idx(feature, q, target)] * model.x_scale[feature];
            }
            const double w_norm = scaled_norm(p, [&](std::size_t f) { return w[f]; });
            if (!(w_norm > 0.0)) {
                continue;
            }
            std::fill(t.begin(), t.end(), 0.0);
            for (std::size_t row = 0; row < n; ++row) {
                double sum = 0.0;
                for (std::size_t feature = 0; feature < p; ++feature) {
                    sum += z[idx(row, p, feature)] * (w[feature] / w_norm);
                }
                t[row] = sum;
            }
            const double t_norm = scaled_norm(n, [&](std::size_t row) { return t[row]; });
            if (!(t_norm > 0.0)) {
                continue;
            }
            for (std::size_t feature = 0; feature < p; ++feature) {
                double sum = 0.0;
                for (std::size_t row = 0; row < n; ++row) {
                    sum += z[idx(row, p, feature)] * (t[row] / t_norm);
                }
                loading[feature] = sum / t_norm;
            }
            status = selectivity_ratio_from_reconstruction(ctx, z, n, p, t, loading, 1, ratio);
            if (status != N4M_OK) {
                out.clear();
                return status;
            }
            if (!any) {
                out = ratio;
                any = true;
            } else {
                for (std::size_t feature = 0; feature < p; ++feature) {
                    out[feature] = std::max(out[feature], ratio[feature]);
                }
            }
        }
        if (!any) {
            ctx.set_error("the regression vector or its target-projected scores are zero: the "
                          "selectivity ratio is undefined");
            out.clear();
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while computing selectivity ratio");
        out.clear();
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        ctx.set_error("unexpected exception while computing selectivity ratio");
        out.clear();
        return N4M_ERR_INTERNAL;
    }
}

}  // namespace n4m::core
