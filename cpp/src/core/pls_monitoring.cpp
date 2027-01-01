// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/pls_monitoring.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/common/distributions.hpp"

namespace n4m::core {

namespace {

[[nodiscard]] double percentile(std::vector<double> sorted_values,
                                double quantile) {
    // Sorted values assumed; this overload sorts a copy.
    std::sort(sorted_values.begin(), sorted_values.end());
    if (sorted_values.empty()) return 0.0;
    if (sorted_values.size() == 1U) return sorted_values.front();
    const double position = quantile *
        static_cast<double>(sorted_values.size() - 1U);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    if (lower == upper) return sorted_values[lower];
    const double fraction = position - static_cast<double>(lower);
    return sorted_values[lower] +
           fraction * (sorted_values[upper] - sorted_values[lower]);
}

double chi_square_limit(double alpha, double df) {
    return distributions::chi2_quantile(std::min(alpha, 1.0 - alpha), df, alpha <= 0.5);
}

struct DistanceMoments {
    double mean;
    double dof;
};

DistanceMoments distance_moments(const std::vector<double>& values, bool robust) {
    if (robust) {
        const double median = percentile(values, 0.5);
        const double iqr = percentile(values, 0.75) - percentile(values, 0.25);
        const double ratio = iqr / median;
        double dof = 1.0;
        if (ratio < 0.194565995) {
            dof = 100.0;
        } else if (ratio <= 2.685592117) {
            dof = std::clamp(std::nearbyint(std::exp(std::pow(
                1.380948 * std::log(2.68631 / ratio), 1.185785))), 1.0, 250.0);
        }
        const double median_chi = chi_square_limit(0.5, dof);
        const double iqr_chi = chi_square_limit(0.25, dof) - chi_square_limit(0.75, dof);
        return {0.5 * dof * (median / median_chi + iqr / iqr_chi), dof};
    }
    const double n = static_cast<double>(values.size());
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / n;
    double ss = 0.0;
    for (double value : values) ss += (value - mean) * (value - mean);
    const double ratio = mean / std::sqrt(ss / (n - 1.0));
    const double dof = 2.0 * ratio * ratio;
    return {mean, std::isfinite(dof) ? std::clamp(std::nearbyint(dof), 1.0, 250.0) : 1.0};
}

n4m_status_t distance_limits(Context& ctx, const Model& model, const n4m_matrix_view_t& X,
                            double alpha, PlsLimitType type, MonitoringThresholds& result) {
    const bool robust = type == PlsLimitType::ddrobust;
    const auto q = distance_moments(result.q_reference, robust);
    if (type == PlsLimitType::ddmoments || robust) {
        const auto t2 = distance_moments(result.t2_reference, robust);
        const double critical = chi_square_limit(alpha, q.dof + t2.dof);
        result.q_threshold = critical * q.mean / q.dof;
        result.t2_threshold = critical * t2.mean / t2.dof;
    } else {
        const auto k = static_cast<std::int64_t>(pls_latent_directions(model));
        if (k == 0 || k >= X.rows) {
            ctx.set_error("PLS parametric limits require 0 < latent directions < reference rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const double d1 = static_cast<double>(k);
        const double d2 = static_cast<double>(X.rows - k);
        result.t2_threshold = d1 * static_cast<double>(X.rows - 1) / d2 *
            distributions::f_quantile(std::min(alpha, 1.0 - alpha), d1, d2, alpha <= 0.5);
        if (type == PlsLimitType::chisq) {
            result.q_threshold = chi_square_limit(alpha, q.dof) * q.mean / q.dof;
        } else {
            const auto remaining = std::min(X.rows - 1, X.cols) - k;
            if (remaining > 0) {
                std::vector<double> eig;
                const auto status = pls_residual_eigenvalues(ctx, model, X, eig);
                if (status != N4M_OK) return status;
                double m1 = 0.0, m2 = 0.0, m3 = 0.0;
                for (std::int64_t j = 0; j < remaining; ++j) {
                    const double v = eig[static_cast<std::size_t>(j)];
                    m1 += v;
                    m2 += v * v;
                    m3 += v * v * v;
                }
                if (m2 > 0.0) {
                    const double h = std::max(0.001, 1.0 - 2.0 * m1 * m3 / (3.0 * m2 * m2));
                    const double tail = 2.0 * std::min(alpha, 1.0 - alpha);
                    const double normal = alpha == 0.5 ? 0.0 :
                        std::copysign(std::sqrt(chi_square_limit(tail, 1.0)), 0.5 - alpha);
                    const double base =
                        1.0 + normal * std::sqrt(2.0 * m2) * h / m1 +
                        m2 * h * (h - 1.0) / (m1 * m1);
                    result.q_threshold = m1 * std::pow(base, 1.0 / h);
                }
            }
        }
    }
    if (!std::isfinite(result.q_threshold) || !std::isfinite(result.t2_threshold)) {
        ctx.set_error("PLS parametric limits are undefined at these reference distances or alpha");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    return N4M_OK;
}

}  // namespace

n4m_status_t pls_monitoring_fit(Context& ctx,
                                 const Model& model,
                                 const n4m_matrix_view_t& X_reference,
                                 double alpha,
                                 MonitoringThresholds& out,
                                 PlsScoreScale score_scale,
                                 PlsLimitType limit_type) {
    out = MonitoringThresholds{};
    if (!(alpha > 0.0 && alpha < 1.0)) {
        ctx.set_errorf("alpha must be in (0, 1); got %.6g", alpha);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> t2;
    n4m_status_t status = pls_hotelling_t2(ctx, model, X_reference,
                                            &X_reference, t2, score_scale);
    if (status != N4M_OK) return status;
    std::vector<double> q;
    status = pls_q_residuals(ctx, model, X_reference, q);
    if (status != N4M_OK) return status;

    if (t2.size() != q.size() || t2.empty()) {
        ctx.set_error("reference statistics produced inconsistent sizes");
        return N4M_ERR_INTERNAL;
    }

    out.alpha = alpha;
    out.score_scale = score_scale;
    out.n_reference = static_cast<std::int64_t>(t2.size());
    out.t2_reference = t2;
    out.q_reference = q;
    if (limit_type == PlsLimitType::empirical) {
        const double quantile = 1.0 - alpha;
        out.t2_threshold = percentile(t2, quantile);
        out.q_threshold = percentile(q, quantile);
    } else {
        out.joint_limit = limit_type == PlsLimitType::ddmoments || limit_type == PlsLimitType::ddrobust;
        status = distance_limits(ctx, model, X_reference, alpha, limit_type, out);
        if (status != N4M_OK) return status;
    }
    ctx.clear_error();
    return N4M_OK;
}

n4m_status_t pls_monitoring_evaluate(Context& ctx,
                                      const Model& model,
                                      const MonitoringThresholds& thresholds,
                                      const n4m_matrix_view_t& X,
                                      MonitoringResult& out) {
    out = MonitoringResult{};
    if (thresholds.n_reference <= 0 || thresholds.t2_reference.empty()) {
        ctx.set_error("monitoring thresholds are not fitted");
        return N4M_ERR_NOT_FITTED;
    }
    // Score variances are baked into the model.scores_t when the model
    // was fitted with store_scores=1. The fit step in pls_monitoring_fit
    // also produced t2_reference using those variances; the new samples
    // here re-use that same reference.
    std::vector<double> t2;
    n4m_status_t status = pls_hotelling_t2(ctx, model, X, nullptr, t2, thresholds.score_scale);
    if (status != N4M_OK) return status;
    std::vector<double> q;
    status = pls_q_residuals(ctx, model, X, q);
    if (status != N4M_OK) return status;
    if (t2.size() != q.size()) {
        ctx.set_error("monitoring statistics produced inconsistent sizes");
        return N4M_ERR_INTERNAL;
    }
    out.t2 = std::move(t2);
    out.q = std::move(q);
    out.t2_alarms.resize(out.t2.size());
    out.q_alarms.resize(out.q.size());
    out.any_alarms.resize(out.t2.size());
    for (std::size_t i = 0; i < out.t2.size(); ++i) {
        out.t2_alarms[i] =
            (out.t2[i] > thresholds.t2_threshold) ? 1 : 0;
        out.q_alarms[i] = (out.q[i] > thresholds.q_threshold) ? 1 : 0;
        const bool alarm =
            thresholds.joint_limit
                ? out.t2[i] / thresholds.t2_threshold + out.q[i] / thresholds.q_threshold > 1.0
                : out.t2_alarms[i] != 0 || out.q_alarms[i] != 0;
        out.any_alarms[i] = alarm ? 1 : 0;
    }
    ctx.clear_error();
    return N4M_OK;
}

}  // namespace n4m::core
