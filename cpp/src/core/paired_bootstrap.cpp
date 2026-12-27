// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/paired_bootstrap.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "core/augmentation/aug_rng_utils.h"
#include "core/common/context.hpp"
#include "core/common/rng_pcg64.h"
#include "core/utilities/q_residuals.h"

namespace n4m::core {

namespace {

constexpr double kUndefined = std::numeric_limits<double>::quiet_NaN();

// Every metric is a function of these sums, so a draw adds units and not rows.
struct Sums {
    double rows = 0, first = 0, second = 0;  // Losses, hits or scores of each model.
    double mean = 0, spread = 0;             // Reference: mean and squared deviations from it.
    double low = std::numeric_limits<double>::infinity(), high = -low;
};

// The deviations of two sets join around their common mean (Chan, Golub and LeVeque 1983): a
// draw of close references far from the others keeps its digits.
void add(Sums& to, const Sums& s, double times) {
    const double rows = times * s.rows;
    if (rows == 0.0) return;
    const double joined = to.rows + rows;
    const double apart = s.mean - to.mean;
    to.spread += times * s.spread + apart * apart * (to.rows * rows / joined);
    to.mean += apart * (rows / joined);
    to.rows = joined;
    to.first += times * s.first;
    to.second += times * s.second;
    to.low = std::min(to.low, s.low);
    to.high = std::max(to.high, s.high);
}

double score(PairedMetric metric, const Sums& s, double total) {
    if (metric == PairedMetric::rmse) return std::sqrt(total / s.rows);
    if (metric != PairedMetric::r2) return total / s.rows;
    return s.low < s.high ? 1.0 - total / s.spread : kUndefined;
}

double difference(PairedMetric metric, const Sums& s) {
    return score(metric, s, s.first) - score(metric, s, s.second);
}

double loss(PairedMetric metric, double prediction, double y) {
    switch (metric) {
        case PairedMetric::mean_score: return prediction;
        case PairedMetric::mae: return std::abs(prediction - y);
        case PairedMetric::accuracy: return prediction == y ? 1.0 : 0.0;
        case PairedMetric::rmse:
        case PairedMetric::r2: break;
    }
    return (prediction - y) * (prediction - y);
}

double normal_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

// Linear interpolation of the order statistics (type 7, the default of NumPy).
double quantile(const std::vector<double>& sorted, double q) {
    const double h = static_cast<double>(sorted.size() - 1) * q;
    const auto low = static_cast<std::size_t>(h);
    const auto high = std::min(low + 1, sorted.size() - 1);
    return sorted[low] + (h - static_cast<double>(low)) * (sorted[high] - sorted[low]);
}

n4m_status_t refuse(n4m_context_t* ctx, n4m_status_t status, const char* why) {
    if (ctx != nullptr) ctx->set_error(why);
    return status;
}

// Efron (1987): bias correction from the share of the draws below the
// estimate, acceleration from the values without each unit.
n4m_status_t bca_levels(n4m_context_t* ctx, PairedMetric metric, const std::vector<Sums>& units,
                        const std::vector<double>& sorted, double estimate, double& lower,
                        double& upper) {
    const auto below = std::lower_bound(sorted.begin(), sorted.end(), estimate) - sorted.begin();
    const auto up_to = std::upper_bound(sorted.begin(), sorted.end(), estimate) - sorted.begin();
    const double share = static_cast<double>(below + up_to) / (2.0 * static_cast<double>(sorted.size()));
    if (!(share > 0.0 && share < 1.0)) {
        return refuse(ctx, N4M_ERR_NUMERICAL_FAILURE,
                      "all resampled differences are on one side of the difference: "
                      "take more resamples or interval=percentile");
    }
    std::vector<Sums> from(units.size() + 1);  // The units from u on.
    for (std::size_t u = units.size(); u-- > 0;) {
        from[u] = from[u + 1];
        add(from[u], units[u], 1.0);
    }
    std::vector<double> without(units.size());
    Sums before;
    for (std::size_t u = 0; u < units.size(); ++u) {
        Sums rest = before;
        add(rest, from[u + 1], 1.0);
        add(before, units[u], 1.0);
        without[u] = difference(metric, rest);
        if (!std::isfinite(without[u])) {
            return refuse(ctx, N4M_ERR_NUMERICAL_FAILURE,
                          "interval=bca needs the metric without each unit, and r2 is not defined "
                          "when the remaining references are equal: take interval=percentile");
        }
    }
    const double mean = std::accumulate(without.begin(), without.end(), 0.0) / static_cast<double>(units.size());
    double squares = 0.0, cubes = 0.0;
    for (double value : without) {
        const double d = mean - value;
        squares += d * d;
        cubes += d * d * d;
    }
    const double acceleration = squares > 0.0 ? cubes / (6.0 * squares * std::sqrt(squares)) : 0.0;
    const double bias = -n4m_util_normal_upper_quantile(share);
    const auto level = [&](double z) {
        return normal_cdf(bias + (bias + z) / (1.0 - acceleration * (bias + z)));
    };
    const double z = n4m_util_normal_upper_quantile(lower);
    lower = level(-z);
    upper = level(z);
    return N4M_OK;
}

}  // namespace

n4m_status_t paired_bootstrap(n4m_context_t* ctx, const double* models, const double* reference,
                              const std::vector<std::int64_t>& unit, std::int64_t n_units,
                              PairedMetric metric, BootstrapInterval interval, double confidence,
                              std::int64_t n_resamples, std::uint64_t seed, PairedBootstrap& out) {
    if (n_units < 2) {
        return refuse(ctx, N4M_ERR_INVALID_ARGUMENT, "the bootstrap needs at least two samples, or two groups");
    }
    for (std::size_t i = 0; i < unit.size(); ++i) {
        if (!std::isfinite(models[2 * i]) || !std::isfinite(models[2 * i + 1]) ||
            (reference != nullptr && !std::isfinite(reference[i]))) {
            return refuse(ctx, N4M_ERR_INVALID_ARGUMENT, "X and y must be finite");
        }
    }
    std::vector<Sums> units(static_cast<std::size_t>(n_units));
    for (std::size_t i = 0; i < unit.size(); ++i) {
        const double y = reference != nullptr ? reference[i] : 0.0;
        add(units[static_cast<std::size_t>(unit[i])],
            {1.0, loss(metric, models[2 * i], y), loss(metric, models[2 * i + 1], y), y, 0.0, y, y}, 1.0);
    }
    Sums all;
    for (const Sums& s : units) add(all, s, 1.0);
    out.first = score(metric, all, all.first);
    out.second = score(metric, all, all.second);
    out.difference = out.first - out.second;
    if (std::isnan(out.difference) && metric == PairedMetric::r2) {
        return refuse(ctx, N4M_ERR_INVALID_ARGUMENT, "r2 is not defined when all values of y are equal");
    }
    if (!std::isfinite(out.difference)) {
        return refuse(ctx, N4M_ERR_NUMERICAL_FAILURE, "the metric of a model is too large for a 64-bit number");
    }

    n4m_rng_pcg64 rng{};
    n4m_pcg64_engine_seed(&rng, seed);
    std::vector<std::int64_t> times(units.size());
    out.resampled.reserve(static_cast<std::size_t>(n_resamples));
    for (std::int64_t b = 0; b < n_resamples; ++b) {
        std::fill(times.begin(), times.end(), 0);
        for (std::int64_t u = 0; u < n_units; ++u) {
            ++times[static_cast<std::size_t>(n4m_aug_rng_bounded(&rng, static_cast<std::uint64_t>(n_units - 1)))];
        }
        // The sums follow the order of the units, so equal draws give equal bits.
        Sums drawn;
        for (std::size_t u = 0; u < units.size(); ++u) {
            if (times[u] != 0) add(drawn, units[u], static_cast<double>(times[u]));
        }
        const double value = difference(metric, drawn);
        if (std::isfinite(value)) out.resampled.push_back(value);
    }
    if (out.resampled.size() < 2) {
        return refuse(ctx, N4M_ERR_NUMERICAL_FAILURE, "fewer than two resamples have a defined metric");
    }

    std::vector<double> sorted = out.resampled;
    std::sort(sorted.begin(), sorted.end());
    const auto count = static_cast<double>(sorted.size());
    const double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / count;
    double squares = 0.0;
    for (double value : sorted) squares += (value - mean) * (value - mean);
    out.standard_error = std::sqrt(squares / (count - 1.0));

    double lower = 0.5 * (1.0 - confidence);
    double upper = 1.0 - lower;
    // Without any spread the interval is the value itself.
    if (interval == BootstrapInterval::bca && sorted.front() != sorted.back()) {
        const n4m_status_t st = bca_levels(ctx, metric, units, sorted, out.difference, lower, upper);
        if (st != N4M_OK) return st;
    }
    out.lower = quantile(sorted, lower);
    out.upper = quantile(sorted, upper);
    if (interval == BootstrapInterval::basic) {
        const double low = 2.0 * out.difference - out.upper;
        out.upper = 2.0 * out.difference - out.lower;
        out.lower = low;
    }
    return N4M_OK;
}

}  // namespace n4m::core
