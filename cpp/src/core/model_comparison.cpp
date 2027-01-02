// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <cmath>
#include <limits>
#include <numeric>

#include "core/common/average_ranks.hpp"
#include "core/common/distributions.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"

namespace n4m::estimator {
namespace {
using namespace core::distributions;
using Values = std::vector<double>;
using Result = n4m_method_result_s;

n4m_status_t invalid(n4m_context_t* ctx, const char* message) {
    set_error(ctx, message);
    return N4M_ERR_INVALID_ARGUMENT;
}

void summary(Result& out, double statistic, double p) {
    out.set_scalar("statistic", statistic);
    out.set_scalar("p_value", std::min(p, 1.0));
}

n4m_status_t signed_rank(n4m_context_t* ctx, const Params& params, Values& d, Result& out) {
    const auto zeros = params.get_int("zero_method");
    const auto method = params.get_int("method");
    const auto n = d.size();
    if (!zeros)
        d.erase(std::remove(d.begin(), d.end(), 0.0), d.end());
    Values magnitude(d.size());
    std::transform(d.begin(), d.end(), magnitude.begin(), [](double v) {
        return std::abs(v);
    });
    const auto ranks = core::average_ranks(magnitude.data(), d.size());
    std::sort(magnitude.begin(), magnitude.end());
    const bool tied = n != d.size() || magnitude.empty() || magnitude.front() == 0
                      || std::adjacent_find(magnitude.begin(), magnitude.end()) != magnitude.end();
    double plus = 0, minus = 0, split = 0, variance = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double r = ranks[i];
        if (d[i] > 0)
            plus += r;
        if (d[i] < 0)
            minus += r;
        if (d[i] == 0 && zeros == 2)
            split += 0.5 * r;
        if (d[i] != 0 || zeros == 2)
            variance += 0.25 * r * r;
    }
    out.set_scalar("r_plus", plus + split);
    out.set_scalar("r_minus", minus + split);
    const double w = std::min(plus, minus);
    const bool exact = method == 1 || (method == 0 && n <= (tied ? 13U : 50U));
    out.set_scalar("exact", exact ? 1 : 0);
    if (exact) {
        if (n > 200)
            return invalid(ctx, "Exact signed ranks support up to 200 pairs");
        // Twice the midranks are integers. Convolve the sign flips, excluding
        // fixed zeros. Only the smaller tail can contribute to the answer.
        Values mass{1.0};
        mass.resize(static_cast<std::size_t>(2 * w) + 1);
        for (std::size_t i = 0; i < d.size(); ++i) {
            if (d[i] == 0)
                continue;
            const auto step = static_cast<std::size_t>(2 * ranks[i]);
            for (std::size_t j = mass.size(); j-- > 0;)
                mass[j] = 0.5 * (mass[j] + (j < step ? 0.0 : mass[j - step]));
        }
        summary(out, w + split, 2 * std::accumulate(mass.begin(), mass.end(), 0.0));
    } else {
        if (variance == 0)
            return invalid(ctx, "No nonzero differences for the normal approximation");
        double delta = std::abs(plus - minus) * 0.5;
        if (params.get_bool("correction") && delta > 0)
            delta -= 0.5;
        summary(out, w + split, std::erfc(std::abs(delta) / std::sqrt(2 * variance)));
    }
    return N4M_OK;
}

// Normal range survival function at infinite degrees of freedom. Condition on
// the minimum of k normals and integrate the difference of the two tails.
// expm1 avoids subtracting two almost equal powers for large separations.
double nemenyi(double q, double k) {
    if (q == 0)
        return 1;
    auto integrand = [=](double z) {
        const double a = 0.5 * std::erfc(z / std::sqrt(2.0));
        const double b = 0.5 * std::erfc((z + q) / std::sqrt(2.0));
        const double tail = -std::expm1((k - 1) * std::log1p(-std::min(1.0, b / a)));
        return k * std::exp(-0.5 * z * z) / 2.5066282746310005 * std::pow(a, k - 1) * tail;
    };
    constexpr int steps = 512;
    constexpr double h = 20.0 / steps;
    double sum = integrand(-10) + integrand(10);
    for (int i = 1; i < steps; ++i)
        sum += (i % 2 ? 4 : 2) * integrand(-10 + h * i);
    return std::min(1.0, sum * h / 3);
}

n4m_status_t
friedman(n4m_context_t* ctx, const Params& params, const n4m_matrix_view_t& x, Result& out) {
    const auto m = static_cast<std::size_t>(x.cols);
    const double k = static_cast<double>(m), n = static_cast<double>(x.rows);
    const auto posthoc = params.get_int("posthoc"), control = params.get_int("control");
    if (control >= x.cols || (control >= 0 && posthoc != 2))
        return invalid(ctx, "control must index one model in the Holm comparison");
    Values sums(m), row(m);
    double within = 0;
    const auto* data = static_cast<const double*>(x.data);
    for (std::int64_t i = 0; i < x.rows; ++i) {
        for (std::int64_t j = 0; j < x.cols; ++j)
            row[static_cast<std::size_t>(j)] = data[i * x.row_stride + j * x.col_stride];
        const auto ranks = core::average_ranks(row.data(), m);
        for (std::size_t j = 0; j < m; ++j) {
            sums[j] += ranks[j];
            const double delta = ranks[j] - (k + 1) / 2;
            within += delta * delta;
        }
    }
    if (within == 0)
        return invalid(ctx, "Friedman requires at least one block with distinct scores");
    double ss = 0;
    for (auto& value : sums) {
        const double delta = value - n * (k + 1) / 2;
        ss += delta * delta;
        value /= n;
    }
    const double ratio = std::min(1.0, ss / (n * within));
    const double chi = n * (k - 1) * ratio;
    summary(out, chi, regularized_gamma_q((k - 1) / 2, chi / 2));
    out.set_double_matrix("average_ranks", sums, 1, x.cols);
    out.set_scalar("iman_davenport",
                   ratio == 1 ? std::numeric_limits<double>::infinity()
                              : (n - 1) * ratio / (1 - ratio));
    out.set_scalar("iman_davenport_p_value",
                   regularized_beta((k - 1) * (n - 1) / 2, (k - 1) / 2, 1 - ratio, ratio));
    if (!posthoc)
        return N4M_OK;
    const double se = std::sqrt(k * (k + 1) / (6 * n));
    Values pairs, p;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i + 1; j < m; ++j) {
            if (control >= 0 && static_cast<std::size_t>(control) != i
                && static_cast<std::size_t>(control) != j)
                continue;
            const double z = std::abs(sums[i] - sums[j]) / se;
            pairs.push_back(static_cast<double>(i));
            pairs.push_back(static_cast<double>(j));
            p.push_back(posthoc == 1 ? nemenyi(z * std::sqrt(2.0), k)
                                     : std::erfc(z / std::sqrt(2.0)));
        }
    }
    const auto count = static_cast<std::int64_t>(p.size());
    if (posthoc == 2) {
        Values adjusted(p.size());
        const auto st = n4m_preflight_holm_adjust(ctx, p.data(), count, adjusted.data());
        if (st != N4M_OK)
            return st;
        p.swap(adjusted);
    }
    out.set_double_matrix("pairs", std::move(pairs), count, 2);
    out.set_double_matrix("adjusted_p_values", std::move(p), count, 1);
    return N4M_OK;
}
}  // namespace

n4m_status_t run_model_comparison(n4m_context_t* ctx,
                                  const Params& params,
                                  const FitInputs& in,
                                  n4m_method_result_t** output) {
    const auto& x = *in.X;
    const auto test = params.get_int("test");
    if (x.dtype != N4M_DTYPE_F64 || x.rows < 2 || (test == 4 ? x.cols < 3 : x.cols != 2))
        return invalid(
            ctx,
            "Provide at least two matched rows and two model columns (three or more for Friedman)");
    const auto* data = static_cast<const double*>(x.data);
    Values d;
    double b = 0, c = 0;
    for (std::int64_t i = 0; i < x.rows; ++i) {
        const auto* row = data + i * x.row_stride;
        for (std::int64_t j = 0; j < x.cols; ++j) {
            const double v = row[j * x.col_stride];
            if (!std::isfinite(v))
                return invalid(ctx, "Model scores must be finite");
            if (test == 3 && v != 0 && v != 1)
                return invalid(ctx, "McNemar requires two binary correctness indicators");
        }
        if (test == 4)
            continue;
        d.push_back(row[0] - row[x.col_stride]);
        if (!std::isfinite(d.back()))
            return invalid(ctx, "Paired difference overflow");
        if (d.back() > 0)
            ++b;
        if (d.back() < 0)
            ++c;
    }
    auto result = std::make_unique<Result>();
    auto& out = *result;
    n4m_status_t st = N4M_OK;
    if (test == 4)
        st = friedman(ctx, params, x, out);
    else if (test == 3) {
        const auto method = params.get_int("mcnemar_method");
        const double low = std::min(b, c), high = std::max(b, c);
        out.set_scalar("first_only", b);
        out.set_scalar("second_only", c);
        if (high == 0)
            summary(out, 0, 1);
        else if (method < 2) {
            double p = std::min(1.0, 2 * regularized_beta(high, low + 1, 0.5, 0.5));
            // Equal counts leave half of their own probability, as in Fagerland et al. (2013).
            if (method == 1)
                p -= (b == c ? 0.5 : 1.0)
                     * std::exp(std::lgamma(b + c + 1) - std::lgamma(b + 1) - std::lgamma(c + 1)
                                - (b + c) * std::log(2.0));
            summary(out, low, std::max(0.0, p));
        } else {
            const double diff = std::max(0.0, high - low - (method == 2 ? 1 : 0));
            const double chi = diff * diff / (b + c);
            summary(out, chi, std::erfc(std::sqrt(chi / 2)));
        }
    } else if (test == 1)
        st = signed_rank(ctx, params, d, out);
    else {
        const auto ratio = params.get_double("test_train_ratio");
        if (test == 2 && !(ratio > 0))
            return invalid(ctx, "corrected_t needs a positive test_train_ratio");
        const double n = static_cast<double>(x.rows);
        double mean = 0, ss = 0, count = 0;
        for (double v : d) {
            const double delta = v - mean;
            mean += delta / ++count;
            ss += delta * (v - mean);
        }
        const double se = std::sqrt((1 / n + ratio) * ss / (n - 1));
        if (!(se > 0 && std::isfinite(se)))
            return invalid(ctx, "Paired differences need positive finite variance");
        out.set_scalar("difference", mean);
        out.set_scalar("standard_error", se);
        out.set_scalar("df", n - 1);
        summary(out, mean / se, 2 * student_t_upper(std::abs(mean / se), n - 1));
    }
    if (st == N4M_OK)
        *output = result.release();
    return st;
}
}  // namespace n4m::estimator
