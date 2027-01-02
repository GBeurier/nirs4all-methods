// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "dense_codes.hpp"
#include "exploration.hpp"
#include "n4m/metrics.h"
#include "spectral_noise.hpp"

namespace n4m::estimator {
namespace {
using namespace exploration;

enum Metric { Euclidean, Manhattan, Cosine, Correlation, Angle, Mahalanobis, Pca };

double dot(const double* x, const double* y, size_t p) {
    double s = 0;
    for (size_t j = 0; j < p; ++j)
        s += x[j] * y[j];
    return s;
}

double length(const Vector& x) {
    return norm(x.size(), [&](size_t j) {
        return x[j];
    });
}

// Ledoit-Wolf uses tr(S^2), identical for the two Gram matrices. In the
// wide case solve a ridge least squares problem in observation space and
// evaluate its residual explicitly to avoid subtracting two large norms.
struct Precision {
    Vector z, lower, rhs;
    size_t m = 0, p = 0;
    double scale = 0, shrink = 0, ridge = 0;
    void fit(Vector data, size_t width) {
        p = width;
        z = std::move(data);
        m = z.size() / p;
        require(m >= 2, "covariance needs at least two observations");
        for (double a : z)
            scale = std::max(scale, std::abs(a));
        require(scale > 0 && std::isfinite(scale), "zero or invalid covariance");
        for (double& a : z)
            a /= scale;
        double trace = 0, fourth = 0;
        for (size_t i = 0; i < m; ++i) {
            auto row = z.data() + i * p;
            double ss = dot(row, row, p);
            trace += ss;
            fourth += ss * ss;
        }
        const double count = static_cast<double>(m);
        trace /= count;
        size_t k = std::min(m, p);
        lower.resize(product(k, k));
        if (p > m) {
            core::spd::syrk(m, p, 1 / count, z.data(), p, 0, lower.data(), m);
        } else {
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < p; ++j) {
                    const double a = z[i * p + j];
                    for (size_t l = 0; l <= j; ++l)
                        lower[j * p + l] += a * z[i * p + l];
                }
            for (double& a : lower)
                a /= count;
        }
        double ss = 0;
        for (size_t j = 0; j < k; ++j)
            for (size_t l = 0; l <= j; ++l) {
                double a = lower[j * k + l];
                ss += (l == j ? 1 : 2) * a * a;
            }
        const double mu = trace / static_cast<double>(p);
        const double delta = ss - trace * mu;
        if (p > 1 && delta > 0)
            shrink = std::clamp((fourth / count - ss) / (count * delta), 0., 1.);
        ridge = shrink * mu;
        if (p > m) {
            require(ridge > 0, "singular Ledoit-Wolf covariance");
            for (double& a : z)
                a *= std::sqrt((1 - shrink) / count);
            rhs.resize(m);
        }
        for (double& a : lower)
            a *= 1 - shrink;
        for (size_t j = 0; j < k; ++j)
            lower[j * k + j] += ridge;
        require(core::spd::factor(lower.data(), k, k) == k, "singular Ledoit-Wolf covariance");
    }
    double distance(Vector& diff) {
        for (double& a : diff)
            a /= scale;
        if (p <= m) {
            core::spd::solve(lower.data(), p, p, diff.data(), 1, 1, false);
            return length(diff);
        }
        for (size_t i = 0; i < m; ++i)
            rhs[i] = dot(z.data() + i * p, diff.data(), p);
        for (bool transpose : {false, true})
            core::spd::solve(lower.data(), m, m, rhs.data(), 1, 1, transpose);
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < p; ++j)
                diff[j] -= rhs[i] * z[i * p + j];
        return std::hypot(length(rhs), length(diff) / std::sqrt(ridge));
    }
};

struct Summary {
    double count = 0, mean = 0, m2 = 0, maximum = 0;
    void add(double d) {
        double delta = d - mean;
        mean += delta / ++count;
        // Welford's sum in units of the largest distance seen so far.
        if (d > maximum) {
            double ratio = maximum / d;
            m2 *= ratio * ratio;
            maximum = d;
        }
        if (maximum > 0)
            m2 += (delta / maximum) * ((d - mean) / maximum);
    }
    double sd() const {
        return count > 0 ? maximum * std::sqrt(m2 / count) : missing;
    }
};

void append(Vector& data, const View& x, size_t i) {
    for (size_t j = 0; j < static_cast<size_t>(x.cols); ++j)
        data.push_back(value(x, i, j));
}

void distances(
    n4m_context_t* ctx, const Params& params, const FitInputs& in, bool repeat, Result& out) {
    const View& x = *in.X;
    size_t n = size(x.rows), p = size(x.cols);
    product(n, p);
    const auto metric = params.get_int("metric"), source = params.get_int("covariance");
    const auto center = repeat ? params.get_int("center") : 3;
    const bool project = metric == Pca && !repeat;
    const bool fit = metric == Mahalanobis || project;
    require((center == 3) == (in.Y != nullptr),
            "reference center requires y and other centers exclude it");
    require(!in.Y || (in.Y->cols == x.cols && in.Y->rows == x.rows),
            "paired matrices must have equal shape");
    require(fit || source == 0, "covariance selection needs Mahalanobis or paired PCA");
    require((source == 2) == (in.X_target != nullptr),
            "user covariance requires target_domain exclusively");
    require(!in.X_target || in.X_target->cols == x.cols,
            "target_domain must have the same columns as X");
    const bool paired_norm = !repeat && metric == Euclidean;
    // The paired norm checks the difference in the same pass.
    if (!paired_norm)
        for (auto view : {in.X, in.Y, in.X_target})
            if (view)
                require(check_finite(ctx, view, "spectra") == N4M_OK, "spectra must be finite");

    DenseCodes groups;
    std::vector<int64_t> counts;
    Codes first;
    Vector means;
    size_t g = 0, singletons = 0;
    if (repeat) {
        groups = dense_codes(in.groups, x.rows);
        g = groups.ids.size();
        counts.resize(g);
        means.resize(product(g, p));
        first.resize(g);
        require(
            n4m_stats_group_means(
                ctx, &x, groups.codes.data(), static_cast<int64_t>(g), means.data(), counts.data())
                == N4M_OK,
            "invalid group means input or numeric range");
        for (size_t i = n; i--;)
            first[static_cast<size_t>(groups.codes[i])] = i;
        singletons = static_cast<size_t>(std::count(counts.begin(), counts.end(), 1));
    }
    auto group = [&](size_t i) {
        return repeat ? static_cast<size_t>(groups.codes[i]) : 0;
    };
    Precision precision;
    Vector loadings;
    if (fit && singletons != n) {
        Vector data;
        const View& source_x = source == 2 ? *in.X_target : x;
        size_t m = size(source_x.rows);
        data.reserve(product(m, p));
        if (repeat && source == 0) {
            for (size_t i = 0; i < n; ++i) {
                size_t id = group(i);
                if (counts[id] > 1)
                    for (size_t j = 0; j < p; ++j)
                        data.push_back(value(x, i, j) - means[id * p + j]);
            }
        } else {
            for (size_t i = 0; i < m; ++i)
                append(data, source_x, i);
            if (source == 0)
                for (size_t i = 0; i < n; ++i)
                    append(data, *in.Y, i);
            m = data.size() / p;
            Vector offsets(p);
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < p; ++j)
                    offsets[j] += data[i * p + j] - data[j];
            for (size_t i = m; i--;)
                for (size_t j = 0; j < p; ++j)
                    data[i * p + j] =
                        (data[i * p + j] - data[j]) - offsets[j] / static_cast<double>(m);
        }
        finite(data);
        if (project)
            loadings = pca(data, m, p, size(params.get_int("n_components")));
        else {
            precision.fit(std::move(data), p);
            out.set_scalar("shrinkage", precision.shrink);
        }
    }

    Vector a(p), b(p), dists(n, missing), valid;
    std::vector<Summary> samples(g);
    Summary total;
    for (size_t i = 0; i < n; ++i) {
        size_t id = group(i);
        if (repeat && counts[id] == 1)
            continue;
        double d = 0;
        if (paired_norm) {
            d = norm(p, [&](size_t j) {
                return value(x, i, j) - value(*in.Y, i, j);
            });
        } else {
            for (size_t j = 0; j < p; ++j) {
                a[j] = value(x, i, j);
                if (center == 3)
                    b[j] = value(*in.Y, i, j);
                else if (center == 2)
                    b[j] = value(x, first[id], j);
                else {
                    b[j] = means[id * p + j];
                    if (center == 1)
                        b[j] += (b[j] - a[j]) / static_cast<double>(counts[id] - 1);
                }
            }
            if (metric == Angle || metric == Cosine || metric == Correlation) {
                if (!normalize(a.data(), p, metric == Correlation)
                    || !normalize(b.data(), p, metric == Correlation))
                    continue;
                for (size_t j = 0; j < p; ++j) {
                    double sum = a[j] + b[j];
                    a[j] -= b[j];
                    b[j] = sum;
                }
                d = metric == Angle ? 2 * std::atan2(length(a), length(b))
                                    : std::min(2., .5 * dot(a.data(), a.data(), p));
            } else {
                for (size_t j = 0; j < p; ++j)
                    a[j] -= b[j];
                finite(a);
                if (metric == Manhattan)
                    for (double v : a)
                        d += std::abs(v);
                else if (metric == Mahalanobis)
                    d = precision.distance(a);
                else if (project) {
                    for (size_t j = 0; j < loadings.size(); j += p)
                        d = std::hypot(d, dot(a.data(), loadings.data() + j, p));
                } else
                    d = length(a);
            }
        }
        require(std::isfinite(d), "distance outside numeric range");
        dists[i] = d;
        valid.push_back(d);
        total.add(d);
        if (repeat)
            samples[id].add(d);
    }
    col(out, "distances", dists);
    out.set_scalar("missing_count", static_cast<double>(n - valid.size()));
    out.set_scalar("mean", valid.empty() ? missing : total.mean);
    out.set_scalar("std", total.sd());
    Vector q = params.get_doubles("quantiles");
    for (double& v : q)
        v = valid.empty() ? missing : quantile(valid, v);
    col(out, "quantiles", q);
    if (repeat) {
        Vector means_out, sd, maximum;
        std::vector<int64_t> defined;
        for (auto& s : samples) {
            means_out.push_back(s.count > 0 ? s.mean : missing);
            maximum.push_back(s.count > 0 ? s.maximum : missing);
            sd.push_back(s.sd());
            defined.push_back(static_cast<int64_t>(s.count));
        }
        out.set_scalar("singleton_count", static_cast<double>(singletons));
        out.set_int64_vector("group_ids", std::move(groups.ids));
        out.set_int64_vector("sample_count", std::move(counts));
        out.set_int64_vector("sample_valid_count", std::move(defined));
        col(out, "sample_mean", means_out);
        col(out, "sample_std", sd);
        col(out, "sample_max", maximum);
    }
}
}  // namespace

n4m_status_t
run_paired_distances(n4m_context_t* ctx, const Params& params, const FitInputs& in, Result** out) {
    return checked(ctx, [&] {
        auto result = std::make_unique<Result>();
        distances(ctx, params, in, false, *result);
        *out = result.release();
    });
}
n4m_status_t
run_repetition_spread(n4m_context_t* ctx, const Params& params, const FitInputs& in, Result** out) {
    return checked(ctx, [&] {
        auto result = std::make_unique<Result>();
        distances(ctx, params, in, true, *result);
        *out = result.release();
    });
}
}  // namespace n4m::estimator
