// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Shared by the evaluators of a restricted likelihood whose parameters are
// variances, the residual ones last.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

#include "reml.hpp"

namespace n4m::core::mixed {
inline double log_ratio(double old, double next) {
    return next < old * .5 ? std::log(next / old) : std::log1p((next - old) / old);
}
// The first p columns of Q, m by p, from a Householder QR.
Vector orthonormal(const Vector& qr, const Vector& tau, size_t m, size_t p);
// Variances, derivatives and free directions in input units.
void report_variances(const Vector& variance,
                      const Vector& score,
                      const Vector& ai,
                      const Options&,
                      const VarianceMap&,
                      Result&);
// `beta` and the p by p upper triangular root of its information, in reduced
// coordinates, to coefficients of the columns of the data.
void report_fixed(const Vector& beta, Vector upper, size_t columns, Result&);

// Average information steps with halving. A Point holds t, score and
// likelihood. `direction` also fills the convergence measures of the report.
template<class Point, class Direction, class Compute, class Gain>
Point ascend(Point pt,
             size_t strata,
             size_t observations,
             const Options& options,
             Report& report,
             Direction direction,
             Compute compute,
             Gain gain) {
    const size_t k = pt.t.size();
    const double noise = std::numeric_limits<double>::epsilon() * static_cast<double>(observations);
    for (;;) {
        report.history.push_back(pt.likelihood);
        report.last = pt.t;
        Vector step = direction(pt);
        for (size_t h = k - strata; h < k; ++h)
            if (pt.t[h] <= noise && pt.score[h] < 0 && (!options.constraints || step[h] < 0)) {
                report.component = h;
                report.reason = Reason::residual_boundary;
                throw N4M_ERR_CONVERGENCE_FAILED;
            }
        if (report.projected_score < 1e-8 && report.relative_step < 1e-6)
            return pt;
        if (report.iterations >= options.max_iterations) {
            report.reason = Reason::budget;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        bool accepted = false;
        for (int cut = 0; cut < 40; ++cut) {
            Vector next = pt.t;
            for (size_t j = 0; j < k; ++j)
                next[j] += std::ldexp(step[j], -cut);
            if (std::all_of(
                    next.end() - static_cast<std::ptrdiff_t>(strata), next.end(), [](double v) {
                        return v > 0;
                    })) {
                Point trial = compute(next);
                double increase = gain(pt, trial);
                if (std::abs(increase) <= 64 * noise) {
                    // At roundoff use the local integral of the directional
                    // score. It has no subtraction of rounded log likelihoods.
                    increase = 0;
                    for (size_t j = 0; j < k; ++j)
                        increase += (next[j] - pt.t[j]) * (pt.score[j] + trial.score[j]) * .5;
                }
                if (increase > 0) {
                    pt = std::move(trial);
                    accepted = true;
                    break;
                }
            }
            ++report.cuts;
        }
        if (!accepted) {
            report.reason =
                step.back() <= -pt.t.back() ? Reason::residual_boundary : Reason::line_search;
            throw N4M_ERR_CONVERGENCE_FAILED;
        }
        ++report.iterations;
    }
}

// A small sample can have a maximum with a variance at zero and a higher one
// elsewhere. From a converged point, look at other ratios of the random to
// the residual variances, each with its best scale, and climb again from a
// better one. `value` gives the likelihood and quadratic form at a point.
template<class Point, class Value, class Climb>
Point challenge(Point best,
                size_t free,
                double df,
                const VarianceMap& map,
                Report& report,
                Value value,
                Climb climb) {
    const size_t k = best.t.size();
    bool zero = false;
    for (size_t h = 0; h < free; ++h)
        zero = zero || (best.t[h] == 0 && map.upper[h] > 0);
    if (!free || !(k == 2 || zero))
        return best;
    double residual = 0;
    for (size_t h = free; h < k; ++h)
        residual += best.t[h] / static_cast<double>(k - free);
    const double roundoff = 1e-9 * std::max(1., std::abs(best.likelihood));
    double highest = best.likelihood + roundoff;
    Vector start;
    for (double ratio : {0., 1. / 64, 1. / 8, 1., 8., 64., 1024.}) {
        if (ratio == 0 && k > 2)
            continue;
        Vector t = best.t;
        for (size_t h = 0; h < free; ++h)
            if (map.upper[h] > 0)
                t[h] = ratio * (k > 2 && t[h] > 0 ? t[h] : residual);
        t = map.project(t);
        try {
            const Point at = value(t);
            const double scale = at.quad / df;
            Vector scaled = t;
            for (double& v : scaled)
                v *= scale;
            const Vector allowed = map.project(scaled);
            double likelihood = at.likelihood;
            bool same = scale > 0;
            for (size_t h = 0; h < k; ++h)
                same = same && std::abs(allowed[h] - scaled[h]) <= 1e-9 * scaled[h];
            if (same) {
                likelihood -= .5 * (df * std::log(scale) + df - at.quad);
                t = scaled;
            }
            if (likelihood > highest) {
                highest = likelihood;
                start = t;
            }
        } catch (n4m_status_t) {
        }
    }
    if (start.empty())
        return best;
    const Report before = report;
    report.history.clear();
    report.active.clear();
    report.iterations = report.cuts = 0;
    try {
        Point other = climb(start);
        if (other.likelihood > best.likelihood + roundoff)
            return other;
    } catch (n4m_status_t) {
    }
    report = before;
    return best;
}
}  // namespace n4m::core::mixed
