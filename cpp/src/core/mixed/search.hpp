// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Shared by the evaluators of a restricted likelihood.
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

// Gain between two close points as the integral of the directional score. It
// has no subtraction of rounded log likelihoods, and its own error is of third
// order in the step.
template<class Point>
double integral(const Point& from, const Point& to) {
    double sum = 0;
    for (size_t j = 0; j < from.t.size(); ++j)
        sum += (to.t[j] - from.t[j]) * (from.score[j] + to.score[j]) * .5;
    return sum;
}

// Average information steps with halving. A Point holds t, score and
// likelihood. `direction` also fills the convergence measures of the report.
template<class Point, class Direction, class Compute, class Gain>
Point ascend(Point pt,
             const std::vector<size_t>& scales,  // residual variances, positive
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
        for (size_t h : scales)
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
        n4m_status_t failure = N4M_OK;
        for (int cut = 0; cut < 40; ++cut) {
            Vector next = pt.t;
            for (size_t j = 0; j < k; ++j)
                next[j] += std::ldexp(step[j], -cut);
            if (std::all_of(scales.begin(), scales.end(), [&](size_t h) {
                    return next[h] > 0;
                })) {
                Point trial;
                try {
                    trial = compute(next);
                } catch (n4m_status_t status) {
                    // Too far for the factorisation, like a correlation beside one.
                    if (status != N4M_ERR_NUMERICAL_FAILURE)
                        throw;
                    failure = status;
                    ++report.cuts;
                    continue;
                }
                double increase = gain(pt, trial);
                if (std::abs(increase) <= std::max(64 * noise, 1e-8)) {
                    increase = integral(pt, trial);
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
            if (failure != N4M_OK)
                throw failure;
            report.reason = step[scales.back()] <= -pt.t[scales.back()] ? Reason::residual_boundary
                                                                        : Reason::line_search;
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
                const std::vector<size_t>& scales,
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
    for (size_t h : scales)
        residual += best.t[h] / static_cast<double>(scales.size());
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
            for (size_t h = 0; h < free; ++h)
                scaled[h] *= scale;
            for (size_t h : scales)
                scaled[h] *= scale;
            const Vector allowed = map.project(scaled);
            double likelihood = at.likelihood;
            bool same = scale > 0;
            for (size_t h = 0; h < k; ++h)
                same = same && std::abs(allowed[h] - scaled[h]) <= 1e-9 * std::abs(scaled[h]);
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
