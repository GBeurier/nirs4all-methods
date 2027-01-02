// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "prediction.hpp"

#include "internal.hpp"
#include "marker_solve.hpp"
namespace n4m::core::genomic {
namespace {
// Henderson's BLUP for marker coefficients (VanRaden 2008). Undo column
// scaling once more so slopes apply directly to counts of the coded allele.
void add_effects(
    const Calls& calls, const Coding& c, const Vector& factor, size_t term, Model& model) {
    size_t m = c.markers.size();
    auto& e = model.effects;
    auto& fit = model.fit;
    double variance = fit.variance[term];
    for (size_t j = 0; j < m; ++j) {
        long double sum = 0;
        if (!factor.empty()) {
            for (size_t i = 0; i < m; ++i)
                sum += factor[i * m + j] * fit.dual[i];
            sum /= std::sqrt(c.denominator);
        } else {
            for (size_t i = 0; i < fit.dual.size(); ++i)
                sum += c.code(calls(c.rows[i], c.markers[j]), j) * fit.dual[i];
            sum /= c.denominator;
        }
        size_t k = c.markers[j];
        double slope = static_cast<double>(sum * variance * c.multiplier[j]);
        if (!std::isfinite(slope))
            throw N4M_ERR_NUMERICAL_FAILURE;
        e.slope[k] += slope;
        e.mean[k] = ploidy * c.frequency[j];
        e.offset -= slope * e.mean[k];
    }
}
double genetic_value(const Effects& e, const Calls& query, size_t row) {
    long double sum = 0;
    for (size_t j = 0; j < e.slope.size(); ++j) {
        if (!e.slope[j])
            continue;
        double x = query(row, j);
        if (!std::isnan(x))
            sum += e.slope[j] * (x - e.mean[j]);
    }
    return static_cast<double>(sum);
}
bool linear(Kernel k) {
    return k == Kernel::additive || k == Kernel::standardized;
}
}  // namespace
n4m_status_t fit(const Calls& calls,
                 const QC& q,
                 const mixed::Data& plots,
                 const std::vector<Spec>& specs,
                 const FitOptions& options,
                 Model& out) noexcept {
    Model model;
    auto status = guarded([&] {
        size_t n = q.rows.size();
        require(calls.valid() && q.frequency.size() == calls.markers && n && n == plots.entities
                && plots.kernels.empty() && !specs.empty() && plots.y && plots.entity
                && plots.plots <= INT_MAX);
        for (auto i : q.rows)
            require(i < calls.samples);
        std::vector<bool> observed(n);
        for (size_t i = 0; i < plots.plots; ++i) {
            require(plots.entity[i] < n);
            if (!std::isnan(plots.y[i]))
                observed[plots.entity[i]] = true;
        }
        // An unphenotyped candidate must be a query, never part of QC.
        require(std::all_of(observed.begin(), observed.end(), [](bool x) {
            return x;
        }));
        model.terms.resize(specs.size());
        for (size_t k = 0; k < specs.size(); ++k)
            check(coding(q, specs[k], model.terms[k]));
        const auto& c = model.terms[0];
        bool smaller = specs.size() == 1 && linear(c.kind) && c.markers.size() < n;
        model.space = options.space == Space::automatic ? (smaller ? Space::marker : Space::entity)
                                                        : options.space;
        Vector factor;
        if (model.space == Space::marker) {
            require(smaller);
            factor = marker_solve(calls, c, plots, options, model.fit);
        } else {
            require(model.space == Space::entity);
            mixed::Data data = plots;
            std::vector<Vector> kernels(specs.size());
            for (size_t k = 0; k < specs.size(); ++k) {
                check(relationship(calls, model.terms[k], kernels[k]));
                data.kernels.push_back(square(kernels[k], n));
            }
            check(options.variance.empty()
                      ? mixed::fit(data, options.solver, model.fit)
                      : mixed::evaluate(data, options.solver, options.variance, model.fit));
            model.genetic = std::move(model.fit.blup);
        }
        model.effects.slope.resize(calls.markers);
        model.effects.mean.resize(calls.markers);
        for (size_t k = 0; k < specs.size(); ++k)
            if (linear(specs[k].kind))
                add_effects(calls, model.terms[k], factor, k, model);
        if (model.space == Space::marker) {
            for (auto i : q.rows)
                model.genetic.push_back(genetic_value(model.effects, calls, i));
        }
    });
    if (status != N4M_OK) {
        auto report = std::move(model.fit.report);
        out = {};
        out.fit.report = std::move(report);
        out.fit.report.status = status;
        if (out.fit.report.reason == mixed::Reason::none)
            out.fit.report.reason =
                status == N4M_ERR_OUT_OF_MEMORY ? mixed::Reason::memory : mixed::Reason::input;
    } else
        out = std::move(model);
    return status;
}
n4m_status_t predict(const Model& model,
                     const Calls& query,
                     const Vector& fixed,
                     Vector& mean,
                     const Calls* reference) noexcept {
    return guarded([&] {
        if (model.fit.report.status != N4M_OK)
            throw N4M_ERR_NOT_FITTED;
        size_t h = query.samples, p = model.fit.blue.size();
        require(query.valid() && query.markers == model.effects.slope.size()
                && fixed.size() == area(h, p));
        Vector values(h), scratch;
        for (size_t i = 0; i < h; ++i)
            values[i] = mixed::fixed_mean(model.fit, p ? fixed.data() + i * p : nullptr, scratch)
                        + genetic_value(model.effects, query, i);
        for (size_t k = 0; k < model.terms.size(); ++k) {
            const auto& c = model.terms[k];
            if (linear(c.kind))
                continue;
            require(reference);
            Vector cross, diag;
            check(cross_rows(*reference, c, query, cross, diag));
            size_t n = c.rows.size();
            for (size_t i = 0; i < h; ++i) {
                long double sum = 0;
                for (size_t j = 0; j < n; ++j)
                    sum += cross[i * n + j] * model.fit.dual[j];
                values[i] += static_cast<double>(sum * model.fit.variance[k]);
            }
        }
        for (double x : values)
            if (!std::isfinite(x))
                throw N4M_ERR_NUMERICAL_FAILURE;
        mean.swap(values);
    });
}
}  // namespace n4m::core::genomic
