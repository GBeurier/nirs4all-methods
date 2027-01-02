// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "prediction.hpp"

#include <limits>

#include "core/common/spd.hpp"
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
    double variance = model.method == Method::approximate ? 1 : fit.variance[term];
    for (size_t j = 0; j < m; ++j) {
        long double sum = 0;
        if (model.method == Method::approximate) {
            sum = model.approximation.effects[term][j];
        } else if (!factor.empty()) {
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
ExactBytes exact_bytes(const QC& q,
                       const mixed::Data& d,
                       const std::vector<Spec>& specs,
                       size_t iterations) noexcept {
    ExactBytes result{SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
    if (specs.empty())
        return result;
    const long double g = q.rows.size(), p = static_cast<long double>(d.columns) + 1,
                      k = specs.size() + 1.L;
    long double selected = 0, widest = 0;
    for (const auto& spec : specs) {
        long double m = spec.markers.empty() ? q.kept.size() : spec.markers.size();
        selected += m;
        widest = std::max(widest, m);
    }
    // Count simultaneous arrays, in double-sized words. Include vector
    // growth for coding, dropped rows and the accepted likelihood history.
    const long double state = 5 * selected + 2.L * q.frequency.size() + g * (k + 3) + 2.L * d.plots
                              + 2.L * iterations + 16 * p * p + 32 * k * k + 256 * k + 8 * g * p;
    auto bytes = [&](long double extra) {
        long double total = sizeof(double) * (state + extra);
        return total >= static_cast<long double>(SIZE_MAX) ? SIZE_MAX : static_cast<size_t>(total);
    };
    auto solve = [&](long double a, bool spectral) {
        // PSD fallback and eigenvectors each need two simultaneous squares.
        // Include LAPACK work arrays or portable QL rotations, and the two
        // live trial points, projected independence test and derivative RHS.
        long double work = (a + p) * (p * (k + 6) + 6 * k + 16);
        return std::max(2 * a * a + 80 * a, (spectral ? 2 : 1) * a * a + work);
    };
    auto entity = [&](bool spectral) {
        return bytes((k - 1) * g * g
                     + std::max(g * std::min(widest, static_cast<long double>(block_size)),
                                solve(g, spectral)));
    };
    result.entity_general = entity(false);
    if (specs.size() == 1) {
        result.entity_spectral = entity(true);
        if (linear(specs[0].kind) && selected > 0 && selected < g) {
            long double m = selected, w = m + p;
            long double qr =
                2 * m * m
                + w * (w + std::min(g, std::max(w, static_cast<long double>(block_size))));
            auto marker = [&](bool spectral) {
                return bytes(std::max({qr, 4 * m * m, 2 * m * m + solve(m, spectral)}));
            };
            result.marker_general = marker(false);
            result.marker_spectral = marker(true);
        }
    }
    return result;
}

n4m_status_t fit(const Calls& calls,
                 const QC& q,
                 const mixed::Data& plots,
                 const std::vector<Spec>& specs,
                 const FitOptions& options,
                 Model& out) noexcept {
    Model model;
    model.method = options.method;
    auto status = guarded([&] {
        size_t n = q.rows.size();
        require(calls.valid() && q.frequency.size() == calls.markers && n && n == plots.entities
                && plots.kernels.empty() && !specs.empty() && plots.y && plots.entity
                && plots.plots <= INT_MAX);
        require(plots.terms.empty()
                && (model.method == Method::exact || model.method == Method::approximate));
        if (model.method == Method::exact) {
            const auto estimates = exact_bytes(q, plots, specs, options.solver.max_iterations);
            const size_t markers =
                specs[0].markers.empty() ? q.kept.size() : specs[0].markers.size();
            require(markers > 0);
            bool smaller = specs.size() == 1 && linear(specs[0].kind) && markers < n;
            model.space = options.space == Space::automatic
                              ? (smaller ? Space::marker : Space::entity)
                              : options.space;
            require(model.space == Space::entity || (smaller && model.space == Space::marker));
            bool spectral =
                options.solver.route == mixed::Route::spectral
                || (options.solver.route == mixed::Route::automatic && specs.size() == 1);
            require(!spectral || specs.size() == 1);
            bool marker = model.space == Space::marker;
            model.required_bytes =
                marker ? (spectral ? estimates.marker_spectral : estimates.marker_general)
                       : (spectral ? estimates.entity_spectral : estimates.entity_general);
            size_t dim = marker ? markers : n;
            if (model.required_bytes == SIZE_MAX || model.required_bytes > options.memory_limit
                || dim > options.solver.square_bytes / sizeof(double) / dim) {
                model.refusal = Refusal::exact_memory_limit_use_approximate;
                model.fit.report.required_bytes = model.required_bytes;
                throw N4M_ERR_OUT_OF_MEMORY;
            }
        } else {
            require((options.space == Space::automatic || options.space == Space::entity)
                    && options.variance.empty());
            model.space = Space::entity;
        }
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
        auto& factor = model.marker_factor;
        if (model.method == Method::approximate) {
            check(mixed::approximate(calls,
                                     model.terms,
                                     plots,
                                     options.solver,
                                     options.approximate,
                                     model.fit,
                                     model.approximation));
            model.genetic = std::move(model.fit.blup);
        } else if (model.space == Space::marker) {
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
        out.method = model.method;
        out.space = model.space;
        out.required_bytes = model.required_bytes;
        out.refusal = model.refusal;
        model.approximation.effects.clear();
        out.approximation = std::move(model.approximation);
        out.fit.report = std::move(report);
        out.fit.report.status = status;
        if (out.fit.report.reason == mixed::Reason::none)
            out.fit.report.reason =
                status == N4M_ERR_OUT_OF_MEMORY ? mixed::Reason::memory : mixed::Reason::input;
    } else
        out = std::move(model);
    return status;
}
static n4m_status_t point(const Model& model,
                          const Calls& query,
                          const Vector* fixed,
                          Vector& mean,
                          const Calls* reference) noexcept {
    return guarded([&] {
        if (model.fit.report.status != N4M_OK)
            throw N4M_ERR_NOT_FITTED;
        size_t h = query.samples, p = model.fit.blue.size();
        require(query.valid() && query.markers == model.effects.slope.size()
                && (fixed ? fixed->size() == area(h, p) : p == 1));
        Vector values(h), scratch;
        for (size_t i = 0; i < h; ++i)
            values[i] =
                (fixed ? mixed::fixed_mean(model.fit, p ? fixed->data() + i * p : nullptr, scratch)
                       : model.fit.blue[0])
                + genetic_value(model.effects, query, i);
        for (size_t k = 0; k < model.terms.size(); ++k) {
            const auto& c = model.terms[k];
            if (linear(c.kind))
                continue;
            if (model.method == Method::approximate) {
                const auto& effects = model.approximation.effects[k];
                for (size_t i = 0; i < h; ++i)
                    for (size_t j = 0; j < c.markers.size(); ++j)
                        values[i] += c.code(query(i, c.markers[j]), j) * effects[j];
                continue;
            }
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
n4m_status_t predict(const Model& model,
                     const Calls& query,
                     const Vector& fixed,
                     Vector& mean,
                     const Calls* reference) noexcept {
    return point(model, query, &fixed, mean, reference);
}
n4m_status_t predict_intercept(const Model& model,
                               const Calls& query,
                               Vector& mean,
                               const Calls* reference) noexcept {
    return point(model, query, nullptr, mean, reference);
}
n4m_status_t predict(const Model& model,
                     const Calls& query,
                     const Vector& fixed,
                     Prediction& out,
                     const Calls* reference) noexcept {
    return guarded([&] {
        if (model.fit.report.status != N4M_OK)
            throw N4M_ERR_NOT_FITTED;
        const size_t h = query.samples, k = model.terms.size(), n = model.fit.dual.size();
        require(model.method == Method::exact && query.valid()
                && query.markers == model.effects.slope.size()
                && fixed.size() == area(h, model.fit.blue.size())
                && (reference || model.space == Space::marker));
        mixed::Data data{};
        data.entities = n;
        std::vector<Vector> kernels(k);
        // Stack the requested targets and the random-only targets so the
        // mixed solver validates support once per kernel.
        Vector rows = fixed, prior(area(2 * h, k)), cross(area(prior.size(), n));
        rows.resize(2 * fixed.size());
        for (size_t j = 0; j < k; ++j) {
            const auto& c = model.terms[j];
            if (model.space == Space::marker) {
                const auto& factor = model.marker_factor;
                auto& gram = kernels[j];
                gram.resize(area(n, n));
                spd::syrk(n, n, 1, factor.data(), n, 0, gram.data(), n);
                for (size_t a = 0; a < n; ++a)
                    for (size_t b = 0; b < a; ++b)
                        gram[b * n + a] = gram[a * n + b];
                for (size_t i = 0; i < h; ++i)
                    for (size_t m = 0; m < n; ++m) {
                        double u = c.code(query(i, c.markers[m]), m) / std::sqrt(c.denominator);
                        prior[i] += u * u;
                        for (size_t a = 0; a < n; ++a)
                            cross[i * n + a] += factor[a * n + m] * u;
                    }
            } else {
                Vector values, diag;
                check(relationship(*reference, c, kernels[j]));
                check(cross_rows(*reference, c, query, values, diag));
                for (size_t i = 0; i < h; ++i) {
                    prior[i * k + j] = diag[i];
                    std::copy_n(values.data() + i * n, n, cross.data() + (i * k + j) * n);
                }
            }
            data.kernels.push_back(square(kernels[j], n));
        }
        std::copy_n(prior.data(), h * k, prior.data() + h * k);
        std::copy_n(cross.data(), h * k * n, cross.data() + h * k * n);
        std::vector<mixed::Prediction> batch;
        check(mixed::predict(data, model.fit, 2 * h, rows, cross, prior, batch));
        Prediction result;
        for (size_t i = 0; i < h; ++i) {
            result.mean.push_back(batch[i].mean);
            result.pev.push_back(batch[i].pev);
            result.genetic_pev.push_back(batch[h + i].pev);
            double total = 0;
            for (size_t j = 0; j < k; ++j)
                total += prior[i * k + j] * model.fit.variance[j];
            result.reliability.push_back(total > 0 ? 1 - batch[h + i].pev / total
                                                   : std::numeric_limits<double>::quiet_NaN());
        }
        out = std::move(result);
    });
}
}  // namespace n4m::core::genomic
