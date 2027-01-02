// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "crosses.hpp"

#include <cmath>
#include <set>
#include <unordered_map>

#include "internal.hpp"
namespace n4m::core::genomic {
namespace {
using Map = std::unordered_map<int64_t, size_t>;
Map index(const Pool& pool) {
    size_t n = pool.ids.size();
    require(n && (!pool.kernel.data || mixed::valid_view(pool.kernel, n, n)));
    Map map;
    for (size_t i = 0; i < n; ++i)
        require(map.emplace(pool.ids[i], i).second);
    return map;
}
// Parents without differences, for example all heterozygous at every marker.
bool empty(const Pool& p) {
    for (size_t i = 0; i < p.ids.size(); ++i)
        for (size_t j = 0; j < p.ids.size(); ++j)
            if (mixed::at(p.kernel, i, j) != 0)
                return false;
    return true;
}
double covariance(const Pool& p, size_t i, size_t j) {
    return p.kernel.data ? mixed::at(p.kernel, i, j) : static_cast<double>(i == j);
}
template<class Write>
void variances(
    const Pool& a, const Pool& b, const Crossing& model, size_t m, size_t f, Write write) {
    model.variances(
        covariance(a, m, m), model.shared ? covariance(a, m, f) : 0, covariance(b, f, f), write);
}
template<class Write>
void gather(const Pool& a,
            const Pool& b,
            const Crossing& model,
            bool repeated,
            const std::vector<Cross>& observed,
            const std::vector<Cross>& query,
            Write write) {
    auto ma = index(a), mb = index(b);
    if (model.shared)
        require(a.ids == b.ids && a.kernel.data == b.kernel.data);
    else
        for (auto key : a.ids)
            require(!mb.count(key));
    size_t n = observed.size();
    std::set<std::pair<int64_t, int64_t>> seen;
    auto row = [&](const Cross& x) {
        require(ma.count(x.mother) && mb.count(x.father));
        return std::make_pair(ma.at(x.mother), mb.at(x.father));
    };
    std::vector<std::pair<size_t, size_t>> ref;
    for (auto x : observed) {
        require(seen.emplace(x.mother, x.father).second || repeated);
        ref.push_back(row(x));
    }
    for (size_t i = 0; i < query.size(); ++i) {
        auto [m, f] = row(query[i]);
        for (size_t j = 0; j <= n; ++j) {
            auto [k, l] = j < n ? ref[j] : std::make_pair(m, f);
            model.covariances(covariance(a, m, k),
                              model.shared ? covariance(a, m, l) : 0,
                              model.shared ? covariance(a, f, k) : 0,
                              covariance(b, f, l),
                              [&](size_t h, double v) {
                                  write(i, j, h, v);
                              });
        }
    }
}
}  // namespace
n4m_status_t crosses(const Pool& a,
                     const Pool& b,
                     const std::vector<Cross>& observed,
                     const mixed::Data& plots,
                     const mixed::Options& opt,
                     Combining& out,
                     const Vector& variance,
                     const Crossing& crossing,
                     const Vector& segregation) noexcept {
    Combining model;
    auto status = guarded([&] {
        size_t n = observed.size(), terms = crossing.terms();
        require(n && n <= INT_MAX / terms && plots.entities == n && plots.kernels.empty()
                && (segregation.empty() || segregation.size() == n * terms));
        auto data = plots;
        model.observed = observed;
        model.model = crossing;
        model.kernels.assign(terms, Vector(area(n, n)));
        gather(a,
               b,
               crossing,
               !segregation.empty(),
               observed,
               observed,
               [&](size_t i, size_t j, size_t h, double v) {
                   if (j < n)
                       model.kernels[h][i * n + j] = v;
               });
        // A term that cancels for one cross cancels with all others.
        const auto ma = index(a), mb = index(b);
        for (size_t i = 0; i < n; ++i)
            variances(a,
                      b,
                      crossing,
                      ma.at(observed[i].mother),
                      mb.at(observed[i].father),
                      [&](size_t h, double v) {
                          if (!(v > 0))
                              for (size_t j = 0; j < n; ++j)
                                  model.kernels[h][i * n + j] = model.kernels[h][j * n + i] = 0;
                      });
        for (size_t i = 0; i < segregation.size(); ++i) {
            require(segregation[i] >= 0 && std::isfinite(segregation[i]));
            model.kernels[i % terms][i / terms * (n + 1)] += segregation[i];
        }
        // A known variance can belong to a term without effect on these
        // crosses. An unknown one cannot be estimated.
        for (size_t h = 0; h < terms && variance.empty(); ++h) {
            double largest = 0;
            for (size_t i = 0; i < n; ++i)
                largest = std::max(largest, model.kernels[h][i * (n + 1)]);
            if (!(largest > 0)) {
                model.fit.report.reason = mixed::Reason::no_variation;
                model.fit.report.component = h;
                throw N4M_ERR_INVALID_ARGUMENT;
            }
        }
        for (auto& kernel : model.kernels)
            data.kernels.push_back(square(kernel, n));
        // Sums and products of semidefinite relationships are semidefinite.
        // Checking the parents avoids one eigendecomposition per cross kernel.
        for (const auto* pool : {&a, &b})
            if (pool->kernel.data && (pool == &a || !crossing.shared) && !empty(*pool)) {
                size_t pivot = 0;
                double minimum = 0;
                model.fit.report.reason = mixed::Reason::kernel;
                mixed::validate_kernel(pool->kernel, pool->ids.size(), true, pivot, minimum);
            }
        data.definite = true;
        check(variance.empty() ? mixed::fit(data, opt, model.fit)
                               : mixed::evaluate(data, opt, variance, model.fit));
        require(model.fit.reduced.d.size() == n);
    });
    if (status == N4M_OK)
        out = std::move(model);
    else {
        out = {};
        out.fit.report = std::move(model.fit.report);
        out.fit.report.status = status;
    }
    return status;
}
n4m_status_t predict_crosses(const Pool& a,
                             const Pool& b,
                             const Combining& model,
                             const std::vector<Cross>& query,
                             const Vector& fixed,
                             std::vector<mixed::Prediction>& out) noexcept {
    return guarded([&] {
        size_t n = model.observed.size(), terms = model.model.terms();
        require(n && model.kernels.size() == terms && model.fit.reduced.d.size() == n);
        mixed::Data data{};
        data.entities = n;
        for (auto& kernel : model.kernels) {
            require(kernel.size() == area(n, n));
            data.kernels.push_back(square(kernel, n));
        }
        Vector cross(area(terms * n, query.size())), prior;
        gather(a,
               b,
               model.model,
               true,
               model.observed,
               query,
               [&](size_t i, size_t j, size_t h, double v) {
                   if (j == n)
                       prior.push_back(v);
                   else
                       cross[(terms * i + h) * n + j] = v;
               });
        const auto ma = index(a), mb = index(b);
        for (size_t i = 0; i < query.size(); ++i)
            variances(a,
                      b,
                      model.model,
                      ma.at(query[i].mother),
                      mb.at(query[i].father),
                      [&](size_t h, double v) {
                          prior[i * terms + h] = v;
                          if (!(v > 0))
                              std::fill_n(&cross[(terms * i + h) * n], n, 0.);
                      });
        for (size_t j = 0; j < n; ++j)
            variances(a,
                      b,
                      model.model,
                      ma.at(model.observed[j].mother),
                      mb.at(model.observed[j].father),
                      [&](size_t h, double v) {
                          for (size_t i = 0; i < query.size() && !(v > 0); ++i)
                              cross[(terms * i + h) * n + j] = 0;
                      });
        check(mixed::predict(data, model.fit, query.size(), fixed, cross, prior, out));
    });
}
namespace {
// Variance of twice the allele that one sample transmits at each marker.
struct Meiosis {
    const Calls& calls;
    const Coding& coding;
    Vector ratio;  // observed over expected heterozygosity of each row
    double expected(size_t k) const {
        return ploidy * coding.frequency[k] * (1 - coding.frequency[k]);
    }
    Meiosis(const Calls& x, const Coding& c) : calls(x), coding(c) {
        require(x.valid() && x.markers == c.width && c.kind == Kernel::additive);
        for (size_t i = 0; i < x.samples; ++i) {
            double sum = 0, scale = 0;
            for (size_t k = 0; k < c.markers.size(); ++k) {
                double dose = x(i, c.markers[k]);
                if (std::isnan(dose))
                    continue;
                require(dose >= 0 && dose <= ploidy);
                sum += dose * (ploidy - dose);
                scale += expected(k);
            }
            require(scale > 0);
            ratio.push_back(sum / scale);
        }
    }
    // Centred dose and variance. One heterozygous locus has variance one.
    std::pair<double, double> operator()(size_t i, size_t k) const {
        double dose = calls(i, coding.markers[k]);
        if (std::isnan(dose))
            return {0., std::min(1., ratio[i] * expected(k))};
        return {coding.code(dose, k), dose * (ploidy - dose)};
    }
    // Sums of squared doses and of variances, over the denominator.
    std::pair<Vector, Vector> norms() const {
        Vector square, variance;
        for (size_t i = 0; i < calls.samples; ++i) {
            double a = 0, b = 0;
            for (size_t k = 0; k < coding.markers.size(); ++k) {
                auto [z, v] = (*this)(i, k);
                a += z * z;
                b += v;
            }
            square.push_back(a / coding.denominator);
            variance.push_back(b / coding.denominator);
        }
        return {square, variance};
    }
};
}  // namespace
n4m_status_t heterozygosity(const Calls& calls, const Coding& c, Vector& out) noexcept {
    return guarded([&] {
        out = Meiosis(calls, c).norms().second;
    });
}
n4m_status_t segregation(const Calls& mothers,
                         const Coding& cm,
                         const Calls& fathers,
                         const Coding& cf,
                         const std::vector<Cross>& pairs,
                         const Vector& plants,
                         const Crossing& model,
                         Vector& out) noexcept {
    return guarded([&] {
        const Meiosis dam(mothers, cm), sire(fathers, cf);
        require(plants.size() == pairs.size()
                && (!model.shared || (cm.markers == cf.markers && cm.frequency == cf.frequency)));
        const auto [km, hm] = dam.norms();
        const auto [kf, hf] = sire.norms();
        size_t terms = model.terms();
        Vector result(area(pairs.size(), terms));
        for (size_t j = 0; j < pairs.size(); ++j) {
            auto m = static_cast<size_t>(pairs[j].mother), f = static_cast<size_t>(pairs[j].father);
            require(m < hm.size() && f < hf.size() && plants[j] > 0 && std::isfinite(plants[j]));
            auto* row = result.data() + j * terms;
            double product = km[m] * hf[f] + hm[m] * kf[f] + hm[m] * hf[f];
            if (!model.shared) {
                row[0] = hm[m];
                row[1] = hf[f];
                row[2] = product;
            } else {
                // Both gametes carry alleles of the same loci.
                double common = 0;
                if (hm[m] > 0 || hf[f] > 0)
                    for (size_t k = 0; k < cm.markers.size(); ++k) {
                        auto [a, va] = dam(m, k);
                        auto [b, vb] = sire(f, k);
                        common += va * b * b + a * a * vb + va * vb;
                    }
                common = common / cm.denominator / cm.denominator;
                size_t h = 2;
                row[0] = hm[m] + hf[f];
                row[1] = product + common;
                if (model.general_reciprocal)
                    row[h++] = hm[m] + hf[f];
                if (model.specific_reciprocal)
                    row[h] = product - common > 1e-12 * product ? product - common : 0;
            }
            for (size_t h = 0; h < terms; ++h)
                row[h] /= plants[j];
        }
        out.swap(result);
    });
}
}  // namespace n4m::core::genomic
