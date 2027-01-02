// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "crosses.hpp"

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
double covariance(const Pool& p, size_t i, size_t j) {
    return p.kernel.data ? mixed::at(p.kernel, i, j) : static_cast<double>(i == j);
}
template<class Write>
void gather(const Pool& a,
            const Pool& b,
            const std::vector<Cross>& observed,
            const std::vector<Cross>& query,
            Write write) {
    auto ma = index(a), mb = index(b);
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
        require(seen.emplace(x.mother, x.father).second);
        ref.push_back(row(x));
    }

    for (size_t i = 0; i < query.size(); ++i) {
        auto [u, v] = row(query[i]);
        for (size_t j = 0; j <= n; ++j) {
            double x = covariance(a, u, j < n ? ref[j].first : u),
                   y = covariance(b, v, j < n ? ref[j].second : v);
            // Separate-pool hybrid model (Technow et al. 2014). Restrict
            // the Kronecker product to the requested pairs.
            write(i, j, x, y, x * y);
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
                     const Vector& variance) noexcept {
    Combining model;
    auto status = guarded([&] {
        size_t n = observed.size();
        require(n && n <= INT_MAX / 3 && plots.entities == n && plots.kernels.empty());
        auto data = plots;
        for (auto* kernel : {&model.maternal, &model.paternal, &model.specific})
            kernel->resize(area(n, n));
        model.observed = observed;
        gather(a, b, observed, observed, [&](size_t i, size_t j, double x, double y, double xy) {
            if (j == n)
                return;
            model.maternal[i * n + j] = x;
            model.paternal[i * n + j] = y;
            model.specific[i * n + j] = xy;
        });
        data.kernels = {
            square(model.maternal, n), square(model.paternal, n), square(model.specific, n)};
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
        size_t n = model.observed.size();
        require(n && model.maternal.size() == area(n, n) && model.fit.reduced.d.size() == n);
        mixed::Data data{};
        data.entities = n;
        data.kernels = {
            square(model.maternal, n), square(model.paternal, n), square(model.specific, n)};
        Vector cross(area(3 * n, query.size())), prior;
        gather(a, b, model.observed, query, [&](size_t i, size_t j, double x, double y, double xy) {
            if (j == n)
                prior.insert(prior.end(), {x, y, xy});
            else {
                cross[3 * i * n + j] = x;
                cross[(3 * i + 1) * n + j] = y;
                cross[(3 * i + 2) * n + j] = xy;
            }
        });
        check(mixed::predict(data, model.fit, query.size(), fixed, cross, prior, out));
    });
}
}  // namespace n4m::core::genomic
