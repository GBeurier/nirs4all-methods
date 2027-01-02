// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "stability.hpp"

#include <map>
#include <numeric>
#include <random>

#include "internal.hpp"
namespace n4m::core::genomic {
namespace {
double measure(const Panels& panels, Vector* pairs) {
    double sum = 0;
    for (size_t i = 0; i < panels.size(); ++i)
        for (size_t j = i + 1; j < panels.size(); ++j) {
            auto& a = panels[i];
            auto& b = panels[j];
            size_t common = 0;
            for (size_t l = 0, r = 0; l < a.size() && r < b.size();) {
                if (a[l] < b[r])
                    ++l;
                else if (a[l] > b[r])
                    ++r;
                else {
                    ++common;
                    ++l;
                    ++r;
                }
            }
            size_t total = a.size() + b.size() - common;
            require(total);
            double jac = number(common) / number(total);
            sum += jac;
            if (pairs)
                pairs->push_back(jac);
        }
    return 2 * sum / number(panels.size()) / number(panels.size() - 1);
}
}  // namespace
n4m_status_t panel_stability(const Panels& observed,
                             const std::vector<int64_t>& chromosome,
                             const Indices& bins,
                             Stability& out,
                             const Reference& ref) noexcept {
    return guarded([&] {
        size_t m = chromosome.size(), n = observed.size(),
               draws = ref.recorded ? ref.recorded->size() : ref.draws;
        require(m && n >= 2 && draws && (bins.empty() || bins.size() == m)
                && (!ref.exhaustive || ref.recorded));
        std::map<std::pair<int64_t, size_t>, size_t> index;
        Panels strata;
        Indices code(m);
        for (size_t i = 0; i < m; ++i) {
            auto it = index.emplace(std::make_pair(chromosome[i], bins.empty() ? 0 : bins[i]),
                                    index.size());
            if (it.second)
                strata.emplace_back();
            code[i] = it.first->second;
            strata[code[i]].push_back(i);
        }
        Stability result;
        result.inclusion.resize(m);
        Panels sample(n);
        using Counts = std::map<size_t, size_t>;
        std::vector<Counts> counts(n);
        auto load = [&](const Panels& panels, bool original) {
            require(panels.size() == n);
            for (size_t i = 0; i < n; ++i) {
                auto& row = sample[i];
                row = panels[i];
                std::sort(row.begin(), row.end());
                require(std::adjacent_find(row.begin(), row.end()) == row.end());
                Counts freq;
                for (auto j : row) {
                    require(j < m);
                    ++freq[code[j]];
                    if (original)
                        ++result.inclusion[j];
                }
                if (original)
                    counts[i] = std::move(freq);
                else
                    require(freq == counts[i]);
            }
        };
        load(observed, true);
        for (double& v : result.inclusion)
            v /= number(n);
        result.mean = measure(sample, &result.jaccard);
        std::mt19937_64 rng(ref.seed);
        size_t tail = 0;
        for (size_t b = 0; b < draws; ++b) {
            if (ref.recorded)
                load((*ref.recorded)[b], false);
            else
                for (size_t i = 0; i < n; ++i) {
                    auto& row = sample[i];
                    row.clear();
                    for (auto [s, count] : counts[i]) {
                        auto& pool = strata[s];
                        for (size_t j = 0; j < count; ++j) {
                            // Partial Fisher-Yates with unbiased, portable integer draws.
                            uint64_t width = pool.size() - j, x;
                            do {
                                x = rng();
                            } while (x < (-width) % width);
                            std::swap(pool[j], pool[j + x % width]);
                            row.push_back(pool[j]);
                        }
                    }
                    std::sort(row.begin(), row.end());
                }
            double value = measure(sample, nullptr);
            result.null_means.push_back(value);
            // Equal means can differ by rounding when the pairs come in another order.
            if (value >= result.mean - 1e-12)
                ++tail;
        }
        double correction = ref.exhaustive ? 0. : 1.;
        result.upper_tail = (number(tail) + correction) / (number(draws) + correction);
        result.excess = result.mean
                        - std::accumulate(result.null_means.begin(), result.null_means.end(), 0.)
                              / number(draws);
        out = std::move(result);
    });
}
}  // namespace n4m::core::genomic
