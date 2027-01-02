// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "rank.hpp"

#include <numeric>
#include <unordered_set>

#include "internal.hpp"

namespace n4m::core::genomic {
n4m_status_t candidate_rank(const std::vector<int64_t>& ids,
                            const Vector& scores,
                            Ranking& out,
                            const std::vector<int64_t>& groups,
                            size_t cutoff) noexcept {
    return guarded([&] {
        size_t n = ids.size();
        require(n && scores.size() == n && (groups.empty() || groups.size() == n));
        require(std::unordered_set<int64_t>(ids.begin(), ids.end()).size() == n);
        for (double x : scores)
            require(std::isfinite(x));
        auto group = [&](size_t i) {
            return groups.empty() ? 0 : groups[i];
        };
        Ranking result;
        result.order.resize(n);
        result.rank.resize(n);
        auto& order = result.order;
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
            if (group(i) != group(j))
                return group(i) < group(j);
            if (scores[i] != scores[j])
                return scores[i] > scores[j];
            return ids[i] < ids[j];
        });
        size_t start = 0, rank = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!i || group(order[i]) != group(order[i - 1]))
                start = i;
            if (i == start || scores[order[i]] != scores[order[i - 1]])
                rank = i - start + 1;
            result.rank[order[i]] = rank;
        }
        if (cutoff)
            order.erase(std::remove_if(order.begin(),
                                       order.end(),
                                       [&](size_t i) {
                                           return result.rank[i] > cutoff;
                                       }),
                        order.end());
        out = std::move(result);
    });
}
}  // namespace n4m::core::genomic
