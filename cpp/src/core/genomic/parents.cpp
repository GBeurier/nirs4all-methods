// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "parents.hpp"

#include <unordered_map>

#include "internal.hpp"
namespace n4m::core::genomic {
n4m_status_t
parents(const Calls& calls, const std::vector<Cross>& pairs, Parents& result) noexcept {
    return guarded([&] {
        require(calls.valid() && pairs.size() == calls.samples);
        Parents out;
        std::unordered_map<int64_t, size_t> ids;
        auto id = [&](int64_t key) {
            auto item = ids.emplace(key, ids.size());
            if (item.second)
                out.ids.push_back(key);
            return item.first->second;
        };
        std::vector<std::pair<size_t, size_t>> edges;
        for (auto pair : pairs) {
            require(pair.mother != pair.father);
            auto first = id(pair.mother);
            edges.emplace_back(first, id(pair.father));
        }
        size_t n = ids.size(), length = area(n, calls.markers);
        out.dose.assign(length, 3);
        out.ambiguous.resize(length);
        out.inconsistent.resize(length);
        struct Edge {
            size_t to;
            int sum;
        };
        std::vector<std::vector<Edge>> graph(n);
        Indices component;
        std::vector<int> state(n);
        for (size_t j = 0; j < calls.markers; ++j) {
            for (auto& row : graph)
                row.clear();
            for (size_t i = 0; i < edges.size(); ++i) {
                double x = calls(i, j);
                if (std::isnan(x))
                    continue;
                require(x == 0 || x == 1 || x == 2);
                auto [a, b] = edges[i];
                graph[a].push_back({b, static_cast<int>(x)});
                graph[b].push_back({a, static_cast<int>(x)});
            }
            std::fill(state.begin(), state.end(), -1);
            for (size_t root = 0; root < n; ++root) {
                if (state[root] >= 0)
                    continue;
                // Every edge determines its other end. Try both orientations,
                // visiting the entire component even after a contradiction.
                int solutions = 0;
                for (int start : {0, 1}) {
                    if (start)
                        for (auto i : component)
                            state[i] = -1;
                    component.assign(1, root);
                    state[root] = start;
                    bool feasible = true;
                    for (size_t k = 0; k < component.size(); ++k) {
                        auto i = component[k];
                        for (auto edge : graph[i]) {
                            int b = edge.sum - state[i];
                            if (state[edge.to] < 0) {
                                state[edge.to] = std::clamp(b, 0, 1);
                                component.push_back(edge.to);
                            }
                            feasible &= b == state[edge.to];
                        }
                    }
                    if (feasible) {
                        ++solutions;
                        for (auto i : component)
                            out.dose[j * n + i] = static_cast<int8_t>(2 * state[i]);
                    }
                }
                if (solutions != 1)
                    for (auto i : component) {
                        out.dose[j * n + i] = 3;
                        out.ambiguous[j * n + i] = solutions == 2;
                        out.inconsistent[j * n + i] = solutions == 0;
                    }
            }
        }
        result = std::move(out);
    });
}
}  // namespace n4m::core::genomic
