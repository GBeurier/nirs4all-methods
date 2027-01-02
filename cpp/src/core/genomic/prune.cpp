// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "prune.hpp"

#include <deque>
#include <unordered_set>

#include "internal.hpp"
namespace n4m::core::genomic {
n4m_status_t prune(const Calls& calls,
                   const QC& q,
                   const int64_t* groups,
                   const double* axis,
                   Indices& kept,
                   size_t window,
                   double threshold) noexcept {
    return guarded([&] {
        require(calls.valid() && window && threshold >= 0 && threshold <= 1 && groups && axis
                && !q.rows.empty() && q.frequency.size() == calls.markers);
        struct Locus {
            size_t position;
            Vector values;
            long double ss;
        };
        std::deque<Locus> previous;
        std::unordered_set<int64_t> seen;
        Indices out;
        for (size_t k = 0; k < q.kept.size(); ++k) {
            size_t j = q.kept[k];
            require(j < calls.markers && std::isfinite(axis[j]) && (!k || j > q.kept[k - 1]));
            if (!k || groups[j] != groups[q.kept[k - 1]]) {
                require(seen.insert(groups[j]).second);
                previous.clear();
            } else
                require(axis[j] >= axis[q.kept[k - 1]]);
            while (!previous.empty() && k - previous.front().position >= window)
                previous.pop_front();
            Locus current{k, {}, 0};
            current.values.reserve(q.rows.size());
            for (auto i : q.rows) {
                require(i < calls.samples);
                double x = calls(i, j);
                double v = std::isnan(x) ? 0 : x - ploidy * q.frequency[j];
                current.values.push_back(v);
                current.ss += static_cast<long double>(v) * v;
            }
            require(current.ss > 0);
            bool drop = false;
            for (const auto& other : previous) {
                long double dot = 0;
                for (size_t i = 0; i < q.rows.size(); ++i)
                    dot += static_cast<long double>(current.values[i]) * other.values[i];
                if (threshold < 1 && dot * dot > threshold * current.ss * other.ss) {
                    drop = true;
                    break;
                }
            }
            if (!drop) {
                previous.push_back(std::move(current));
                out.push_back(j);
            }
        }
        kept.swap(out);
    });
}
}  // namespace n4m::core::genomic
