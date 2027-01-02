// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "prune.hpp"

#include <deque>
#include <limits>
#include <unordered_set>

#include "../common/pairwise.h"
#include "internal.hpp"
namespace n4m::core::genomic {
namespace {
// Kept loci of the window, interleaved for the block kernel.
struct Block {
    Vector values;
    size_t used = 0;
    size_t position[N4M_PACK] = {};
    long double ss[N4M_PACK] = {};
};
}  // namespace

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
        std::deque<Block> previous;
        std::unordered_set<int64_t> seen;
        Indices out;
        // Centred calls of the next kept markers, read by rows for row-major doses.
        constexpr size_t ahead = 32;
        const size_t n = q.rows.size();
        Vector tile(area(n, std::min(ahead, q.kept.size())));
        for (auto i : q.rows)
            require(i < calls.samples);
        for (size_t k = 0; k < q.kept.size(); ++k) {
            size_t j = q.kept[k];
            require(j < calls.markers && std::isfinite(axis[j]) && (!k || j > q.kept[k - 1]));
            if (!k || groups[j] != groups[q.kept[k - 1]]) {
                require(seen.insert(groups[j]).second);
                previous.clear();
            } else
                require(axis[j] >= axis[q.kept[k - 1]]);
            while (!previous.empty()
                   && k - previous.front().position[previous.front().used - 1] >= window)
                previous.pop_front();
            if (k % ahead == 0) {
                const size_t width = std::min(ahead, q.kept.size() - k);
                for (size_t h = k; h < k + width; ++h)
                    require(q.kept[h] < calls.markers);
                for (size_t i = 0; i < n; ++i)
                    for (size_t h = 0; h < width; ++h) {
                        const double x = calls(q.rows[i], q.kept[k + h]);
                        tile[h * n + i] =
                            std::isnan(x) ? 0 : x - ploidy * q.frequency[q.kept[k + h]];
                    }
            }
            const double* column = tile.data() + k % ahead * n;
            long double ss = 0;
            for (size_t i = 0; i < n; ++i)
                ss += static_cast<long double>(column[i]) * column[i];
            require(ss > 0);
            // Bound of the rounding error of the products, relative to the norms.
            const double slack = 2 * number(n + 8) * std::numeric_limits<double>::epsilon();
            auto correlated = [&](const Block& block, size_t l, double product) {
                const long double limit = threshold * ss * block.ss[l];
                const double error = slack * static_cast<double>(std::sqrt(ss * block.ss[l]));
                const double edge = std::sqrt(static_cast<double>(limit));
                if (std::abs(product) + error < edge * (1 - slack))
                    return false;
                if (std::abs(product) - error > edge * (1 + slack))
                    return true;
                // Too close to the threshold for double precision.
                long double dot = 0;
                for (size_t i = 0; i < n; ++i)
                    dot += static_cast<long double>(column[i]) * block.values[i * N4M_PACK + l];
                return dot * dot > limit;
            };
            bool drop = false;
            for (auto block = previous.begin(); threshold < 1 && !drop && block != previous.end();
                 ++block) {
                const n4m_packed_rows_t packed{
                    block->values.data(), N4M_PACK, static_cast<int64_t>(n), 1};
                double product[N4M_PACK];
                n4m_block_products(&packed, 0, column, product);
                for (size_t l = 0; l < block->used && !drop; ++l)
                    drop = k - block->position[l] < window && correlated(*block, l, product[l]);
            }
            if (drop)
                continue;
            if (previous.empty() || previous.back().used == N4M_PACK) {
                previous.emplace_back();
                previous.back().values.resize(area(n, N4M_PACK));
            }
            auto& block = previous.back();
            const size_t l = block.used++;
            block.position[l] = k;
            block.ss[l] = ss;
            for (size_t i = 0; i < n; ++i)
                block.values[i * N4M_PACK + l] = column[i];
            out.push_back(j);
        }
        kept.swap(out);
    });
}
}  // namespace n4m::core::genomic
