// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "qc.hpp"

#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "internal.hpp"
namespace n4m::core::genomic {
namespace {
// Wigginton, Cutler & Abecasis (2005), conditional probability ordering.
// Start near the mode so neither factorials nor huge weights are needed.
double exact(size_t n, size_t rare_count, size_t het, std::vector<long double>& weights) {
    size_t r = rare_count;
    size_t mid = static_cast<size_t>(number(r) * (1 - number(r) / (2 * number(n))));
    mid += (r - mid) % 2;
    weights.resize(r / 2 + 1);
    weights[mid / 2] = 1;
    for (size_t h = mid; h >= 2; h -= 2) {
        size_t a = (r - h) / 2, b = n - h - a;
        weights[h / 2 - 1] = weights[h / 2] * h * (h - 1) / (4.L * (a + 1) * (b + 1));
    }
    for (size_t h = mid; h < r; h += 2) {
        size_t a = (r - h) / 2, b = n - h - a;
        weights[h / 2 + 1] = weights[h / 2] * 4 * a * b / ((h + 1.L) * (h + 2));
    }
    long double sum = 0, tail = 0;
    auto cutoff = weights[het / 2] * (1 + 8 * std::numeric_limits<long double>::epsilon() * n);
    for (auto w : weights) {
        sum += w;
        if (w <= cutoff)
            tail += w;
    }
    return static_cast<double>(tail / sum);
}
// Visit every call in tiles: row-major doses are not read one distant cell at
// a time, and packed loci stay contiguous.
template<class F>
void each_call(const Calls& calls, const Indices& rows, F visit) {
    for (size_t first = 0; first < calls.markers; first += 64) {
        const size_t last = std::min(calls.markers, first + 64);
        for (size_t k = 0; k < rows.size(); ++k)
            for (size_t j = first; j < last; ++j)
                visit(k, j, calls(rows[k], j));
    }
}
struct Tally {
    size_t count = 0, het = 0, hom = 0;
    long double sum = 0;
    double low = ploidy, high = 0;
    bool hard = true;
};
}  // namespace
n4m_status_t qc(const Calls& calls,
                const Indices& training,
                const Filters& f,
                QC& result,
                const int64_t* groups) noexcept {
    return guarded([&] {
        require(calls.valid() && !training.empty());
        for (double x : {f.min_sample_rate, f.min_marker_rate, f.min_maf, f.min_hwe, f.max_missing})
            require(x >= 0 && x <= 1);
        require(f.min_maf <= .5);
        QC q;
        std::unordered_map<int64_t, size_t> seen;
        size_t m = calls.markers;
        std::unordered_set<size_t> unique;
        for (auto i : training) {
            require(i < calls.samples && (!groups || unique.insert(i).second));
            auto it = seen.emplace(groups ? groups[i] : static_cast<int64_t>(i), i);
            if (!it.second) {
                size_t first = it.first->second;
                require(first != i);
                for (size_t j = 0; j < m; ++j) {
                    double a = calls(first, j), b = calls(i, j);
                    require(a == b || (std::isnan(a) && std::isnan(b)));
                }
            } else
                q.training.push_back(i);
        }
        struct Sample {
            size_t count = 0, het = 0;
            bool hard = true;
        };
        std::vector<Sample> samples(q.training.size());
        each_call(calls, q.training, [&](size_t k, size_t, double x) {
            if (std::isnan(x))
                return;
            auto& s = samples[k];
            ++s.count;
            s.het += x == 1;
            s.hard &= (x == 0) | (x == 1) | (x == 2);
        });
        for (size_t k = 0; k < samples.size(); ++k) {
            auto [count, het, hard] = samples[k];
            size_t i = q.training[k];
            double rate = number(count) / number(m);
            q.sample_rate.push_back(rate);
            q.sample_heterozygosity.push_back(hard && count
                                                  ? number(het) / number(count)
                                                  : std::numeric_limits<double>::quiet_NaN());
            unsigned reason = rate < f.min_sample_rate ? low_rate : 0u;
            q.sample_reason.push_back(reason);
            if (!reason)
                q.rows.push_back(i);
        }
        require(!q.rows.empty());
        std::vector<long double> weights;
        std::vector<Tally> tallies(m);
        each_call(calls, q.rows, [&](size_t, size_t j, double x) {
            if (std::isnan(x))
                return;
            auto& t = tallies[j];
            ++t.count;
            t.sum += x;
            t.het += x == 1;
            t.hom += x == 2;
            t.hard &= (x == 0) | (x == 1) | (x == 2);
            t.low = std::min(t.low, x);
            t.high = std::max(t.high, x);
        });
        for (size_t j = 0; j < m; ++j) {
            const auto [count, het, hom, sum, low, high, hard] = tallies[j];
            double rate = number(count) / number(q.rows.size());
            double freq = count ? static_cast<double>(sum / count / ploidy)
                                : std::numeric_limits<double>::quiet_NaN();
            double p = hard && count
                           ? exact(count, 2 * std::min(hom, count - hom - het) + het, het, weights)
                           : std::numeric_limits<double>::quiet_NaN();
            q.rate.push_back(rate);
            q.called.push_back(count);
            q.heterozygotes.push_back(het);
            q.frequency.push_back(freq);
            q.heterozygosity.push_back(hard && count ? number(het) / number(count)
                                                     : std::numeric_limits<double>::quiet_NaN());
            q.hwe.push_back(p);
            unsigned reason = !count ? no_calls
                              : low == high && !(f.segregating && low > 0 && low < ploidy)
                                  ? constant
                                  : 0u;
            if (rate < f.min_marker_rate
                || number(q.rows.size() - count) / number(q.rows.size()) > f.max_missing)
                reason |= low_rate;
            const long double alleles = static_cast<long double>(count) * ploidy;
            if (count && static_cast<double>(std::min(sum, alleles - sum) / alleles) < f.min_maf)
                reason |= rare;
            if (f.min_hwe > 0 && count) {
                require(hard);
                if (p < f.min_hwe)
                    reason |= disequilibrium;
            }
            q.reason.push_back(reason);
            if (!reason)
                q.kept.push_back(j);
        }
        result = std::move(q);
    });
}
}  // namespace n4m::core::genomic
