// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "calls.hpp"

namespace n4m::core::genomic {
using Panels = std::vector<Indices>;
struct Reference {
    size_t draws = 999;
    uint64_t seed = 375;
    // Optional recorded draws replace sampling. Exhaustive enumeration
    // uses the exact tail count without the Monte Carlo correction.
    const std::vector<Panels>* recorded = nullptr;
    bool exhaustive = false;
};
struct Stability {
    Vector jaccard, inclusion, null_means;
    double mean = 0, excess = 0, upper_tail = 0;
};
// Panels index one common eligible universe. Pair order i<j, i first.
// O(universe + selected + replicates^2 + draws) words.
n4m_status_t panel_stability(const Panels&,
                             const std::vector<int64_t>& chromosome,
                             const Indices& maf_bin,
                             Stability&,
                             const Reference& = {}) noexcept;
}  // namespace n4m::core::genomic
