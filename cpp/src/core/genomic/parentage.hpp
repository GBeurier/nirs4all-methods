// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "calls.hpp"
namespace n4m::core::genomic {
// Dose probabilities of diploid parents from the calls of their offspring.
struct Offspring {
    size_t mother, father;  // equal for a self
};
struct Transmission {
    double error = .01;        // probability that a call is wrong, both others equally likely
    double inbreeding = 0;     // of the parents, lowers their prior heterozygosity
    bool approximate = false;  // belief propagation instead of the exact sum
};
struct Parentage {
    // parents*markers, one row per parent. NaN in an impossible component.
    Vector probability[3];
    std::vector<uint8_t> inconsistent;
    Vector call_error;               // samples*markers, NaN for a missing call
    Vector frequency;                // per marker, from the calls
    Vector log_likelihood;           // per marker, exact only, -inf if impossible
    std::vector<uint8_t> converged;  // per marker
    size_t clique = 0;               // parents in the largest joint table of the exact sum
};
inline constexpr size_t largest_clique = 12;  // 3^12 doubles
// Parents are 0..n-1. The exact sum eliminates one parent after the other and
// needs 3^clique doubles per parent and marker at a time, UNSUPPORTED above largest_clique with
// `clique` set. Belief propagation is exact when the crosses form no cycle. It
// needs error > 0: around a cycle it would not notice calls that are impossible.
n4m_status_t parentage(const Calls&,
                       const std::vector<Offspring>&,
                       size_t n,
                       const Transmission&,
                       Parentage&) noexcept;
}  // namespace n4m::core::genomic
