// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "calls.hpp"
namespace n4m::core::genomic {
struct Cross {
    int64_t mother, father;
};
struct Parents {
    std::vector<int64_t> ids;  // first occurrence, global parent IDs
    // Marker-major arrays, dose 3 when either mask is set.
    std::vector<int8_t> dose;
    std::vector<uint8_t> ambiguous, inconsistent;
};
// Exact Mendelian b_i+b_j=x_ij for inbred diploid F1 offspring. Missing
// edges impose no constraint. O(parents+crosses) work plus 3 bytes/output.
n4m_status_t parents(const Calls&, const std::vector<Cross>&, Parents&) noexcept;
}  // namespace n4m::core::genomic
