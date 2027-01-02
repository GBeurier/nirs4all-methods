// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "calls.hpp"
namespace n4m::core::genomic {
struct Ranking {
    Indices order;  // input indices by group, score descending, ID ascending
    Indices rank;   // competition ranks in input order, including beyond cutoff
};
// O(n) words. Zero cutoff keeps all rows. Cutoffs include every tie.
n4m_status_t candidate_rank(const std::vector<int64_t>& ids,
                            const Vector& scores,
                            Ranking&,
                            const std::vector<int64_t>& groups = {},
                            size_t cutoff = 0) noexcept;
}  // namespace n4m::core::genomic
