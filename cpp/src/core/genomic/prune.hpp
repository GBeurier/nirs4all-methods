// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "qc.hpp"
namespace n4m::core::genomic {
// Input order is genomic order. A window includes the current QC locus.
// O(window * training + markers) words. Returns original indices.
n4m_status_t prune(const Calls&,
                   const QC&,
                   const int64_t* feature_groups,
                   const double* axis,
                   Indices& kept,
                   size_t window = 50,
                   double threshold = .8) noexcept;
}  // namespace n4m::core::genomic
