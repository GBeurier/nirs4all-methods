// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "calls.hpp"
namespace n4m::core::genomic {
enum Rejection : unsigned {
    no_calls = 1,
    constant = 2,
    low_rate = 4,
    rare = 8,
    disequilibrium = 16
};
struct Filters {
    double min_sample_rate = 0, min_marker_rate = 0, min_maf = 0, min_hwe = 0;
    // Compare the missing count directly to avoid rounding at inclusive cutoffs.
    double max_missing = 1;
    // Keep markers at which every sample is heterozygous. Their dose is
    // constant but their gametes differ.
    bool segregating = false;
};
struct QC {
    // Sample arrays follow unique training rows before sample filtering.
    // Marker arrays follow original columns, computed after sample filtering.
    // Hard-call statistics are NaN for fractional doses or empty margins.
    Indices training, rows, kept, called, heterozygotes;
    Vector sample_rate, sample_heterozygosity, rate, frequency, heterozygosity, hwe;
    std::vector<unsigned> sample_reason, reason;
};
// O(training + markers) words. Duplicate row indices refused. With groups,
// equal IDs must have the same calls, their first row represents the genotype.
n4m_status_t qc(const Calls&,
                const Indices& training,
                const Filters&,
                QC&,
                const int64_t* groups = nullptr) noexcept;
}  // namespace n4m::core::genomic
