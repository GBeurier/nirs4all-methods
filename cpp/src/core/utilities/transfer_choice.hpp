// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The choice of the steps that bring the spectra of another instrument, the
// target domain, close to those of the first one (n4m_transfer_choice_t of
// n4m/domain_adaptation.h). The session never applies a step: it names a chain,
// and the caller gives the two matrices after it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "n4m/domain_adaptation.h"

namespace n4m::core {

using Chain = std::vector<std::int64_t>;  // steps of the caller, in order

// A setting of a default candidate: a number, or the choice of an enum.
struct TransferSetting {
    const char* name;
    const char* choice;  // null for a number
    std::int64_t number;
};

struct TransferCandidate {
    const char* method_id;
    std::vector<TransferSetting> settings;
};

const std::vector<TransferCandidate>& default_transfer_candidates();
// {"method_id": ..., "params": {...}} of each default candidate.
const std::vector<std::string>& default_transfer_candidate_texts();

class TransferChoice {
public:
    static constexpr std::size_t kMeasures = 9;
    using Measures = std::array<double, kMeasures>;

    // Refuses with a text in `ctx`. The candidates without a step are dropped.
    n4m_status_t start(n4m_context_t* ctx, const n4m_matrix_view_t& source,
                       const n4m_matrix_view_t& target, std::vector<Chain> candidates,
                       const n4m_transfer_choice_options_v1_t& options);
    // The chain to apply, or null when the search is complete.
    const Chain* next();
    // N4M_ERR_NUMERICAL_FAILURE leaves the chain out, and the search goes on.
    n4m_status_t submit(n4m_context_t* ctx, const n4m_matrix_view_t& source,
                        const n4m_matrix_view_t& target);
    void leave_out();
    std::int64_t round() const { return round_; }
    n4m_status_t result(n4m_context_t* ctx, n4m_method_result_t** out) const;

private:
    struct Ranked {
        Chain steps;
        double score;
        Measures measures;
    };

    n4m_status_t measure(n4m_context_t* ctx, const n4m_matrix_view_t& source,
                         const n4m_matrix_view_t& target, Measures& out) const;
    bool score(const Measures& own, double& out) const;
    void sort_ranking();
    void next_round();

    n4m_transfer_choice_options_v1_t options_{};
    std::int64_t n_source_ = 0, n_target_ = 0;
    Measures raw_{};
    std::vector<Ranked> ranking_;
    std::vector<Chain> best_;     // candidates that make the longer chains
    std::vector<Chain> pending_;  // chains of this round
    std::vector<Chain> scored_;   // those of them that have a score, in order
    std::size_t at_ = 0;
    std::int64_t round_ = 1;
    bool complete_ = false;
};

}  // namespace n4m::core

struct n4m_transfer_choice_s {
    n4m::core::TransferChoice search;
};
