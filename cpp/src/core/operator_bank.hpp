// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal OperatorBank — unordered list of operators used by AOM-PLS
// (Phase 6) for soft / hard / sparse gating.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "n4m/n4m.h"
#include "core/operator_entry.hpp"

namespace n4m::core {

// Human-readable names for the validated descriptors returned in AOM results.
std::string operator_name(n4m_operator_kind_t kind, const double* params, std::size_t count);
std::vector<std::string> operator_names(const std::vector<std::int32_t>& kinds,
                                        const std::vector<std::int32_t>& offsets,
                                        const std::vector<double>& params);
std::vector<std::string> chain_names(const std::vector<std::int32_t>& offsets,
                                     const std::vector<std::string>& operators);

class OperatorBank {
  public:
    OperatorBank() = default;

    OperatorBank(const OperatorBank&) = default;
    OperatorBank& operator=(const OperatorBank&) = default;
    OperatorBank(OperatorBank&&) noexcept = default;
    OperatorBank& operator=(OperatorBank&&) noexcept = default;

    void add(n4m_operator_kind_t kind, const double* params, std::int32_t n_params) {
        entries_.emplace_back(kind, params, n_params);
    }
    [[nodiscard]] std::int32_t size() const noexcept {
        return static_cast<std::int32_t>(entries_.size());
    }
    [[nodiscard]] const std::vector<OperatorEntry>& entries() const noexcept {
        return entries_;
    }

  private:
    std::vector<OperatorEntry> entries_;
};

}  // namespace n4m::core

struct n4m_operator_bank_s : public ::n4m::core::OperatorBank {};
