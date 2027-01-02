// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Compile-time constants surfaced through the n4m_get_*_version_* family.
// All values are derived from the canonical n4m/n4m_version.h so that the
// runtime library can never drift from the header consumers compile against.

#pragma once

#include <cstdint>

#include "n4m/n4m_version.h"

namespace n4m::core {

[[nodiscard]] const char* version_string() noexcept;
[[nodiscard]] const char* build_info() noexcept;
[[nodiscard]] const char* git_revision() noexcept;

constexpr std::uint32_t abi_major() noexcept {
    return static_cast<std::uint32_t>(N4M_ABI_VERSION_MAJOR);
}
constexpr std::uint32_t abi_minor() noexcept {
    return static_cast<std::uint32_t>(N4M_ABI_VERSION_MINOR);
}
constexpr std::uint32_t abi_patch() noexcept {
    return static_cast<std::uint32_t>(N4M_ABI_VERSION_PATCH);
}
constexpr std::uint32_t abi_int() noexcept {
    return static_cast<std::uint32_t>(N4M_ABI_VERSION_INT);
}

// Saved states are read from this ABI minor on. Raise it when a calculation or the
// content of a state changes, so that no old state gives other values than before.
constexpr std::uint32_t kOldestStateMinor = 32;
// Only labelled estimators use the 2.33 wire extension. Preserve the 2.32
// writer for matrix models, including nested states and their checksums.
constexpr std::uint32_t matrix_state_minor() noexcept {
    return abi_minor() == 33 ? 32 : abi_minor();
}
constexpr const char* kOldStateMessage =
    "the model was saved by an earlier release of Methods: fit it again";

static_assert(kOldestStateMinor <= abi_minor());

constexpr const char* state_minor_error(std::uint64_t minor) noexcept {
    if (minor < kOldestStateMinor) return kOldStateMessage;
    if (minor > abi_minor()) return "the model was saved by a later release of Methods";
    return nullptr;
}

}  // namespace n4m::core
