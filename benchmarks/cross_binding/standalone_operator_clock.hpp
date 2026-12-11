// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include <chrono>
#include <cstddef>
#include <utility>

namespace n4m_qualification {

// Bench probes record compute calls separately from reading or writing outputs.
struct OperatorClock {
    using Clock = std::chrono::steady_clock;

    bool enabled = false;
    std::size_t calls = 0;
    Clock::duration elapsed{};

    template <class Function, class... Args>
    auto call(Function function, Args&&... args) {
        if (!enabled) return function(std::forward<Args>(args)...);
        const auto started = Clock::now();
        const auto status = function(std::forward<Args>(args)...);
        elapsed += Clock::now() - started;
        ++calls;
        return status;
    }

    double milliseconds() const {
        return std::chrono::duration<double, std::milli>(elapsed).count();
    }
};

}  // namespace n4m_qualification
