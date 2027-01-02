// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <climits>
#include <new>
#include <stdexcept>

#include "calls.hpp"

namespace n4m::core::genomic {
inline void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
inline void check(n4m_status_t status) {
    if (status != N4M_OK)
        throw status;
}
inline size_t area(size_t n, size_t m) {
    if (m && n > PTRDIFF_MAX / sizeof(double) / m)
        throw N4M_ERR_OUT_OF_MEMORY;
    return n * m;
}
template<class F>
n4m_status_t guarded(F function) noexcept {
    try {
        function();
        return N4M_OK;
    } catch (n4m_status_t code) {
        return code;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (const std::length_error&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}
inline double number(size_t n) {
    return static_cast<double>(n);
}
inline Matrix square(const Vector& a, size_t n) {
    return {a.data(), static_cast<int64_t>(n), 1};
}
}  // namespace n4m::core::genomic
