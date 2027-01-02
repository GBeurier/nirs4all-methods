// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// C handle for the six X outlier methods.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>

#include "n4m/n4m.h"

#include "core/common/matrix_view.hpp"
#include "core/estimator/state_io.hpp"
#include "core/filters/x_outlier.h"

// Layout check: the internal struct mirrors the public one. Both have the
// same field order (n_samples, n_kept, n_excluded, exclusion_rate).
static_assert(sizeof(n4m_core_x_filter_stats_t) == sizeof(n4m_filter_stats_t),
              "n4m_core_x_filter_stats_t / n4m_filter_stats_t layout mismatch");
static_assert(offsetof(n4m_core_x_filter_stats_t, n_samples) ==
              offsetof(n4m_filter_stats_t, n_samples),
              "n4m_filter_stats_t::n_samples offset mismatch");
static_assert(offsetof(n4m_core_x_filter_stats_t, n_kept) ==
              offsetof(n4m_filter_stats_t, n_kept),
              "n4m_filter_stats_t::n_kept offset mismatch");
static_assert(offsetof(n4m_core_x_filter_stats_t, n_excluded) ==
              offsetof(n4m_filter_stats_t, n_excluded),
              "n4m_filter_stats_t::n_excluded offset mismatch");
static_assert(offsetof(n4m_core_x_filter_stats_t, exclusion_rate) ==
              offsetof(n4m_filter_stats_t, exclusion_rate),
              "n4m_filter_stats_t::exclusion_rate offset mismatch");

// ---------------------------------------------------------------------------
// Opaque public handle.
// ---------------------------------------------------------------------------

struct n4m_filter_x_outlier_handle_t {
    n4m_filter_x_outlier_state_t* state;
};

// ---------------------------------------------------------------------------
namespace {

n4m_status_t require_rowmajor_f64(const n4m_matrix_view_t& v,
                                    const double*& out_ptr,
                                    std::int64_t& out_rows,
                                    std::int64_t& out_cols) noexcept {
    const n4m_status_t s = ::n4m::core::validate_nonnull_view(v);
    if (s != N4M_OK) return s;
    if (v.dtype != N4M_DTYPE_F64)         return N4M_ERR_DTYPE_MISMATCH;
    if (v.col_stride != 1)                return N4M_ERR_STRIDE_INVALID;
    if (v.rows > 0 && v.cols > 0 && v.row_stride != v.cols) {
        return N4M_ERR_STRIDE_INVALID;
    }
    out_ptr  = static_cast<const double*>(v.data);
    out_rows = v.rows;
    out_cols = v.cols;
    return N4M_OK;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// XOutlierFilter
// ---------------------------------------------------------------------------

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_create(
    n4m_filter_x_outlier_handle_t** out,
    std::int32_t method,
    int          use_threshold,
    double       threshold,
    std::int32_t n_components,
    double       contamination,
    std::uint64_t seed,
    std::int32_t n_estimators,
    std::int64_t max_samples) {
    if (out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    *out = nullptr;
    try {
        n4m_filter_x_outlier_state_t* s = n4m_filter_x_outlier_state_new(
            method, use_threshold, threshold, n_components,
            contamination, seed, n_estimators, max_samples);
        if (s == nullptr) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        n4m_filter_x_outlier_handle_t* h =
            new (std::nothrow) n4m_filter_x_outlier_handle_t{s};
        if (h == nullptr) {
            n4m_filter_x_outlier_state_free(s);
            return N4M_ERR_OUT_OF_MEMORY;
        }
        *out = h;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API void n4m_outlier_detection_x_outlier_destroy(n4m_filter_x_outlier_handle_t* h) {
    if (h == nullptr) return;
    try {
        n4m_filter_x_outlier_state_free(h->state);
        delete h;
    } catch (...) {
        // swallow
    }
}

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_fit(
    n4m_filter_x_outlier_handle_t* h,
    n4m_matrix_view_t X) {
    if (h == nullptr) return N4M_ERR_NULL_POINTER;
    try {
        const double* xp = nullptr;
        std::int64_t  xr = 0, xc = 0;
        const n4m_status_t s = require_rowmajor_f64(X, xp, xr, xc);
        if (s != N4M_OK) return s;
        return n4m_filter_x_outlier_state_fit(h->state, xp, xr, xc);
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_is_fitted(
    const n4m_filter_x_outlier_handle_t* h, int* out_fitted) {
    if (h == nullptr || out_fitted == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        *out_fitted = n4m_filter_x_outlier_state_is_fitted(h->state);
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_apply(
    const n4m_filter_x_outlier_handle_t* h,
    n4m_matrix_view_t X,
    std::uint8_t* mask_out,
    n4m_filter_stats_t* stats_out) {
    if (h == nullptr || mask_out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        if (stats_out != nullptr) {
            stats_out->n_samples = 0;
            stats_out->n_kept = 0;
            stats_out->n_excluded = 0;
            stats_out->exclusion_rate = 0.0;
        }
        const double* xp = nullptr;
        std::int64_t  xr = 0, xc = 0;
        const n4m_status_t s = require_rowmajor_f64(X, xp, xr, xc);
        if (s != N4M_OK) return s;
        return n4m_filter_x_outlier_state_apply(
            h->state, xp, xr, xc, mask_out,
            reinterpret_cast<n4m_core_x_filter_stats_t*>(stats_out));
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_scores(const n4m_filter_x_outlier_handle_t* h,
                                                            n4m_matrix_view_t X,
                                                            double* scores,
                                                            double* threshold) {
    if (!h || !scores)
        return N4M_ERR_NULL_POINTER;
    try {
        const double* xp = nullptr;
        std::int64_t rows = 0, cols = 0;
        const auto st = require_rowmajor_f64(X, xp, rows, cols);
        if (st != N4M_OK)
            return st;
        return n4m_filter_x_outlier_scores(h->state, xp, rows, cols, scores, threshold);
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_save(const n4m_filter_x_outlier_handle_t* h,
                                                          std::uint32_t flags,
                                                          std::uint8_t* buffer,
                                                          std::size_t capacity,
                                                          std::size_t* out_size) {
    if (!out_size)
        return N4M_ERR_NULL_POINTER;
    *out_size = 0;
    if (!h || (!buffer && capacity))
        return N4M_ERR_NULL_POINTER;
    if ((flags & ~N4M_EXPORT_ALLOW_TRAINING_ROWS)
        || (!flags && n4m_filter_x_outlier_retains_rows(h->state)))
        return N4M_ERR_INVALID_ARGUMENT;
    try {
        n4m_state_writer_t w;
        const auto st = n4m_filter_x_outlier_state_save(h->state, &w);
        if (st != N4M_OK)
            return st;
        const auto checksum = n4m::estimator::fnv1a64(w.bytes.data(), w.bytes.size());
        n4m_state_write_i64(&w, static_cast<std::int64_t>(checksum));
        *out_size = w.bytes.size();
        if (!buffer)
            return N4M_OK;
        if (capacity < *out_size)
            return N4M_ERR_INVALID_ARGUMENT;
        std::memcpy(buffer, w.bytes.data(), *out_size);
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_outlier_detection_x_outlier_load(const std::uint8_t* buffer,
                                                          std::size_t size,
                                                          n4m_filter_x_outlier_handle_t** out) {
    if (!out)
        return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    if (!buffer)
        return N4M_ERR_NULL_POINTER;
    try {
        if (size < 8)
            return N4M_ERR_CORRUPT_BUFFER;
        n4m_state_reader_t checksum(buffer + size - 8, 8);
        std::uint64_t saved;
        if (!checksum.take(saved) || saved != n4m::estimator::fnv1a64(buffer, size - 8))
            return N4M_ERR_CORRUPT_BUFFER;
        n4m_state_reader_t r(buffer, size - 8);
        auto h = std::make_unique<n4m_filter_x_outlier_handle_t>();
        const auto st = n4m_filter_x_outlier_restore(&r, &h->state);
        if (st == N4M_OK)
            *out = h.release();
        return st;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

}  // extern "C"
