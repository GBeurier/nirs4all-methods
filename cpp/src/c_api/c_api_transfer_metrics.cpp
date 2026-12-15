// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
#include <cstddef>
#include <cstdint>
#include <exception>

#include "n4m/n4m.h"

#include "core/common/matrix_view.hpp"
#include "core/utilities/transfer_metrics.h"

namespace {

// Re-use the same view validator as the preprocessing wrappers. Kept TU-local
// because the preprocessing TU's helper is `static`-equivalent (in an
// anonymous namespace).
n4m_status_t require_rowmajor_f64(const n4m_matrix_view_t& v,
                                  const double*& out_ptr,
                                  std::int64_t& out_rows,
                                  std::int64_t& out_cols) noexcept {
    const n4m_status_t s = ::n4m::core::validate_nonnull_view(v);
    if (s != N4M_OK) {
        return s;
    }
    if (v.dtype != N4M_DTYPE_F64) {
        return N4M_ERR_DTYPE_MISMATCH;
    }
    if (v.col_stride != 1) {
        return N4M_ERR_STRIDE_INVALID;
    }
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

N4M_API n4m_status_t n4m_domain_adaptation_transfer_metrics_compute_v2(
    n4m_matrix_view_t X_source,
    n4m_matrix_view_t X_target,
    int32_t n_components,
    int32_t k_neighbors,
    uint64_t seed,
    int paired,
    n4m_transfer_metrics_v2_t* out) {

    if (out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        const double* xs = nullptr;
        const double* xt = nullptr;
        std::int64_t  rs = 0, cs = 0, rt = 0, ct = 0;
        n4m_status_t s = require_rowmajor_f64(X_source, xs, rs, cs);
        if (s != N4M_OK) return s;
        s = require_rowmajor_f64(X_target, xt, rt, ct);
        if (s != N4M_OK) return s;

        n4m_transfer_metrics_result_t r{};
        s = n4m_transfer_metrics_compute_impl(
            xs, rs, cs,
            xt, rt, ct,
            n_components, k_neighbors, seed, paired, 1,
            &r);
        if (s != N4M_OK) {
            return s;
        }
        out->centroid_distance    = r.centroid_distance;
        out->cka_similarity       = r.cka_similarity;
        out->grassmann_distance   = r.grassmann_distance;
        out->rv_coefficient       = r.rv_coefficient;
        out->procrustes_disparity = r.procrustes_disparity;
        out->trustworthiness      = r.trustworthiness;
        out->spread_distance      = r.spread_distance;
        out->evr_source           = r.evr_source;
        out->evr_target           = r.evr_target;
        out->covariance_similarity = r.covariance_similarity;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_domain_adaptation_transfer_metrics_compute(
    n4m_matrix_view_t X_source,
    n4m_matrix_view_t X_target,
    int32_t n_components,
    int32_t k_neighbors,
    uint64_t seed,
    n4m_transfer_metrics_t* out) {
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    n4m_transfer_metrics_v2_t result{};
    const auto status = n4m_domain_adaptation_transfer_metrics_compute_v2(
        X_source, X_target, n_components, k_neighbors, seed, 0, &result);
    if (status == N4M_OK) {
        *out = {result.centroid_distance, result.covariance_similarity, result.grassmann_distance,
                result.rv_coefficient, result.procrustes_disparity, result.trustworthiness,
                result.spread_distance, result.evr_source, result.evr_target};
    }
    return status;
}

}  // extern "C"
