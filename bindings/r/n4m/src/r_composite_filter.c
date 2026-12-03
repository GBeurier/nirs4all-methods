/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>

#include "n4m/n4m.h"
#include "n4m/outlier_detection.h"

static n4m_matrix_view_t matrix_view(SEXP x, int row_major) {
    if (!Rf_isMatrix(x) || TYPEOF(x) != REALSXP) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[row_major ? 1 : 0], cols = shape[row_major ? 0 : 1];
    n4m_matrix_view_t view = {REAL(x), rows, cols, row_major ? cols : 1,
                              row_major ? 1 : (rows ? rows : 1), N4M_DTYPE_F64, 0};
    return view;
}

SEXP r_n4m_composite_filter(SEXP train, SEXP probe, SEXP options, SEXP mode) {
    const n4m_matrix_view_t fit = matrix_view(train, 1), check = matrix_view(probe, 1);
    const n4m_matrix_view_t params = matrix_view(options, 0);
    if (params.rows != 9) Rf_error("Expected packed composite filter options");
    const int policy = Rf_asInteger(mode);
    const int size = (int)params.cols;
    const double* columns = (const double*)params.data;
    const size_t storage = size ? (size_t)size : 1;
    n4m_filter_leverage_handle_t** leverage = (n4m_filter_leverage_handle_t**)R_alloc(storage, sizeof(*leverage));
    n4m_filter_quality_handle_t** quality = (n4m_filter_quality_handle_t**)R_alloc(storage, sizeof(*quality));
    for (int i = 0; i < size; ++i) {
        leverage[i] = NULL;
        quality[i] = NULL;
    }
    uint8_t* keep = (uint8_t*)R_alloc(check.rows ? (size_t)check.rows : 1, sizeof(*keep));
    SEXP mask = PROTECT(Rf_allocVector(LGLSXP, check.rows));
    n4m_filter_stats_t stats;
    n4m_filter_composite_handle_t* composite = NULL;
    n4m_status_t status = n4m_outlier_detection_composite_create(&composite, policy);
    for (int i = 0; status == N4M_OK && i < size; ++i) {
        const double* p = columns + 9 * (size_t)i;
        if (p[0] == 0) {
            if (!(p[5] >= INT32_MIN && p[5] <= INT32_MAX)) {
                status = N4M_ERR_INVALID_ARGUMENT;
                break;
            }
            status = n4m_outlier_detection_high_leverage_create(&leverage[i], p[1] == 1,
                p[2], p[3] != 0, p[4], (int32_t)p[5], p[6] != 0);
            if (status == N4M_OK) status = n4m_outlier_detection_high_leverage_fit(leverage[i], fit);
            if (status == N4M_OK) status = n4m_outlier_detection_composite_add_leverage(composite, leverage[i]);
        } else {
            status = n4m_outlier_detection_spectral_quality_create(&quality[i], p[1], p[2], p[3],
                p[4] != 0, p[5], p[6] != 0, p[7], p[8] != 0);
            if (status == N4M_OK) status = n4m_outlier_detection_composite_add_quality(composite, quality[i]);
        }
    }
    if (status == N4M_OK) status = n4m_outlier_detection_composite_apply(composite, check, keep, &stats);
    if (composite) n4m_outlier_detection_composite_destroy(composite);
    for (int i = 0; i < size; ++i) {
        if (leverage[i]) n4m_outlier_detection_high_leverage_destroy(leverage[i]);
        if (quality[i]) n4m_outlier_detection_spectral_quality_destroy(quality[i]);
    }
    if (status != N4M_OK) Rf_error("Composite filter: %s", n4m_status_to_string(status));
    for (int64_t i = 0; i < check.rows; ++i) LOGICAL(mask)[i] = keep[i] != 0;
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 5));
    SET_VECTOR_ELT(result, 0, mask);
    SET_VECTOR_ELT(result, 1, Rf_ScalarReal((double)stats.n_samples));
    SET_VECTOR_ELT(result, 2, Rf_ScalarReal((double)stats.n_kept));
    SET_VECTOR_ELT(result, 3, Rf_ScalarReal((double)stats.n_excluded));
    SET_VECTOR_ELT(result, 4, Rf_ScalarReal(stats.exclusion_rate));
    const char* names[] = {"keep", "n_samples", "n_kept", "n_excluded", "exclusion_rate"};
    SEXP labels = PROTECT(Rf_allocVector(STRSXP, 5));
    for (int i = 0; i < 5; ++i) SET_STRING_ELT(labels, i, Rf_mkChar(names[i]));
    Rf_setAttrib(result, R_NamesSymbol, labels);
    UNPROTECT(3);
    return result;
}
