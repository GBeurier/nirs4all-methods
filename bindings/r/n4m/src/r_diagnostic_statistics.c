/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>

#include <math.h>
#include <stdio.h>

#include "n4m/n4m.h"

static void finish(n4m_context_t* ctx, n4m_status_t status) {
    char message[1024];
    if (status != N4M_OK) {
        const char* detail = ctx ? n4m_context_last_error(ctx) : NULL;
        snprintf(message, sizeof(message), "%s: %s", n4m_status_to_string(status),
                 detail ? detail : "");
    }
    if (ctx) n4m_context_destroy(ctx);
    if (status != N4M_OK) Rf_error("%s", message);
}

static SEXP adjusted_p_values(SEXP p_values,
                              n4m_status_t (*adjust)(n4m_context_t*, const double*,
                                                    int64_t, double*)) {
    const R_xlen_t size = XLENGTH(p_values);
    if (TYPEOF(p_values) != REALSXP || size == 0) Rf_error("Expected nonempty p-values");
    SEXP result = PROTECT(Rf_allocVector(REALSXP, size));
    const double* input = REAL(p_values);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) status = adjust(ctx, input, size, REAL(result));
    finish(ctx, status);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_holm_adjust(SEXP p_values) {
    return adjusted_p_values(p_values, n4m_preflight_holm_adjust);
}

SEXP r_n4m_bh_adjust(SEXP p_values) {
    return adjusted_p_values(p_values, n4m_stats_bh_adjust);
}

static int64_t* label_data(SEXP labels) {
    const R_xlen_t size = XLENGTH(labels);
    if (TYPEOF(labels) != REALSXP) Rf_error("Expected numeric labels");
    int64_t* data = (int64_t*)R_alloc(size ? (size_t)size : 1, sizeof(*data));
    const double* input = REAL(labels);
    for (R_xlen_t i = 0; i < size; ++i) {
        const double value = input[i];
        if (!R_FINITE(value) || fabs(value) > 0x1p53 || value != trunc(value))
            Rf_error("Labels must be finite integers in [-2^53, 2^53]");
        data[i] = (int64_t)value;
    }
    return data;
}

SEXP r_n4m_adjusted_rand_index(SEXP labels_a, SEXP labels_b) {
    const R_xlen_t size = XLENGTH(labels_a);
    if (XLENGTH(labels_b) != size) Rf_error("Label vectors must have equal length");
    const int64_t* a = label_data(labels_a);
    const int64_t* b = label_data(labels_b);
    double result;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) status = n4m_preflight_adjusted_rand_index(ctx, a, b, size, &result);
    finish(ctx, status);
    return Rf_ScalarReal(result);
}
