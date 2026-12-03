/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>

#include "n4m/ranking.h"

SEXP r_n4m_paired_relative_gain(SEXP baseline, SEXP candidate, SEXP present, SEXP variances) {
    R_xlen_t n = XLENGTH(baseline);
    if (TYPEOF(baseline) != REALSXP || TYPEOF(candidate) != REALSXP
        || TYPEOF(present) != RAWSXP || n == 0 || XLENGTH(candidate) != n
        || XLENGTH(present) != n
        || (variances != R_NilValue && (TYPEOF(variances) != REALSXP || XLENGTH(variances) != n))) {
        Rf_error("Losses, mask and optional variances must have matching nonempty lengths");
    }
    SEXP result = PROTECT(Rf_allocVector(REALSXP, 8));
    n4m_status_t status = n4m_ranking_relative_gain_v1(
        REAL(baseline), REAL(candidate), RAW(present),
        variances == R_NilValue ? NULL : REAL(variances), n, REAL(result), 8);
    if (status != N4M_OK)
        Rf_error("Paired relative gain: %s", n4m_status_to_string(status));
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_rank_scores(SEXP scores, SEXP present, SEXP method, SEXP higher) {
    if (TYPEOF(scores) != REALSXP || !Rf_isMatrix(scores) || TYPEOF(present) != RAWSXP ||
        XLENGTH(scores) == 0 || XLENGTH(present) != XLENGTH(scores) ||
        TYPEOF(method) != INTSXP || XLENGTH(method) != 1 ||
        TYPEOF(higher) != LGLSXP || XLENGTH(higher) != 1) {
        Rf_error("Expected a nonempty score matrix, matching byte mask and scalar ranking options");
    }
    const int* shape = INTEGER(Rf_getAttrib(scores, R_DimSymbol));
    const int64_t rows = shape[0], cols = shape[1];
    const n4m_matrix_view_t view = {REAL(scores), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    n4m_ranking_options_v1_t options;
    n4m_status_t status = n4m_ranking_options_init_v1(&options);
    if (status != N4M_OK)
        Rf_error("Ranking options: %s", n4m_status_to_string(status));
    options.method = INTEGER(method)[0];
    options.higher_is_better = LOGICAL(higher)[0];
    SEXP candidates = PROTECT(Rf_allocVector(REALSXP, cols * 10));
    SEXP summary = PROTECT(Rf_allocVector(REALSXP, 9));
    status = n4m_ranking_compute_v1(&view, RAW(present), &options, REAL(candidates), cols * 10,
                                    REAL(summary), 9);
    if (status != N4M_OK)
        Rf_error("Ranking: %s", n4m_status_to_string(status));
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(result, 0, candidates);
    SET_VECTOR_ELT(result, 1, summary);
    UNPROTECT(3);
    return result;
}
