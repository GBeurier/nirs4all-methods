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
