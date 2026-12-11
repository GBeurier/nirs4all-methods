// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#define R_NO_REMAP
#include <Rinternals.h>
#include <limits.h>
#include <string.h>
#include "bridge.h"

static SEXP matrix(StackMatrix view) {
    if (view.rows > INT_MAX || view.columns > INT_MAX) Rf_error("Unsupported matrix dimensions");
    SEXP result = PROTECT(Rf_allocMatrix(REALSXP, (int)view.rows, (int)view.columns));
    for (size_t column = 0; column < view.columns; ++column)
        for (size_t row = 0; row < view.rows; ++row)
            REAL(result)[column * view.rows + row] = view.data[row * view.columns + column];
    UNPROTECT(1);
    return result;
}

static int invoke(void* user, int operation, const unsigned char* text, size_t length,
                  StackMatrix x, StackMatrix y, StackMatrix q, double* output, size_t count) {
    if (length > INT_MAX) return 1;
    SEXP op = PROTECT(Rf_ScalarInteger(operation));
    SEXP recipe = PROTECT(Rf_ScalarString(Rf_mkCharLenCE((const char*)text, (int)length, CE_UTF8)));
    SEXP train = PROTECT(matrix(x));
    SEXP response = PROTECT(matrix(y));
    SEXP query = PROTECT(matrix(q));
    SEXP call = PROTECT(Rf_lang6((SEXP)user, op, recipe, train, response, query));
    int status = 0;
    SEXP result = R_tryEval(call, R_GlobalEnv, &status);
    if (!status && TYPEOF(result) == REALSXP && (size_t)XLENGTH(result) == count) {
        memcpy(output, REAL(result), count * sizeof(double));
    } else {
        status = 1;
    }
    UNPROTECT(6);
    return status;
}

SEXP n4a_r_execute_nested_stack(SEXP source, SEXP controller, SEXP sdk) {
    if (TYPEOF(source) != STRSXP || XLENGTH(source) != 1 || STRING_ELT(source, 0) == NA_STRING ||
        !Rf_isFunction(controller)) Rf_error("Expected recipe text and an R controller");
    const char* text = CHAR(STRING_ELT(source, 0));
    StackReply result = n4a_stack_run((const unsigned char*)text, strlen(text), invoke, (void*)controller, Rf_asLogical(sdk));
    if (result.length > INT_MAX) { n4a_stack_reply_free(result); Rf_error("Nested stack response exceeds R text capacity"); }
    SEXP value = PROTECT(Rf_ScalarString(Rf_mkCharLenCE((const char*)result.bytes, (int)result.length, CE_UTF8)));
    n4a_stack_reply_free(result);
    UNPROTECT(1);
    return value;
}
