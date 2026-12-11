// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
/* Translate an in-process R callback to the Core owner's staged selection API. */
#define R_NO_REMAP
#include <Rinternals.h>
#include <limits.h>
#include <string.h>
#include "dag_ml.h"

typedef struct {
    SEXP function;
    SEXP reply;
    int protected_reply;
} Controller;

static DagMlStatusCode invoke(void *opaque, DagMlBytesView input, DagMlBytesView *output) {
    Controller *controller = opaque;
    if (input.len > INT_MAX) return DAG_ML_STATUS_VALIDATION_ERROR;
    SEXP task = PROTECT(Rf_ScalarString(Rf_mkCharLenCE((const char *)input.ptr, (int)input.len, CE_UTF8)));
    SEXP call = PROTECT(Rf_lang2(controller->function, task));
    int error = 0;
    SEXP reply = R_tryEval(call, R_GlobalEnv, &error);
    if (!error && TYPEOF(reply) == STRSXP && XLENGTH(reply) == 1 && STRING_ELT(reply, 0) != NA_STRING) {
        R_PreserveObject(reply);
        if (controller->protected_reply) R_ReleaseObject(controller->reply);
        controller->reply = reply;
        controller->protected_reply = 1;
        output->ptr = (const uint8_t *)CHAR(STRING_ELT(reply, 0));
        output->len = strlen((const char *)output->ptr);
    } else {
        error = 1;
    }
    UNPROTECT(2);
    return error ? DAG_ML_STATUS_VALIDATION_ERROR : DAG_ML_STATUS_OK;
}

SEXP n4a_r_execute_staged_selection(SEXP recipe, SEXP controller) {
    if (TYPEOF(recipe) != STRSXP || XLENGTH(recipe) != 1 || STRING_ELT(recipe, 0) == NA_STRING ||
        !Rf_isFunction(controller)) Rf_error("Expected recipe text and an R controller");
    const char *text = CHAR(STRING_ELT(recipe, 0));
    DagMlBytesView input = { (const uint8_t *)text, strlen(text) };
    DagMlOwnedBytes output = {0};
    DagMlString error = {0};
    Controller state = { controller, R_NilValue, 0 };
    DagMlStatusCode status = dagml_execute_staged_selection_json(input, invoke, &state, &output, &error);
    if (state.protected_reply) R_ReleaseObject(state.reply);
    if (status != DAG_ML_STATUS_OK || output.len > INT_MAX) {
        char message[1024] = "Staged selection was refused";
        if (error.ptr) snprintf(message, sizeof(message), "%.*s", (int)(error.len < 1000 ? error.len : 1000), error.ptr);
        dagml_string_free(error);
        dagml_owned_bytes_free(output);
        Rf_error("%s", message);
    }
    SEXP result = PROTECT(Rf_ScalarString(Rf_mkCharLenCE((const char *)output.ptr, (int)output.len, CE_UTF8)));
    dagml_owned_bytes_free(output);
    UNPROTECT(1);
    return result;
}
