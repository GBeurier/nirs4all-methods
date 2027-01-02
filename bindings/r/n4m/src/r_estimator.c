/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * R .Call gateway for the generic estimator roles and procedures
 * (n4m/estimator.h).
 *
 * Translation only: R matrices are passed as column-major views (no copy),
 * named R parameter lists are set through the typed n4m_params_* setters
 * using the native manifest's parameter types, and fitted state crosses
 * into R as N4ME bytes kept next to the external pointer so saveRDS/readRDS
 * rehydrate without refitting.
 */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Visibility.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "n4m/n4m.h"

attribute_hidden int r_snv_parameters(SEXP values, const char** bad);

static void r_est_finalize(SEXP ptr) {
    n4m_estimator_t* est = (n4m_estimator_t*)R_ExternalPtrAddr(ptr);
    if (est != NULL) {
        n4m_estimator_destroy(est);
        R_ClearExternalPtr(ptr);
    }
}

static SEXP r_est_wrap(n4m_estimator_t* est) {
    SEXP ptr = PROTECT(R_MakeExternalPtr(est, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_est_finalize, TRUE);
    UNPROTECT(1);
    return ptr;
}

static n4m_estimator_t* r_est_get(SEXP ptr) {
    if (TYPEOF(ptr) != EXTPTRSXP || R_ExternalPtrAddr(ptr) == NULL) {
        Rf_error("n4m estimator pointer is not alive; rehydrate it from its N4ME bytes");
    }
    return (n4m_estimator_t*)R_ExternalPtrAddr(ptr);
}

/* Copies the context message, releases what the caller registered, then
 * raises the R error (longjmp skips normal cleanup). */
static void r_est_fail(const char* where, n4m_status_t st, n4m_context_t* ctx,
                       n4m_params_t* params, n4m_estimator_t* est) {
    char buf[1024];
    buf[0] = '\0';
    if (ctx != NULL) {
        const char* msg = n4m_context_last_error(ctx);
        if (msg != NULL) {
            strncpy(buf, msg, sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
        }
        n4m_context_destroy(ctx);
    }
    if (params != NULL) n4m_params_destroy(params);
    if (est != NULL) n4m_estimator_destroy(est);
    if (buf[0] != '\0') {
        Rf_error("%s: %s (%s)", where, n4m_status_to_string(st), buf);
    }
    Rf_error("%s: %s", where, n4m_status_to_string(st));
}

static n4m_context_t* r_est_context(void) {
    n4m_context_t* ctx = NULL;
    if (n4m_context_create(&ctx) != N4M_OK) Rf_error("n4m_context_create failed");
    return ctx;
}

static n4m_matrix_view_t r_est_view(SEXP m, const char* name) {
    if (!Rf_isReal(m) || !Rf_isMatrix(m)) Rf_error("%s must be a double matrix", name);
    n4m_matrix_view_t v;
    memset(&v, 0, sizeof(v));
    n4m_matrix_view_init_colmajor(&v, REAL(m), Rf_nrows(m), Rf_ncols(m), N4M_DTYPE_F64);
    return v;
}

/* A finite whole number representable as int64 (R integers arrive as doubles). */
/* A finite whole number within int64 (2^63 is exact in double). */
static int r_est_whole(double d) {
    return R_FINITE(d) && d >= -9223372036854775808.0 && d < 9223372036854775808.0 &&
           d == floor(d);
}

/* Strict R storage of one value for a manifest parameter type: numbers are
 * integer or double vectors (no logical, string or list, no NA integer),
 * booleans one non-NA logical, enums one non-NA string. */
static int r_est_strict_value(int32_t type, SEXP v) {
    const int number = (TYPEOF(v) == INTSXP && !Rf_isFactor(v)) || TYPEOF(v) == REALSXP;
    if (number && TYPEOF(v) == INTSXP) {
        for (R_xlen_t k = 0; k < XLENGTH(v); ++k)
            if (INTEGER(v)[k] == NA_INTEGER) return 0;
    }
    switch (type) {
        case N4M_METHOD_PARAM_INT:
        case N4M_METHOD_PARAM_DOUBLE:
        case N4M_METHOD_PARAM_INT_ARRAY:
        case N4M_METHOD_PARAM_DOUBLE_ARRAY:
            return number;
        case N4M_METHOD_PARAM_BOOL:
            return TYPEOF(v) == LGLSXP && XLENGTH(v) == 1 && LOGICAL(v)[0] != NA_LOGICAL;
        case N4M_METHOD_PARAM_STRING:
        case N4M_METHOD_PARAM_ENUM:
            return TYPEOF(v) == STRSXP && XLENGTH(v) == 1 && STRING_ELT(v, 0) != NA_STRING;
        default:
            return 0;
    }
}

/* Sets each element of a named list with the manifest type of that name.
 * With `strict`, each value must also have the R storage of its type
 * (r_est_strict_value) instead of being coerced. */
static n4m_status_t r_est_set_params(n4m_params_t* params, int32_t index, SEXP values,
                                     const char** bad, int strict) {
    SEXP names = Rf_getAttrib(values, R_NamesSymbol);
    n4m_method_info_v1_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    n4m_status_t st = n4m_method_info_v1(index, &info);
    if (st != N4M_OK) return st;
    if (strcmp(info.method_id, "preprocessing.scatter.snv") == 0 && !r_snv_parameters(values, bad))
        return N4M_ERR_INVALID_ARGUMENT;
    for (R_xlen_t i = 0; i < XLENGTH(values); ++i) {
        const char* name = CHAR(STRING_ELT(names, i));
        SEXP v = VECTOR_ELT(values, i);
        *bad = name;
        n4m_param_info_v1_t pi;
        int32_t p = 0;
        for (; p < info.n_params; ++p) {
            memset(&pi, 0, sizeof(pi));
            pi.struct_size = sizeof(pi);
            if (n4m_method_param_info_v1(index, p, &pi) == N4M_OK && strcmp(pi.name, name) == 0) {
                break;
            }
        }
        if (p == info.n_params) return N4M_ERR_INVALID_ARGUMENT;
        /* A scalar parameter takes exactly one value; nothing is recycled
         * or truncated. */
        const int array = pi.type == N4M_METHOD_PARAM_INT_ARRAY ||
                          pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY;
        if (!array && XLENGTH(v) != 1) return N4M_ERR_INVALID_ARGUMENT;
        if (strict && !r_est_strict_value(pi.type, v)) return N4M_ERR_INVALID_ARGUMENT;
        switch (pi.type) {
            case N4M_METHOD_PARAM_INT: {
                const double d = Rf_asReal(v);
                if (!r_est_whole(d)) return N4M_ERR_INVALID_ARGUMENT;
                st = n4m_params_set_int(params, name, (int64_t)d);
                break;
            }
            case N4M_METHOD_PARAM_DOUBLE:
                st = n4m_params_set_double(params, name, Rf_asReal(v));
                break;
            case N4M_METHOD_PARAM_BOOL:
                if (Rf_asLogical(v) == NA_LOGICAL) return N4M_ERR_INVALID_ARGUMENT;
                st = n4m_params_set_bool(params, name, Rf_asLogical(v) == TRUE ? 1 : 0);
                break;
            case N4M_METHOD_PARAM_STRING:
                if (!r_est_strict_value(pi.type, v)) return N4M_ERR_INVALID_ARGUMENT;
                st = n4m_params_set_string(params, name, Rf_translateCharUTF8(STRING_ELT(v, 0)));
                break;
            case N4M_METHOD_PARAM_ENUM:
                if (!Rf_isString(v)) return N4M_ERR_INVALID_ARGUMENT;
                st = n4m_params_set_enum(params, name, CHAR(STRING_ELT(v, 0)));
                break;
            case N4M_METHOD_PARAM_INT_ARRAY: {
                SEXP d = PROTECT(Rf_coerceVector(v, REALSXP));
                int64_t* buf = (int64_t*)R_alloc((size_t)XLENGTH(d), sizeof(int64_t));
                for (R_xlen_t k = 0; k < XLENGTH(d); ++k) {
                    if (!r_est_whole(REAL(d)[k])) {
                        UNPROTECT(1);
                        return N4M_ERR_INVALID_ARGUMENT;
                    }
                    buf[k] = (int64_t)REAL(d)[k];
                }
                st = n4m_params_set_int_array(params, name, buf, (int64_t)XLENGTH(d));
                UNPROTECT(1);
                break;
            }
            case N4M_METHOD_PARAM_DOUBLE_ARRAY: {
                SEXP d = PROTECT(Rf_coerceVector(v, REALSXP));
                st = n4m_params_set_double_array(params, name, REAL(d), (int64_t)XLENGTH(d));
                UNPROTECT(1);
                break;
            }
            default:
                st = N4M_ERR_INVALID_ARGUMENT;
        }
        if (st != N4M_OK) return st;
    }
    return N4M_OK;
}

static int64_t* r_est_int64(SEXP v, const char* name) {
    if (Rf_isNull(v)) return NULL;
    if (TYPEOF(v) == STRSXP) {
        int64_t* out = (int64_t*)R_alloc((size_t)XLENGTH(v), sizeof(int64_t));
        for (R_xlen_t k = 0; k < XLENGTH(v); ++k) {
            SEXP entry = STRING_ELT(v, k);
            if (entry == NA_STRING) Rf_error("%s must contain signed decimal integers", name);
            const char* text = CHAR(entry);
            const char* digits = *text == '-' ? text + 1 : text;
            char* end = NULL;
            errno = 0;
            const intmax_t value = strtoimax(text, &end, 10);
            if (*digits < '0' || *digits > '9' || *end != '\0' || errno == ERANGE ||
                value < INT64_MIN || value > INT64_MAX) {
                Rf_error("%s must contain signed decimal integers in the int64 range", name);
            }
            out[k] = (int64_t)value;
        }
        return out;
    }
    SEXP d = PROTECT(Rf_coerceVector(v, REALSXP));
    int64_t* out = (int64_t*)R_alloc((size_t)XLENGTH(d), sizeof(int64_t));
    for (R_xlen_t k = 0; k < XLENGTH(d); ++k) {
        if (!r_est_whole(REAL(d)[k])) {
            Rf_error("%s must contain finite integers", name);
        }
        out[k] = (int64_t)REAL(d)[k];
    }
    UNPROTECT(1);
    return out;
}

static double* r_est_double(SEXP v) {
    SEXP d = PROTECT(Rf_coerceVector(v, REALSXP));
    double* out = (double*)R_alloc((size_t)XLENGTH(d), sizeof(double));
    memcpy(out, REAL(d), (size_t)XLENGTH(d) * sizeof(double));
    UNPROTECT(1);
    return out;
}

/* Fit / procedure inputs over R objects. `inputs` is a named list among
 * labels, sample_weight, groups, feature_groups, blocks, axis, X_target,
 * fold_ids, external_parameter, draws (R 1-based ids are not used: class labels, groups and fold ids are
 * opaque integers, feature groups are labels, blocks are sizes; draws is a
 * list of numeric records, one per random call, concatenated here). */
typedef struct {
    n4m_fit_inputs_v1_t in;
    n4m_matrix_view_t X, Y, T;
} r_est_inputs_t;

static void r_est_inputs(r_est_inputs_t* s, SEXP X, SEXP y, SEXP inputs) {
    memset(s, 0, sizeof(*s));
    s->in.struct_size = sizeof(s->in);
    if (!Rf_isNull(X)) {
        s->X = r_est_view(X, "X");
        s->in.X = &s->X;
    }
    if (!Rf_isNull(y)) {
        s->Y = r_est_view(y, "y");
        s->in.Y = &s->Y;
    }
    SEXP names = Rf_getAttrib(inputs, R_NamesSymbol);
    for (R_xlen_t i = 0; i < XLENGTH(inputs); ++i) {
        const char* name = CHAR(STRING_ELT(names, i));
        SEXP v = VECTOR_ELT(inputs, i);
        int64_t n = (int64_t)XLENGTH(v);
        if (strcmp(name, "named") == 0) {
            n4m_named_input_v1_t* items = (n4m_named_input_v1_t*)R_alloc((size_t)n, sizeof(*items));
            s->in.named = items;
            s->in.n_named = n;
            for (int64_t j = 0; j < n; ++j) {
                SEXP entry = VECTOR_ELT(v, j);
                SEXP m = VECTOR_ELT(entry, 2);
                n4m_named_input_v1_t* item = items + j;
                item->struct_size = sizeof(*item);
                item->kind = Rf_asInteger(VECTOR_ELT(entry, 0));
                item->name = Rf_translateCharUTF8(STRING_ELT(VECTOR_ELT(entry, 1), 0));
                n4m_matrix_view_t* view = (n4m_matrix_view_t*)R_alloc(1, sizeof(*view));
                *view = r_est_view(m, item->name);
                if (item->kind == N4M_NAMED_FACTOR) {
                    view->data = (void*)r_est_int64(m, item->name);
                    view->dtype = N4M_DTYPE_I64;
                }
                item->matrix = view;
                for (int axis = 0; axis < 2; ++axis) {
                    SEXP ids = VECTOR_ELT(entry, 3 + axis);
                    int64_t count = XLENGTH(ids);
                    const char** text = (const char**)R_alloc((size_t)count, sizeof(*text));
                    for (int64_t k = 0; k < count; ++k) {
                        if (STRING_ELT(ids, k) == NA_STRING) Rf_error("missing id");
                        text[k] = Rf_translateCharUTF8(STRING_ELT(ids, k));
                    }
                    if (axis) { item->column_ids = text; item->n_column_ids = count; }
                    else { item->row_ids = text; item->n_row_ids = count; }
                }
            }
        } else if (strcmp(name, "labels") == 0) {
            s->in.labels = r_est_int64(v, name);
            s->in.n_labels = n;
        } else if (strcmp(name, "sample_weight") == 0) {
            s->in.sample_weight = r_est_double(v);
            s->in.n_sample_weight = n;
        } else if (strcmp(name, "external_parameter") == 0) {
            s->in.external_parameter = r_est_double(v);
            s->in.n_external_parameter = n;
        } else if (strcmp(name, "draws") == 0) {
            if (TYPEOF(v) != VECSXP) Rf_error("draws must be a list of numeric vectors");
            int64_t* lengths = (int64_t*)R_alloc((size_t)n + 1, sizeof(int64_t));
            int64_t total = 0;
            for (R_xlen_t k = 0; k < XLENGTH(v); ++k) {
                lengths[k] = (int64_t)XLENGTH(VECTOR_ELT(v, k));
                total += lengths[k];
            }
            double* values = (double*)R_alloc((size_t)total + 1, sizeof(double));
            int64_t at = 0;
            for (R_xlen_t k = 0; k < XLENGTH(v); ++k) {
                SEXP record = PROTECT(Rf_coerceVector(VECTOR_ELT(v, k), REALSXP));
                if (XLENGTH(record) > 0) {
                    memcpy(values + at, REAL(record), (size_t)XLENGTH(record) * sizeof(double));
                }
                at += (int64_t)XLENGTH(record);
                UNPROTECT(1);
            }
            s->in.draws = values;
            s->in.n_draws = total;
            s->in.draw_lengths = lengths;
            s->in.n_draw_calls = n;
        } else if (strcmp(name, "axis") == 0) {
            s->in.axis = r_est_double(v);
            s->in.n_axis = n;
        } else if (strcmp(name, "groups") == 0) {
            s->in.groups = r_est_int64(v, name);
            s->in.n_groups = n;
        } else if (strcmp(name, "feature_groups") == 0) {
            s->in.feature_groups = r_est_int64(v, name);
            s->in.n_feature_groups = n;
        } else if (strcmp(name, "blocks") == 0) {
            s->in.block_sizes = r_est_int64(v, name);
            s->in.n_blocks = n;
        } else if (strcmp(name, "fold_ids") == 0) {
            s->in.fold_ids = r_est_int64(v, name);
            s->in.n_fold_ids = n;
        } else if (strcmp(name, "X_target") == 0) {
            s->T = r_est_view(v, "X_target");
            s->in.X_target = &s->T;
        } else {
            Rf_error("unknown fit input '%s'", name);
        }
    }
}

/* Validated native parameters of method `index` from a named R list. */
static n4m_params_t* r_est_params(n4m_context_t* ctx, int32_t index, SEXP values,
                                  const char* id, int strict) {
    n4m_params_t* params = NULL;
    n4m_status_t st = n4m_params_create(ctx, index, &params);
    if (st != N4M_OK) r_est_fail("n4m_params_create", st, ctx, NULL, NULL);
    const char* bad = "";
    st = r_est_set_params(params, index, values, &bad, strict);
    if (st != N4M_OK) {
        n4m_context_destroy(ctx);
        n4m_params_destroy(params);
        Rf_error("invalid value for parameter '%s' of %s", bad, id);
    }
    return params;
}

static int32_t r_est_find(SEXP method_id, const char** id) {
    *id = CHAR(STRING_ELT(method_id, 0));
    int32_t index = -1;
    if (n4m_method_find(*id, &index) != N4M_OK) Rf_error("unknown n4m method '%s'", *id);
    return index;
}

/* fit(method_id, params, X, y, inputs) -> external pointer. */
SEXP r_n4m_estimator_fit(SEXP method_id, SEXP values, SEXP X, SEXP y, SEXP inputs) {
    const char* id = NULL;
    const int32_t index = r_est_find(method_id, &id);
    r_est_inputs_t s;
    r_est_inputs(&s, X, y, inputs);
    n4m_context_t* ctx = r_est_context();
    n4m_params_t* params = r_est_params(ctx, index, values, id, 0);
    n4m_estimator_t* est = NULL;
    n4m_status_t st = n4m_estimator_create(ctx, id, params, &est);
    if (st != N4M_OK) r_est_fail("n4m_estimator_create", st, ctx, params, NULL);
    n4m_params_destroy(params);
    st = n4m_estimator_fit(ctx, est, &s.in);
    if (st != N4M_OK) r_est_fail("n4m_estimator_fit", st, ctx, NULL, est);
    n4m_context_destroy(ctx);
    return r_est_wrap(est);
}

/* One named result entry as an R value (matrices column-major). */
static SEXP r_est_entry(const n4m_method_result_t* res, const char* name, int32_t kind) {
    SEXP out = R_NilValue;
    if (kind == N4M_RESULT_DOUBLE_MATRIX) {
        const double* d = NULL;
        int64_t rows = 0, cols = 0;
        n4m_method_result_get_double_matrix(res, name, &d, &rows, &cols);
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = 0; j < cols; ++j) REAL(out)[j * rows + i] = d[i * cols + j];
        }
    } else if (kind == N4M_RESULT_INT_VECTOR) {
        const int32_t* d = NULL;
        int32_t n = 0;
        n4m_method_result_get_int_vector(res, name, &d, &n);
        out = PROTECT(Rf_allocVector(REALSXP, n));
        for (int32_t k = 0; k < n; ++k) REAL(out)[k] = (double)d[k];
    } else if (kind == N4M_RESULT_INT64_VECTOR) {
        const int64_t* d = NULL;
        int64_t n = 0;
        n4m_method_result_get_int64_vector(res, name, &d, &n);
        out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
        for (int64_t k = 0; k < n; ++k) REAL(out)[k] = (double)d[k];
    } else if (kind == N4M_RESULT_STRING_VECTOR) {
        int64_t n = 0;
        n4m_status_t st = n4m_method_result_get_string_vector_size(res, name, &n);
        if (st != N4M_OK) r_est_fail(name, st, NULL, NULL, NULL);
        if (n > R_XLEN_T_MAX) Rf_error("String vector '%s' exceeds R's length limit", name);
        out = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n));
        for (int64_t i = 0; i < n; ++i) {
            const char* text = NULL;
            int64_t bytes = 0;
            st = n4m_method_result_get_string_vector_entry(res, name, i, &text, &bytes);
            if (st != N4M_OK) r_est_fail(name, st, NULL, NULL, NULL);
            if (bytes > INT_MAX) Rf_error("String in '%s' exceeds R's byte limit", name);
            SET_STRING_ELT(out, (R_xlen_t)i, Rf_mkCharLenCE(text, (int)bytes, CE_UTF8));
        }
    } else if (kind == N4M_RESULT_SCALAR) {
        double v = 0.0;
        n4m_method_result_get_scalar(res, name, &v);
        out = PROTECT(Rf_ScalarReal(v));
    } else {
        Rf_error("Unknown native result kind %d for '%s'", kind, name);
    }
    UNPROTECT(1);
    return out;
}

static SEXP r_est_int64_vector(const int64_t* d, int64_t n) {
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    for (int64_t k = 0; k < n; ++k) REAL(out)[k] = (double)d[k];
    UNPROTECT(1);
    return out;
}

/* procedure(method_id, params, X, y, inputs) -> named list of the result
 * entries; a splitter result adds `.folds`, a list of (train, test) 0-based
 * row indices. */
SEXP r_n4m_procedure_run(SEXP method_id, SEXP values, SEXP X, SEXP y, SEXP inputs) {
    const char* id = NULL;
    const int32_t index = r_est_find(method_id, &id);
    r_est_inputs_t s;
    r_est_inputs(&s, X, y, inputs);
    n4m_context_t* ctx = r_est_context();
    n4m_params_t* params = r_est_params(ctx, index, values, id, 0);
    n4m_method_result_t* res = NULL;
    n4m_status_t st = n4m_procedure_run(ctx, index, params, &s.in, &res);
    if (st != N4M_OK) r_est_fail("n4m_procedure_run", st, ctx, params, NULL);
    n4m_params_destroy(params);
    n4m_context_destroy(ctx);

    int32_t count = 0;
    n4m_method_result_entry_count(res, &count);
    int32_t n_folds = 0;
    const int has_folds = n4m_method_result_get_n_folds(res, &n_folds) == N4M_OK;
    const int32_t n = count + (has_folds ? 1 : 0);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, n));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, n));
    for (int32_t i = 0; i < count; ++i) {
        const char* name = NULL;
        int32_t kind = 0;
        n4m_method_result_entry(res, i, &name, &kind);
        SET_STRING_ELT(names, i, Rf_mkChar(name));
        SET_VECTOR_ELT(out, i, r_est_entry(res, name, kind));
    }
    if (has_folds) {
        SEXP folds = PROTECT(Rf_allocVector(VECSXP, n_folds));
        for (int32_t f = 0; f < n_folds; ++f) {
            const int64_t *train = NULL, *test = NULL;
            int64_t n_train = 0, n_test = 0;
            n4m_method_result_get_fold(res, f, &train, &n_train, &test, &n_test);
            SEXP fold = PROTECT(Rf_allocVector(VECSXP, 2));
            SET_VECTOR_ELT(fold, 0, r_est_int64_vector(train, n_train));
            SET_VECTOR_ELT(fold, 1, r_est_int64_vector(test, n_test));
            SET_VECTOR_ELT(folds, f, fold);
            UNPROTECT(1);
        }
        SET_STRING_ELT(names, count, Rf_mkChar(".folds"));
        SET_VECTOR_ELT(out, count, folds);
        UNPROTECT(1);
    }
    n4m_method_result_destroy(res);
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(2);
    return out;
}

/* ---- typed procedure results ------------------------------------------ */

/* The result is owned by an external pointer while R values are built, so an
 * R error (allocation, refusal) never leaks it. */
static void r_est_result_finalize(SEXP ptr) {
    n4m_method_result_t* res = (n4m_method_result_t*)R_ExternalPtrAddr(ptr);
    if (res != NULL) {
        n4m_method_result_destroy(res);
        R_ClearExternalPtr(ptr);
    }
}

/* Native result kind labels, indexed by N4M_RESULT_*. */
static const char* const r_est_kind_labels[] = {"double_matrix", "int_vector", "int64_vector",
                                                "scalar", "string_vector"};

static void r_est_entry_check(n4m_status_t st, const char* name) {
    if (st != N4M_OK) Rf_error("procedure result entry '%s': %s", name, n4m_status_to_string(st));
}

/* One entry value in the R type of its native kind, or an R error; nothing is
 * rounded or widened. double_matrix: a double matrix with the native rows and
 * columns (zero-extent included); int_vector: an integer vector (int32 minimum
 * is NA_integer_ in R and is refused); int64_vector: the exact decimal text of
 * each int64 (R has no int64 type); scalar: one double without dim;
 * string_vector: UTF-8 strings. */
static SEXP r_est_typed_value(const n4m_method_result_t* res, const char* name, int32_t kind) {
    SEXP out = R_NilValue;
    if (kind == N4M_RESULT_DOUBLE_MATRIX) {
        const double* d = NULL;
        int64_t rows = 0, cols = 0;
        r_est_entry_check(n4m_method_result_get_double_matrix(res, name, &d, &rows, &cols), name);
        if (rows < 0 || cols < 0 || rows > INT_MAX || cols > INT_MAX || (rows && cols && d == NULL))
            Rf_error("procedure result matrix '%s' has no R matrix shape", name);
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        double* o = REAL(out);
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < cols; ++j) o[(R_xlen_t)(j * rows + i)] = d[i * cols + j];
    } else if (kind == N4M_RESULT_INT_VECTOR) {
        const int32_t* d = NULL;
        int32_t n = 0;
        r_est_entry_check(n4m_method_result_get_int_vector(res, name, &d, &n), name);
        if (n < 0 || (n && d == NULL)) Rf_error("procedure result vector '%s' is invalid", name);
        out = PROTECT(Rf_allocVector(INTSXP, n));
        for (int32_t k = 0; k < n; ++k) {
            if (d[k] == NA_INTEGER)
                Rf_error("int32 entry '%s' holds -2147483648, which R reads as NA", name);
            INTEGER(out)[k] = d[k];
        }
    } else if (kind == N4M_RESULT_INT64_VECTOR) {
        const int64_t* d = NULL;
        int64_t n = 0;
        r_est_entry_check(n4m_method_result_get_int64_vector(res, name, &d, &n), name);
        if (n < 0 || n > R_XLEN_T_MAX || (n && d == NULL))
            Rf_error("procedure result vector '%s' is invalid", name);
        out = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n));
        for (int64_t k = 0; k < n; ++k) {
            char text[24];
            snprintf(text, sizeof(text), "%" PRId64, d[k]);
            SET_STRING_ELT(out, (R_xlen_t)k, Rf_mkChar(text));
        }
    } else if (kind == N4M_RESULT_SCALAR) {
        double v = 0.0;
        r_est_entry_check(n4m_method_result_get_scalar(res, name, &v), name);
        out = PROTECT(Rf_ScalarReal(v));
    } else if (kind == N4M_RESULT_STRING_VECTOR) {
        int64_t n = 0;
        r_est_entry_check(n4m_method_result_get_string_vector_size(res, name, &n), name);
        if (n < 0 || n > R_XLEN_T_MAX) Rf_error("procedure result vector '%s' is invalid", name);
        out = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n));
        for (int64_t k = 0; k < n; ++k) {
            const char* text = NULL;
            int64_t bytes = 0;
            r_est_entry_check(n4m_method_result_get_string_vector_entry(res, name, k, &text, &bytes),
                              name);
            if (bytes < 0 || bytes > INT_MAX || (bytes && text == NULL))
                Rf_error("String in '%s' exceeds R's byte limit", name);
            SET_STRING_ELT(out, (R_xlen_t)k, Rf_mkCharLenCE(text ? text : "", (int)bytes, CE_UTF8));
        }
    } else {
        Rf_error("Unknown native result kind %d for '%s'", kind, name);
    }
    UNPROTECT(1);
    return out;
}

/* procedure_typed(method_id, params, X, y, inputs) -> list of every result
 * entry in native order, each list(name, kind, value), named by entry, class
 * "n4m_procedure_result". Parameters must have the R storage of their
 * manifest type (strict). The untyped r_n4m_procedure_run is unchanged. */
SEXP r_n4m_procedure_run_typed(SEXP method_id, SEXP values, SEXP X, SEXP y, SEXP inputs) {
    if (!Rf_isString(method_id) || XLENGTH(method_id) != 1 || STRING_ELT(method_id, 0) == NA_STRING)
        Rf_error("method_id must be one string");
    if (TYPEOF(values) != VECSXP ||
        (XLENGTH(values) && Rf_isNull(Rf_getAttrib(values, R_NamesSymbol))))
        Rf_error("procedure parameters must be a named list");
    const char* id = NULL;
    const int32_t index = r_est_find(method_id, &id);
    r_est_inputs_t s;
    r_est_inputs(&s, X, y, inputs);
    SEXP holder = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(holder, r_est_result_finalize, TRUE);
    n4m_context_t* ctx = r_est_context();
    n4m_params_t* params = r_est_params(ctx, index, values, id, 1);
    n4m_method_result_t* res = NULL;
    n4m_status_t st = n4m_procedure_run(ctx, index, params, &s.in, &res);
    if (st != N4M_OK) r_est_fail("n4m_procedure_run", st, ctx, params, NULL);
    n4m_params_destroy(params);
    n4m_context_destroy(ctx);
    R_SetExternalPtrAddr(holder, res);

    int32_t count = 0;
    st = n4m_method_result_entry_count(res, &count);
    if (st != N4M_OK || count < 0) Rf_error("n4m_method_result_entry_count: %s", n4m_status_to_string(st));
    SEXP out = PROTECT(Rf_allocVector(VECSXP, count));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, count));
    for (int32_t i = 0; i < count; ++i) {
        const char* name = NULL;
        int32_t kind = -1;
        st = n4m_method_result_entry(res, i, &name, &kind);
        if (st != N4M_OK || name == NULL)
            Rf_error("n4m_method_result_entry: %s", n4m_status_to_string(st));
        if (kind < N4M_RESULT_DOUBLE_MATRIX || kind > N4M_RESULT_STRING_VECTOR)
            Rf_error("Unknown native result kind %d for '%s'", kind, name);
        SEXP label = PROTECT(Rf_mkCharCE(name, CE_UTF8));
        SEXP entry = PROTECT(Rf_allocVector(VECSXP, 3));
        SEXP fields = PROTECT(Rf_allocVector(STRSXP, 3));
        SET_STRING_ELT(fields, 0, Rf_mkChar("name"));
        SET_STRING_ELT(fields, 1, Rf_mkChar("kind"));
        SET_STRING_ELT(fields, 2, Rf_mkChar("value"));
        SET_VECTOR_ELT(entry, 0, Rf_ScalarString(label));
        SET_VECTOR_ELT(entry, 1, Rf_mkString(r_est_kind_labels[kind]));
        SET_VECTOR_ELT(entry, 2, r_est_typed_value(res, name, kind));
        Rf_setAttrib(entry, R_NamesSymbol, fields);
        SET_STRING_ELT(names, i, label);
        SET_VECTOR_ELT(out, i, entry);
        UNPROTECT(3);
    }
    Rf_setAttrib(out, R_NamesSymbol, names);
    Rf_setAttrib(out, R_ClassSymbol, Rf_mkString("n4m_procedure_result"));
    n4m_method_result_destroy(res);
    R_ClearExternalPtr(holder);
    UNPROTECT(3);
    return out;
}

typedef n4m_status_t (*r_est_matrix_fn)(n4m_context_t*, const n4m_estimator_t*,
                                         const n4m_matrix_view_t*, n4m_matrix_view_t*);

typedef n4m_status_t (*r_est_width_fn)(const n4m_estimator_t*, int64_t*);

/* Row-wise matrix operation with the output width that `width` reads. */
static SEXP r_est_matrix_op(SEXP ptr, SEXP X, r_est_matrix_fn fn, r_est_width_fn width,
                            const char* where) {
    n4m_estimator_t* est = r_est_get(ptr);
    int64_t cols = 0;
    n4m_status_t st = width(est, &cols);
    if (st != N4M_OK) r_est_fail(where, st, NULL, NULL, NULL);
    n4m_matrix_view_t Xv = r_est_view(X, "X");
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, Rf_nrows(X), (int)cols));
    n4m_matrix_view_t Ov = r_est_view(out, "out");
    n4m_context_t* ctx = r_est_context();
    st = fn(ctx, est, &Xv, &Ov);
    if (st != N4M_OK) {
        UNPROTECT(1);
        r_est_fail(where, st, ctx, NULL, NULL);
    }
    n4m_context_destroy(ctx);
    UNPROTECT(1);
    return out;
}

SEXP r_n4m_estimator_predict(SEXP ptr, SEXP X) {
    return r_est_matrix_op(ptr, X, n4m_estimator_predict, n4m_estimator_n_outputs,
                           "n4m_estimator_predict");
}

SEXP r_n4m_estimator_transform(SEXP ptr, SEXP X) {
    return r_est_matrix_op(ptr, X, n4m_estimator_transform, n4m_estimator_transform_cols,
                           "n4m_estimator_transform");
}

SEXP r_n4m_estimator_inverse_transform(SEXP ptr, SEXP X) {
    return r_est_matrix_op(ptr, X, n4m_estimator_inverse_transform, n4m_estimator_n_features_in,
                           "n4m_estimator_inverse_transform");
}

SEXP r_n4m_estimator_decision_function(SEXP ptr, SEXP X) {
    return r_est_matrix_op(ptr, X, n4m_estimator_decision_function, n4m_estimator_n_outputs,
                           "n4m_estimator_decision_function");
}

SEXP r_n4m_estimator_predict_proba(SEXP ptr, SEXP X) {
    return r_est_matrix_op(ptr, X, n4m_estimator_predict_proba, n4m_estimator_n_outputs,
                           "n4m_estimator_predict_proba");
}

/* Class ids (as fitted) of each row. */
SEXP r_n4m_estimator_predict_labels(SEXP ptr, SEXP X) {
    n4m_estimator_t* est = r_est_get(ptr);
    n4m_matrix_view_t Xv = r_est_view(X, "X");
    const int64_t n = (int64_t)Rf_nrows(X);
    int64_t* buf = (int64_t*)R_alloc((size_t)(n > 0 ? n : 1), sizeof(int64_t));
    n4m_context_t* ctx = r_est_context();
    n4m_status_t st = n4m_estimator_predict_labels(ctx, est, &Xv, buf, n);
    if (st != N4M_OK) r_est_fail("n4m_estimator_predict_labels", st, ctx, NULL, NULL);
    n4m_context_destroy(ctx);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    for (int64_t k = 0; k < n; ++k) REAL(out)[k] = (double)buf[k];
    UNPROTECT(1);
    return out;
}

/* Keep mask (logical) of the rows of X; Y is the one-column target or NULL. */
SEXP r_n4m_estimator_apply_mask(SEXP ptr, SEXP X, SEXP Y) {
    n4m_estimator_t* est = r_est_get(ptr);
    n4m_matrix_view_t Xv = r_est_view(X, "X");
    n4m_matrix_view_t Yv;
    if (!Rf_isNull(Y)) Yv = r_est_view(Y, "y");
    const int64_t n = (int64_t)Rf_nrows(X);
    uint8_t* mask = (uint8_t*)R_alloc((size_t)(n > 0 ? n : 1), sizeof(uint8_t));
    n4m_context_t* ctx = r_est_context();
    n4m_status_t st =
        n4m_estimator_apply_mask(ctx, est, &Xv, Rf_isNull(Y) ? NULL : &Yv, mask, n);
    if (st != N4M_OK) r_est_fail("n4m_estimator_apply_mask", st, ctx, NULL, NULL);
    n4m_context_destroy(ctx);
    SEXP out = PROTECT(Rf_allocVector(LGLSXP, (R_xlen_t)n));
    for (int64_t k = 0; k < n; ++k) LOGICAL(out)[k] = mask[k] != 0;
    UNPROTECT(1);
    return out;
}

/* The native manifest as a JSON string. */
SEXP r_n4m_manifest_json(void) {
    size_t size = 0;
    if (n4m_method_manifest_json(NULL, 0, &size) != N4M_OK) Rf_error("n4m manifest unavailable");
    char* buf = R_alloc(size + 1, 1);
    if (n4m_method_manifest_json(buf, size, &size) != N4M_OK) Rf_error("n4m manifest unavailable");
    buf[size] = '\0';
    return Rf_mkString(buf);
}

/* Fitted class ids, sorted. */
SEXP r_n4m_estimator_classes(SEXP ptr) {
    n4m_estimator_t* est = r_est_get(ptr);
    int64_t count = 0;
    n4m_status_t st = n4m_estimator_classes(est, NULL, 0, &count);
    if (st != N4M_OK) r_est_fail("n4m_estimator_classes", st, NULL, NULL, NULL);
    int64_t* buf = (int64_t*)R_alloc((size_t)(count > 0 ? count : 1), sizeof(int64_t));
    st = n4m_estimator_classes(est, buf, count, &count);
    if (st != N4M_OK) r_est_fail("n4m_estimator_classes", st, NULL, NULL, NULL);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)count));
    for (int64_t k = 0; k < count; ++k) REAL(out)[k] = (double)buf[k];
    UNPROTECT(1);
    return out;
}

/* Selected input columns (0-based, native selection order). */
SEXP r_n4m_estimator_selected_indices(SEXP ptr) {
    n4m_estimator_t* est = r_est_get(ptr);
    int64_t count = 0;
    n4m_status_t st = n4m_estimator_selected_indices(est, NULL, 0, &count);
    if (st != N4M_OK) r_est_fail("n4m_estimator_selected_indices", st, NULL, NULL, NULL);
    int64_t* buf = (int64_t*)R_alloc((size_t)(count > 0 ? count : 1), sizeof(int64_t));
    st = n4m_estimator_selected_indices(est, buf, count, &count);
    if (st != N4M_OK) r_est_fail("n4m_estimator_selected_indices", st, NULL, NULL, NULL);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)count));
    for (int64_t k = 0; k < count; ++k) REAL(out)[k] = (double)buf[k];
    UNPROTECT(1);
    return out;
}

/* N4ME bytes; a state that embeds training rows exports only when
 * allow_training_rows is TRUE. */
SEXP r_n4m_estimator_export(SEXP ptr, SEXP allow_training_rows) {
    n4m_estimator_t* est = r_est_get(ptr);
    const uint32_t flags =
        Rf_asLogical(allow_training_rows) == TRUE ? N4M_EXPORT_ALLOW_TRAINING_ROWS : 0u;
    n4m_context_t* ctx = r_est_context();
    size_t size = 0;
    n4m_status_t st = n4m_estimator_export_size(ctx, est, flags, &size);
    if (st != N4M_OK) r_est_fail("n4m_estimator_export_size", st, ctx, NULL, NULL);
    SEXP out = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)size));
    size_t written = 0;
    st = n4m_estimator_export_to_buffer(ctx, est, flags, RAW(out), size, &written);
    if (st != N4M_OK) {
        UNPROTECT(1);
        r_est_fail("n4m_estimator_export_to_buffer", st, ctx, NULL, NULL);
    }
    n4m_context_destroy(ctx);
    UNPROTECT(1);
    return out;
}

SEXP r_n4m_estimator_contains_training_rows(SEXP ptr) {
    int32_t out = 0;
    const n4m_status_t st = n4m_estimator_contains_training_rows(r_est_get(ptr), &out);
    if (st != N4M_OK) r_est_fail("n4m_estimator_contains_training_rows", st, NULL, NULL, NULL);
    return Rf_ScalarLogical(out != 0);
}

static SEXP r_est_result_list(const n4m_method_result_t* res);

SEXP r_n4m_estimator_query(SEXP ptr, SEXP op, SEXP X, SEXP inputs) {
    if (TYPEOF(op) != STRSXP || XLENGTH(op) != 1) Rf_error("expected a query name");
    r_est_inputs_t s;
    r_est_inputs(&s, X, R_NilValue, inputs);
    n4m_estimator_t* est = r_est_get(ptr);
    SEXP holder = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(holder, r_est_result_finalize, TRUE);
    n4m_context_t* ctx = r_est_context();
    n4m_method_result_t* res = NULL;
    n4m_status_t st = n4m_estimator_query(ctx, est, CHAR(STRING_ELT(op, 0)), &s.in, &res);
    if (st != N4M_OK) r_est_fail("n4m_estimator_query", st, ctx, NULL, NULL);
    n4m_context_destroy(ctx);
    R_SetExternalPtrAddr(holder, res);
    SEXP value = PROTECT(r_est_result_list(res));
    r_est_result_finalize(holder);
    UNPROTECT(2);
    return value;
}

/* Named entries of the last fit's diagnostics (n4m_estimator_fit_result), or
 * NULL when the method keeps none, including after import. */
SEXP r_n4m_estimator_fit_result(SEXP ptr) {
    const n4m_method_result_t* res = NULL;
    n4m_status_t st = n4m_check_abi_compatibility(N4M_ABI_VERSION_MAJOR, N4M_ABI_VERSION_MINOR);
    if (st != N4M_OK) r_est_fail("fit diagnostics ABI", st, NULL, NULL, NULL);
    st = n4m_estimator_fit_result(r_est_get(ptr), &res);
    if (st == N4M_ERR_UNSUPPORTED) return R_NilValue;
    if (st != N4M_OK) r_est_fail("n4m_estimator_fit_result", st, NULL, NULL, NULL);
    return r_est_result_list(res);
}

/* The named entries of a fit result as an R list. */
static SEXP r_est_result_list(const n4m_method_result_t* res) {
    int32_t count = 0;
    n4m_method_result_entry_count(res, &count);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, count));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, count));
    for (int32_t i = 0; i < count; ++i) {
        const char* name = NULL;
        int32_t kind = 0;
        n4m_method_result_entry(res, i, &name, &kind);
        SET_STRING_ELT(names, i, Rf_mkChar(name));
        SET_VECTOR_ELT(out, i, r_est_entry(res, name, kind));
    }
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(2);
    return out;
}

SEXP r_n4m_estimator_import(SEXP bytes) {
    if (TYPEOF(bytes) != RAWSXP) Rf_error("N4ME state must be a raw vector");
    n4m_context_t* ctx = r_est_context();
    n4m_estimator_t* est = NULL;
    n4m_status_t st = n4m_estimator_import_from_buffer(ctx, RAW(bytes), (size_t)XLENGTH(bytes), &est);
    if (st != N4M_OK) r_est_fail("n4m_estimator_import_from_buffer", st, ctx, NULL, NULL);
    n4m_context_destroy(ctx);
    return r_est_wrap(est);
}

SEXP r_n4m_estimator_alive(SEXP ptr) {
    return Rf_ScalarLogical(TYPEOF(ptr) == EXTPTRSXP && R_ExternalPtrAddr(ptr) != NULL);
}

/* list(method_id, capabilities, n_features_in, n_outputs, params) for a fitted
 * estimator; params are the resolved native values (names -> R values).
 * Without `est`: for method `index` with `params`, which are destroyed. */
static SEXP r_est_info(n4m_estimator_t* est, int32_t index, n4m_params_t* params) {
    uint64_t caps = 0;
    int64_t n_in = 0, n_out = 0;
    if (est != NULL) {
        n4m_estimator_info(est, &index, &caps);
        n4m_estimator_n_features_in(est, &n_in);
        n4m_estimator_n_outputs(est, &n_out);
        n4m_context_t* ctx = r_est_context();
        n4m_status_t st = n4m_estimator_get_params(ctx, est, &params);
        if (st != N4M_OK) r_est_fail("n4m_estimator_get_params", st, ctx, NULL, NULL);
        n4m_context_destroy(ctx);
    }
    n4m_method_info_v1_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    n4m_method_info_v1(index, &info);
    SEXP values = PROTECT(Rf_allocVector(VECSXP, info.n_params));
    SEXP value_names = PROTECT(Rf_allocVector(STRSXP, info.n_params));
    for (int32_t p = 0; p < info.n_params; ++p) {
        n4m_param_info_v1_t pi;
        memset(&pi, 0, sizeof(pi));
        pi.struct_size = sizeof(pi);
        n4m_method_param_info_v1(index, p, &pi);
        SET_STRING_ELT(value_names, p, Rf_mkChar(pi.name));
        int64_t count = 0;
        if (pi.type == N4M_METHOD_PARAM_DOUBLE || pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) {
            n4m_params_get_double(params, pi.name, NULL, 0, &count);
            SEXP v = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)count));
            n4m_params_get_double(params, pi.name, REAL(v), count, &count);
            SET_VECTOR_ELT(values, p, v);
            UNPROTECT(1);
            continue;
        }
        if (pi.type == N4M_METHOD_PARAM_STRING) {
            const char* text = NULL;
            n4m_params_get_string(params, pi.name, &text);
            SET_VECTOR_ELT(values, p, Rf_mkString(text));
            continue;
        }
        n4m_params_get_int(params, pi.name, NULL, 0, &count);
        int64_t* buf = (int64_t*)R_alloc((size_t)(count > 0 ? count : 1), sizeof(int64_t));
        n4m_params_get_int(params, pi.name, buf, count, &count);
        SEXP v;
        if (pi.type == N4M_METHOD_PARAM_BOOL) {
            v = PROTECT(Rf_ScalarLogical(buf[0] != 0));
        } else if (pi.type == N4M_METHOD_PARAM_ENUM) {
            v = PROTECT(Rf_mkString(pi.choices[buf[0]]));
        } else {
            v = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)count));
            for (int64_t k = 0; k < count; ++k) REAL(v)[k] = (double)buf[k];
        }
        SET_VECTOR_ELT(values, p, v);
        UNPROTECT(1);
    }
    n4m_params_destroy(params);
    Rf_setAttrib(values, R_NamesSymbol, value_names);

    const char* fields[] = {"method_id", "capabilities", "n_features_in", "n_outputs", "params"};
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 5));
    SEXP out_names = PROTECT(Rf_allocVector(STRSXP, 5));
    SET_VECTOR_ELT(out, 0, Rf_mkString(info.method_id));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal((double)caps));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal((double)n_in));
    SET_VECTOR_ELT(out, 3, Rf_ScalarReal((double)n_out));
    SET_VECTOR_ELT(out, 4, values);
    for (int k = 0; k < 5; ++k) SET_STRING_ELT(out_names, k, Rf_mkChar(fields[k]));
    Rf_setAttrib(out, R_NamesSymbol, out_names);
    UNPROTECT(4);
    return out;
}

SEXP r_n4m_estimator_info(SEXP ptr) { return r_est_info(r_est_get(ptr), -1, NULL); }

/* The same list for an unfitted method given `values`: its params are those in use. */
SEXP r_n4m_method_info(SEXP method_id, SEXP values) {
    const char* id = NULL;
    const int32_t index = r_est_find(method_id, &id);
    n4m_context_t* ctx = r_est_context();
    n4m_params_t* params = r_est_params(ctx, index, values, id, 0);
    n4m_context_destroy(ctx);
    return r_est_info(NULL, index, params);
}

/* c(form, columns) of an unfitted method for `n_columns` input columns. */
SEXP r_n4m_method_output_columns(SEXP method_id, SEXP values, SEXP n_columns) {
    const char* id = NULL;
    const int32_t index = r_est_find(method_id, &id);
    const double n = Rf_asReal(n_columns);
    if (!r_est_whole(n)) Rf_error("n_columns must be a whole number");
    n4m_context_t* ctx = r_est_context();
    n4m_params_t* params = r_est_params(ctx, index, values, id, 0);
    int32_t form = 0;
    int64_t count = 0;
    n4m_status_t st = n4m_params_output_columns(ctx, params, (int64_t)n, &form, &count);
    if (st != N4M_OK) r_est_fail("n4m_params_output_columns", st, ctx, params, NULL);
    n4m_params_destroy(params);
    n4m_context_destroy(ctx);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, 2));
    REAL(out)[0] = form;
    REAL(out)[1] = (double)count;
    UNPROTECT(1);
    return out;
}

/* ---- Role pipelines (ABI 2.14) ---------------------------------------- */

static void r_rp_finalize(SEXP ptr) {
    n4m_role_pipeline_t* p = (n4m_role_pipeline_t*)R_ExternalPtrAddr(ptr);
    if (p != NULL) {
        n4m_role_pipeline_destroy(p);
        R_ClearExternalPtr(ptr);
    }
}

static SEXP r_rp_wrap(n4m_role_pipeline_t* p) {
    SEXP ptr = PROTECT(R_MakeExternalPtr(p, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_rp_finalize, TRUE);
    UNPROTECT(1);
    return ptr;
}

static n4m_role_pipeline_t* r_rp_get(SEXP ptr) {
    if (TYPEOF(ptr) != EXTPTRSXP || R_ExternalPtrAddr(ptr) == NULL) {
        Rf_error("n4m role pipeline pointer is not alive; rehydrate it from its N4ME states");
    }
    return (n4m_role_pipeline_t*)R_ExternalPtrAddr(ptr);
}

/* Like r_est_fail, for a pipeline under construction. */
static void r_rp_fail(const char* where, n4m_status_t st, n4m_context_t* ctx,
                      n4m_role_pipeline_t* p) {
    if (p != NULL) n4m_role_pipeline_destroy(p);
    r_est_fail(where, st, ctx, NULL, NULL);
}

/* Native recipe from method ids and one named parameter list per step. */
static n4m_role_pipeline_t* r_rp_create(n4m_context_t* ctx, SEXP method_ids, SEXP values) {
    const R_xlen_t n = XLENGTH(method_ids);
    const char** ids = (const char**)R_alloc((size_t)(n > 0 ? n : 1), sizeof(char*));
    n4m_params_t** params = (n4m_params_t**)R_alloc((size_t)(n > 0 ? n : 1), sizeof(n4m_params_t*));
    memset(params, 0, (size_t)(n > 0 ? n : 1) * sizeof(n4m_params_t*));
    const char* bad = NULL;
    R_xlen_t failed = -1;
    for (R_xlen_t k = 0; k < n && failed < 0; ++k) {
        ids[k] = CHAR(STRING_ELT(method_ids, k));
        int32_t index = -1;
        /* An unknown id is reported by the native create, step included. */
        if (n4m_method_find(ids[k], &index) != N4M_OK) continue;
        if (n4m_params_create(ctx, index, &params[k]) != N4M_OK ||
            r_est_set_params(params[k], index, VECTOR_ELT(values, k), &bad, 0) != N4M_OK) {
            failed = k;
        }
    }
    n4m_role_pipeline_t* p = NULL;
    n4m_status_t st = N4M_OK;
    if (failed < 0) {
        st = n4m_role_pipeline_create(ctx, (int32_t)n, ids, (const n4m_params_t* const*)params, &p);
    }
    for (R_xlen_t k = 0; k < n; ++k) {
        if (params[k] != NULL) n4m_params_destroy(params[k]);
    }
    if (failed >= 0) {
        n4m_context_destroy(ctx);
        Rf_error("invalid value for parameter '%s' of %s (step %d)", bad != NULL ? bad : "",
                 ids[failed], (int)failed);
    }
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline_create", st, ctx, NULL, NULL);
    return p;
}

/* Refuses an invalid recipe (role order, final step, parameters). */
SEXP r_n4m_role_pipeline_validate(SEXP method_ids, SEXP values) {
    n4m_context_t* ctx = r_est_context();
    n4m_role_pipeline_destroy(r_rp_create(ctx, method_ids, values));
    n4m_context_destroy(ctx);
    return R_NilValue;
}

/* Column names as a C array, NULL for positional data. */
static const char** r_rp_names(SEXP names) {
    if (Rf_isNull(names)) return NULL;
    const R_xlen_t n = XLENGTH(names);
    const char** out = (const char**)R_alloc((size_t)(n > 0 ? n : 1), sizeof(char*));
    for (R_xlen_t k = 0; k < n; ++k) out[k] = Rf_translateCharUTF8(STRING_ELT(names, k));
    return out;
}

static void r_rp_set_names(n4m_context_t* ctx, n4m_role_pipeline_t* p, SEXP names) {
    if (Rf_isNull(names)) return;
    n4m_status_t st = n4m_role_pipeline_set_feature_names(ctx, p, r_rp_names(names),
                                                          (int64_t)XLENGTH(names));
    if (st != N4M_OK) r_rp_fail("n4m_role_pipeline_set_feature_names", st, ctx, p);
}

/* fit(method_ids, params, X, y, inputs, feature_names) -> external pointer. */
SEXP r_n4m_role_pipeline_fit(SEXP method_ids, SEXP values, SEXP X, SEXP y, SEXP inputs,
                             SEXP names) {
    r_est_inputs_t s;
    r_est_inputs(&s, X, y, inputs);
    n4m_context_t* ctx = r_est_context();
    n4m_role_pipeline_t* p = r_rp_create(ctx, method_ids, values);
    r_rp_set_names(ctx, p, names);
    n4m_status_t st = n4m_role_pipeline_fit(ctx, p, &s.in);
    if (st != N4M_OK) r_rp_fail("n4m_role_pipeline_fit", st, ctx, p);
    n4m_context_destroy(ctx);
    return r_rp_wrap(p);
}

/* import(method_ids, params, states, feature_names) -> external pointer. */
SEXP r_n4m_role_pipeline_import(SEXP method_ids, SEXP values, SEXP states, SEXP names) {
    const R_xlen_t n = XLENGTH(states);
    const void** buffers = (const void**)R_alloc((size_t)(n > 0 ? n : 1), sizeof(void*));
    size_t* sizes = (size_t*)R_alloc((size_t)(n > 0 ? n : 1), sizeof(size_t));
    for (R_xlen_t k = 0; k < n; ++k) {
        SEXP bytes = VECTOR_ELT(states, k);
        if (TYPEOF(bytes) != RAWSXP) Rf_error("N4ME state %d must be a raw vector", (int)k);
        buffers[k] = RAW(bytes);
        sizes[k] = (size_t)XLENGTH(bytes);
    }
    n4m_context_t* ctx = r_est_context();
    n4m_role_pipeline_t* p = r_rp_create(ctx, method_ids, values);
    r_rp_set_names(ctx, p, names);
    n4m_status_t st = n4m_role_pipeline_import_states(ctx, p, (int32_t)n, buffers, sizes);
    if (st != N4M_OK) r_rp_fail("n4m_role_pipeline_import_states", st, ctx, p);
    n4m_context_destroy(ctx);
    return r_rp_wrap(p);
}

typedef n4m_status_t (*r_rp_matrix_fn)(n4m_context_t*, const n4m_role_pipeline_t*,
                                        const n4m_matrix_view_t*, n4m_matrix_view_t*);

/* op(ptr, X, names, kind, inputs): kind 0 predict, 1 transform, 2 decision function,
 * 3 probabilities, 4 class ids. Row inputs (external_parameter) are transform
 * operands only. The input columns are checked first. */
SEXP r_n4m_role_pipeline_op(SEXP ptr, SEXP X, SEXP names, SEXP kind, SEXP inputs) {
    n4m_role_pipeline_t* p = r_rp_get(ptr);
    const int op = Rf_asInteger(kind);
    if (op < 0 || op > 4) Rf_error("invalid role pipeline operation");
    r_est_inputs_t s;
    r_est_inputs(&s, X, R_NilValue, inputs);
    const int with_inputs = s.in.external_parameter != NULL;
    if (with_inputs && op != 1) Rf_error("external_parameter is a transform input");
    n4m_context_t* ctx = r_est_context();
    n4m_status_t st = n4m_role_pipeline_check_features(ctx, p, (int64_t)Rf_ncols(X),
                                                       r_rp_names(names));
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline_check_features", st, ctx, NULL, NULL);
    const int64_t n = (int64_t)Rf_nrows(X);
    if (op == 4) {
        int64_t* buf = (int64_t*)R_alloc((size_t)(n > 0 ? n : 1), sizeof(int64_t));
        st = n4m_role_pipeline_predict_labels(ctx, p, s.in.X, buf, n);
        if (st != N4M_OK) r_est_fail("n4m_role_pipeline_predict_labels", st, ctx, NULL, NULL);
        n4m_context_destroy(ctx);
        return r_est_int64_vector(buf, n);
    }
    const r_rp_matrix_fn fns[] = {n4m_role_pipeline_predict, n4m_role_pipeline_transform,
                                  n4m_role_pipeline_decision_function,
                                  n4m_role_pipeline_predict_proba};
    int64_t cols = 0;
    st = op == 1 ? n4m_role_pipeline_transform_cols(p, &cols) : n4m_role_pipeline_n_outputs(p, &cols);
    /* The width getters carry no context: let the operation itself state why
     * it is unsupported (a recipe of sample filters only). */
    if (st == N4M_ERR_UNSUPPORTED) {
        const n4m_status_t why = with_inputs
                                     ? n4m_role_pipeline_transform_with_inputs(ctx, p, &s.in, NULL)
                                     : fns[op](ctx, p, s.in.X, NULL);
        if (why != N4M_OK) r_est_fail("n4m_role_pipeline", why, ctx, NULL, NULL);
    }
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline output width", st, ctx, NULL, NULL);
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, (int)n, (int)cols));
    n4m_matrix_view_t Ov = r_est_view(out, "out");
    st = with_inputs ? n4m_role_pipeline_transform_with_inputs(ctx, p, &s.in, &Ov)
                     : fns[op](ctx, p, s.in.X, &Ov);
    if (st != N4M_OK) {
        UNPROTECT(1);
        r_est_fail("n4m_role_pipeline", st, ctx, NULL, NULL);
    }
    n4m_context_destroy(ctx);
    UNPROTECT(1);
    return out;
}

SEXP r_n4m_role_pipeline_input_affine(SEXP ptr) {
    n4m_role_pipeline_t* p = r_rp_get(ptr);
    int64_t rows = 0, cols = 0;
    n4m_status_t st = n4m_role_pipeline_n_features_in(p, &rows);
    if (st == N4M_OK) st = n4m_role_pipeline_n_outputs(p, &cols);
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline affine dimensions", st, NULL, NULL, NULL);
    if (rows <= 0 || cols <= 0 || rows > INT_MAX || cols > INT_MAX ||
        rows * cols > R_XLEN_T_MAX || (uint64_t)(rows * cols) > SIZE_MAX / sizeof(double)) {
        Rf_error("RolePipeline affine dimensions exceed R matrix limits");
    }
    double* row_major = (double*)R_alloc((size_t)(rows * cols), sizeof(double));
    SEXP B = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
    SEXP b = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)cols));
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 2));
    n4m_context_t* ctx = r_est_context();
    st = n4m_role_pipeline_input_affine_coefficients_v1(ctx, p, row_major, rows * cols, REAL(b), cols);
    if (st != N4M_OK) {
        UNPROTECT(4);
        r_est_fail("n4m_role_pipeline_input_affine_coefficients_v1", st, ctx, NULL, NULL);
    }
    n4m_context_destroy(ctx);
    double* B_data = REAL(B);
    for (int64_t j = 0; j < cols; ++j) {
        for (int64_t i = 0; i < rows; ++i) B_data[i + j * rows] = row_major[i * cols + j];
    }
    SET_VECTOR_ELT(out, 0, B);
    SET_VECTOR_ELT(out, 1, b);
    SET_STRING_ELT(names, 0, Rf_mkChar("coefficients"));
    SET_STRING_ELT(names, 1, Rf_mkChar("intercept"));
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(4);
    return out;
}

/* One N4ME raw vector per stateful step. */
SEXP r_n4m_role_pipeline_export(SEXP ptr, SEXP allow_training_rows) {
    n4m_role_pipeline_t* p = r_rp_get(ptr);
    const uint32_t flags = Rf_asLogical(allow_training_rows) == TRUE
                               ? N4M_EXPORT_ALLOW_TRAINING_ROWS : 0u;
    int32_t n = 0;
    n4m_role_pipeline_n_states(p, &n);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, n));
    n4m_context_t* ctx = r_est_context();
    for (int32_t k = 0; k < n; ++k) {
        size_t size = 0;
        n4m_status_t st = n4m_role_pipeline_export_state_size(ctx, p, k, flags, &size);
        if (st != N4M_OK) {
            UNPROTECT(1);
            r_est_fail("n4m_role_pipeline_export_state_size", st, ctx, NULL, NULL);
        }
        SEXP bytes = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)size));
        size_t written = 0;
        st = n4m_role_pipeline_export_state_to_buffer(ctx, p, k, flags, RAW(bytes), size, &written);
        if (st != N4M_OK) {
            UNPROTECT(2);
            r_est_fail("n4m_role_pipeline_export_state_to_buffer", st, ctx, NULL, NULL);
        }
        SET_VECTOR_ELT(out, k, bytes);
        UNPROTECT(1);
    }
    n4m_context_destroy(ctx);
    UNPROTECT(1);
    return out;
}

/* Fit-result entries (n4m_estimator_fit_result) of step `step` (0-based),
 * rebuilt by the core from that step's N4ME state alone; the bytes stay in
 * native memory and no other state is serialized. NULL for a step without
 * state (a sample filter) or a method that publishes none. A state that
 * embeds training rows is refused, not copied. */
SEXP r_n4m_role_pipeline_step_fit_result(SEXP ptr, SEXP step) {
    n4m_role_pipeline_t* p = r_rp_get(ptr);
    n4m_status_t st = n4m_check_abi_compatibility(N4M_ABI_VERSION_MAJOR, N4M_ABI_VERSION_MINOR);
    if (st != N4M_OK) r_est_fail("fit diagnostics ABI", st, NULL, NULL, NULL);
    int32_t n = 0;
    n4m_role_pipeline_n_steps(p, &n);
    const int k = Rf_asInteger(step);
    if (k == NA_INTEGER || k < 0 || k >= n) Rf_error("step %d is outside the %d pipeline steps", k + 1, n);
    n4m_role_pipeline_step_info_v1_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    st = n4m_role_pipeline_step_info_v1(p, k, &info);
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline_step_info_v1", st, NULL, NULL, NULL);
    if (info.state_index < 0) return R_NilValue;
    if (info.contains_training_rows != 0)
        Rf_error("step %d (%s) keeps training rows; its fit result is not read", k + 1, info.method_id);
    n4m_context_t* ctx = r_est_context();
    size_t size = 0;
    st = n4m_role_pipeline_export_state_size(ctx, p, info.state_index, 0u, &size);
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline_export_state_size", st, ctx, NULL, NULL);
    unsigned char* bytes = (unsigned char*)R_alloc(size > 0 ? size : 1, 1);
    size_t written = 0;
    st = n4m_role_pipeline_export_state_to_buffer(ctx, p, info.state_index, 0u, bytes, size, &written);
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline_export_state_to_buffer", st, ctx, NULL, NULL);
    n4m_estimator_t* est = NULL;
    st = n4m_estimator_import_from_buffer(ctx, bytes, written, &est);
    if (st != N4M_OK) r_est_fail("n4m_estimator_import_from_buffer", st, ctx, NULL, NULL);
    const n4m_method_result_t* res = NULL;
    st = n4m_estimator_fit_result(est, &res);
    if (st == N4M_ERR_UNSUPPORTED) {
        n4m_estimator_destroy(est);
        n4m_context_destroy(ctx);
        return R_NilValue;
    }
    if (st != N4M_OK) r_est_fail("n4m_estimator_fit_result", st, ctx, NULL, est);
    n4m_context_destroy(ctx);
    /* The estimator is released by its finalizer, after the copy into R. */
    PROTECT(r_est_wrap(est));
    SEXP out = r_est_result_list(res);
    UNPROTECT(1);
    return out;
}

/* Training keep mask of the last fit (ABI 2.27): a logical vector with one
 * entry per row given to the fit, TRUE when every sample filter kept the row.
 * The core refuses a pipeline imported from states (a fit fact, not a state
 * fact) and a row count that differs from the fit. */
SEXP r_n4m_role_pipeline_fit_keep_mask(SEXP ptr, SEXP rows) {
    n4m_role_pipeline_t* p = r_rp_get(ptr);
    const double n = Rf_asReal(rows);
    if (!R_FINITE(n) || n < 0 || n != floor(n) || n > (double)R_XLEN_T_MAX)
        Rf_error("rows must be a non-negative whole number");
    uint8_t* buf = (uint8_t*)R_alloc((size_t)(n > 0 ? n : 1), 1);
    n4m_context_t* ctx = r_est_context();
    n4m_status_t st = n4m_role_pipeline_fit_keep_mask(ctx, p, buf, (int64_t)n);
    if (st != N4M_OK) r_est_fail("n4m_role_pipeline_fit_keep_mask", st, ctx, NULL, NULL);
    n4m_context_destroy(ctx);
    SEXP out = PROTECT(Rf_allocVector(LGLSXP, (R_xlen_t)n));
    for (R_xlen_t k = 0; k < (R_xlen_t)n; ++k) LOGICAL(out)[k] = buf[k] != 0;
    UNPROTECT(1);
    return out;
}

/* list(steps = list(method_id, role, state_index, contains_training_rows,
 * n_features_in, n_features_out, affine, column_aligned), n_features,
 * feature_names, classes). */
SEXP r_n4m_role_pipeline_info(SEXP ptr) {
    n4m_role_pipeline_t* p = r_rp_get(ptr);
    int32_t n = 0;
    n4m_role_pipeline_n_steps(p, &n);
    SEXP ids = PROTECT(Rf_allocVector(STRSXP, n));
    SEXP role = PROTECT(Rf_allocVector(INTSXP, n));
    SEXP state = PROTECT(Rf_allocVector(INTSXP, n));
    SEXP rows = PROTECT(Rf_allocVector(LGLSXP, n));
    SEXP n_in = PROTECT(Rf_allocVector(REALSXP, n));
    SEXP n_out = PROTECT(Rf_allocVector(REALSXP, n));
    /* ABI 2.24 step traits; a library with the 2.14 layout leaves them 0. */
    SEXP affine = PROTECT(Rf_allocVector(LGLSXP, n));
    SEXP aligned = PROTECT(Rf_allocVector(LGLSXP, n));
    for (int32_t k = 0; k < n; ++k) {
        n4m_role_pipeline_step_info_v1_t info;
        memset(&info, 0, sizeof(info));
        info.struct_size = sizeof(info);
        n4m_role_pipeline_step_info_v1(p, k, &info);
        SET_STRING_ELT(ids, k, Rf_mkChar(info.method_id));
        INTEGER(role)[k] = (int)info.role;
        INTEGER(state)[k] = info.state_index;
        LOGICAL(rows)[k] = info.contains_training_rows != 0;
        REAL(n_in)[k] = (double)info.n_features_in;
        REAL(n_out)[k] = (double)info.n_features_out;
        LOGICAL(affine)[k] = info.affine != 0;
        LOGICAL(aligned)[k] = info.column_aligned != 0;
    }
    const char* step_fields[] = {"method_id", "role", "state_index", "contains_training_rows",
                                 "n_features_in", "n_features_out", "affine", "column_aligned"};
    SEXP steps = PROTECT(Rf_allocVector(VECSXP, 8));
    SEXP step_names = PROTECT(Rf_allocVector(STRSXP, 8));
    SEXP columns[] = {ids, role, state, rows, n_in, n_out, affine, aligned};
    for (int k = 0; k < 8; ++k) {
        SET_VECTOR_ELT(steps, k, columns[k]);
        SET_STRING_ELT(step_names, k, Rf_mkChar(step_fields[k]));
    }
    Rf_setAttrib(steps, R_NamesSymbol, step_names);

    int64_t n_features = 0, n_names = 0;
    n4m_role_pipeline_n_features_in(p, &n_features);
    n4m_role_pipeline_n_feature_names(p, &n_names);
    SEXP feature_names = PROTECT(n_names > 0 ? Rf_allocVector(STRSXP, (R_xlen_t)n_names) : R_NilValue);
    for (int64_t k = 0; k < n_names; ++k) {
        const char* name = NULL;
        n4m_role_pipeline_feature_name(p, k, &name);
        SET_STRING_ELT(feature_names, (R_xlen_t)k, Rf_mkCharCE(name, CE_UTF8));
    }
    SEXP classes = R_NilValue;
    int64_t count = 0;
    if (n4m_role_pipeline_classes(p, NULL, 0, &count) == N4M_OK) {
        int64_t* buf = (int64_t*)R_alloc((size_t)(count > 0 ? count : 1), sizeof(int64_t));
        n4m_role_pipeline_classes(p, buf, count, &count);
        classes = r_est_int64_vector(buf, count);
    }
    PROTECT(classes);
    const char* fields[] = {"steps", "n_features", "feature_names", "classes"};
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 4));
    SEXP out_names = PROTECT(Rf_allocVector(STRSXP, 4));
    SET_VECTOR_ELT(out, 0, steps);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal((double)n_features));
    SET_VECTOR_ELT(out, 2, feature_names);
    SET_VECTOR_ELT(out, 3, classes);
    for (int k = 0; k < 4; ++k) SET_STRING_ELT(out_names, k, Rf_mkChar(fields[k]));
    Rf_setAttrib(out, R_NamesSymbol, out_names);
    UNPROTECT(14);
    return out;
}

SEXP r_n4m_explain_linear(SEXP ptr, SEXP pipeline, SEXP x, SEXP background, SEXP groups,
                          SEXP n_groups) {
    const n4m_matrix_view_t X = r_est_view(x, "X"), bg = r_est_view(background, "background");
    const int count = Rf_asInteger(n_groups);
    if (count < 1 || count > X.cols ||
        (groups == R_NilValue ? count != X.cols : XLENGTH(groups) != X.cols))
        Rf_error("Incompatible feature groups");
    const int64_t* codes = groups == R_NilValue ? NULL : r_est_int64(groups, "feature_group");
    n4m_role_pipeline_t* pipe = Rf_asLogical(pipeline) ? r_rp_get(ptr) : NULL;
    n4m_estimator_t* est = pipe ? NULL : r_est_get(ptr);
    int64_t q = 0;
    n4m_status_t st = pipe ? n4m_role_pipeline_n_outputs(pipe, &q) : n4m_estimator_n_outputs(est, &q);
    if (st != N4M_OK) r_est_fail("n_outputs", st, NULL, NULL, NULL);
    if (q < 1 || q > INT_MAX || X.rows > R_XLEN_T_MAX / count / q)
        Rf_error("Invalid attribution dimensions");
    const int64_t n = X.rows * q;
    SEXP dims = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(dims)[0] = (int)q;
    INTEGER(dims)[1] = count;
    INTEGER(dims)[2] = (int)X.rows;
    SEXP attr = PROTECT(Rf_allocArray(REALSXP, dims));
    SEXP expected = PROTECT(Rf_allocMatrix(REALSXP, (int)q, (int)X.rows));
    SEXP pred = PROTECT(Rf_allocMatrix(REALSXP, (int)q, (int)X.rows));
    n4m_context_t* ctx = NULL;
    st = n4m_context_create(&ctx);
    if (st == N4M_OK) {
        st = pipe ? n4m_role_pipeline_explain_linear_v1(ctx, pipe, &X, &bg, codes, count,
                        REAL(attr), n * count, REAL(expected), n, REAL(pred), n)
                  : n4m_estimator_explain_linear_v1(ctx, est, &X, &bg, codes, count,
                        REAL(attr), n * count, REAL(expected), n, REAL(pred), n);
    }
    if (st != N4M_OK) r_est_fail("explain_linear", st, ctx, NULL, NULL);
    n4m_context_destroy(ctx);
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 3));
    SET_VECTOR_ELT(result, 0, attr);
    SET_VECTOR_ELT(result, 1, expected);
    SET_VECTOR_ELT(result, 2, pred);
    UNPROTECT(5);
    return result;
}
