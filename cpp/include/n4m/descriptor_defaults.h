/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
 *
 * Header-only helpers for bindings: read the default of a scalar parameter from
 * the native manifest instead of repeating its value in a wrapper. */

#ifndef N4M_DESCRIPTOR_DEFAULTS_H
#define N4M_DESCRIPTOR_DEFAULTS_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "n4m/estimator.h"
#include "n4m/n4m.h"

/* Index of the method whose fq_name ends in ".<name>", or -1. */
static inline int32_t n4m_descriptor_find(const char* name) {
    int32_t count = 0;
    if (n4m_method_count(&count) != N4M_OK) return -1;
    for (int32_t i = 0; i < count; ++i) {
        n4m_method_info_v1_t info;
        memset(&info, 0, sizeof info);
        info.struct_size = (uint32_t)sizeof info;
        if (n4m_method_info_v1(i, &info) != N4M_OK) continue;
        const char* leaf = strrchr(info.fq_name, '.');
        if (leaf != NULL && strcmp(leaf + 1, name) == 0) return i;
    }
    return -1;
}

/* 1 with *out set when the method publishes a scalar default for `param`
 * (BOOL as 0/1, ENUM as its choice index); 0 when it has no such parameter or
 * the parameter has no published default. */
static inline int n4m_descriptor_default(int32_t method, const char* param, double* out) {
    n4m_method_info_v1_t info;
    memset(&info, 0, sizeof info);
    info.struct_size = (uint32_t)sizeof info;
    if (method < 0 || n4m_method_info_v1(method, &info) != N4M_OK) return 0;
    for (int32_t i = 0; i < info.n_params; ++i) {
        n4m_param_info_v1_t p;
        memset(&p, 0, sizeof p);
        p.struct_size = (uint32_t)sizeof p;
        if (n4m_method_param_info_v1(method, i, &p) != N4M_OK || strcmp(p.name, param) != 0)
            continue;
        int64_t count = 0;
        if (!p.has_default || p.default_length != 1) return 0;
        if (p.type == N4M_METHOD_PARAM_DOUBLE)
            return n4m_method_param_default_double(method, i, out, 1, &count) == N4M_OK;
        int64_t value = 0;
        if (n4m_method_param_default_int(method, i, &value, 1, &count) != N4M_OK) return 0;
        *out = (double)value;
        return 1;
    }
    return 0;
}

/* Position of a parameter of the method, or -1. */
static inline int32_t n4m_descriptor_param(int32_t method, const char* param) {
    n4m_param_info_v1_t p;
    memset(&p, 0, sizeof p);
    p.struct_size = (uint32_t)sizeof p;
    for (int32_t i = 0; method >= 0 && n4m_method_param_info_v1(method, i, &p) == N4M_OK; ++i) {
        if (strcmp(p.name, param) == 0) return i;
        memset(&p, 0, sizeof p);
        p.struct_size = (uint32_t)sizeof p;
    }
    return -1;
}

/* The first `n_operators` operators of the bank that the method declares by
 * default (op_kinds, param_offsets, op_params); all of them when it is < 1. */
static inline n4m_status_t n4m_descriptor_operator_bank(int32_t method, int32_t n_operators,
                                                        n4m_operator_bank_t** out) {
    enum { N4M_BANK_MAX = 64 };
    int64_t kinds[N4M_BANK_MAX], offsets[N4M_BANK_MAX + 1];
    double params[4 * N4M_BANK_MAX];
    int64_t n_kinds = 0, n_offsets = 0, n_params = 0;
    *out = NULL;
    if (n4m_method_param_default_int(method, n4m_descriptor_param(method, "op_kinds"), kinds,
                                     N4M_BANK_MAX, &n_kinds) != N4M_OK ||
        n4m_method_param_default_int(method, n4m_descriptor_param(method, "param_offsets"),
                                     offsets, N4M_BANK_MAX + 1, &n_offsets) != N4M_OK ||
        n4m_method_param_default_double(method, n4m_descriptor_param(method, "op_params"), params,
                                        4 * N4M_BANK_MAX, &n_params) != N4M_OK ||
        n_offsets != n_kinds + 1)
        return N4M_ERR_UNSUPPORTED;
    if (n_operators < 1 || n_operators > n_kinds) n_operators = (int32_t)n_kinds;
    n4m_status_t st = n4m_operator_bank_create(out);
    for (int32_t i = 0; st == N4M_OK && i < n_operators; ++i)
        st = n4m_operator_bank_add(*out, (n4m_operator_kind_t)kinds[i], params + offsets[i],
                                   (int32_t)(offsets[i + 1] - offsets[i]));
    if (st != N4M_OK) {
        n4m_operator_bank_destroy(*out);
        *out = NULL;
    }
    return st;
}

/* The contiguous folds that a native role uses for `cv`: row i is in the test
 * set of fold i * cv / n. */
static inline n4m_status_t n4m_contiguous_plan(int64_t n, int64_t cv, n4m_validation_plan_t** out) {
    *out = NULL;
    if (cv < 2 || cv > n) return N4M_ERR_INVALID_ARGUMENT;
    int64_t* rows = (int64_t*)malloc((size_t)n * 2u * sizeof *rows);
    if (rows == NULL) return N4M_ERR_OUT_OF_MEMORY;
    n4m_status_t st = n4m_validation_plan_create(out);
    if (st == N4M_OK) st = n4m_validation_plan_set_n_samples(*out, n);
    for (int64_t fold = 0; st == N4M_OK && fold < cv; ++fold) {
        int64_t n_train = 0, n_test = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (i * cv / n == fold) rows[n + n_test++] = i;
            else rows[n_train++] = i;
        }
        st = n4m_validation_plan_add_fold(*out, rows, n_train, rows + n, n_test);
    }
    free(rows);
    if (st != N4M_OK) {
        n4m_validation_plan_destroy(*out);
        *out = NULL;
    }
    return st;
}

#endif /* N4M_DESCRIPTOR_DEFAULTS_H */
