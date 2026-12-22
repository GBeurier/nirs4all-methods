/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
 *
 * Header-only helpers for bindings: read the default of a scalar parameter from
 * the native manifest instead of repeating its value in a wrapper. */

#ifndef N4M_DESCRIPTOR_DEFAULTS_H
#define N4M_DESCRIPTOR_DEFAULTS_H

#include <stdint.h>
#include <string.h>

#include "n4m/estimator.h"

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

#endif /* N4M_DESCRIPTOR_DEFAULTS_H */
