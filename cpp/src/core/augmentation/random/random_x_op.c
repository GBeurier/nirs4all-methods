/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "random_x_op.h"

#include <float.h>
#include <stdlib.h>
#include <string.h>

#include "../../common/rng_pcg64.h"

struct n4m_aug_random_x_op_state_t {
    int32_t op_kind;
    double  operator_range_min;
    double  operator_range_max;
    int     float32;
};

n4m_aug_random_x_op_state_t* n4m_aug_random_x_op_state_new(
    int32_t op_kind, double operator_range_min, double operator_range_max) {
    if (op_kind < 0 || op_kind > 2) return NULL;
    if (operator_range_min > operator_range_max) return NULL;
    n4m_aug_random_x_op_state_t* s =
        (n4m_aug_random_x_op_state_t*)calloc(1, sizeof(*s));
    if (s == NULL) return NULL;
    s->op_kind            = op_kind;
    s->operator_range_min = operator_range_min;
    s->operator_range_max = operator_range_max;
    return s;
}

void n4m_aug_random_x_op_state_free(n4m_aug_random_x_op_state_t* state) {
    free(state);
}

void n4m_aug_random_x_op_state_set_float32(n4m_aug_random_x_op_state_t* state) {
    state->float32 = 1;
}

static double clip_float32(double value) {
    const double limit = (double)FLT_MAX;
    if (value > limit) return limit;
    if (value < -limit) return -limit;
    return value;
}

n4m_status_t n4m_aug_random_x_op_state_apply(
    const n4m_aug_random_x_op_state_t* state,
    void* rng_void,
    const double* X, int64_t rows, int64_t cols,
    double* out) {
    if (state == NULL || X == NULL || out == NULL || rng_void == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (rows == 0 || cols == 0) {
        if (out != X) memcpy(out, X, (size_t)(rows * cols) * sizeof(double));
        return N4M_OK;
    }
    n4m_rng_pcg64* rng = (n4m_rng_pcg64*)rng_void;
    const double lo = state->operator_range_min;
    const double interval = state->operator_range_max - lo;
    const int64_t total = rows * cols;
    for (int64_t k = 0; k < total; ++k) {
        const double u = n4m_pcg64_engine_next_double(rng);
        double v = lo + u * interval;
        double x = X[k];
        if (state->float32) {
            x = (double)(float)clip_float32(x);
            v = (double)(float)clip_float32(v);
        }
        double r;
        switch (state->op_kind) {
            case N4M_AUG_RANDOM_X_OP_MUL: r = x * v; break;
            case N4M_AUG_RANDOM_X_OP_ADD: r = x + v; break;
            case N4M_AUG_RANDOM_X_OP_SUB: r = x - v; break;
            default:                     r = x;     break;
        }
        r = clip_float32(r);
        out[k] = state->float32 ? (double)(float)r : r;
    }
    return N4M_OK;
}
