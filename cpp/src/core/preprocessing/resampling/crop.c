/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* Column slice [start, end), resolved against each input width. */
#include "crop.h"

#include <stdlib.h>
#include <string.h>

struct n4m_pp_crop_state_t {
    int64_t start;
    int64_t end;
};

n4m_pp_crop_state_t* n4m_pp_crop_state_new(int64_t start, int64_t end) {
    n4m_pp_crop_state_t* s = (n4m_pp_crop_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->start = start;
    s->end   = end;
    return s;
}

void n4m_pp_crop_state_free(n4m_pp_crop_state_t* state) {
    free(state);
}

int64_t n4m_pp_crop_output_cols_helper(const n4m_pp_crop_state_t* state,
                                        int64_t input_cols) {
    if (state == NULL || input_cols <= 0) {
        return 0;
    }
    const int64_t start = n4m_pp_crop_bound(state->start, input_cols);
    const int64_t end = n4m_pp_crop_bound(state->end, input_cols);
    return end > start ? end - start : 0;
}

n4m_status_t n4m_pp_crop_apply(const n4m_pp_crop_state_t* state,
                                const double* X,
                                int64_t rows, int64_t cols,
                                int64_t out_cols,
                                double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0 || out_cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int64_t expected_out = n4m_pp_crop_output_cols_helper(state, cols);
    if (expected_out == 0) return N4M_ERR_INVALID_ARGUMENT;
    const int64_t start = n4m_pp_crop_bound(state->start, cols);
    if (out_cols != expected_out) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (rows == 0 || out_cols == 0) {
        return N4M_OK;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const double* src = X + (size_t)i * (size_t)cols + (size_t)start;
        double* dst = out + (size_t)i * (size_t)out_cols;
        memcpy(dst, src, (size_t)out_cols * sizeof(double));
    }
    return N4M_OK;
}
