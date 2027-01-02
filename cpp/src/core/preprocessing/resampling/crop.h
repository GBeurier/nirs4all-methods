/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#ifndef N4M_CORE_PP_RESAMPLING_CROP_H
#define N4M_CORE_PP_RESAMPLING_CROP_H

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_crop_state_t n4m_pp_crop_state_t;

static inline int64_t n4m_pp_crop_bound(int64_t index, int64_t width) {
    if (index < 0) return index < -width ? 0 : width + index;
    return index > width ? width : index;
}

n4m_pp_crop_state_t* n4m_pp_crop_state_new(int64_t start, int64_t end);

void n4m_pp_crop_state_free(n4m_pp_crop_state_t* state);

/* Compute the output column count for a given input column count. Returns 0
 * for degenerate cases (start >= cols, etc.). */
int64_t n4m_pp_crop_output_cols_helper(const n4m_pp_crop_state_t* state,
                                        int64_t input_cols);

n4m_status_t n4m_pp_crop_apply(const n4m_pp_crop_state_t* state,
                                const double* X,
                                int64_t rows, int64_t cols,
                                int64_t out_cols,
                                double* out);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_PP_RESAMPLING_CROP_H */
