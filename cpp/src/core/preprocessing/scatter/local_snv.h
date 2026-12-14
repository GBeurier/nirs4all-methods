/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Local Standard Normal Variate (LSNV) — per-sample sliding window SNV
 * along the feature axis.
 *
 * Pad each row with `window / 2` samples on each side (reflect, edge,
 * or constant). Standardize the center value with the local mean and
 * the population standard deviation, computed using centered differences.
 * A constant window produces zero.
 */
#ifndef N4M_CORE_PP_SCATTER_LOCAL_SNV_H
#define N4M_CORE_PP_SCATTER_LOCAL_SNV_H

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

/* n4m_pp_lsnv_pad_mode_t is declared in n4m/n4m.h (public). */

typedef struct n4m_pp_lsnv_state_t n4m_pp_lsnv_state_t;

/* `window` must be odd and >= 3. Returns NULL on allocation failure or
 * invalid parameters. */
n4m_pp_lsnv_state_t* n4m_pp_lsnv_state_new(int32_t window,
                                           n4m_pp_lsnv_pad_mode_t pad_mode,
                                           double constant_value);

void n4m_pp_lsnv_state_free(n4m_pp_lsnv_state_t* state);

n4m_pp_lsnv_state_t* n4m_pp_lsnv_state_new_ex(int32_t window, int32_t pad_mode,
                                            double constant_value, int truncate, int32_t ddof, int nan_on_constant);

n4m_status_t n4m_pp_lsnv_apply(const n4m_pp_lsnv_state_t* state,
                               const double* X, int64_t rows, int64_t cols,
                               double* out);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_PP_SCATTER_LOCAL_SNV_H */
