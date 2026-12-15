/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * ToAbsorbance — element-wise log10 conversion from reflectance/transmittance
 * to absorbance.
 *
 * With clipping, floor the fraction at epsilon when positive.
 * Without clipping, require positive fractions and ignore epsilon.
 */
#ifndef N4M_CORE_PP_SIGNAL_CONVERSION_TO_ABSORBANCE_H
#define N4M_CORE_PP_SIGNAL_CONVERSION_TO_ABSORBANCE_H

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_to_absorbance_state_t n4m_pp_to_absorbance_state_t;

n4m_pp_to_absorbance_state_t* n4m_pp_to_absorbance_state_new(
    int is_percent, double epsilon, int clip_negative);

void n4m_pp_to_absorbance_state_free(n4m_pp_to_absorbance_state_t* state);

n4m_status_t n4m_pp_to_absorbance_apply(
    const n4m_pp_to_absorbance_state_t* state,
    const double* X, int64_t rows, int64_t cols,
    double* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_PP_SIGNAL_CONVERSION_TO_ABSORBANCE_H */
