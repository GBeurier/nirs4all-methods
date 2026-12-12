/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * IModPoly — improved modified polynomial baseline (Zhao, Lui, McLean and
 * Zeng 2007); see imodpoly.c. `mask_initial_peaks` removes the major peak
 * points after the first fit; `deviation_all` computes DEV over every point
 * (pybaselines) instead of the retained points (the paper).
 */
#ifndef N4M_CORE_PREPROCESSING_BASELINES_IMODPOLY_H
#define N4M_CORE_PREPROCESSING_BASELINES_IMODPOLY_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_imodpoly_state_t n4m_pp_imodpoly_state_t;

n4m_pp_imodpoly_state_t* n4m_pp_imodpoly_state_new(int32_t polyorder,
                                                     int32_t max_iter,
                                                     double tol);
n4m_pp_imodpoly_state_t* n4m_pp_imodpoly_state_new_v2(int32_t polyorder,
                                                       int32_t max_iter,
                                                       double tol,
                                                       int32_t mask_initial_peaks,
                                                       int32_t deviation_all);
void                      n4m_pp_imodpoly_state_free(n4m_pp_imodpoly_state_t* state);

n4m_status_t n4m_pp_imodpoly_state_apply(const n4m_pp_imodpoly_state_t* state,
                                          const double* X,
                                          int64_t rows, int64_t cols,
                                          double* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_PREPROCESSING_BASELINES_IMODPOLY_H */
