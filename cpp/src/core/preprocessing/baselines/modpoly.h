/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * ModPoly — modified polynomial baseline (see modpoly.c): `use_original`
 * clips against the original row (Lieber & Mahadevan-Jansen 2003, R
 * baseline::modpolyfit), otherwise against the previous modified spectrum
 * (Gan, Ruan & Mo 2006, pybaselines modpoly default).
 *
 * Output: original_y - z_final (baseline-subtracted spectrum).
 */
#ifndef N4M_CORE_PREPROCESSING_BASELINES_MODPOLY_H
#define N4M_CORE_PREPROCESSING_BASELINES_MODPOLY_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_modpoly_state_t n4m_pp_modpoly_state_t;

n4m_pp_modpoly_state_t* n4m_pp_modpoly_state_new(int32_t polyorder,
                                                   int32_t max_iter,
                                                   double tol);
n4m_pp_modpoly_state_t* n4m_pp_modpoly_state_new_v2(int32_t polyorder,
                                                     int32_t max_iter,
                                                     double tol,
                                                     int32_t use_original);
void                     n4m_pp_modpoly_state_free(n4m_pp_modpoly_state_t* state);

n4m_status_t n4m_pp_modpoly_state_apply(const n4m_pp_modpoly_state_t* state,
                                         const double* X,
                                         int64_t rows, int64_t cols,
                                         double* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_PREPROCESSING_BASELINES_MODPOLY_H */
