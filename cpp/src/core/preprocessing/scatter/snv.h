/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for the Standard Normal Variate (SNV) row-wise
 * preprocessing operator. The public C ABI lives in n4m.h and is
 * implemented in c_api/c_api_preprocessing.cpp which wraps this engine.
 *
 * Reference: nirs4all.operators.transforms.scalers.StandardNormalVariate
 * (operating on axis=1, with optional centering and scaling, ddof for std).
 *
 * Numerical contract:
 *   - mean is the arithmetic mean across cols of each row.
 *   - std is the population (ddof=0) or sample (ddof>0) standard deviation.
 *   - A zero std leaves the row unscaled (nirs4all `std[std == 0] = 1.0`).
 *   - A constant finite row maps to exact zeros when centred and is never
 *     scaled; finite rows are computed on power-of-two rescaled values with
 *     compensated sums (no overflow or underflow); a non-finite result for a
 *     finite row is N4M_ERR_NUMERICAL_FAILURE; rows with NaN/Inf propagate
 *     them (see snv.c).
 */
#ifndef N4M_CORE_PP_SCATTER_SNV_H
#define N4M_CORE_PP_SCATTER_SNV_H

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_snv_state_t n4m_pp_snv_state_t;

/* Allocate a new SNV state. `with_mean` / `with_std` are booleans (any
 * non-zero int means enabled); `ddof` must be 0 or positive but is not
 * upper-bounded here. A nonempty apply with scaling refuses ddof >= cols
 * before writing output/bounds; centering-only does not use variance. */
n4m_pp_snv_state_t* n4m_pp_snv_state_new(int with_mean, int with_std, int ddof);
n4m_pp_snv_state_t* n4m_pp_snv_state_new_with_policy(
    int with_mean, int with_std, int ddof, int nan_on_zero_spread);

/* Release a state allocated by n4m_pp_snv_state_new. NULL-safe. */
void n4m_pp_snv_state_free(n4m_pp_snv_state_t* state);

/* Apply SNV row-wise on the row-major buffer X (shape rows x cols), writing
 * the result to `out` (same shape, may equal X for in-place operation). */
n4m_status_t n4m_pp_snv_apply(const n4m_pp_snv_state_t* state,
                              const double* X, int64_t rows, int64_t cols,
                              double* out);

/* Same, and, when row_bounds is non-NULL, one first-order rounding bound per
 * row on the absolute error of every output entry (see snv.c): 0 for constant
 * rows, NaN for rows with NaN/Inf or when the state does not centre and scale. */
n4m_status_t n4m_pp_snv_apply_bounded(const n4m_pp_snv_state_t* state,
                                      const double* X, int64_t rows, int64_t cols,
                                      double* out, double* row_bounds);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_PP_SCATTER_SNV_H */
