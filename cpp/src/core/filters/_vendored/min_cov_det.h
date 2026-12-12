/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* FAST-MCD (Rousseeuw and Van Driessen, 1999), internal. */
#ifndef N4M_CORE_FILTERS_VENDORED_MIN_COV_DET_H
#define N4M_CORE_FILTERS_VENDORED_MIN_COV_DET_H

#include <stdint.h>

#include "core/common/draws.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_mcd_t n4m_mcd_t;

n4m_mcd_t* n4m_mcd_new(void);
void       n4m_mcd_free(n4m_mcd_t* mcd);

/* Draws: 500 permutations of 0..rows-1, one per elemental start. */
n4m_status_t n4m_mcd_fit(n4m_mcd_t* mcd,
                          const double* X, int64_t rows, int64_t cols,
                          n4m_draws* draws);

/* Compute squared Mahalanobis distances per row of X (X_rows, cols) against
 * the fitted location + precision. Writes to ``mahal_sq`` (X_rows,). */
n4m_status_t n4m_mcd_mahalanobis_sq(const n4m_mcd_t* mcd,
                                     const double* X, int64_t X_rows,
                                     int64_t cols, double* mahal_sq);

/* Access the fitted location (length cols). Returns NULL if not fitted. */
const double* n4m_mcd_location(const n4m_mcd_t* mcd);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_FILTERS_VENDORED_MIN_COV_DET_H */
