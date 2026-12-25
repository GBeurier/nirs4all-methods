/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#ifndef N4M_CORE_COMMON_FLAT_ROW_H
#define N4M_CORE_COMMON_FLAT_ROW_H

#include <math.h>
#include <stdint.h>

/* 1 if every value of the row is the same finite number. Filters give the exact
 * result of such a row: their coefficients would leave a rounding of 1e-16, and
 * a step such as SNV scales it up to values above 1. */
static inline int n4m_row_is_flat(const double* row, int64_t cols) {
    int64_t same = 1;
    while (same < cols && row[same] == row[0]) ++same;
    return same >= cols && isfinite(row[0]);
}

static inline void n4m_fill_row(double* row, int64_t cols, double value) {
    for (int64_t j = 0; j < cols; ++j) row[j] = value;
}

#endif
