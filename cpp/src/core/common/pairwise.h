/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Distances between one row and eight others at the same time.
 *
 * The rows of a matrix are packed once in blocks of eight, so that eight sums
 * advance together in the vector registers. Each sum runs over the columns in
 * order, and has the bits of the plain loop on two rows.
 *
 * Pure C, no dependencies. INTERNAL: never exposed by the public ABI.
 */
#ifndef N4M_CORE_COMMON_PAIRWISE_H
#define N4M_CORE_COMMON_PAIRWISE_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { N4M_PACK = 8 };

typedef struct {
    double* blocks; /* block, then column, then the eight rows of the block */
    int64_t rows;
    int64_t cols;
    int64_t count; /* of blocks. The last one is completed with zeros. */
} n4m_packed_rows_t;

n4m_status_t n4m_pack_rows(const double* X, int64_t rows, int64_t cols, n4m_packed_rows_t* out);
void n4m_packed_rows_free(n4m_packed_rows_t* packed);

/* For each row r of the block: sum of (r - x)^2, of |r - x|, or of r * x. */
void n4m_block_squared_distances(const n4m_packed_rows_t* packed, int64_t block, const double* x,
                                 double out[N4M_PACK]);
void n4m_block_absolute_distances(const n4m_packed_rows_t* packed, int64_t block, const double* x,
                                  double out[N4M_PACK]);
void n4m_block_products(const n4m_packed_rows_t* packed, int64_t block, const double* x,
                        double out[N4M_PACK]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* N4M_CORE_COMMON_PAIRWISE_H */
