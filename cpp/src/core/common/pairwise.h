/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Distances between one row and sixteen others at the same time.
 *
 * The rows of a matrix are packed once in blocks of sixteen, so that sixteen sums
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

enum { N4M_PACK = 16 };

typedef struct {
    double* blocks; /* block, then column, then the sixteen rows of the block */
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

/* Sums of (r - x)^2 between the (count x cols) rows of X and every packed row r, into the
 * (count x rows) out. Some N4M_PACK rows of X at a time make the best use of the caches. */
void n4m_squared_distances(const n4m_packed_rows_t* packed, const double* X, int64_t count,
                           double* out);

/* The k smallest values, in the order (value, position), without position `skip` (-1 for
 * none). k must not exceed the number of values left. */
void n4m_smallest(const double* values, int64_t count, int64_t skip, int64_t k, double* smallest,
                  int64_t* positions);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* N4M_CORE_COMMON_PAIRWISE_H */
