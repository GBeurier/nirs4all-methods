/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Blocked kernels for dense matrices of doubles.
 *
 * Pure C, no dependencies. INTERNAL: never exposed by the public ABI.
 */
#ifndef N4M_CORE_COMMON_DENSE_H
#define N4M_CORE_COMMON_DENSE_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A matrix seen through its strides: element (i, j) is data[i * down + j * across]. */
typedef struct {
    const double* data;
    int64_t down;
    int64_t across;
} n4m_strided_t;

enum { N4M_WHOLE = 0, N4M_UPPER = 1 };

/* C += sign * A B, with A (m x depth), B (depth x n), C (m x n, row-major with
 * stride ldc) and sign 1 or -1. Each element adds its products in the order of
 * the depth, so the result has the bits of the plain loop on every processor.
 * N4M_UPPER: only the elements on and above the diagonal are asked for. The
 * others are left with arbitrary values. */
n4m_status_t n4m_multiply_add(int64_t m, int64_t n, int64_t depth, double sign, n4m_strided_t A,
                              n4m_strided_t B, double* C, int64_t ldc, int part);

/* Compensated A B (Ogita, Rump and Oishi's Sum2): S holds the plain sums of the rounded
 * products and E the sums of their errors, both (m x n) row-major and replaced. The
 * result is S + E. Same order and same bits as the plain loop on every processor. */
void n4m_compensated_multiply(int64_t m, int64_t n, int64_t depth, n4m_strided_t A, n4m_strided_t B,
                              double* S, double* E, int part);

/* y = A x and y = A' x for the (rows x cols) row-major A with stride ld. The sums keep
 * the order of the plain loops. */
void n4m_multiply_vector(const double* A, int64_t rows, int64_t cols, int64_t ld, const double* x,
                         double* y);
void n4m_multiply_transposed_vector(const double* A, int64_t rows, int64_t cols, int64_t ld,
                                    const double* x, double* y);

/* One pass of rotations over the columns first + count, ..., first: for i from
 * first + count - 1 down to first, with (c, s) = turns[2 k], turns[2 k + 1] and
 * k = first + count - 1 - i,
 *   (column i, column i + 1) <- (c column i - s column i + 1, s column i + c column i + 1). */
typedef struct {
    int64_t first;
    int64_t count;
    const double* turns;
} n4m_rotations_t;

/* Applies the passes in order to the (rows x cols) row-major V. */
n4m_status_t n4m_rotate_columns(double* V, int64_t rows, int64_t cols,
                                const n4m_rotations_t* passes, int64_t count);

/* Factor R'R of a symmetric positive definite matrix. Reads and writes the upper
 * triangle of the (n x n) row-major A. N4M_ERR_NUMERICAL_FAILURE when a pivot is
 * not positive. */
n4m_status_t n4m_cholesky(double* A, int64_t n);

/* Solves R'X = B, then R'R X = B, in place for the q columns of the (n x q) row-major B. */
n4m_status_t n4m_forward_solve(const double* R, int64_t n, double* B, int64_t q);
n4m_status_t n4m_cholesky_solve(const double* R, int64_t n, double* B, int64_t q);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* N4M_CORE_COMMON_DENSE_H */
