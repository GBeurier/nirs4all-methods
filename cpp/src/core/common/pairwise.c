/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */

#include "pairwise.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

n4m_status_t n4m_pack_rows(const double* X, int64_t rows, int64_t cols, n4m_packed_rows_t* out) {
    const int64_t count = (rows + N4M_PACK - 1) / N4M_PACK;
    /* One value at least, so that a matrix without columns has a buffer. */
    double* blocks = (double*)calloc((size_t)count * (size_t)cols * N4M_PACK + 1, sizeof(double));
    if (blocks == NULL) return N4M_ERR_OUT_OF_MEMORY;
    for (int64_t i = 0; i < rows; ++i) {
        double* block = blocks + (i / N4M_PACK) * cols * N4M_PACK + i % N4M_PACK;
        for (int64_t c = 0; c < cols; ++c) block[c * N4M_PACK] = X[i * cols + c];
    }
    out->blocks = blocks;
    out->rows = rows;
    out->cols = cols;
    out->count = count;
    return N4M_OK;
}

void n4m_packed_rows_free(n4m_packed_rows_t* packed) {
    free(packed->blocks);
    packed->blocks = NULL;
}

/* GCC vectorizes the plain loops across the columns, which costs more in shuffles than it
 * gains. So the lanes are explicit vectors of `width` values. */
#if defined(__GNUC__)
#define N4M_LANES(name, width, attributes, term)                                          \
    attributes static void name(const double* values, const double* x, int64_t cols,      \
                                double* out) {                                            \
        typedef double lane_t __attribute__((vector_size(width * 8)));                    \
        lane_t sum[N4M_PACK / width];                                                     \
        memset(sum, 0, sizeof(sum));                                                      \
        for (int64_t c = 0; c < cols; ++c, values += N4M_PACK) {                          \
            for (int l = 0; l < N4M_PACK / width; ++l) {                                  \
                lane_t other;                                                             \
                memcpy(&other, values + l * width, sizeof(other));                        \
                sum[l] += term;                                                           \
            }                                                                             \
        }                                                                                 \
        memcpy(out, sum, sizeof(sum));                                                    \
    }
/* The absolute value clears the sign bits. */
#define N4M_MAGNITUDE(width, value)                                                       \
    ((lane_t)((int64_t __attribute__((vector_size(width * 8))))(value) & INT64_MAX))
#if defined(__x86_64__)
/* No fused multiply-add: it would change the bits. */
#define N4M_BLOCK_KERNEL(name, term, portable_term)                                       \
    N4M_LANES(name##_portable, 2, , portable_term)                                        \
    N4M_LANES(name##_avx2, 4, __attribute__((target("avx2"))), term)                      \
    void name(const n4m_packed_rows_t* packed, int64_t block, const double* x,            \
              double out[N4M_PACK]) {                                                     \
        const double* values = packed->blocks + block * packed->cols * N4M_PACK;          \
        (__builtin_cpu_supports("avx2") ? name##_avx2 : name##_portable)(                 \
            values, x, packed->cols, out);                                                \
    }
#else
#define N4M_BLOCK_KERNEL(name, term, portable_term)                                       \
    N4M_LANES(name##_portable, 2, , portable_term)                                        \
    void name(const n4m_packed_rows_t* packed, int64_t block, const double* x,            \
              double out[N4M_PACK]) {                                                     \
        name##_portable(packed->blocks + block * packed->cols * N4M_PACK, x,              \
                        packed->cols, out);                                               \
    }
#endif
#else
#define N4M_MAGNITUDE(width, value) fabs(value)
#define N4M_BLOCK_KERNEL(name, term, portable_term)                                       \
    void name(const n4m_packed_rows_t* packed, int64_t block, const double* x,            \
              double out[N4M_PACK]) {                                                     \
        const double* values = packed->blocks + block * packed->cols * N4M_PACK;          \
        memset(out, 0, N4M_PACK * sizeof(double));                                        \
        for (int64_t c = 0; c < packed->cols; ++c, values += N4M_PACK) {                  \
            for (int l = 0; l < N4M_PACK; ++l) {                                          \
                const double other = values[l];                                           \
                out[l] += portable_term;                                                  \
            }                                                                             \
        }                                                                                 \
    }
#endif

N4M_BLOCK_KERNEL(n4m_block_squared_distances, (other - x[c]) * (other - x[c]),
                 (other - x[c]) * (other - x[c]))
N4M_BLOCK_KERNEL(n4m_block_absolute_distances, N4M_MAGNITUDE(4, other - x[c]),
                 N4M_MAGNITUDE(2, other - x[c]))
N4M_BLOCK_KERNEL(n4m_block_products, other * x[c], other * x[c])

void n4m_squared_distances(const n4m_packed_rows_t* packed, const double* X, int64_t count,
                           double* out) {
    for (int64_t block = 0; block < packed->count; ++block) {
        const int64_t first = block * N4M_PACK;
        const int64_t left = packed->rows - first;
        const size_t used = (size_t)(left < N4M_PACK ? left : N4M_PACK);
        for (int64_t i = 0; i < count; ++i) {
            double near[N4M_PACK];
            n4m_block_squared_distances(packed, block, X + i * packed->cols, near);
            memcpy(out + i * packed->rows + first, near, used * sizeof(double));
        }
    }
}

void n4m_smallest(const double* values, int64_t count, int64_t skip, int64_t k, double* smallest,
                  int64_t* positions) {
    int64_t found = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (i == skip || (found == k && !(values[i] < smallest[k - 1]))) continue;
        int64_t at = found < k ? found++ : k - 1;
        for (; at > 0 && values[i] < smallest[at - 1]; --at) {
            smallest[at] = smallest[at - 1];
            positions[at] = positions[at - 1];
        }
        smallest[at] = values[i];
        positions[at] = i;
    }
}
