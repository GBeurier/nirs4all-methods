/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */

#include "pairwise.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* GCC vectorizes the plain loops across the columns, which costs more in
 * shuffles than it gains. So the lanes are explicit vectors of two values. */
#if defined(__GNUC__)
typedef double lane_t __attribute__((vector_size(16)));
static inline lane_t spread(double value) {
    return (lane_t){value, value};
}
static inline lane_t magnitude(lane_t value) {
    typedef int64_t bits_t __attribute__((vector_size(16)));
    return (lane_t)((bits_t)value & (bits_t){INT64_MAX, INT64_MAX});
}
#else
typedef double lane_t;
static inline lane_t spread(double value) {
    return value;
}
static inline lane_t magnitude(lane_t value) {
    return fabs(value);
}
#endif

enum { N4M_WIDTH = sizeof(lane_t) / sizeof(double) };

static inline lane_t load(const double* values) {
    lane_t lane;
    memcpy(&lane, values, sizeof(lane));
    return lane;
}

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

#define N4M_BLOCK_KERNEL(name, term)                                                      \
    void name(const n4m_packed_rows_t* packed, int64_t block, const double* x,            \
              double out[N4M_PACK]) {                                                     \
        const int64_t cols = packed->cols;                                                \
        const double* values = packed->blocks + block * cols * N4M_PACK;                  \
        lane_t sum[N4M_PACK / N4M_WIDTH];                                                 \
        memset(sum, 0, sizeof(sum));                                                      \
        for (int64_t c = 0; c < cols; ++c, values += N4M_PACK) {                          \
            const lane_t value = spread(x[c]);                                            \
            for (int l = 0; l < N4M_PACK / N4M_WIDTH; ++l) {                              \
                const lane_t other = load(values + l * N4M_WIDTH);                        \
                sum[l] += (term);                                                         \
            }                                                                             \
        }                                                                                 \
        memcpy(out, sum, sizeof(sum));                                                    \
    }

N4M_BLOCK_KERNEL(n4m_block_squared_distances, (other - value) * (other - value))
N4M_BLOCK_KERNEL(n4m_block_absolute_distances, magnitude(other - value))
N4M_BLOCK_KERNEL(n4m_block_products, other * value)
