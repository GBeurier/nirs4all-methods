/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */

#include "dense.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* A tile of TILE_ROWS x TILE_COLS elements stays in the registers, a panel of
 * DEPTH x TILE_COLS in the first cache, the packed blocks in the second one. */
enum { TILE_ROWS = 4, TILE_COLS = 8, DEPTH = 256, BLOCK_ROWS = 64, BLOCK_COLS = 384 };

typedef void (*tile_fn)(int64_t depth, const double* a, const double* b, double* c, int64_t ldc);

#if defined(__GNUC__)
/* One tile, two vectors of `width` columns at a time. */
#define N4M_TILE(name, width, attributes)                                                 \
    attributes static void name(int64_t depth, const double* a, const double* b,          \
                                double* c, int64_t ldc) {                                 \
        typedef double vector_t __attribute__((vector_size(width * 8)));                  \
        for (int start = 0; start < TILE_COLS; start += 2 * width) {                      \
            vector_t s00, s01, s10, s11, s20, s21, s30, s31;                              \
            memcpy(&s00, c + start, sizeof(s00));                                         \
            memcpy(&s01, c + start + width, sizeof(s01));                                 \
            memcpy(&s10, c + ldc + start, sizeof(s10));                                   \
            memcpy(&s11, c + ldc + start + width, sizeof(s11));                           \
            memcpy(&s20, c + 2 * ldc + start, sizeof(s20));                               \
            memcpy(&s21, c + 2 * ldc + start + width, sizeof(s21));                       \
            memcpy(&s30, c + 3 * ldc + start, sizeof(s30));                               \
            memcpy(&s31, c + 3 * ldc + start + width, sizeof(s31));                       \
            for (int64_t k = 0; k < depth; ++k) {                                         \
                const double* row = a + k * TILE_ROWS;                                    \
                vector_t b0, b1;                                                          \
                memcpy(&b0, b + k * TILE_COLS + start, sizeof(b0));                       \
                memcpy(&b1, b + k * TILE_COLS + start + width, sizeof(b1));               \
                s00 += row[0] * b0;                                                       \
                s01 += row[0] * b1;                                                       \
                s10 += row[1] * b0;                                                       \
                s11 += row[1] * b1;                                                       \
                s20 += row[2] * b0;                                                       \
                s21 += row[2] * b1;                                                       \
                s30 += row[3] * b0;                                                       \
                s31 += row[3] * b1;                                                       \
            }                                                                             \
            memcpy(c + start, &s00, sizeof(s00));                                         \
            memcpy(c + start + width, &s01, sizeof(s01));                                 \
            memcpy(c + ldc + start, &s10, sizeof(s10));                                   \
            memcpy(c + ldc + start + width, &s11, sizeof(s11));                           \
            memcpy(c + 2 * ldc + start, &s20, sizeof(s20));                               \
            memcpy(c + 2 * ldc + start + width, &s21, sizeof(s21));                       \
            memcpy(c + 3 * ldc + start, &s30, sizeof(s30));                               \
            memcpy(c + 3 * ldc + start + width, &s31, sizeof(s31));                       \
        }                                                                                 \
    }

N4M_TILE(tile_portable, 2, )
#if defined(__x86_64__)
/* No fused multiply-add: it would change the bits. */
N4M_TILE(tile_avx2, 4, __attribute__((target("avx2"))))
#endif
#else
static void tile_portable(int64_t depth, const double* a, const double* b, double* c,
                          int64_t ldc) {
    for (int64_t k = 0; k < depth; ++k) {
        for (int i = 0; i < TILE_ROWS; ++i) {
            for (int j = 0; j < TILE_COLS; ++j) {
                c[i * ldc + j] += a[k * TILE_ROWS + i] * b[k * TILE_COLS + j];
            }
        }
    }
}
#endif

static tile_fn best_tile(void) {
#if defined(__GNUC__) && defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) return tile_avx2;
#endif
    return tile_portable;
}

/* Packs `count` vectors of `depth` values in groups of `width`, completed with zeros.
 * `next` goes from a vector to the next one, `along` from a value to the next one. */
static void pack(const double* data, int64_t next, int64_t along, int64_t count, int64_t depth,
                 int64_t width, double sign, double* out) {
    for (int64_t first = 0; first < count; first += width) {
        const int64_t used = count - first < width ? count - first : width;
        /* Full panels of the right operand have unit scale. Expose a
         * fixed-size copy or transpose to the compiler, including for
         * transposed views with a large leading dimension. */
        if (width == TILE_COLS && used == TILE_COLS && sign == 1.0) {
            const double* base = data + first * next;
            if (next == 1) {
                for (int64_t k = 0; k < depth; ++k)
                    memcpy(out + k * TILE_COLS, base + k * along, TILE_COLS * sizeof(double));
            } else {
                for (int64_t k = 0; k < depth; ++k)
                    for (int l = 0; l < TILE_COLS; ++l)
                        out[k * TILE_COLS + l] = base[k * along + l * next];
            }
            out += depth * TILE_COLS;
            continue;
        }
        for (int64_t k = 0; k < depth; ++k, out += width) {
            const double* source = data + first * next + k * along;
            for (int64_t l = 0; l < used; ++l) out[l] = sign * source[l * next];
            for (int64_t l = used; l < width; ++l) out[l] = 0.0;
        }
    }
}

static int64_t smaller(int64_t a, int64_t b) {
    return a < b ? a : b;
}

/* The case of one column: no copy of A. */
static void multiply_add_vector(int64_t m, int64_t depth, double sign, n4m_strided_t A,
                                n4m_strided_t B, double* C, int64_t ldc) {
    if (A.across != 1) {
        /* A is read by columns. */
        for (int64_t k = 0; k < depth; ++k) {
            const double* a = A.data + k * A.across;
            const double b = sign * B.data[k * B.down];
            if (ldc == 1) {
                for (int64_t i = 0; i < m; ++i) C[i] += a[i] * b;
            } else {
                for (int64_t i = 0; i < m; ++i) C[i * ldc] += a[i] * b;
            }
        }
        return;
    }
    int64_t i = 0;
    for (; i + 4 <= m; i += 4) {
        const double* a = A.data + i * A.down;
        double* c = C + i * ldc;
        double s0 = c[0], s1 = c[ldc], s2 = c[2 * ldc], s3 = c[3 * ldc];
        for (int64_t k = 0; k < depth; ++k) {
            const double b = sign * B.data[k * B.down];
            s0 += a[k] * b;
            s1 += a[A.down + k] * b;
            s2 += a[2 * A.down + k] * b;
            s3 += a[3 * A.down + k] * b;
        }
        c[0] = s0;
        c[ldc] = s1;
        c[2 * ldc] = s2;
        c[3 * ldc] = s3;
    }
    for (; i < m; ++i) {
        for (int64_t k = 0; k < depth; ++k) {
            C[i * ldc] += A.data[i * A.down + k] * (sign * B.data[k * B.down]);
        }
    }
}

n4m_status_t n4m_multiply_add(int64_t m, int64_t n, int64_t depth, double sign, n4m_strided_t A,
                              n4m_strided_t B, double* C, int64_t ldc, int part) {
    if (m < 1 || n < 1 || depth < 1) return N4M_OK;
    if (n == 1 && (A.across == 1 || A.down == 1)) {
        multiply_add_vector(m, depth, sign, A, B, C, ldc);
        return N4M_OK;
    }
    if (m * n <= 4096 / depth) {
        /* Too small to be worth packing. */
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t k = 0; k < depth; ++k) {
                const double a = sign * A.data[i * A.down + k * A.across];
                const double* b = B.data + k * B.down;
                for (int64_t j = part == N4M_UPPER ? i : 0; j < n; ++j) {
                    C[i * ldc + j] += a * b[j * B.across];
                }
            }
        }
        return N4M_OK;
    }
    double* a = (double*)malloc((size_t)(BLOCK_ROWS * DEPTH) * sizeof(double));
    double* b = (double*)malloc((size_t)(BLOCK_COLS * DEPTH) * sizeof(double));
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    const tile_fn tile = best_tile();
    for (int64_t k = 0; k < depth; k += DEPTH) {
        const int64_t deep = smaller(depth - k, DEPTH);
        for (int64_t left = 0; left < n; left += BLOCK_COLS) {
            const int64_t cols = smaller(n - left, BLOCK_COLS);
            const int64_t last = part == N4M_UPPER ? smaller(m, left + cols) : m;
            pack(B.data + k * B.down + left * B.across, B.across, B.down, cols, deep, TILE_COLS,
                 1.0, b);
            for (int64_t top = 0; top < last; top += BLOCK_ROWS) {
                const int64_t rows = smaller(last - top, BLOCK_ROWS);
                pack(A.data + top * A.down + k * A.across, A.down, A.across, rows, deep,
                     TILE_ROWS, sign, a);
                for (int64_t j = 0; j < cols; j += TILE_COLS) {
                    const int64_t width = smaller(cols - j, TILE_COLS);
                    for (int64_t i = 0; i < rows; i += TILE_ROWS) {
                        if (part == N4M_UPPER && left + j + width <= top + i) break;
                        const int64_t height = smaller(rows - i, TILE_ROWS);
                        double* c = C + (top + i) * ldc + left + j;
                        if (height == TILE_ROWS && width == TILE_COLS) {
                            tile(deep, a + i * deep, b + j * deep, c, ldc);
                            continue;
                        }
                        double edge[TILE_ROWS * TILE_COLS] = {0.0};
                        for (int64_t r = 0; r < height; ++r) {
                            memcpy(edge + r * TILE_COLS, c + r * ldc, (size_t)width * sizeof(double));
                        }
                        tile(deep, a + i * deep, b + j * deep, edge, TILE_COLS);
                        for (int64_t r = 0; r < height; ++r) {
                            memcpy(c + r * ldc, edge + r * TILE_COLS, (size_t)width * sizeof(double));
                        }
                    }
                }
            }
        }
    }
    free(a);
    free(b);
    return N4M_OK;
}

/* One row of A against TILE_COLS packed columns of B. */
typedef void (*compensated_fn)(int64_t depth, const double* a, int64_t across, const double* b,
                               double* sums, double* errors);

#if defined(__GNUC__)
#define N4M_COMPENSATED(name, width, attributes)                                          \
    attributes static void name(int64_t depth, const double* a, int64_t across,           \
                                const double* b, double* sums, double* errors) {          \
        typedef double vector_t __attribute__((vector_size(width * 8)));                  \
        for (int start = 0; start < TILE_COLS; start += 2 * width) {                      \
            vector_t s0, s1, e0, e1;                                                      \
            memcpy(&s0, sums + start, sizeof(s0));                                        \
            memcpy(&s1, sums + start + width, sizeof(s1));                                \
            memcpy(&e0, errors + start, sizeof(e0));                                      \
            memcpy(&e1, errors + start + width, sizeof(e1));                              \
            for (int64_t k = 0; k < depth; ++k) {                                         \
                vector_t x0, x1;                                                          \
                memcpy(&x0, b + k * TILE_COLS + start, sizeof(x0));                       \
                memcpy(&x1, b + k * TILE_COLS + start + width, sizeof(x1));               \
                x0 *= a[k * across];                                                      \
                x1 *= a[k * across];                                                      \
                const vector_t t0 = s0 + x0, t1 = s1 + x1;                                \
                const vector_t part0 = t0 - s0, part1 = t1 - s1;                          \
                e0 += (s0 - (t0 - part0)) + (x0 - part0);                                 \
                e1 += (s1 - (t1 - part1)) + (x1 - part1);                                 \
                s0 = t0;                                                                  \
                s1 = t1;                                                                  \
            }                                                                             \
            memcpy(sums + start, &s0, sizeof(s0));                                        \
            memcpy(sums + start + width, &s1, sizeof(s1));                                \
            memcpy(errors + start, &e0, sizeof(e0));                                      \
            memcpy(errors + start + width, &e1, sizeof(e1));                              \
        }                                                                                 \
    }

N4M_COMPENSATED(compensated_portable, 2, )
#if defined(__x86_64__)
N4M_COMPENSATED(compensated_avx2, 4, __attribute__((target("avx2"))))
#endif
#else
static void compensated_portable(int64_t depth, const double* a, int64_t across, const double* b,
                                 double* sums, double* errors) {
    for (int64_t k = 0; k < depth; ++k) {
        for (int j = 0; j < TILE_COLS; ++j) {
            const double x = a[k * across] * b[k * TILE_COLS + j];
            const double t = sums[j] + x, part = t - sums[j];
            errors[j] += (sums[j] - (t - part)) + (x - part);
            sums[j] = t;
        }
    }
}
#endif

void n4m_compensated_multiply(int64_t m, int64_t n, int64_t depth, n4m_strided_t A, n4m_strided_t B,
                              double* S, double* E, int part) {
    compensated_fn tile = compensated_portable;
#if defined(__GNUC__) && defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) tile = compensated_avx2;
#endif
    memset(S, 0, (size_t)(m * n) * sizeof(double));
    memset(E, 0, (size_t)(m * n) * sizeof(double));
    double columns[DEPTH * TILE_COLS];
    for (int64_t from = 0; from < depth; from += DEPTH) {
        const int64_t deep = smaller(DEPTH, depth - from);
        for (int64_t j = 0; j < n; j += TILE_COLS) {
            const int64_t used = smaller(TILE_COLS, n - j);
            pack(B.data + from * B.down + j * B.across, B.across, B.down, used, deep, TILE_COLS, 1.0,
                 columns);
            const int64_t rows = part == N4M_UPPER ? smaller(m, j + used) : m;
            for (int64_t i = 0; i < rows; ++i) {
                double sums[TILE_COLS] = {0.0}, errors[TILE_COLS] = {0.0};
                memcpy(sums, S + i * n + j, (size_t)used * sizeof(double));
                memcpy(errors, E + i * n + j, (size_t)used * sizeof(double));
                tile(deep, A.data + i * A.down + from * A.across, A.across, columns, sums, errors);
                memcpy(S + i * n + j, sums, (size_t)used * sizeof(double));
                memcpy(E + i * n + j, errors, (size_t)used * sizeof(double));
            }
        }
    }
}

void n4m_multiply_vector(const double* A, int64_t rows, int64_t cols, int64_t ld, const double* x,
                         double* y) {
    int64_t i = 0;
    for (; i + 4 <= rows; i += 4) {
        const double* a = A + i * ld;
        const double* b = a + ld;
        const double* c = b + ld;
        const double* d = c + ld;
        double sa = 0.0, sb = 0.0, sc = 0.0, sd = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            sa += a[j] * x[j];
            sb += b[j] * x[j];
            sc += c[j] * x[j];
            sd += d[j] * x[j];
        }
        y[i] = sa;
        y[i + 1] = sb;
        y[i + 2] = sc;
        y[i + 3] = sd;
    }
    for (; i < rows; ++i) {
        double sum = 0.0;
        for (int64_t j = 0; j < cols; ++j) sum += A[i * ld + j] * x[j];
        y[i] = sum;
    }
}

void n4m_multiply_transposed_vector(const double* A, int64_t rows, int64_t cols, int64_t ld,
                                    const double* x, double* restrict y) {
    for (int64_t j = 0; j < cols; ++j) y[j] = 0.0;
    int64_t i = 0;
    for (; i + 4 <= rows; i += 4) {
        const double* a = A + i * ld;
        const double* b = a + ld;
        const double* c = b + ld;
        const double* d = c + ld;
        const double xa = x[i], xb = x[i + 1], xc = x[i + 2], xd = x[i + 3];
        for (int64_t j = 0; j < cols; ++j) {
            y[j] = y[j] + a[j] * xa + b[j] * xb + c[j] * xc + d[j] * xd;
        }
    }
    for (; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) y[j] += A[i * ld + j] * x[i];
    }
}

/* Rotations of TURNED rows at a time. `columns` holds them by column. Each step waits
 * for the one before, so four vectors advance together. */
enum { TURNED = 16 };
typedef void (*rotate_fn)(double* columns, const n4m_rotations_t* passes, int64_t count);

#if defined(__GNUC__)
#define N4M_ROTATE(name, width, attributes)                                                \
    attributes static void name(double* columns, const n4m_rotations_t* passes,            \
                                int64_t count) {                                           \
        typedef double vector_t __attribute__((vector_size(width * 8)));                   \
        for (int64_t pass = 0; pass < count; ++pass) {                                     \
            const double* turn = passes[pass].turns;                                       \
            const int64_t first = passes[pass].first;                                      \
            for (int start = 0; start < TURNED; start += 4 * width) {                      \
                double* at = columns + (first + passes[pass].count) * TURNED + start;      \
                vector_t old[4], now[4];                                                   \
                memcpy(old, at, sizeof(old));                                              \
                for (int64_t k = 0; k < passes[pass].count; ++k) {                         \
                    const double c = turn[2 * k], s = turn[2 * k + 1];                     \
                    memcpy(now, at - TURNED, sizeof(now));                                 \
                    const vector_t up[4] = {s * now[0] + c * old[0], s * now[1] + c * old[1],\
                                            s * now[2] + c * old[2], s * now[3] + c * old[3]};\
                    memcpy(at, up, sizeof(up));                                            \
                    old[0] = c * now[0] - s * old[0];                                      \
                    old[1] = c * now[1] - s * old[1];                                      \
                    old[2] = c * now[2] - s * old[2];                                      \
                    old[3] = c * now[3] - s * old[3];                                      \
                    at -= TURNED;                                                          \
                }                                                                          \
                memcpy(at, old, sizeof(old));                                              \
            }                                                                              \
        }                                                                                  \
    }

N4M_ROTATE(rotate_portable, 2, )
#if defined(__x86_64__)
N4M_ROTATE(rotate_avx2, 4, __attribute__((target("avx2"))))
#endif
#else
static void rotate_portable(double* columns, const n4m_rotations_t* passes, int64_t count) {
    for (int64_t pass = 0; pass < count; ++pass) {
        const double* turn = passes[pass].turns;
        double* at = columns + (passes[pass].first + passes[pass].count) * TURNED;
        for (int64_t k = 0; k < passes[pass].count; ++k, at -= TURNED) {
            for (int j = 0; j < TURNED; ++j) {
                const double before = at[j - TURNED];
                const double after = at[j];
                at[j] = turn[2 * k + 1] * before + turn[2 * k] * after;
                at[j - TURNED] = turn[2 * k] * before - turn[2 * k + 1] * after;
            }
        }
    }
}
#endif

static rotate_fn best_rotate(void) {
#if defined(__GNUC__) && defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) return rotate_avx2;
#endif
    return rotate_portable;
}

n4m_status_t n4m_rotate_columns(double* V, int64_t rows, int64_t cols,
                                const n4m_rotations_t* passes, int64_t count) {
    if (count < 1) return N4M_OK;
    int64_t from = cols;
    int64_t to = 0;
    for (int64_t pass = 0; pass < count; ++pass) {
        const int64_t last = passes[pass].first + passes[pass].count;
        if (passes[pass].first < from) from = passes[pass].first;
        if (last > to) to = last;
    }
    double* columns = (double*)malloc((size_t)(cols * TURNED) * sizeof(double));
    if (columns == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const rotate_fn rotate = best_rotate();
    for (int64_t row = 0; row < rows; row += TURNED) {
        const int64_t used = smaller(rows - row, TURNED);
        double* block = V + row * cols;
        for (int64_t j = from; j <= to; ++j) {
            for (int64_t r = 0; r < TURNED; ++r) {
                columns[j * TURNED + r] = r < used ? block[r * cols + j] : 0.0;
            }
        }
        rotate(columns, passes, count);
        for (int64_t j = from; j <= to; ++j) {
            for (int64_t r = 0; r < used; ++r) block[r * cols + j] = columns[j * TURNED + r];
        }
    }
    free(columns);
    return N4M_OK;
}

n4m_status_t n4m_cholesky(double* A, int64_t n) {
    enum { PANEL = 64 };
    for (int64_t start = 0; start < n; start += PANEL) {
        const int64_t end = smaller(n, start + PANEL);
        /* The rows of the panel, over their whole length. */
        for (int64_t k = start; k < end; ++k) {
            double* pivot_row = A + k * n;
            const double pivot = pivot_row[k];
            if (!(pivot > 0.0) || !isfinite(pivot)) return N4M_ERR_NUMERICAL_FAILURE;
            const double root = sqrt(pivot);
            for (int64_t j = k; j < n; ++j) pivot_row[j] /= root;
            for (int64_t i = k + 1; i < end; ++i) {
                const double factor = pivot_row[i];
                double* row = A + i * n;
                for (int64_t j = i; j < n; ++j) row[j] -= factor * pivot_row[j];
            }
        }
        const double* panel = A + start * n + end;
        const n4m_strided_t transposed = {panel, 1, n};
        const n4m_strided_t plain = {panel, n, 1};
        const n4m_status_t st =
            n4m_multiply_add(n - end, n - end, end - start, -1.0, transposed, plain,
                             A + end * n + end, n, N4M_UPPER);
        if (st != N4M_OK) return st;
    }
    return N4M_OK;
}

enum { SOLVE_BLOCK = 64 };

n4m_status_t n4m_forward_solve(const double* R, int64_t n, double* B, int64_t q) {
    for (int64_t start = 0; start < n; start += SOLVE_BLOCK) {
        const int64_t end = start + SOLVE_BLOCK < n ? start + SOLVE_BLOCK : n;
        for (int64_t k = start; k < end; ++k) {
            const double* row = R + k * n;
            double* solved = B + k * q;
            for (int64_t t = 0; t < q; ++t) solved[t] /= row[k];
            for (int64_t i = k + 1; i < end; ++i) {
                for (int64_t t = 0; t < q; ++t) B[i * q + t] -= row[i] * solved[t];
            }
        }
        if (end == n) break;
        const n4m_strided_t left = {R + start * n + end, 1, n}, right = {B + start * q, q, 1};
        const n4m_status_t st = n4m_multiply_add(n - end, q, end - start, -1.0, left, right,
                                                 B + end * q, q, N4M_WHOLE);
        if (st != N4M_OK) return st;
    }
    return N4M_OK;
}

n4m_status_t n4m_cholesky_solve(const double* R, int64_t n, double* B, int64_t q) {
    n4m_status_t st = n4m_forward_solve(R, n, B, q);
    for (int64_t end = n; end > 0 && st == N4M_OK; end -= SOLVE_BLOCK) {
        const int64_t start = end > SOLVE_BLOCK ? end - SOLVE_BLOCK : 0;
        if (end < n) {
            const n4m_strided_t left = {R + start * n + end, n, 1}, right = {B + end * q, q, 1};
            st = n4m_multiply_add(end - start, q, n - end, -1.0, left, right, B + start * q, q,
                                  N4M_WHOLE);
            if (st != N4M_OK) return st;
        }
        for (int64_t k = end; k-- > start; ) {
            const double* row = R + k * n;
            double* solved = B + k * q;
            for (int64_t j = k + 1; j < end; ++j) {
                for (int64_t t = 0; t < q; ++t) solved[t] -= row[j] * B[j * q + t];
            }
            for (int64_t t = 0; t < q; ++t) solved[t] /= row[k];
        }
    }
    return st;
}
