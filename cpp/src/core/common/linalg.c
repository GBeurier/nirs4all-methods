/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Shared dense linear algebra helpers (Householder QR + companions).
 *
 * Bit-exact replacement for the in-line QR previously duplicated in
 * emsc.c, savitzky_golay.c (main coef build) and savitzky_golay.c
 * (sg_fit_edge_left / sg_fit_edge_right). Same algorithm, same
 * arithmetic order — kept identical so the 3 QR copies elimination
 * doesn't shift any fixture byte.
 */

#include "linalg.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#include "dense.h"

/* Columns factored together when the matrix is wider. */
enum { PANEL = 32 };

/* Sums of squares below this value have lost entries to underflow. */
#define N4M_QR_SMALL 0x1p-900
/* Above this one the square of the reflector can overflow. */
#define N4M_QR_LARGE 0x1p+900

static double column_squares(const double* A, int64_t rows, int64_t cols, int64_t k) {
    double sum = 0.0;
    for (int64_t i = k; i < rows; ++i) {
        const double v = A[(size_t)i * (size_t)cols + (size_t)k];
        sum += v * v;
    }
    return sum;
}

/* Factors the columns first..last - 1 and applies their reflectors up to column
 * last - 1. */
static void factor_panel(double* A, int64_t rows, int64_t cols, int64_t first, int64_t last,
                         double* tau, int64_t* perm) {
    for (int64_t k = first; k < last && k < rows; ++k) {
        if (perm != NULL) {
            /* Recompute trailing norms. Downdating loses the last digits
             * precisely where a nearly aliased column needs them. */
            double best = -1.0;
            int64_t pivot = k;
            for (int64_t j = k; j < last; ++j) {
                double norm = 0.0;
                for (int64_t i = k; i < rows; ++i) {
                    const double v = A[i * cols + j];
                    norm += v * v;
                }
                if (norm > best) {
                    best = norm;
                    pivot = j;
                }
            }
            const int64_t tmp = perm[k];
            perm[k] = perm[pivot];
            perm[pivot] = tmp;
            for (int64_t i = 0; i < rows; ++i) {
                const double v = A[i * cols + k];
                A[i * cols + k] = A[i * cols + pivot];
                A[i * cols + pivot] = v;
            }
        }
        /* Compute ||A[k:rows, k]||. */
        double sigma = column_squares(A, rows, cols, k);
        /* A column of rounding noise, such as the rest of an equal column,
         * has squares below the normal range. Rescale it by a power of two:
         * the reflector does not depend on the scale. */
        int exponent = 0;
        if (!(sigma >= N4M_QR_SMALL && sigma <= N4M_QR_LARGE)) {
            double largest = 0.0;
            for (int64_t i = k; i < rows; ++i) {
                largest = fmax(largest, fabs(A[(size_t)i * (size_t)cols + (size_t)k]));
            }
            if (largest > 0.0 && isfinite(largest)) {
                (void)frexp(largest, &exponent);
                for (int64_t i = k; i < rows; ++i) {
                    double* v = A + (size_t)i * (size_t)cols + (size_t)k;
                    *v = ldexp(*v, -exponent);
                }
                sigma = column_squares(A, rows, cols, k);
            }
        }
        sigma = sqrt(sigma);
        const double Akk = A[(size_t)k * (size_t)cols + (size_t)k];
        const double alpha = (Akk >= 0.0) ? -sigma : sigma;
        if (sigma == 0.0) {
            tau[k] = 0.0;
            continue;
        }
        const double vk0 = Akk - alpha;
        /* ||v||^2 = vk0^2 + (sigma^2 - Akk^2). The parenthesised term loses
         * precision via catastrophic cancellation when the column is near
         * axis-aligned (Akk ~= +/-sigma). Use the algebraically-equal,
         * cancellation-free form:
         *   ||v||^2 = (Akk - alpha)^2 + sigma^2 - Akk^2
         *           = alpha^2 + sigma^2 - 2*Akk*alpha   (alpha^2 = sigma^2)
         *           = 2*sigma^2 - 2*Akk*alpha
         *           = -2*alpha*(Akk - alpha) = -2*alpha*vk0.
         * Because alpha = -sign(Akk)*sigma, vk0 = Akk - alpha is a sum of
         * same-sign terms (no cancellation), and -2*alpha*vk0 stays exact. */
        const double v_norm_sq = -2.0 * alpha * vk0;
        const double t = 2.0 / v_norm_sq * vk0 * vk0;
        const double inv_vk0 = 1.0 / vk0;
        A[(size_t)k * (size_t)cols + (size_t)k] = exponent ? ldexp(alpha, exponent) : alpha;
        for (int64_t i = k + 1; i < rows; ++i) {
            A[(size_t)i * (size_t)cols + (size_t)k] *= inv_vk0;
        }
        tau[k] = t;
        /* Apply the reflector to the other columns, one row after the other
         * because A is stored by rows. tau[k+1:] holds the coefficients: its
         * own values are written later. Each sum keeps its order. */
        for (int64_t j = k + 1; j < last; ++j) {
            tau[j] = A[(size_t)k * (size_t)cols + (size_t)j];
        }
        for (int64_t i = k + 1; i < rows; ++i) {
            const double* row = A + (size_t)i * (size_t)cols;
            const double vi = row[k];
            for (int64_t j = k + 1; j < last; ++j) {
                tau[j] += vi * row[j];
            }
        }
        for (int64_t j = k + 1; j < last; ++j) {
            tau[j] *= t;
            A[(size_t)k * (size_t)cols + (size_t)j] -= tau[j];
        }
        for (int64_t i = k + 1; i < rows; ++i) {
            double* row = A + (size_t)i * (size_t)cols;
            const double vi = row[k];
            for (int64_t j = k + 1; j < last; ++j) {
                row[j] -= tau[j] * vi;
            }
        }
    }
}

/* Applies the reflectors first..last - 1 all at once to the `right` columns of C, whose
 * first row is row `first`: H1 H2 ... = I - V T V' with T upper triangular, or its
 * transpose ... H2 H1. */
static n4m_status_t apply_panel(const double* A, int64_t rows, int64_t cols, int64_t first,
                                int64_t last, const double* tau, int transposed, double* C,
                                int64_t ldc, int64_t right) {
    const int64_t m = rows - first;
    const int64_t k = last - first;
    double* V = (double*)malloc((size_t)(m * k) * sizeof(double));
    double* W = (double*)calloc((size_t)(2 * k * right), sizeof(double));
    if (V == NULL || W == NULL) {
        free(V);
        free(W);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < m; ++i) {
        const double* row = A + (first + i) * cols + first;
        for (int64_t j = 0; j < k; ++j) V[i * k + j] = i > j ? row[j] : (i == j ? 1.0 : 0.0);
    }
    const n4m_strided_t by_column = {V, 1, k};
    double overlap[PANEL * PANEL] = {0.0};
    double T[PANEL * PANEL] = {0.0};
    n4m_status_t st = n4m_multiply_add(k, k, m, 1.0, by_column, (n4m_strided_t){V, k, 1}, overlap,
                                       k, N4M_UPPER);
    for (int64_t j = 0; j < k; ++j) {
        const double t = tau[first + j];
        T[j * k + j] = t;
        for (int64_t i = 0; i < j; ++i) {
            double sum = 0.0;
            for (int64_t l = i; l < j; ++l) sum += T[i * k + l] * overlap[l * k + j];
            T[i * k + j] = -t * sum;
        }
    }
    double* product = W + k * right;
    if (st == N4M_OK) {
        st = n4m_multiply_add(k, right, m, 1.0, by_column, (n4m_strided_t){C, ldc, 1}, W, right,
                              N4M_WHOLE);
    }
    if (st == N4M_OK) {
        const n4m_strided_t factor = {T, transposed ? 1 : k, transposed ? k : 1};
        st = n4m_multiply_add(k, right, k, 1.0, factor,
                              (n4m_strided_t){W, right, 1}, product, right, N4M_WHOLE);
    }
    if (st == N4M_OK) {
        st = n4m_multiply_add(m, right, k, -1.0, (n4m_strided_t){V, k, 1},
                              (n4m_strided_t){product, right, 1}, C, ldc, N4M_WHOLE);
    }
    free(V);
    free(W);
    return st;
}

void n4m_polynomial_basis(int64_t channels, int64_t terms, double* V) {
    for (int64_t i = 0; i < channels; ++i) {
        const double x =
            channels > 1 ? -1.0 + 2.0 * (double)i / (double)(channels - 1) : 0.0;
        double power = 1.0;
        for (int64_t j = 0; j < terms; ++j) {
            V[(size_t)i * (size_t)terms + (size_t)j] = power;
            power *= x;
        }
    }
}

void n4m_pivoted_panel(double* A, int64_t rows, int64_t cols, double* tau, int64_t* perm) {
    for (int64_t j = 0; j < cols; ++j) perm[j] = j;
    factor_panel(A, rows, cols, 0, cols, tau, perm);
}

n4m_status_t n4m_householder_qr(double* A, int64_t rows, int64_t cols, double* tau) {
    if (A == NULL || tau == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 1 || rows < cols) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* A narrow matrix gains nothing from the panels. */
    const int64_t width = cols <= 2 * PANEL ? cols : PANEL;
    for (int64_t first = 0; first < cols; first += width) {
        const int64_t last = first + width < cols ? first + width : cols;
        factor_panel(A, rows, cols, first, last, tau, NULL);
        if (last < cols) {
            const n4m_status_t st = apply_panel(A, rows, cols, first, last, tau, 1,
                                                A + first * cols + last, cols, cols - last);
            if (st != N4M_OK) return st;
        }
    }
    return N4M_OK;
}

static n4m_status_t apply_reflectors(const double* A, int64_t rows, int64_t cols,
                                     const double* tau, double* b, int backward) {
    if (A == NULL || tau == NULL || b == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 1 || rows < cols) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (int64_t step = 0; step < cols; ++step) {
        const int64_t k = backward ? cols - 1 - step : step;
        if (tau[k] == 0.0) continue;
        double dot = b[k];
        for (int64_t i = k + 1; i < rows; ++i) {
            dot += A[(size_t)i * (size_t)cols + (size_t)k] * b[i];
        }
        const double coef = tau[k] * dot;
        b[k] -= coef;
        for (int64_t i = k + 1; i < rows; ++i) {
            b[i] -= coef * A[(size_t)i * (size_t)cols + (size_t)k];
        }
    }
    return N4M_OK;
}

n4m_status_t n4m_apply_qt(const double* A, int64_t rows, int64_t cols,
                          const double* tau, double* b) {
    return apply_reflectors(A, rows, cols, tau, b, 0);
}

n4m_status_t n4m_apply_q(const double* A, int64_t rows, int64_t cols,
                         const double* tau, double* b) {
    return apply_reflectors(A, rows, cols, tau, b, 1);
}

n4m_status_t n4m_apply_q_block(const double* A, int64_t rows, int64_t cols,
                               const double* tau, double* B, int64_t q) {
    if (A == NULL || tau == NULL || B == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 1 || rows < cols || q < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (int64_t last = cols; last > 0;) {
        const int64_t first = (last - 1) / PANEL * PANEL;
        const n4m_status_t st =
            apply_panel(A, rows, cols, first, last, tau, 0, B + first * q, q, q);
        if (st != N4M_OK) return st;
        last = first;
    }
    return N4M_OK;
}

n4m_status_t n4m_back_solve_R(const double* A, int64_t rows, int64_t cols,
                              const double* y, double* x) {
    (void)rows;  /* only the storage stride matters; we read the upper block. */
    if (A == NULL || y == NULL || x == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 1 || rows < cols) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Reject a rank-deficient R relative to its largest diagonal: a diagonal
     * with |R_ii| <= rtol * max_j|R_jj| means R is (numerically) singular, so
     * the back-substitution would amplify it into a garbage huge solution.
     * Flag it as a numerical failure instead. rtol is a few ulps scaled by the
     * problem dimension — tight enough that well-conditioned solves are
     * unaffected, loose enough to catch exact / near-exact rank deficiency
     * (e.g. two identical design columns -> a zero pivot up to rounding). */
    double max_abs_diag = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        const double d = A[(size_t)i * (size_t)cols + (size_t)i];
        const double ad = (d < 0.0) ? -d : d;
        if (ad > max_abs_diag) {
            max_abs_diag = ad;
        }
    }
    const double rtol = 2.220446049250313e-16 * (double)cols * max_abs_diag;
    for (int64_t i = cols - 1; i >= 0; --i) {
        double s = y[i];
        for (int64_t j = i + 1; j < cols; ++j) {
            s -= A[(size_t)i * (size_t)cols + (size_t)j] * x[j];
        }
        const double diag = A[(size_t)i * (size_t)cols + (size_t)i];
        const double abs_diag = (diag < 0.0) ? -diag : diag;
        if (abs_diag <= rtol) {
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        x[i] = s / diag;
    }
    return N4M_OK;
}
