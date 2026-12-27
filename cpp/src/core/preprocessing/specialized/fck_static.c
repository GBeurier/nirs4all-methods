/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * FCKStaticTransformer reference implementation.
 *
 * Builds L = n_orders * n_scales kernels at `_create` time, then applies them
 * row-by-row to the input matrix. For each (alpha_a, scale_s) pair the kernel
 * is computed once via n4m_fck_kernel_1d with sigma=3.0; the L kernels are stored in a
 * single contiguous (L, kernel_size) double buffer with row-major layout:
 *
 *   kernels[l * kernel_size + k]    where l = a * n_scales + s
 *
 * (i.e., alpha varies slowest, matching the typical nested-loop ordering
 * `for a in alphas: for s in scales: emit kernel(a, s, K)`.)
 *
 * Convolution uses scipy.ndimage.convolve1d semantics with mode='nearest':
 *   - The kernel is reversed (h_rev[k] = h[K - 1 - k]) so that the
 *     correlation we apply implements a true convolution.
 *   - Out-of-range source indices are clamped to the nearest edge.
 *
 * The output layout is (n_samples, n_kernels, n_features) flattened as
 * (n_samples, n_kernels * n_features) along the inner-axis-contiguous form
 *
 *   out[i * (L * p) + l * p + j] = sum_{k=0}^{K-1} h_l_rev[k] *
 *                                     X[i * p + idx(j + k - lw)]
 *
 * where lw = (K - 1) / 2 and idx() clamps to the nearest edge.
 */

#include "fck_static.h"

#include <stdlib.h>
#include <string.h>

#include "core/common/fck_kernel.h"
#include "core/common/padding.h"

#define N4M_FCK_STATIC_SIGMA 3.0

struct n4m_pp_fck_static_state_t {
    int32_t kernel_size;     /* maximum K */
    int32_t before;          /* channels that a kernel reads before its own */
    n4m_pad_mode_t mode;
    int32_t n_kernels;       /* L = n_orders * n_scales */
    double* kernels;         /* reversed kernels, shape (L, K) row-major */
};

n4m_pp_fck_static_state_t* n4m_pp_fck_static_state_new(
    int32_t kernel_size,
    const double* alphas, int32_t n_orders,
    const double* scales, int32_t n_scales) {
    return n4m_pp_fck_static_bank(&kernel_size, 1, alphas, n_orders, scales, n_scales,
                                  N4M_FCK_STATIC_SIGMA, N4M_PAD_NEAREST, N4M_FCK_GAUSSIAN);
}

n4m_pp_fck_static_state_t* n4m_pp_fck_static_bank(
    const int32_t* sizes, int32_t count, const double* alphas, int32_t n_orders,
    const double* scales, int32_t n_scales, double sigma, int32_t mode, n4m_fck_family_t family) {
    if (!sizes || !alphas || !scales || n_orders < 1 || n_scales < 1 || count < 1 ||
        !(sigma > 0) || n_orders > INT32_MAX / n_scales / count) return NULL;
    int32_t kernel_size = 0;
    for (int32_t b = 0; b < count; ++b) {
        /* Only a centred kernel needs a middle place. */
        if (sizes[b] < 3 || (family == N4M_FCK_GAUSSIAN && sizes[b] % 2 == 0)) return NULL;
        if (kernel_size < sizes[b]) kernel_size = sizes[b];
    }
    const int32_t n_kernels = n_orders * n_scales * count;
    if ((size_t)n_kernels > SIZE_MAX / sizeof(double) / (size_t)kernel_size) return NULL;

    n4m_pp_fck_static_state_t* s =
        (n4m_pp_fck_static_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->kernel_size = kernel_size;
    s->before = family == N4M_FCK_GRUNWALD_LETNIKOV ? kernel_size - 1 : (kernel_size - 1) / 2;
    s->mode = (n4m_pad_mode_t)mode;
    s->n_kernels   = n_kernels;
    s->kernels     = (double*)malloc((size_t)n_kernels *
                                      (size_t)kernel_size * sizeof(double));
    if (s->kernels == NULL) {
        free(s);
        return NULL;
    }

    /* Build each kernel into a scratch buffer, then reverse-copy into the
     * destination so the apply loop can use a plain correlation sum. */
    double* scratch = (double*)malloc((size_t)kernel_size * sizeof(double));
    if (scratch == NULL) {
        free(s->kernels);
        free(s);
        return NULL;
    }

    for (int32_t a = 0; a < n_orders; ++a) {
        for (int32_t v = 0; v < n_scales; ++v) {
            for (int32_t b = 0; b < count; ++b) {
                const int32_t l = (a * n_scales + v) * count + b;
                const int32_t width = sizes[b];
                const int built = family == N4M_FCK_GRUNWALD_LETNIKOV
                    ? n4m_grunwald_letnikov_weights(alphas[a], scales[v], width, scratch)
                    : n4m_fck_kernel_1d(alphas[a], scales[v], sigma, width, scratch);
                if (built != 0) {
                    free(scratch); free(s->kernels); free(s);
                    return NULL;
                }
                double* dst = s->kernels + (size_t)l * (size_t)kernel_size;
                if (width < kernel_size) memset(dst, 0, (size_t)kernel_size * sizeof(double));
                /* The last place of a Grünwald-Letnikov row is the channel itself. */
                const int32_t start = s->before - (family == N4M_FCK_GRUNWALD_LETNIKOV ? width - 1 : (width - 1) / 2);
                for (int32_t k = 0; k < width; ++k)
                    dst[start + k] = scratch[width - 1 - k];
            }
        }
    }
    free(scratch);
    return s;
}

void n4m_pp_fck_static_state_free(n4m_pp_fck_static_state_t* state) {
    if (state == NULL) return;
    free(state->kernels);
    free(state);
}

int32_t n4m_pp_fck_static_state_n_kernels(
    const n4m_pp_fck_static_state_t* state) {
    return state == NULL ? 0 : state->n_kernels;
}

int32_t n4m_pp_fck_static_state_kernel_size(
    const n4m_pp_fck_static_state_t* state) {
    return state == NULL ? 0 : state->kernel_size;
}

int n4m_pp_fck_static_state_apply(const n4m_pp_fck_static_state_t* state,
                                   const double* X,
                                   int64_t rows, int64_t cols,
                                   double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return -1;
    }
    if (rows < 0 || cols < 0) {
        return -2;
    }
    if (rows == 0 || cols == 0) {
        return 0;
    }
    const int32_t K = state->kernel_size;
    const int32_t L = state->n_kernels;
    const int32_t lw = state->before;
    const double* kernels = state->kernels;

    for (int64_t r = 0; r < rows; ++r) {
        const double* row_in  = X + (size_t)r * (size_t)cols;
        double*       row_out = out + (size_t)r * (size_t)L * (size_t)cols;
        for (int32_t l = 0; l < L; ++l) {
            const double* h_rev = kernels + (size_t)l * (size_t)K;
            double* out_band = row_out + (size_t)l * (size_t)cols;
            for (int64_t j = 0; j < cols; ++j) {
                double acc = 0.0;
                for (int32_t k = 0; k < K; ++k) {
                    const int64_t src_idx = j + (int64_t)k - (int64_t)lw;
                    const int64_t resolved = (src_idx >= 0 && src_idx < cols) ? src_idx
                        : n4m_pad_resolve_index(src_idx, cols, state->mode);
                    if (resolved >= 0) acc += h_rev[k] * row_in[resolved];
                }
                out_band[j] = acc;
            }
        }
    }
    return 0;
}
