/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#ifndef N4M_WAVELET_BAND_PROJECTION_H
#define N4M_WAVELET_BAND_PROJECTION_H

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "core/common/svd.h"

/* Assemble independent right singular vectors in the existing flattened
 * coordinate system. PCA callers also request a mean and optional whitening. */
static n4m_status_t band_projection(const double* F, int64_t rows, int64_t width,
                                    int32_t bands, const int64_t* lengths, double request,
                                    int whiten, double** mean, int64_t* rank, double** basis) {
    if (request < 1 || request != floor(request)) return N4M_ERR_INVALID_ARGUMENT;
    int64_t count = 0;
    for (int32_t b = 0; b < bands; ++b) {
        const int64_t limit = rows - (mean != NULL);
        const int64_t r = lengths[b] < limit ? lengths[b] : limit;
        count += request < (double)r ? (int64_t)request : r;
    }
    double* components = (double*)calloc((size_t)count * (size_t)width, sizeof(double));
    double* mu = mean ? (double*)calloc((size_t)width, sizeof(double)) : NULL;
    if (!components || (mean && !mu)) {
        free(mu); free(components);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    int64_t offset = 0, index = 0;
    for (int32_t b = 0; b < bands; ++b) {
        const int64_t n = lengths[b];
        const int64_t r = n < rows ? n : rows;
        const int64_t limit = (mean && r == rows) ? r - 1 : r;
        const int64_t k = request < (double)limit ? (int64_t)request : limit;
        double* x = (double*)malloc((size_t)rows * (size_t)n * sizeof(double));
        double* u = (double*)malloc((size_t)rows * (size_t)r * sizeof(double));
        double* s = (double*)malloc((size_t)r * sizeof(double));
        double* vt = (double*)malloc((size_t)r * (size_t)n * sizeof(double));
        n4m_status_t st = N4M_ERR_OUT_OF_MEMORY;
        if (x && u && s && vt) {
            for (int64_t i = 0; i < rows; ++i)
                memcpy(x + i * n, F + i * width + offset, (size_t)n * sizeof(double));
            if (mu) {
                for (int64_t j = 0; j < n; ++j) {
                    for (int64_t i = 0; i < rows; ++i) mu[offset + j] += x[i * n + j];
                    mu[offset + j] /= (double)rows;
                    for (int64_t i = 0; i < rows; ++i) x[i * n + j] -= mu[offset + j];
                }
            }
            st = n4m_svd_compact(x, rows, n, u, s, vt);
            if (st == N4M_OK && whiten &&
                !(s[k - 1] > 16.0 * DBL_EPSILON * (double)(rows > n ? rows : n) * s[0]))
                st = N4M_ERR_NUMERICAL_FAILURE;
            if (st == N4M_OK) {
                for (int64_t a = 0; a < k; ++a) {
                    const double scale = whiten ? sqrt((double)(rows - 1)) / s[a] : 1.0;
                    for (int64_t j = 0; j < n; ++j)
                        components[(index + a) * width + offset + j] = vt[a * n + j] * scale;
                }
            }
        }
        free(x); free(u); free(s); free(vt);
        if (st != N4M_OK) {
            free(mu); free(components);
            return st;
        }
        offset += n;
        index += k;
    }
    *rank = count;
    *basis = components;
    if (mean) *mean = mu;
    return N4M_OK;
}

#endif
