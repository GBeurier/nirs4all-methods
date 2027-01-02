// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "spd.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "linalg.hpp"
#include "svd.h"
#ifdef N4M_SPD_USE_LAPACKE
#    include <lapacke.h>
#endif

namespace n4m::core::spd {
constexpr size_t block = 64;

void syrk(size_t n,
          size_t k,
          double alpha,
          const double* a,
          size_t lda,
          double beta,
          double* c,
          size_t ldc) {
#ifdef N4M_USE_BLAS
    cblas_dsyrk(CblasRowMajor,
                CblasLower,
                CblasNoTrans,
                static_cast<int>(n),
                static_cast<int>(k),
                alpha,
                a,
                static_cast<int>(lda),
                beta,
                c,
                static_cast<int>(ldc));
#else
    double tile[block * block];
    for (size_t i = 0; i < n; i += block) {
        size_t m = std::min(block, n - i);
        for (size_t j = 0; j <= i; j += block) {
            size_t width = std::min(block, n - j);
            linalg::gemm(linalg::Trans_No,
                         linalg::Trans_Yes,
                         m,
                         width,
                         k,
                         alpha,
                         a + i * lda,
                         lda,
                         a + j * lda,
                         lda,
                         0,
                         tile,
                         block);
            for (size_t r = 0; r < m; ++r)
                for (size_t s = 0; s < width && j + s <= i + r; ++s) {
                    auto& x = c[(i + r) * ldc + j + s];
                    x = tile[r * block + s] + (beta == 0 ? 0 : beta * x);
                }
        }
    }
#endif
}

size_t factor(double* a, size_t n, size_t ld) {
#ifdef N4M_SPD_USE_LAPACKE
    // Column-major upper is the same storage. Avoid LAPACKE's transpose copy.
    auto info =
        LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'U', static_cast<int>(n), a, static_cast<int>(ld));
    return info == 0 ? n : static_cast<size_t>(std::max(1, static_cast<int>(info)) - 1);
#else
    return partial(a, n, n, ld);
#endif
}

size_t partial(double* a, size_t n, size_t width, size_t ld) {
    for (size_t start = 0; start < width; start += block) {
        size_t end = std::min(start + block, width);
        for (size_t i = start; i < n; ++i) {
            for (size_t j = start; j < end && j <= i; ++j) {
                double v = a[i * ld + j];
                for (size_t h = start; h < j; ++h)
                    v -= a[i * ld + h] * a[j * ld + h];
                if (i == j && (!(v > 0) || !std::isfinite(v)))
                    return i;
                a[i * ld + j] = i == j ? std::sqrt(v) : v / a[j * ld + j];
            }
        }
        if (end < n)
            syrk(n - end, end - start, -1, a + end * ld + start, ld, 1, a + end * ld + end, ld);
    }
    return width;
}

double logdet(const double* l, size_t n, size_t ld) {
    long double sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += std::log(l[i * ld + i]);
    return static_cast<double>(2 * sum);
}

void solve(const double* l, size_t n, size_t ld, double* b, size_t q, size_t ldb, bool transpose) {
#ifdef N4M_USE_BLAS
    cblas_dtrsm(CblasRowMajor,
                CblasLeft,
                CblasLower,
                transpose ? CblasTrans : CblasNoTrans,
                CblasNonUnit,
                static_cast<int>(n),
                static_cast<int>(q),
                1,
                l,
                static_cast<int>(ld),
                b,
                static_cast<int>(ldb));
#else
    // Solve one diagonal block at a time and update the other rows by products.
    for (size_t done = 0; done < n;) {
        const size_t size = std::min(block, n - done);
        const size_t start = transpose ? n - done - size : done, end = start + size;
        for (size_t t = 0; t < size; ++t) {
            size_t i = transpose ? end - 1 - t : start + t;
            for (size_t u = 0; u < t; ++u) {
                size_t j = transpose ? end - 1 - u : start + u;
                double v = transpose ? l[j * ld + i] : l[i * ld + j];
                for (size_t h = 0; h < q; ++h)
                    b[i * ldb + h] -= v * b[j * ldb + h];
            }
            for (size_t h = 0; h < q; ++h)
                b[i * ldb + h] /= l[i * ld + i];
        }
        done += size;
        if (done < n)
            linalg::gemm(transpose ? linalg::Trans_Yes : linalg::Trans_No,
                         linalg::Trans_No,
                         n - done,
                         q,
                         size,
                         -1,
                         transpose ? l + start * ld : l + end * ld + start,
                         ld,
                         b + start * ldb,
                         ldb,
                         1,
                         transpose ? b : b + end * ldb,
                         ldb);
    }
#endif
}

n4m_status_t inverse(double* l, size_t n, size_t ld) {
    for (size_t i = 0; i < n; ++i)
        if (!(l[i * ld + i] > 0) || !std::isfinite(l[i * ld + i]))
            return N4M_ERR_NUMERICAL_FAILURE;
#ifdef N4M_SPD_USE_LAPACKE
    return LAPACKE_dpotri_work(LAPACK_COL_MAJOR, 'U', static_cast<int>(n), l, static_cast<int>(ld))
                   == 0
               ? N4M_OK
               : N4M_ERR_NUMERICAL_FAILURE;
#else
    // Each trailing principal block of the inverse depends only on the trailing
    // factor. Once solved, the old columns can be overwritten immediately.
    std::vector<double> rhs(n * std::min(n, block));
    for (size_t i = 0; i < n; i += block) {
        size_t m = n - i, q = std::min(m, block);
        std::fill_n(rhs.data(), m * q, 0.);
        for (size_t j = 0; j < q; ++j)
            rhs[j * q + j] = 1;
        double* sub = l + i * ld + i;
        solve(sub, m, ld, rhs.data(), q, q, false);
        solve(sub, m, ld, rhs.data(), q, q, true);
        for (size_t j = 0; j < m; ++j)
            std::copy_n(rhs.data() + j * q, std::min(j + 1, q), sub + j * ld);
    }
    return N4M_OK;
#endif
}

n4m_status_t eigen(double* a, size_t n, double* values) {
#ifdef N4M_SPD_USE_LAPACKE
    const auto m = static_cast<lapack_int>(n);
    lapack_int found = 0;
    std::vector<lapack_int> support(2 * n);
    std::vector<double> vectors(n * n);
    // MRRR avoids the cubic sequence of eigenvector rotations in dsyev.
    if (LAPACKE_dsyevr(LAPACK_COL_MAJOR,
                       'V',
                       'A',
                       'U',
                       m,
                       a,
                       m,
                       0,
                       0,
                       0,
                       0,
                       0,
                       &found,
                       values,
                       vectors.data(),
                       m,
                       support.data())
            != 0
        || found != m)
        return N4M_ERR_CONVERGENCE_FAILED;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            a[i * n + j] = vectors[j * n + i];
    return N4M_OK;
#else
    // The portable driver stages its input before writing any vectors.
    return n4m_symmetric_eigh(a, static_cast<int64_t>(n), values, a);
#endif
}
}  // namespace n4m::core::spd
