// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <cstddef>

#include "n4m/n4m.h"

namespace n4m::core::spd {
using std::size_t;
// Internal row-major buffers with leading dimensions in elements. Only the lower
// triangle is referenced or changed (except eigen, which needs the full square).
// Dimensions and strides must fit a BLAS int. Buffers must not overlap.
// C <- alpha A A' + beta C, A is n by k.
void syrk(size_t n,
          size_t k,
          double alpha,
          const double* a,
          size_t lda,
          double beta,
          double* c,
          size_t ldc);
// Returns n on success or the zero-based failing pivot.
size_t factor(double* a, size_t n, size_t ld);
// The same for the first `width` columns. The other rows and columns hold the
// Schur complement at the end. Returns `width` on success.
size_t partial(double* a, size_t n, size_t width, size_t ld);
double logdet(const double* l, size_t n, size_t ld);
// B <- L^-1 B (transpose=true uses L' instead), B is n by q.
void solve(const double* l, size_t n, size_t ld, double* b, size_t q, size_t ldb, bool transpose);
n4m_status_t inverse(double* l, size_t n, size_t ld);
// Replace a contiguous symmetric matrix by eigenvectors in columns.
n4m_status_t eigen(double* a, size_t n, double* values);
}  // namespace n4m::core::spd
