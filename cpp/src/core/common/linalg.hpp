// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal linear-algebra dispatch layer (Phase 43).
//
// Three entry points cover every hot kernel in cpp/src/core/model.cpp:
//
//   matvec — out = A * x      (replaces matrix_vector_product)
//   gemm   — C = a op(A) op(B) + b C (cross-covariance + rotation GEMMs)
//   ger    — A += a * x * y^T (rank-1 deflations)
//
// When N4M_USE_BLAS is not defined the implementations are the same
// row-major double loops that lived in model.cpp pre-Phase 43, so the
// default-OFF build is bit-identical to the scalar engine.
//
// When N4M_USE_BLAS is defined we dispatch to the system CBLAS
// implementation (OpenBLAS, MKL, Accelerate, Netlib — whichever the
// CMake `find_package(BLAS)` resolved). All buffers stay row-major and
// contiguous; lda equals cols for every internal working buffer, so
// no transposition or copy is needed across the boundary.

#ifndef N4M_CORE_LINALG_HPP
#define N4M_CORE_LINALG_HPP

#include <cstddef>
#include <vector>

#if defined(N4M_USE_BLAS)
#  if defined(__APPLE__) && __has_include(<Accelerate/Accelerate.h>) && !__has_include(<cblas.h>)
#    include <Accelerate/Accelerate.h>
#  else
#    include <cblas.h>
#  endif
#endif

#if defined(N4M_USE_CUDA)
#  include "core/cuda_dispatch.hpp"
#endif

namespace n4m {
namespace linalg {

// ---------------------------------------------------------------------------
// Transpose flag. Defined as a tiny enum on the reference path so the call
// sites can stay #ifdef-free.
// ---------------------------------------------------------------------------
// When N4M_USE_CUDA is defined the dispatch goes to cuda_dispatch which
// uses plain ints (0 = NoTrans, 1 = Trans). The BLAS branch below is
// only compiled when CUDA is OFF (it's gated by `#elif` in the body of
// each dispatch function), so we use the plain enum whenever CUDA is on
// to keep call-site types consistent.
#if defined(N4M_USE_BLAS) && !defined(N4M_USE_CUDA)
using Trans_t = CBLAS_TRANSPOSE;
constexpr CBLAS_TRANSPOSE Trans_No  = CblasNoTrans;
constexpr CBLAS_TRANSPOSE Trans_Yes = CblasTrans;
#else
enum Trans_t { Trans_No = 0, Trans_Yes = 1 };
#endif

// ---------------------------------------------------------------------------
// gemv: y = alpha * op(A) * x + beta * y
//   A is (rows x cols) row-major contiguous, lda = cols.
//   op(A) = A    if trans == Trans_No  -> output length is rows
//   op(A) = A^T  if trans == Trans_Yes -> output length is cols
// Caller owns sizing y to match op(A).
// ---------------------------------------------------------------------------
inline void gemv(Trans_t trans,
                 std::size_t rows, std::size_t cols,
                 double alpha,
                 const double* A,
                 const double* x,
                 double beta,
                 double* y) {
    if (rows == 0 || cols == 0) {
        return;
    }
#if defined(N4M_USE_BLAS) && !defined(N4M_USE_CUDA)
    cblas_dgemv(CblasRowMajor, trans,
                static_cast<int>(rows), static_cast<int>(cols),
                alpha,
                A, static_cast<int>(cols),
                x, 1,
                beta,
                y, 1);
#else
#  if defined(N4M_USE_CUDA)
    // These are host buffers. For at most 4 KiB of matrix data the scalar
    // reduction avoids allocations and round trips and keeps the reference
    // accumulation order for small, cancellation-sensitive fit steps.
    constexpr std::size_t kMaxHostGemvElements = 512;
    if (rows > kMaxHostGemvElements / cols) {
        n4m::cuda_dispatch::gemv(
            (trans == Trans_No) ? 0 : 1,
            rows, cols, alpha, A, x, beta, y);
        return;
    }
#  endif
    if (trans == Trans_Yes) {
        if (beta == 0.0) {
            for (std::size_t col = 0; col < cols; ++col) {
                y[col] = 0.0;
            }
            for (std::size_t row = 0; row < rows; ++row) {
                const double x_value = x[row];
                const double* a_row = A + row * cols;
                for (std::size_t col = 0; col < cols; ++col) {
                    y[col] += a_row[col] * x_value;
                }
            }
            if (alpha != 1.0) {
                for (std::size_t col = 0; col < cols; ++col) {
                    y[col] *= alpha;
                }
            }
            return;
        }
        std::vector<double> sums(cols, 0.0);
        for (std::size_t row = 0; row < rows; ++row) {
            const double x_value = x[row];
            const double* a_row = A + row * cols;
            for (std::size_t col = 0; col < cols; ++col) {
                sums[col] += a_row[col] * x_value;
            }
        }
        for (std::size_t col = 0; col < cols; ++col) {
            y[col] = beta * y[col] + alpha * sums[col];
        }
        return;
    }
    const std::size_t out_len = (trans == Trans_No) ? rows : cols;
    const std::size_t in_len  = (trans == Trans_No) ? cols : rows;
    for (std::size_t i = 0; i < out_len; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < in_len; ++j) {
            const double a_ij = (trans == Trans_No)
                ? A[i * cols + j]
                : A[j * cols + i];
            s += a_ij * x[j];
        }
        y[i] = beta * y[i] + alpha * s;
    }
#endif
}

// ---------------------------------------------------------------------------
// matvec: out = A * x  (thin wrapper around gemv with NoTrans, alpha=1, beta=0).
// `out` is resized to `rows` and overwritten.
// ---------------------------------------------------------------------------
inline void matvec(const std::vector<double>& A,
                   std::size_t rows,
                   std::size_t cols,
                   const std::vector<double>& x,
                   std::vector<double>& out) {
    out.assign(rows, 0.0);
    gemv(Trans_No, rows, cols, 1.0, A.data(), x.data(), 0.0, out.data());
}

// ---------------------------------------------------------------------------
// gemm: C = alpha * op(A) * op(B) + beta * C
//
//   op(A) is (M x K) row-major, op(B) is (K x N) row-major,
//   C is (M x N) row-major.
//   lda, ldb, ldc are the row strides in elements of A, B, C as STORED
//   (i.e. cols of the unmodified buffer, not of op(A)).
//
// Reference path supports any combination of Trans_No / Trans_Yes on
// either operand; this is required because some call sites compute
// X^T Y (op_a = Yes), others compute W^T P (op_a = Yes), and the
// rotations step computes W * ptw_inv (op_a = No, op_b = No).
// ---------------------------------------------------------------------------
inline void gemm(Trans_t trans_a,
                 Trans_t trans_b,
                 std::size_t M, std::size_t N, std::size_t K,
                 double alpha,
                 const double* A, std::size_t lda,
                 const double* B, std::size_t ldb,
                 double beta,
                 double* C, std::size_t ldc) {
    if (M == 0 || N == 0) {
        return;
    }
#if defined(N4M_USE_CUDA)
    n4m::cuda_dispatch::gemm(
        (trans_a == Trans_No) ? 0 : 1,
        (trans_b == Trans_No) ? 0 : 1,
        M, N, K, alpha,
        A, lda, B, ldb, beta, C, ldc);
#elif defined(N4M_USE_BLAS)
    cblas_dgemm(CblasRowMajor, trans_a, trans_b,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                alpha,
                A, static_cast<int>(lda),
                B, static_cast<int>(ldb),
                beta,
                C, static_cast<int>(ldc));
#else
    if (trans_a == Trans_Yes && trans_b == Trans_No) {
        if (beta == 0.0) {
            for (std::size_t i = 0; i < M; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                    C[i * ldc + j] = 0.0;
                }
            }
            for (std::size_t k = 0; k < K; ++k) {
                const double* a_row = A + k * lda;
                const double* b_row = B + k * ldb;
                for (std::size_t i = 0; i < M; ++i) {
                    const double aik = a_row[i];
                    double* c_row = C + i * ldc;
                    for (std::size_t j = 0; j < N; ++j) {
                        c_row[j] += aik * b_row[j];
                    }
                }
            }
            if (alpha != 1.0) {
                for (std::size_t i = 0; i < M; ++i) {
                    double* c_row = C + i * ldc;
                    for (std::size_t j = 0; j < N; ++j) {
                        c_row[j] *= alpha;
                    }
                }
            }
            return;
        }
        std::vector<double> sums(M * N, 0.0);
        for (std::size_t k = 0; k < K; ++k) {
            const double* a_row = A + k * lda;
            const double* b_row = B + k * ldb;
            for (std::size_t i = 0; i < M; ++i) {
                const double aik = a_row[i];
                double* sums_row = sums.data() + i * N;
                for (std::size_t j = 0; j < N; ++j) {
                    sums_row[j] += aik * b_row[j];
                }
            }
        }
        for (std::size_t i = 0; i < M; ++i) {
            double* c_row = C + i * ldc;
            const double* sums_row = sums.data() + i * N;
            for (std::size_t j = 0; j < N; ++j) {
                c_row[j] = beta * c_row[j] + alpha * sums_row[j];
            }
        }
        return;
    }

    // Reference: scalar triple-loop, all four (op_a, op_b) combinations.
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            double& cij = C[i * ldc + j];
            cij = beta * cij;
            if (K == 0 || alpha == 0.0) {
                continue;
            }
            double s = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                // op(A)[i,k] for row-major source A with lda
                const double a_ik = (trans_a == Trans_No)
                    ? A[i * lda + k]
                    : A[k * lda + i];
                const double b_kj = (trans_b == Trans_No)
                    ? B[k * ldb + j]
                    : B[j * ldb + k];
                s += a_ik * b_kj;
            }
            cij += alpha * s;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// ger: A += alpha * x * y^T  with A (M x N) row-major contiguous.
// Used for rank-1 deflations (alpha is typically -1.0).
// ---------------------------------------------------------------------------
inline void ger(std::size_t M, std::size_t N,
                double alpha,
                const double* x,   // length M
                const double* y,   // length N
                double* A, std::size_t lda) {
    if (M == 0 || N == 0 || alpha == 0.0) {
        return;
    }
#if defined(N4M_USE_CUDA)
    n4m::cuda_dispatch::ger(M, N, alpha, x, y, A, lda);
#elif defined(N4M_USE_BLAS)
    cblas_dger(CblasRowMajor,
               static_cast<int>(M), static_cast<int>(N),
               alpha,
               x, 1,
               y, 1,
               A, static_cast<int>(lda));
#else
    for (std::size_t i = 0; i < M; ++i) {
        const double ax = alpha * x[i];
        for (std::size_t j = 0; j < N; ++j) {
            A[i * lda + j] += ax * y[j];
        }
    }
#endif
}

}  // namespace linalg
}  // namespace n4m

#endif  // N4M_CORE_LINALG_HPP
