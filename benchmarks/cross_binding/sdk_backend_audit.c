/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* Test-only forwarding witness, separate from the measured SDK execution. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int native_caller(void *address) {
    Dl_info caller;
    if (!dladdr(address, &caller)) return 0;
    const char *path = strrchr(caller.dli_fname, '/');
    return strncmp(path ? path + 1 : caller.dli_fname, "libn4m.so", 9) == 0;
}

static void *forward(const char *provider, const char *symbol, int native) {
    void *address = NULL;
    if (!native) address = dlsym(RTLD_NEXT, symbol);
    if (!address && provider) {
        void *handle = dlopen(provider, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        if (!handle) handle = dlopen(provider, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if (handle) {
            address = dlsym(handle, symbol);
            dlclose(handle);
        }
    }
    if (!address) {
        fprintf(stderr, "Cannot forward %s to %s\n", symbol, provider ? provider : "next");
        abort();
    }
    return address;
}

static void report_once(unsigned mask, const char *kind, const char *symbol, void *address) {
    static _Atomic unsigned reported;
    if (!(atomic_fetch_or(&reported, mask) & mask)) {
        Dl_info implementation;
        if (dladdr(address, &implementation))
            fprintf(stderr, "N4M_SDK_BACKEND %s %s %s\n", kind, symbol, implementation.dli_fname);
    }
}

#if defined(N4M_TRACE_BLAS)
#include <cblas.h>
#include <lapacke.h>

void cblas_dgemm(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE a, enum CBLAS_TRANSPOSE b,
                 blasint m, blasint n, blasint k, double alpha, const double *x, blasint ldx,
                 const double *y, blasint ldy, double beta, double *z, blasint ldz) {
    int native = native_caller(__builtin_return_address(0));
    void *address = forward(getenv("N4M_WITNESS_BLAS"), "cblas_dgemm", native);
    __typeof__(&cblas_dgemm) driver = address;
    driver(order, a, b, m, n, k, alpha, x, ldx, y, ldy, beta, z, ldz);
    if (native) report_once(1, "cblas", "cblas_dgemm", address);
}

void cblas_dgemv(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE trans, blasint m, blasint n,
                 double alpha, const double *a, blasint lda, const double *x, blasint incx,
                 double beta, double *y, blasint incy) {
    int native = native_caller(__builtin_return_address(0));
    void *address = forward(getenv("N4M_WITNESS_BLAS"), "cblas_dgemv", native);
    __typeof__(&cblas_dgemv) driver = address;
    driver(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    if (native) report_once(1, "cblas", "cblas_dgemv", address);
}

lapack_int LAPACKE_dsyevd(int layout, char jobz, char uplo, lapack_int n,
                          double *a, lapack_int lda, double *w) {
    int native = native_caller(__builtin_return_address(0));
    void *address = forward(getenv("N4M_WITNESS_BLAS"), "LAPACKE_dsyevd", native);
    __typeof__(&LAPACKE_dsyevd) driver = address;
    lapack_int status = driver(layout, jobz, uplo, n, a, lda, w);
    if (native && status == 0) report_once(8, "lapacke", "LAPACKE_dsyevd", address);
    return status;
}
#endif

#if defined(N4M_TRACE_OMP)
struct team {
    void (*body)(void *);
    void *data;
    int (*size)(void);
    void *provider;
};

static void observe_team(void *data) {
    struct team *team = data;
    if (team->size() > 1)
        report_once(2, "openmp-team", "GOMP_parallel", team->provider);
    team->body(team->data);
}

void GOMP_parallel(void (*body)(void *), void *data, unsigned count, unsigned flags) {
    int native = native_caller(__builtin_return_address(0));
    const char *provider = getenv("N4M_WITNESS_OMP");
    void *address = forward(provider, "GOMP_parallel", native);
    __typeof__(&GOMP_parallel) driver = address;
    if (native) {
        struct team team = {body, data, forward(provider, "omp_get_num_threads", 1), address};
        driver(observe_team, &team, count, flags);
    } else {
        driver(body, data, count, flags);
    }
}
#endif

#if defined(N4M_TRACE_CUDA)
#include <cublas_v2.h>

cublasStatus_t cublasDgemm_v2(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b,
                              int m, int n, int k, const double *alpha, const double *x, int ldx,
                              const double *y, int ldy, const double *beta, double *z, int ldz) {
    int native = native_caller(__builtin_return_address(0));
    void *address = forward(getenv("N4M_WITNESS_CUDA"), "cublasDgemm_v2", native);
    __typeof__(&cublasDgemm_v2) driver = address;
    cublasStatus_t status = driver(h, a, b, m, n, k, alpha, x, ldx, y, ldy, beta, z, ldz);
    if (native && status == CUBLAS_STATUS_SUCCESS) report_once(4, "cublas", "cublasDgemm_v2", address);
    return status;
}

cublasStatus_t cublasDgemv_v2(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                              const double *alpha, const double *a, int lda, const double *x,
                              int incx, const double *beta, double *y, int incy) {
    int native = native_caller(__builtin_return_address(0));
    void *address = forward(getenv("N4M_WITNESS_CUDA"), "cublasDgemv_v2", native);
    __typeof__(&cublasDgemv_v2) driver = address;
    cublasStatus_t status = driver(h, trans, m, n, alpha, a, lda, x, incx, beta, y, incy);
    if (native && status == CUBLAS_STATUS_SUCCESS) report_once(4, "cublas", "cublasDgemv_v2", address);
    return status;
}
#endif

#if defined(N4M_TRACE_CUDA_RIDGE)
#include <cusolverDn.h>

static void report_ridge_call(const char *symbol, void *address) {
    Dl_info implementation;
    if (dladdr(address, &implementation))
        fprintf(stderr, "N4M_SDK_RIDGE %s %s\n", symbol, implementation.dli_fname);
}

cusolverStatus_t cusolverDnDpotrf_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                           int n, double *a, int lda, int *lwork) {
    const int native = native_caller(__builtin_return_address(0));
    const char *symbol = "cusolverDnDpotrf_bufferSize";
    void *address = forward(getenv("N4M_WITNESS_CUSOLVER"), symbol, native);
    __typeof__(&cusolverDnDpotrf_bufferSize) driver = address;
    const cusolverStatus_t status = driver(h, uplo, n, a, lda, lwork);
    if (native && status == CUSOLVER_STATUS_SUCCESS) report_ridge_call(symbol, address);
    return status;
}

cusolverStatus_t cusolverDnDpotrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,
                                 int nrhs, const double *a, int lda, double *b,
                                 int ldb, int *info) {
    const int native = native_caller(__builtin_return_address(0));
    const char *symbol = "cusolverDnDpotrs";
    void *address = forward(getenv("N4M_WITNESS_CUSOLVER"), symbol, native);
    __typeof__(&cusolverDnDpotrs) driver = address;
    const cusolverStatus_t status = driver(h, uplo, n, nrhs, a, lda, b, ldb, info);
    if (native && status == CUSOLVER_STATUS_SUCCESS) report_ridge_call(symbol, address);
    return status;
}
#endif
