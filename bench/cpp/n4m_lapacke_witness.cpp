// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Used only by the untimed Linux qualification probe. Forward the real LAPACKE
// call and emit a receipt only after the backend completes successfully.

#include <dlfcn.h>
#include <lapacke.h>

#include <atomic>
#include <cstdio>

extern "C" lapack_int LAPACKE_dsyevd(int matrix_layout, char jobz, char uplo, lapack_int n,
                                     double* a, lapack_int lda, double* w) {
    using Driver = decltype(&LAPACKE_dsyevd);
    static void* address = dlsym(RTLD_NEXT, "LAPACKE_dsyevd");
    static Driver driver = reinterpret_cast<Driver>(address);
    if (!driver) return -1;
    const lapack_int status = driver(matrix_layout, jobz, uplo, n, a, lda, w);
    static std::atomic<bool> reported{false};
    if (status == 0 && !reported.exchange(true)) {
        Dl_info implementation{};
        if (dladdr(address, &implementation) && implementation.dli_fname) {
            std::fprintf(stderr, "N4M_LAPACKE_CALL %s\n", implementation.dli_fname);
        }
    }
    return status;
}
