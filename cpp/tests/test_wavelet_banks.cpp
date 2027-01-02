// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/common/wavelet_kernels.h"
#include <cmath>
#include <cstdio>
#include <vector>

int run_wavelet_bank_tests();
int run_wavelet_bank_tests() {
    int failures = 0;
    n4m_wavelet_family_t dmey{};
    if (n4m_wavelet_family_from_name("dmey", &dmey)) return 1;
    for (int id = 0; id <= N4M_WAVELET_LAST; ++id) {
        const auto family = static_cast<n4m_wavelet_family_t>(id);
        for (int boundary = 0; boundary < 4; ++boundary) {
            const auto mode = static_cast<n4m_wavelet_mode_t>(boundary);
            for (int n : {13, 256, 511}) {
                const auto m = n4m_wavelet_dwt_output_length(n, family, mode);
                std::vector<double> x(n), a(m), d(m), y(n);
                for (int i = 0; i < n; ++i) x[i] = std::sin(i * .317) + (i == n / 2);
                if (n4m_wavelet_dwt(x.data(), n, family, mode, a.data(), d.data()) != N4M_OK ||
                    n4m_wavelet_idwt(a.data(), d.data(), m, n, family, mode, y.data()) != N4M_OK)
                    return 1;
                // The finite discrete Meyer bank is an approximation.
                for (int i = 0; i < n; ++i) {
                    if (!(std::abs(y[i] - x[i]) <= (family == dmey ? 0.01 : 1e-10))) {
                        std::printf("Bank %d boundary %d width %d failed at %d\n",id,boundary,n,i);
                        ++failures;
                        break;
                    }
                }
            }
        }
    }
    return failures;
}
