// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "rank_qr.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "linalg.h"
#include "svd.h"

namespace n4m::core {
using std::size_t;
n4m_status_t
rank_qr(double* a, size_t m, size_t p, size_t original_rows, const double* norms, RankQR& out) {
    if (!a || !m || !p)
        return N4M_ERR_INVALID_ARGUMENT;
    out = {};
    out.scales.resize(p);
    for (size_t j = 0; j < p; ++j) {
        double s = 0;
        if (norms)
            s = norms[j];
        else
            for (size_t i = 0; i < m; ++i)
                s = std::hypot(s, a[i * p + j]);
        if (!std::isfinite(s) || s < 0)
            return N4M_ERR_INVALID_ARGUMENT;
        out.scales[j] = s > 0 ? s : 1;
        for (size_t i = 0; i < m; ++i)
            a[i * p + j] /= out.scales[j];
    }
    const size_t h = std::min(m, p);
    std::vector<double> tau(p), r(h * p), u(h * h), v(h * p), singular(h);
    std::vector<int64_t> perm(p);
    n4m_pivoted_panel(a, static_cast<int64_t>(m), static_cast<int64_t>(p), tau.data(), perm.data());
    out.order.assign(perm.begin(), perm.end());
    for (size_t i = 0; i < h; ++i)
        std::copy(a + i * p + i, a + (i + 1) * p, r.data() + i * p + i);
    // Columns have unit norm, so entries this small are rounding of rounding.
    for (double& x : r)
        if (std::abs(x) < 1e-100)
            x = 0;
    // Inspect the small R directly, without squaring borderline pivots.
    auto st = n4m_svd_compact(r.data(),
                              static_cast<int64_t>(h),
                              static_cast<int64_t>(p),
                              u.data(),
                              singular.data(),
                              v.data());
    if (st != N4M_OK)
        return st;
    out.tolerance = std::numeric_limits<double>::epsilon()
                    * static_cast<double>(std::max(original_rows, p))
                    * (norms ? std::max(1., singular[0]) : singular[0]);
    for (double d : singular)
        if (d > out.tolerance)
            ++out.rank;
    out.rows.resize(out.rank * p);
    for (size_t i = 0; i < out.rank; ++i)
        for (size_t j = i; j < p; ++j)
            out.rows[i * p + out.order[j]] = a[i * p + j] * out.scales[out.order[j]];
    return N4M_OK;
}
}  // namespace n4m::core
