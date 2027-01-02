// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "marker_solve.hpp"

#include <limits>

#include "core/common/linalg.h"
#include "core/common/spd.hpp"
#include "core/common/svd.h"
#include "internal.hpp"
namespace n4m::core::genomic {
namespace {
// A small pivot can be lost when R is squared. Resolve the singular
// directions first and use Householder completion for the null space.
void rotate_singular(Vector& factor, Vector& gram, mixed::Reduction& red) {
    size_t m = red.d.size(), p = red.design.rank;
    auto n = static_cast<int64_t>(m);
    Vector u(m * m), s(m), vt(m * m), tau(m);
    check(n4m_svd_compact(factor.data(), n, n, u.data(), s.data(), vt.data()));
    check(n4m_householder_qr(u.data(), n, n, tau.data()));
    check(n4m_apply_qt(u.data(), n, n, tau.data(), red.y.data()));
    Vector column(m);
    for (size_t j = 0; j < p; ++j) {
        for (size_t i = 0; i < m; ++i)
            column[i] = red.x[i * p + j];
        check(n4m_apply_qt(u.data(), n, n, tau.data(), column.data()));
        for (size_t i = 0; i < m; ++i)
            red.x[i * p + j] = column[i];
    }
    double tol = std::numeric_limits<double>::epsilon() * number(red.n) * s[0];
    for (size_t i = 0; i < m; ++i) {
        double sigma = s[i] > tol ? std::copysign(s[i], u[i * m + i]) : 0;
        gram[i * m + i] = sigma * sigma;
        for (size_t j = 0; j < m; ++j)
            factor[i * m + j] = sigma * vt[i * m + j];
    }
}
}  // namespace
Vector marker_solve(const Calls& calls,
                    const Coding& c,
                    mixed::Data data,
                    const FitOptions& options,
                    mixed::Result& out) {
    mixed::Reduction red;
    check(mixed::reduce(data, red));
    const size_t g = red.d.size(), m = c.markers.size(), p = red.design.rank;
    require(m < g && g == c.rows.size());
    // Tall-skinny QR on [F, X, y], F = DM/sqrt(c). In rotated coordinates
    // FF' is diag(RR',0). This gives the determinant lemma without forming
    // normal equations or subtracting two almost equal Woodbury quadratics.
    size_t width = m + p + 1, batch = std::min(g - 1, std::max(width, block_size));
    Vector block(area(width + batch, width)), tau(width);
    double scale = std::sqrt(c.denominator);
    size_t used = 0;
    for (size_t start = 0; start < red.y.size(); start += batch) {
        size_t rows = std::min(batch, red.y.size() - start);
        for (size_t i = 0; i < rows; ++i) {
            size_t r = start + i;
            auto* row = block.data() + (used + i) * width;
            for (size_t j = 0; j < m; ++j)
                row[j] = r < g ? red.d[r] * c.code(calls(c.rows[r], c.markers[j]), j) / scale : 0;
            for (size_t j = 0; j < p; ++j)
                row[m + j] = red.x[r * p + j];
            row[m + p] = red.y[r];
        }
        used += rows;
        // Pad below the data so a zero pivot cannot move a contrast into
        // a row that would be discarded when the design is wide.
        if (used < width)
            std::fill(block.begin() + static_cast<ptrdiff_t>(used * width), block.end(), 0.);
        check(n4m_householder_qr(block.data(),
                                 static_cast<int64_t>(std::max(used, width)),
                                 static_cast<int64_t>(width),
                                 tau.data()));
        used = std::min(used, width);
        for (size_t i = 0; i < width; ++i)
            std::fill_n(block.data() + i * width, i, 0.);
    }
    // Preserve all log determinants and multiplicities from the plot reduction.
    size_t retained = std::min(width, red.y.size());
    red.y.resize(retained);
    red.x.resize(retained * p);
    for (size_t i = 0; i < retained; ++i) {
        for (size_t j = 0; j < p; ++j)
            red.x[i * p + j] = block[i * width + m + j];
        red.y[i] = block[i * width + m + p];
    }
    red.d.assign(m, 1);
    red.observed.resize(m);
    Vector factor(area(m, m)), gram(factor.size());
    for (size_t i = 0; i < m; ++i)
        std::copy_n(block.data() + i * width, m, factor.data() + i * m);
    Vector().swap(block);
    double low = std::abs(factor[0]), high = low;
    for (size_t i = 1; i < m; ++i) {
        double pivot = std::abs(factor[i * m + i]);
        low = std::min(low, pivot);
        high = std::max(high, pivot);
    }
    if (low <= high * std::sqrt(std::numeric_limits<double>::epsilon() * number(g)))
        rotate_singular(factor, gram, red);
    else {
        spd::syrk(m, m, 1, factor.data(), m, 0, gram.data(), m);
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < i; ++j)
                gram[j * m + i] = gram[i * m + j];
    }
    data.entities = m;
    data.kernels = {square(gram, m)};
    check(mixed::fit_reduced(data,
                             std::move(red),
                             options.solver,
                             options.variance.empty() ? nullptr : &options.variance,
                             out));
    return factor;
}
}  // namespace n4m::core::genomic
