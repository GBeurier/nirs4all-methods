// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "relationship.hpp"

#include <limits>

#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "internal.hpp"

namespace n4m::core::genomic {
n4m_status_t coding(const QC& q, const Spec& spec, Coding& result) noexcept {
    return guarded([&] {
        Coding c{};
        c.kind = spec.kind;
        c.gamma = spec.gamma;
        c.rows = q.rows;
        c.width = q.frequency.size();
        c.markers = spec.markers.empty() ? q.kept : spec.markers;
        require(c.kind >= Kernel::additive && c.kind <= Kernel::gaussian && c.gamma > 0
                && std::isfinite(c.gamma) && !c.rows.empty() && !c.markers.empty()
                && q.reason.size() == c.width);
        long double denominator = 0;
        for (auto j : c.markers) {
            require(j < c.width && !q.reason[j]
                    && (c.frequency.empty() || j > c.markers[c.frequency.size() - 1]));
            double p = q.frequency[j], v = ploidy * p * (1 - p);
            require(v > 0 && std::isfinite(v));
            c.frequency.push_back(p);
            // VanRaden (2008), methods 1 and 2. Each standardized column
            // contributes one unit of prior variance.
            c.multiplier.push_back(c.kind == Kernel::standardized ? 1 / std::sqrt(v) : 1);
            denominator +=
                c.kind == Kernel::standardized ? 1 : (c.kind == Kernel::dominance ? v * v : v);
        }
        c.denominator = static_cast<double>(denominator);
        require(c.denominator > 0 && std::isfinite(c.denominator));
        result = std::move(c);
    });
}
double Coding::code(double x, size_t j) const {
    if (std::isnan(x))
        return 0;
    double p = frequency[j];
    if (kind == Kernel::dominance) {
        // Vitezica, Varona & Legarra (2013). A mean dosage does not
        // determine the probability of heterozygosity.
        require(x == 0 || x == 1 || x == 2);
        double q = 1 - p;
        return x == 0 ? -2 * p * p : (x == 1 ? 2 * p * q : -2 * q * q);
    }
    return (x - ploidy * p) * multiplier[j];
}
namespace {
void validate(const Calls& ref, const Coding& c) {
    require(ref.valid() && ref.markers == c.width && !c.rows.empty() && c.rows.size() <= ref.samples
            && !c.markers.empty() && c.markers.size() == c.multiplier.size()
            && c.markers.size() == c.frequency.size() && c.denominator > 0
            && std::isfinite(c.denominator));
    for (auto i : c.rows)
        require(i < ref.samples);
    for (auto j : c.markers)
        require(j < c.width);
}
void decode(const Calls& calls,
            const Coding& c,
            size_t start,
            size_t width,
            bool train,
            Vector& tile,
            Vector* norms) {
    size_t n = train ? c.rows.size() : calls.samples;
    tile.resize(area(n, width));
    for (size_t i = 0; i < n; ++i) {
        size_t row = train ? c.rows[i] : i;
        double norm = 0;
        for (size_t k = 0; k < width; ++k) {
            size_t j = start + k;
            double v = c.code(calls(row, c.markers[j]), j);
            tile[i * width + k] = v;
            if (norms)
                norm += v * v;
        }
        if (norms)
            (*norms)[i] += norm;
    }
}
// Jiang & Reif (2015) additive-by-additive kernel including self-products.
// Gaussian RKHS (Gianola & van Kaam, 2008) on the same scaled features.
double transform(const Coding& c, double dot, double left, double right) {
    if (c.kind == Kernel::gaussian) {
        double dist = left + right - 2 * dot;
        if (dist < -8 * std::numeric_limits<double>::epsilon() * number(c.markers.size())
                       * (left + right))
            throw N4M_ERR_NUMERICAL_FAILURE;
        return std::exp(-c.gamma * (std::max(0., dist) / c.denominator));
    }
    double v = dot / c.denominator;
    return c.kind == Kernel::epistasis ? v * v : v;
}
}  // namespace
n4m_status_t
accumulate(const Calls& ref, const Coding& c, size_t first, size_t end, Vector& lower) noexcept {
    return guarded([&] {
        validate(ref, c);
        size_t n = c.rows.size();
        require(first < end && end <= c.markers.size() && lower.size() == area(n, n));
        Vector tile;
        for (size_t j = first; j < end; j += block_size) {
            size_t width = std::min(block_size, end - j);
            decode(ref, c, j, width, true, tile, nullptr);
            spd::syrk(n, width, 1, tile.data(), width, j ? 1 : 0, lower.data(), n);
        }
    });
}
n4m_status_t relationship(const Calls& ref, const Coding& c, Vector& train) noexcept {
    return guarded([&] {
        validate(ref, c);
        size_t n = c.rows.size();
        Vector out(area(n, n));
        check(accumulate(ref, c, 0, c.markers.size(), out));
        // Descending rows keep the original diagonal available until its last use.
        for (size_t i = n; i-- > 0;)
            for (size_t j = 0; j <= i; ++j)
                out[i * n + j] = out[j * n + i] =
                    transform(c, out[i * n + j], out[i * n + i], out[j * n + j]);
        train.swap(out);
    });
}
n4m_status_t cross_rows(const Calls& ref,
                        const Coding& c,
                        const Calls& query,
                        Vector& cross,
                        Vector& diagonal) noexcept {
    return guarded([&] {
        validate(ref, c);
        require(query.valid() && query.markers == c.width);
        size_t n = c.rows.size(), h = query.samples;
        Vector out(area(n, h)), diag(h), norm(n), a, b;
        for (size_t j = 0; j < c.markers.size(); j += block_size) {
            size_t width = std::min(block_size, c.markers.size() - j);
            decode(ref, c, j, width, true, a, c.kind == Kernel::gaussian ? &norm : nullptr);
            decode(query, c, j, width, false, b, &diag);
            // Bound portable GEMM's accumulation scratch by a row tile.
            for (size_t i = 0; i < h; i += block_size)
                linalg::gemm(linalg::Trans_No,
                             linalg::Trans_Yes,
                             std::min(block_size, h - i),
                             n,
                             width,
                             1,
                             b.data() + i * width,
                             width,
                             a.data(),
                             width,
                             j ? 1 : 0,
                             out.data() + i * n,
                             n);
        }
        for (size_t i = 0; i < h; ++i) {
            for (size_t j = 0; j < n; ++j)
                out[i * n + j] = transform(c, out[i * n + j], diag[i], norm[j]);
            diag[i] = transform(c, diag[i], diag[i], diag[i]);
        }
        cross.swap(out);
        diagonal.swap(diag);
    });
}
}  // namespace n4m::core::genomic
