// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <limits>

#include "internal.hpp"
namespace n4m::core::genomic {
bool Calls::valid() const {
    if (!samples || !markers || samples > INT_MAX || markers > INT_MAX
        || (packed != nullptr) + (bytes != nullptr) + (doses.data != nullptr) != 1)
        return false;
    if (doses.data)
        return mixed::valid_view(doses, samples, markers);
    return (packed ? (samples + 3) / 4 : samples)
           <= std::min<size_t>(extent, PTRDIFF_MAX) / markers;
}
double Calls::operator()(size_t i, size_t j) const {
    if (packed) {
        auto b = packed[j * ((samples + 3) / 4) + i / 4];
        int x = (b >> (2 * (i % 4))) & 3;
        return x == 3 ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(x);
    }
    double x = bytes ? bytes[j * samples + i] : mixed::at(doses, i, j);
    if (bytes && x == 3)
        return std::numeric_limits<double>::quiet_NaN();
    require(!(x < 0 || x > ploidy));
    return x;
}

n4m_status_t impute(const Calls& calls,
                    const Indices& rows,
                    const Indices& markers,
                    const Vector& frequency,
                    Vector& tile,
                    std::vector<uint8_t>* missing) noexcept {
    return guarded([&] {
        size_t m = markers.size();
        require(calls.valid() && !rows.empty() && m && m <= block_size
                && frequency.size() == calls.markers);
        Vector out(area(rows.size(), m));
        std::vector<uint8_t> mask(missing ? out.size() : 0);
        for (size_t j = 0; j < m; ++j) {
            size_t k = markers[j];
            require(k < calls.markers && frequency[k] >= 0 && frequency[k] <= 1);
            for (size_t i = 0; i < rows.size(); ++i) {
                require(rows[i] < calls.samples);
                double x = calls(rows[i], k);
                if (missing)
                    mask[i * m + j] = std::isnan(x);
                out[i * m + j] = std::isnan(x) ? ploidy * frequency[k] : x;
            }
        }
        tile.swap(out);
        if (missing)
            missing->swap(mask);
    });
}
}  // namespace n4m::core::genomic
