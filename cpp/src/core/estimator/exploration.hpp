// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/common/svd.h"
#include "labelled.hpp"

namespace n4m::estimator::exploration {
using labelled::Codes;
using labelled::col;
using labelled::missing;
using labelled::product;
using labelled::Reader;
using labelled::require;
using labelled::Result;
using labelled::Strings;
using labelled::value;
using labelled::Vector;
using labelled::Writer;
using std::size_t;
using View = n4m_matrix_view_t;

inline size_t size(int64_t n) {
    require(n > 0 && n <= INT32_MAX, "expected positive dimension within int32 range");
    return static_cast<size_t>(n);
}

template<class Work>
n4m_status_t
checked(n4m_context_t* ctx, Work work, n4m_status_t failure = N4M_ERR_INVALID_ARGUMENT) {
    try {
        work();
        return N4M_OK;
    } catch (const std::invalid_argument& error) {
        set_error(ctx, error.what());
        return failure;
    }
}

inline void put(View& view, size_t i, size_t j, double v) {
    static_cast<double*>(view.data)[static_cast<int64_t>(i) * view.row_stride
                                    + static_cast<int64_t>(j) * view.col_stride] = v;
}

inline void finite(const Vector& v) {
    for (double a : v)
        require(std::isfinite(a), "expected finite values");
}

// Keep the vectorizable sum of squares for ordinary magnitudes. Recompute
// in units of the largest term if squaring can overflow or underflow.
template<class Coordinate>
double norm(size_t p, Coordinate coordinate) {
    double sum = 0;
    for (size_t j = 0; j < p; ++j) {
        const double v = coordinate(j);
        sum += v * v;
    }
    if (sum >= std::numeric_limits<double>::min() && std::isfinite(sum))
        return std::sqrt(sum);
    double scale = 0;
    for (size_t j = 0; j < p; ++j) {
        const double v = coordinate(j);
        require(std::isfinite(v), "distance requires finite differences");
        scale = std::max(scale, std::abs(v));
    }
    if (scale == 0)
        return 0;
    sum = 0;
    for (size_t j = 0; j < p; ++j) {
        const double z = coordinate(j) / scale;
        sum += z * z;
    }
    return scale * std::sqrt(sum);
}

// Work with directions, so a change of units cannot overflow a dot product.
// Subtract an origin first to keep deviations around a large offset.
inline bool normalize(double* x, size_t p, bool correlation) {
    const double origin = correlation ? x[0] : 0;
    double scale = 0;
    for (size_t j = 0; j < p; ++j) {
        x[j] -= origin;
        scale = std::max(scale, std::abs(x[j]));
    }
    if (scale == 0)
        return false;
    require(std::isfinite(scale), "direction exceeds numeric range");
    double mean = 0;
    for (size_t j = 0; j < p; ++j) {
        x[j] /= scale;
        if (correlation)
            mean += x[j];
    }
    mean /= static_cast<double>(p);
    double norm = 0;
    for (size_t j = 0; j < p; ++j) {
        x[j] -= mean;
        norm += x[j] * x[j];
    }
    norm = std::sqrt(norm);
    for (size_t j = 0; j < p; ++j)
        x[j] /= norm;
    return true;
}

inline Vector pca(Vector& centered, size_t n, size_t p, size_t d) {
    require(d <= std::min(n - 1, p), "n_components exceeds centered PCA dimensions");
    double scale = 0;
    for (double a : centered)
        scale = std::max(scale, std::abs(a));
    require(scale > 0 && std::isfinite(scale), "PCA needs finite variation");
    for (double& a : centered)
        a /= scale;
    Vector u(product(n, d)), s(d), vt(product(d, p));
    auto svd = n < p ? n4m_svd_truncated_dual_wide : n4m_svd_truncated_tall_gram;
    require(svd(centered.data(),
                static_cast<int64_t>(n),
                static_cast<int64_t>(p),
                static_cast<int64_t>(d),
                u.data(),
                s.data(),
                vt.data())
                    == N4M_OK
                && s.back() > 0,
            "unresolved PCA component");
    return vt;
}
}  // namespace n4m::estimator::exploration
