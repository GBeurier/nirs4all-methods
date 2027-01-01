// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "reduce.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

#include "core/common/linalg.h"

namespace n4m::core::mixed {
bool valid_view(Matrix a, size_t rows, size_t cols) {
    if (!rows || !cols)
        return true;
    if (!a.data || a.down <= 0 || a.across <= 0)
        return false;
    constexpr auto limit = PTRDIFF_MAX / sizeof(double);
    return static_cast<uint64_t>(a.down) <= limit / rows
           && static_cast<uint64_t>(a.across)
                  <= (limit - (rows - 1) * static_cast<size_t>(a.down)) / cols;
}

n4m_status_t reduce(const Data& data, Reduction& out) {
    out = {};
    const size_t n = data.plots, p = data.columns, g = data.entities, c = p + 1;
    if (!n || !g || !data.y || !data.entity || p >= INT_MAX || g > INT_MAX / 3 || n > INT_MAX
        || data.kernels.size() >= INT_MAX || !valid_view(data.x, n, p))
        return N4M_ERR_INVALID_ARGUMENT;
    Vector low(c, INFINITY), high(c, -INFINITY);
    long double logw = 0;
    for (size_t i = 0; i < n; ++i) {
        double w = data.weight ? data.weight[i] : 1.;
        if (data.entity[i] >= g || !(w > 0) || !std::isfinite(w) || std::isinf(data.y[i]))
            return N4M_ERR_INVALID_ARGUMENT;
        for (size_t j = 0; j < c; ++j) {
            double v = j < p ? at(data.x, i, j) : data.y[i];
            if (j < p && !std::isfinite(v))
                return N4M_ERR_INVALID_ARGUMENT;
            if (!std::isnan(data.y[i])) {
                low[j] = std::min(low[j], v);
                high[j] = std::max(high[j], v);
            }
        }
        if (std::isnan(data.y[i]))
            out.dropped.push_back(i);
        else {
            ++out.n;
            logw += std::log(w);
        }
    }
    out.log_weight = static_cast<double>(logw);
    if (!out.n)
        return N4M_ERR_INVALID_ARGUMENT;
    out.intercept = p;
    for (size_t j = 0; j < p; ++j)
        if (low[j] == high[j] && low[j] != 0) {
            out.intercept = j;
            out.constant = low[j];
            break;
        }
    out.origin.resize(c);
    out.scale.resize(c);
    for (size_t j = 0; j < c; ++j) {
        if (out.intercept < p && j != out.intercept)
            out.origin[j] = low[j] * .5 + high[j] * .5;
        double s = std::max(std::abs(low[j] - out.origin[j]), std::abs(high[j] - out.origin[j]));
        out.scale[j] = s > 0 ? s : 1;
    }
    Vector sums(g), mean(g * c), within(2 * c * c), tau(c);
    size_t used = 0;
    // Weighted Helmert contrasts arrive one at a time. Fold each full panel
    // into the preceding R. There is no need to group or retain the plots.
    auto compress = [&]() {
        auto st = n4m_householder_qr(
            within.data(), static_cast<int64_t>(used), static_cast<int64_t>(c), tau.data());
        used = c;
        for (size_t i = 0; i < c; ++i)
            std::fill_n(within.data() + i * c, i, 0.);
        return st;
    };
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data.y[i]))
            continue;
        size_t id = data.entity[i];
        double w = data.weight ? data.weight[i] : 1., old = sums[id];
        sums[id] += w;
        if (!std::isfinite(sums[id]))
            return N4M_ERR_NUMERICAL_FAILURE;
        double f = std::sqrt(old / sums[id]) * std::sqrt(w);
        for (size_t j = 0; j < c; ++j) {
            double v = ((j < p ? at(data.x, i, j) : data.y[i]) - out.origin[j]) / out.scale[j];
            double& m = mean[id * c + j];
            if (old > 0)
                within[used * c + j] = f * (v - m);
            m += (w / sums[id]) * (v - m);
        }
        if (old > 0 && ++used == 2 * c) {
            auto st = compress();
            if (st != N4M_OK)
                return st;
        }
    }
    if (used > c) {
        auto st = compress();
        if (st != N4M_OK)
            return st;
    }
    for (size_t i = 0; i < g; ++i)
        if (sums[i] > 0) {
            out.observed.push_back(i);
            out.d.push_back(std::sqrt(sums[i]));
        }
    const size_t a = out.d.size(), m = a + used;
    Vector x(m * p), y(m);
    for (size_t i = 0; i < m; ++i) {
        const double* row = i < a ? mean.data() + out.observed[i] * c : within.data() + (i - a) * c;
        double d = i < a ? out.d[i] : 1;
        for (size_t j = 0; j < p; ++j)
            x[i * p + j] = d * row[j];
        y[i] = d * row[p];
    }
    if (p) {
        Vector work = x;
        auto st = rank_qr(work.data(), m, p, out.n, nullptr, out.design);
        if (st != N4M_OK)
            return st;
    }
    const size_t r = out.design.rank;
    if (out.n <= r)
        return N4M_ERR_INVALID_ARGUMENT;
    out.x.resize(m * r);
    out.offset.resize(r);
    for (size_t j = 0; j < r; ++j) {
        size_t h = out.design.order[j];
        out.scale[h] *= out.design.scales[h];
        out.log_design += std::log(out.scale[h]);
        for (size_t i = 0; i < m; ++i)
            out.x[i * r + j] = x[i * p + h] / out.design.scales[h];
    }
    double initial = 0;
    for (double v : y)
        initial = std::hypot(initial, v);
    if (r) {
        Vector qr = out.x;
        auto rows = static_cast<int64_t>(m), cols = static_cast<int64_t>(r);
        auto st = n4m_householder_qr(qr.data(), rows, cols, tau.data());
        if (st != N4M_OK)
            return st;
        n4m_apply_qt(qr.data(), rows, cols, tau.data(), y.data());
        st = n4m_back_solve_R(qr.data(), rows, cols, y.data(), out.offset.data());
        if (st != N4M_OK)
            return st;
        std::fill_n(y.data(), r, 0.);
        n4m_apply_q(qr.data(), rows, cols, tau.data(), y.data());
    }
    double norm = 0;
    for (double v : y)
        norm = std::hypot(norm, v);
    if (!(norm > initial * std::numeric_limits<double>::epsilon() * static_cast<double>(out.n)))
        return N4M_ERR_NUMERICAL_FAILURE;
    out.response_scale = out.scale[p] * norm / std::sqrt(static_cast<double>(out.n - r));
    if (!(out.response_scale > 0) || !std::isfinite(out.response_scale))
        return N4M_ERR_NUMERICAL_FAILURE;
    for (double& v : out.offset)
        v *= out.scale[p];
    for (double& v : y)
        v /= norm;
    if (used) {
        Vector norms(r + 1, 1);
        for (size_t i = 0; i < used; ++i) {
            for (size_t j = 0; j < r; ++j)
                within[i * (r + 1) + j] = out.x[(a + i) * r + j];
            within[i * (r + 1) + r] = y[a + i];
        }
        RankQR local;
        auto st = rank_qr(within.data(), used, r + 1, out.n, norms.data(), local);
        if (st != N4M_OK)
            return st;
        used = local.rank;
        for (size_t i = 0; i < used; ++i) {
            for (size_t j = 0; j < r; ++j)
                out.x[(a + i) * r + j] = local.rows[i * (r + 1) + j];
            y[a + i] = local.rows[i * (r + 1) + r];
        }
    }
    out.x.resize((a + used) * r);
    y.resize(a + used);
    for (double& v : y)
        v *= std::sqrt(static_cast<double>(out.n - r));
    out.y = std::move(y);
    return N4M_OK;
}
}  // namespace n4m::core::mixed
