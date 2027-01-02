// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "design.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace n4m::core::mixed {
namespace {
Vector aliases(const RankQR& qr, const Vector& l) {
    const size_t p = l.size();
    Vector t(qr.rank), residual;
    double norm = 0;
    for (size_t j = 0; j < p; ++j)
        norm = std::max(norm, std::abs(l[j] / qr.scales[j]));
    for (size_t j = 0; j < p; ++j) {
        size_t h = qr.order[j];
        double value = l[h], bound = std::abs(value);
        for (size_t i = 0; i < std::min(j, qr.rank); ++i) {
            double x = t[i] * qr.rows[i * p + h];
            value -= x;
            bound += std::abs(x);
        }
        if (j < qr.rank)
            t[j] = value / qr.rows[j * p + h];
        else
            residual.push_back(std::abs(value)
                                       <= 32 * qr.tolerance * std::max(bound, norm * qr.scales[h])
                                   ? 0
                                   : value);
    }
    return residual;
}
}  // namespace
bool estimable(const RankQR& qr, const Vector& l) {
    if (qr.order.size() != l.size())
        return false;
    for (double x : l)
        if (!std::isfinite(x))
            return false;
    for (double x : aliases(qr, l))
        if (x != 0)
            return false;
    return true;
}
Vector fixed_aliases(const Reduction& red, const double* fixed, Vector& scaled) {
    const size_t p = red.design.rank, c = red.design.order.size();
    double intercept = red.intercept < c ? fixed[red.intercept] / red.constant : 0;
    scaled.resize(c);
    for (size_t j = 0; j < c; ++j) {
        if (!std::isfinite(fixed[j]))
            throw N4M_ERR_INVALID_ARGUMENT;
        scaled[j] = (fixed[j] - intercept * red.origin[j]) / red.scale[j];
    }
    if (p == c)
        return {};
    Vector row = scaled;
    for (size_t j = 0; j < p; ++j) {
        size_t h = red.design.order[j];
        row[h] *= red.design.scales[h];
    }
    return aliases(red.design, row);
}
n4m_status_t
encode(const Design& spec, size_t n, const std::vector<Column>& columns, Encoded& out) noexcept {
    try {
        auto require = [](bool ok) {
            if (!ok)
                throw N4M_ERR_INVALID_ARGUMENT;
        };
        size_t m = columns.size(), p = spec.intercept ? 1 : 0;
        require(n && n <= INT_MAX && m == spec.variables.size());
        std::vector<std::unordered_map<int64_t, size_t>> maps(m);
        Indices widths(m), key(m);
        for (size_t j = 0; j < m; ++j) {
            auto& v = spec.variables[j];
            if (v.kind == Kind::numeric) {
                require(valid_view(columns[j].numeric, n, 1));
                widths[j] = 1;
            } else {
                require(columns[j].keys && !v.keys.empty());
                for (size_t i = 0; i < v.keys.size(); ++i)
                    require(maps[j].emplace(v.keys[i], i).second);
                if (v.kind == Kind::factor) {
                    require(v.baseline < v.keys.size());
                    widths[j] = v.keys.size() - 1;
                } else {
                    require(v.kind == Kind::lookup && v.width
                            && valid_view(v.table, v.keys.size(), v.width));
                    widths[j] = v.width;
                    for (size_t i = 0; i < v.keys.size(); ++i)
                        for (size_t h = 0; h < v.width; ++h)
                            require(std::isfinite(at(v.table, i, h)));
                }
            }
        }
        Indices sizes;
        for (auto& term : spec.terms) {
            require(!term.empty());
            size_t width = 1;
            for (size_t j : term) {
                require(j < m && (!widths[j] || width <= INT_MAX / widths[j]));
                width *= widths[j];
            }
            require(p <= INT_MAX - width);
            sizes.push_back(width);
            p += width;
        }
        require(p && p <= PTRDIFF_MAX / sizeof(double) / n);
        Encoded result;
        result.columns = p;
        result.x.resize(n * p);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                if (spec.variables[j].kind == Kind::numeric)
                    require(std::isfinite(at(columns[j].numeric, i, 0)));
                else {
                    auto it = maps[j].find(columns[j].keys[i]);
                    require(it != maps[j].end());
                    key[j] = it->second;
                }
            }
            auto* row = result.x.data() + i * p;
            if (spec.intercept)
                *row++ = 1;
            for (size_t t = 0; t < sizes.size(); ++t)
                for (size_t h = 0; h < sizes[t]; ++h) {
                    size_t index = h;
                    double value = 1;
                    for (auto j : spec.terms[t]) {
                        auto& v = spec.variables[j];
                        size_t l = index % widths[j];
                        index /= widths[j];
                        if (v.kind == Kind::numeric)
                            value *= at(columns[j].numeric, i, 0);
                        else if (v.kind == Kind::lookup)
                            value *= at(v.table, key[j], l);
                        else if (key[j] != l + (l >= v.baseline))
                            value = 0;
                    }
                    require(std::isfinite(value));
                    *row++ = value;
                }
        }
        Vector work = result.x;
        auto st = rank_qr(work.data(), n, p, n, nullptr, result.rank);
        if (st == N4M_OK)
            out = std::move(result);
        return st;
    } catch (n4m_status_t st) {
        return st;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}
}  // namespace n4m::core::mixed
