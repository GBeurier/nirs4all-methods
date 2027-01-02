// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "stages.hpp"

#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "internal.hpp"

namespace n4m::core::genomic {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
void unique(const Keys& ids) {
    require(!ids.empty() && ids.size() <= INT_MAX
            && std::unordered_set<int64_t>(ids.begin(), ids.end()).size() == ids.size());
}
// For each alias express the failed row-space equation on the grid.
// The orthogonal complement of those equations is the estimable margin.
Vector estimable_basis(const mixed::Result& fit, size_t n, Matrix grid) {
    auto& red = fit.reduced;
    auto& qr = red.design;
    size_t p = qr.order.size(), aliases = p - qr.rank;
    if (!aliases)
        return {};
    Vector normal, v(n), row(p), scaled, errors(area(aliases, n));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j)
            row[j] = mixed::at(grid, i, j);
        auto residual = mixed::fixed_aliases(red, row.data(), scaled);
        for (size_t j = 0; j < aliases; ++j)
            errors[j * n + i] = residual[j];
    }
    for (size_t h = 0; h < aliases; ++h) {
        double norm = 0;
        for (size_t i = 0; i < n; ++i)
            norm = std::hypot(norm, errors[h * n + i]);
        if (norm > 0)
            for (size_t i = 0; i < n; ++i)
                normal.push_back(errors[h * n + i] / norm);
    }
    if (normal.empty())
        return {};
    auto orthogonalize = [&](Vector& rows) {
        for (int pass = 0; pass < 2; ++pass)
            for (size_t j = 0; j < rows.size(); j += n) {
                double t = std::inner_product(v.begin(), v.end(), rows.data() + j, 0.);
                for (size_t i = 0; i < n; ++i)
                    v[i] -= t * rows[j + i];
            }
        double norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.));
        if (norm > 32 * eps * number(n))
            for (double t : v)
                rows.push_back(t / norm);
    };
    Vector q;
    for (size_t j = 0; j < normal.size(); j += n) {
        std::copy_n(normal.data() + j, n, v.data());
        orthogonalize(q);
    }
    size_t first = q.size();
    require(first < n * n);
    for (size_t i = 0; i < n && q.size() < n * n; ++i) {
        std::fill(v.begin(), v.end(), 0);
        v[i] = 1;
        orthogonalize(q);
    }
    require(q.size() == n * n);
    return Vector(q.begin() + static_cast<ptrdiff_t>(first), q.end());
}
}  // namespace
n4m_status_t stage_means(const mixed::Data& d,
                         const mixed::Result& fit,
                         const Keys& ids,
                         Matrix grid,
                         Trial& out) noexcept {
    return guarded([&] {
        unique(ids);
        size_t n = ids.size(), p = d.columns;
        require(fit.report.status == N4M_OK && fit.reduced.design.order.size() == p
                && mixed::valid_view(grid, n, p));
        Trial result;
        result.ids = ids;
        result.basis = estimable_basis(fit, n, grid);
        size_t r = result.basis.empty() ? n : result.basis.size() / n;
        std::vector<mixed::Contrast> targets(r);
        for (size_t i = 0; i < r; ++i) {
            auto& v = targets[i].fixed;
            v.resize(p);
            for (size_t j = 0; j < p; ++j) {
                if (result.basis.empty())
                    v[j] = mixed::at(grid, i, j);
                else
                    for (size_t l = 0; l < n; ++l)
                        v[j] += result.basis[i * n + l] * mixed::at(grid, l, j);
            }
        }
        mixed::Inference est;
        check(mixed::contrast(d, fit, targets, {}, est));
        for (bool ok : est.means.estimable)
            require(ok);
        result.means = std::move(est.means.value);
        result.covariance = std::move(est.means.covariance);
        // Redundant grid rows can leave singular covariance even after
        // the alias check. Keep its positive eigenspace without a nugget.
        Vector eig = result.covariance, values(r);
        check(spd::eigen(eig.data(), r, values.data()));
        auto range = std::minmax_element(values.begin(), values.end());
        double tol = eps * number(r) * (*range.second);
        require(*range.first >= -tol && *range.second > 0);
        if (*range.first <= tol) {
            Vector means, basis, diag;
            for (size_t i = 0; i < r; ++i)
                if (values[i] > tol) {
                    double value = 0;
                    for (size_t j = 0; j < r; ++j)
                        value += eig[j * r + i] * result.means[j];
                    means.push_back(value);
                    diag.push_back(values[i]);
                    for (size_t j = 0; j < n; ++j) {
                        double x = 0;
                        if (result.basis.empty())
                            x = eig[j * r + i];
                        else
                            for (size_t h = 0; h < r; ++h)
                                x += eig[h * r + i] * result.basis[h * n + j];
                        basis.push_back(x);
                    }
                }
            result.means = std::move(means);
            result.basis = std::move(basis);
            result.covariance.assign(diag.size() * diag.size(), 0);
            for (size_t i = 0; i < diag.size(); ++i)
                result.covariance[i * diag.size() + i] = diag[i];
        }
        out = std::move(result);
    });
}

n4m_status_t stage_fit(const std::vector<Trial>& trials,
                       const Keys& keys,
                       Matrix kernel,
                       size_t p,
                       Matrix x,
                       const mixed::Options& opt,
                       Staged& out,
                       std::optional<double> variance) noexcept {
    return guarded([&] {
        unique(keys);
        require(!opt.constraints && !opt.ratio && !trials.empty()
                && mixed::valid_view(kernel, keys.size(), keys.size()));
        std::unordered_map<int64_t, size_t> index;
        for (size_t i = 0; i < keys.size(); ++i)
            index.emplace(keys[i], i);
        size_t n = 0, r = 0;
        for (auto& t : trials) {
            unique(t.ids);
            size_t g = t.ids.size(), m = t.means.size();
            require(m && m <= g && t.covariance.size() == area(m, m)
                    && ((t.basis.empty() && m == g) || t.basis.size() == area(m, g))
                    && n <= INT_MAX - g);
            for (auto id : t.ids)
                require(index.count(id));
            for (double value : t.means)
                require(std::isfinite(value));
            for (double value : t.basis)
                require(std::isfinite(value));
            n += g;
            r += m;
        }
        require(p < INT_MAX && mixed::valid_view(x, n, p));
        if (std::max(area(r, r), area(keys.size(), keys.size()))
            > opt.square_bytes / sizeof(double))
            throw N4M_ERR_OUT_OF_MEMORY;
        size_t pivot = 0;
        double minimum = 0;
        mixed::validate_kernel(kernel, keys.size(), true, pivot, minimum);
        Staged result;
        Vector design(area(r, p)), y(r), K(area(r, r));
        double jacobian = 0;
        size_t begin = 0, row = 0;
        for (auto& t : trials) {
            size_t g = t.ids.size(), m = t.means.size();
            Vector L = t.covariance, W = t.basis;
            if (W.empty()) {
                W.resize(m * g);
                for (size_t i = 0; i < m; ++i)
                    W[i * g + i] = 1;
            }
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j <= i; ++j)
                    require(std::isfinite(L[i * m + j])
                            && std::abs(L[i * m + j] - L[j * m + i])
                                   <= eps * number(m)
                                          * std::sqrt(std::abs(L[i * m + i] * L[j * m + j])));
            require(spd::factor(L.data(), m, m) == m);
            jacobian -= .5 * spd::logdet(L.data(), m, m);
            std::copy(t.means.begin(), t.means.end(), y.begin() + static_cast<ptrdiff_t>(row));
            spd::solve(L.data(), m, m, y.data() + row, 1, 1, false);
            spd::solve(L.data(), m, m, W.data(), g, g, false);
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < g; ++j)
                    for (size_t l = 0; l < p; ++l)
                        design[(row + i) * p + l] += W[i * g + j] * mixed::at(x, begin + j, l);
            result.whitening.push_back(std::move(W));
            begin += g;
            row += m;
        }
        row = 0;
        for (size_t i = 0; i < trials.size(); ++i) {
            auto& left = trials[i];
            size_t g = left.ids.size(), m = left.means.size(), col = 0;
            for (size_t j = 0; j <= i; ++j) {
                auto& right = trials[j];
                size_t h = right.ids.size(), q = right.means.size();
                Vector block(area(g, h)), temp(area(m, h));
                for (size_t a = 0; a < g; ++a) {
                    size_t key = index.at(left.ids[a]);
                    for (size_t b = 0; b < h; ++b)
                        block[a * h + b] = mixed::at(kernel, key, index.at(right.ids[b]));
                }
                linalg::gemm(linalg::Trans_No,
                             linalg::Trans_No,
                             m,
                             h,
                             g,
                             1,
                             result.whitening[i].data(),
                             g,
                             block.data(),
                             h,
                             0,
                             temp.data(),
                             h);
                linalg::gemm(linalg::Trans_No,
                             linalg::Trans_Yes,
                             m,
                             q,
                             h,
                             1,
                             temp.data(),
                             h,
                             result.whitening[j].data(),
                             h,
                             0,
                             K.data() + row * r + col,
                             r);
                for (size_t a = 0; a < m; ++a)
                    for (size_t b = 0; b < q; ++b)
                        K[(col + b) * r + row + a] = K[(row + a) * r + col + b];
                col += q;
            }
            row += m;
        }
        Indices id(r);
        std::iota(id.begin(), id.end(), 0);
        mixed::Data d{r, p, r, square(design, p), y.data(), id.data(), nullptr, {square(K, r)}};
        auto options = opt;
        mixed::Constraints fixed;
        fixed.lower = {0, 1};
        fixed.upper = {INFINITY, 1};
        if (variance)
            check(mixed::evaluate(d, options, {*variance, 1}, result.fit));
        else {
            options.constraints = &fixed;
            check(mixed::fit(d, options, result.fit));
        }
        result.fit.likelihood += jacobian;
        for (double& v : result.fit.report.history)
            v += jacobian;
        Vector dual(keys.size());
        row = 0;
        for (size_t i = 0; i < trials.size(); ++i) {
            auto& t = trials[i];
            for (size_t j = 0; j < t.means.size(); ++j, ++row)
                for (size_t l = 0; l < t.ids.size(); ++l)
                    dual[index.at(t.ids[l])] +=
                        result.whitening[i][j * t.ids.size() + l] * result.fit.dual[row];
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            double value = 0;
            for (size_t j = 0; j < keys.size(); ++j)
                value += mixed::at(kernel, i, j) * dual[j];
            result.blup.push_back(value * result.fit.variance.front());
        }
        out = std::move(result);
    });
}
}  // namespace n4m::core::genomic
