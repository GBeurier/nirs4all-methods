// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/koopman_pls.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <numeric>

#include "core/common/column_stats.hpp"
#include "core/common/draws.hpp"
#include "core/common/linalg.hpp"
#include "core/config.hpp"
#include "core/model.hpp"

namespace n4m::core {

namespace {

using linalg::Trans_No;
using linalg::Trans_Yes;
using Vec = std::vector<double>;

Vec dense(const n4m_matrix_view_t& view) {
    Vec out(static_cast<std::size_t>(view.rows * view.cols));
    const auto* data = static_cast<const double*>(view.data);
    std::size_t at = 0;
    for (std::int64_t i = 0; i < view.rows; ++i) {
        for (std::int64_t j = 0; j < view.cols; ++j) {
            out[at++] = data[i * view.row_stride + j * view.col_stride];
        }
    }
    return out;
}

void center(Vec& m, const Vec& mean, const Vec& scale) {
    const std::size_t cols = mean.size();
    for (std::size_t i = 0; i < m.size(); ++i) m[i] = (m[i] - mean[i % cols]) / scale[i % cols];
}

// psi(x) of standardized rows.
Vec apply_map(const KoopmanPlsModel& m, Vec x) {
    if (m.map == KoopmanMap::Identity) return x;
    const auto p = static_cast<std::size_t>(m.n_features);
    const auto d = static_cast<std::size_t>(m.n_mapped);
    const std::size_t n = x.size() / p;
    Vec z(n * d, 0.0);
    if (m.map == KoopmanMap::Rbf) {
        linalg::gemm(Trans_No, Trans_No, n, d, p, 1.0, x.data(), p, m.frequencies.data(), d, 0.0,
                     z.data(), d);
        const double factor = std::sqrt(2.0 / static_cast<double>(d));
        for (std::size_t i = 0; i < z.size(); ++i) z[i] = factor * std::cos(z[i] + m.offsets[i % d]);
        return z;
    }
    const std::int64_t first = m.include_original ? 1 : 2;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            double power = x[i * p + j];
            std::size_t block = 0;
            for (std::int64_t k = 1; k <= m.degree; ++k) {
                if (k >= first) z[i * d + p * block++ + j] = power;
                power *= x[i * p + j];
            }
        }
    }
    return z;
}

struct Pairs {
    std::vector<std::pair<std::int64_t, std::int64_t>> rows;

    Vec take(const Vec& M, std::size_t cols, bool next) const {
        Vec out;
        out.reserve(rows.size() * cols);
        for (const auto& pair : rows) {
            const auto first = M.begin() + static_cast<std::ptrdiff_t>(
                static_cast<std::size_t>(next ? pair.second : pair.first) * cols);
            out.insert(out.end(), first, first + static_cast<std::ptrdiff_t>(cols));
        }
        return out;
    }
};

// Least squares t(s+1) = F t(s) over the pairs: F' = G+ A in the notation of Williams et al.
Vec fit_dynamics(const Vec& T, const Pairs& pairs, std::size_t r) {
    const Vec now = pairs.take(T, r, false), next = pairs.take(T, r, true);
    const std::size_t m = pairs.rows.size();
    const auto dot = [](const Vec& a, const Vec& b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
    };
    std::vector<Vec> basis;           // orthonormal basis of the present scores
    std::vector<std::size_t> column;  // the score that added each direction
    Vec upper(r * r, 0.0);            // now = basis upper
    for (std::size_t a = 0; a < r; ++a) {
        Vec v(m);
        for (std::size_t i = 0; i < m; ++i) v[i] = now[i * r + a];
        const double size = std::sqrt(dot(v, v));
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t b = 0; b < basis.size(); ++b) {
                const double s = dot(basis[b], v);
                upper[b * r + a] += s;
                for (std::size_t i = 0; i < m; ++i) v[i] -= s * basis[b][i];
            }
        }
        const double rest = std::sqrt(dot(v, v));
        // A score without a direction of its own gets no coefficient.
        if (!(rest > size * static_cast<double>(m) * std::numeric_limits<double>::epsilon())) continue;
        for (double& x : v) x /= rest;
        upper[basis.size() * r + a] = rest;
        basis.push_back(std::move(v));
        column.push_back(a);
    }
    Vec F(r * r, 0.0);
    for (std::size_t target = 0; target < r; ++target) {
        for (std::size_t b = basis.size(); b-- > 0;) {
            double s = 0.0;
            for (std::size_t i = 0; i < m; ++i) s += basis[b][i] * next[i * r + target];
            for (std::size_t k = b + 1; k < basis.size(); ++k) {
                s -= upper[b * r + column[k]] * F[target * r + column[k]];
            }
            F[target * r + column[b]] = s / upper[b * r + column[b]];
        }
    }
    return F;
}

n4m_status_t make_map(Context& ctx, const KoopmanPlsOptions& options, KoopmanPlsModel& model) {
    const std::int64_t p = model.n_features;
    model.map = options.map;
    model.degree = options.degree;
    model.include_original = options.include_original;
    model.n_mapped = koopman_map_width(options.map, p, options.degree, options.include_original,
                                       options.n_random_features);
    if (model.n_mapped == 0) {
        ctx.set_error("Koopman PLS: include_original=false needs degree >= 2");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (options.map != KoopmanMap::Rbf) return N4M_OK;
    const auto d = static_cast<std::size_t>(model.n_mapped);
    const double gamma = options.gamma > 0.0 ? options.gamma : 1.0 / static_cast<double>(p);
    model.frequencies.resize(static_cast<std::size_t>(p) * d);
    model.offsets.resize(d);
    // The draws of numpy.random.default_rng(seed).
    DrawSource draws = DrawSource::pcg64(options.seed);
    draws.bind(ctx);
    const n4m_status_t st =
        n4m_draws_normal(draws.c(), "rbf frequencies", 0.0, std::sqrt(2.0 * gamma),
                         model.frequencies.data(), model.frequencies.size());
    return st != N4M_OK ? st : n4m_draws_uniform(draws.c(), "rbf offsets", 0.0,
                                                 2.0 * 3.14159265358979323846,
                                                 model.offsets.data(), d);
}

}  // namespace

std::int64_t koopman_map_width(KoopmanMap map, std::int64_t p, std::int64_t degree,
                               bool include_original, std::int64_t n_random_features) noexcept {
    if (map == KoopmanMap::Identity) return p;
    return map == KoopmanMap::Rbf ? n_random_features : p * (degree - (include_original ? 0 : 1));
}

n4m_status_t koopman_time_pairs(Context& ctx, std::int64_t n, const std::int64_t* series,
                                const double* time,
                                std::vector<std::pair<std::int64_t, std::int64_t>>& pairs) {
    pairs.clear();
    std::map<std::int64_t, std::int64_t> last;  // latest row of each series
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    if (time != nullptr) {
        std::stable_sort(order.begin(), order.end(),
                         [time](std::int64_t a, std::int64_t b) { return time[a] < time[b]; });
    }
    for (const std::int64_t row : order) {
        const auto [entry, first] = last.try_emplace(series != nullptr ? series[row] : 0, row);
        if (first) continue;
        const std::int64_t before = entry->second;
        entry->second = row;
        const double step = time != nullptr ? time[row] - time[before] : 1.0;
        if (step < 1e-6) {
            ctx.set_errorf("Koopman PLS: rows %lld and %lld have the same time in one series; "
                           "average the repetitions or give each its own group",
                           static_cast<long long>(std::min(before, row)),
                           static_cast<long long>(std::max(before, row)));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (std::fabs(step - 1.0) <= 1e-6) pairs.emplace_back(before, row);
    }
    return N4M_OK;
}

n4m_status_t fit_koopman_pls(Context& ctx, const KoopmanPlsOptions& options,
                             const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                             const std::int64_t* series, const double* time,
                             KoopmanPlsModel& model) {
    model = KoopmanPlsModel{};
    if (X.rows != Y.rows || X.rows < 2) {
        ctx.set_error("Koopman PLS: X and y need the same number of rows, at least 2");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const auto n = static_cast<std::size_t>(X.rows);
    const auto r = static_cast<std::size_t>(options.n_components);
    model.n_features = X.cols;
    model.n_targets = Y.cols;
    model.n_components = options.n_components;
    model.horizon = options.horizon;
    n4m_status_t st = make_map(ctx, options, model);
    if (st != N4M_OK) return st;
    const auto d = static_cast<std::size_t>(model.n_mapped);
    if (r > d) {
        ctx.set_errorf("Koopman PLS: n_components upper bound is %llu; got %llu",
                       static_cast<unsigned long long>(d), static_cast<unsigned long long>(r));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    Pairs pairs;
    st = koopman_time_pairs(ctx, X.rows, series, time, pairs.rows);
    if (st != N4M_OK) return st;
    model.n_pairs = static_cast<std::int64_t>(pairs.rows.size());
    const bool enough = pairs.rows.size() > r;
    if (!enough && options.horizon > 0) {
        ctx.set_errorf("Koopman PLS: the dynamics needs more than %llu pairs of rows (n_components) "
                       "one time step apart in one series, found %llu%s",
                       static_cast<unsigned long long>(r),
                       static_cast<unsigned long long>(pairs.rows.size()),
                       time != nullptr ? "; external_parameter counts time steps" : "");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    Vec Z = dense(X);
    detail::column_means(Z, n, static_cast<std::size_t>(X.cols), model.x_mean);
    model.x_scale.assign(model.x_mean.size(), 1.0);
    center(Z, model.x_mean, model.x_scale);
    if (options.standardize) {
        detail::column_scales(Z, n, model.x_mean.size(), model.x_mean, model.x_scale);
        center(Z, Vec(model.x_mean.size(), 0.0), model.x_scale);
    }
    Z = apply_map(model, std::move(Z));
    if (!std::all_of(Z.begin(), Z.end(), [](double v) { return std::isfinite(v); })) {
        ctx.set_error("Koopman PLS: the feature map overflows; lower the degree");
        return N4M_ERR_NUMERICAL_FAILURE;
    }

    // PLS2 with the first singular vectors of Z'Y and orthogonal scores.
    Config cfg;
    cfg.solver = N4M_SOLVER_SVD;
    cfg.n_components = static_cast<std::int32_t>(options.n_components);
    cfg.scale_x = 0;
    cfg.scale_y = options.standardize ? 1 : 0;
    n4m_matrix_view_t z_view{};
    z_view.data = Z.data();
    z_view.rows = X.rows;
    z_view.cols = model.n_mapped;
    z_view.row_stride = model.n_mapped;
    z_view.col_stride = 1;
    z_view.dtype = N4M_DTYPE_F64;
    std::unique_ptr<Model> pls;
    st = fit_model(ctx, cfg, z_view, Y, pls);
    if (st != N4M_OK) return st;
    model.z_mean = pls->x_mean;
    model.rotation = pls->rotations_r;
    model.intercept = pls->y_mean;
    const std::size_t q = pls->y_mean.size();
    model.score_coefficients.resize(r * q);
    for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t k = 0; k < q; ++k) {
            model.score_coefficients[a * q + k] = pls->y_loadings_q[k * r + a] * pls->y_scale[k];
        }
    }
    if (enough) {
        Vec T;
        koopman_pls_scores(model, X, T);
        model.dynamics = fit_dynamics(T, pairs, r);
    }
    return N4M_OK;
}

void koopman_pls_scores(const KoopmanPlsModel& model, const n4m_matrix_view_t& X, Vec& scores) {
    const auto n = static_cast<std::size_t>(X.rows);
    const auto d = static_cast<std::size_t>(model.n_mapped);
    const auto r = static_cast<std::size_t>(model.n_components);
    Vec Z = dense(X);
    center(Z, model.x_mean, model.x_scale);
    Z = apply_map(model, std::move(Z));
    center(Z, model.z_mean, Vec(d, 1.0));
    scores.assign(n * r, 0.0);
    linalg::gemm(Trans_No, Trans_No, n, r, d, 1.0, Z.data(), d, model.rotation.data(), r, 0.0,
                 scores.data(), r);
}

void predict_koopman_pls(const KoopmanPlsModel& model, const n4m_matrix_view_t& X, Vec& out) {
    const auto n = static_cast<std::size_t>(X.rows);
    const auto r = static_cast<std::size_t>(model.n_components);
    const auto q = static_cast<std::size_t>(model.n_targets);
    // T now, after `horizon` steps: T (F')^horizon.
    Vec T, power = model.dynamics;
    koopman_pls_scores(model, X, T);
    for (std::int64_t left = model.horizon; left > 0; left >>= 1) {
        if ((left & 1) != 0) {
            Vec moved(n * r, 0.0);
            linalg::gemm(Trans_No, Trans_Yes, n, r, r, 1.0, T.data(), r, power.data(), r, 0.0,
                         moved.data(), r);
            T = std::move(moved);
        }
        Vec square(r * r, 0.0);
        linalg::gemm(Trans_No, Trans_No, r, r, r, 1.0, power.data(), r, power.data(), r, 0.0,
                     square.data(), r);
        power = std::move(square);
    }
    out.assign(n * q, 0.0);
    linalg::gemm(Trans_No, Trans_No, n, q, r, 1.0, T.data(), r, model.score_coefficients.data(), q,
                 0.0, out.data(), q);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] += model.intercept[i % q];
}

}  // namespace n4m::core
