// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// C ABI for advanced chemometric operators promoted from the Python Tier-2
// surface. The implementations live here for now to keep the promotion scoped:
// the public ABI remains opaque handles and row-major F64 matrices only.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include "n4m/n4m.h"
#include "core/common/dense.h"
#include "core/common/matrix_view.hpp"
#include "core/common/svd.h"
#include "core/estimator/advanced_state.hpp"

namespace {

struct MatrixIn {
    const double* data = nullptr;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
};

struct MatrixOut {
    double* data = nullptr;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
};

n4m_status_t require_f64_rowmajor(const n4m_matrix_view_t& v,
                                  MatrixIn& out) noexcept {
    const n4m_status_t s = ::n4m::core::validate_nonnull_view(v);
    if (s != N4M_OK) return s;
    if (v.dtype != N4M_DTYPE_F64) return N4M_ERR_DTYPE_MISMATCH;
    if (v.col_stride != 1) return N4M_ERR_STRIDE_INVALID;
    if (v.rows > 0 && v.cols > 0 && v.row_stride != v.cols) {
        return N4M_ERR_STRIDE_INVALID;
    }
    out.data = static_cast<const double*>(v.data);
    out.rows = v.rows;
    out.cols = v.cols;
    return N4M_OK;
}

n4m_status_t require_f64_rowmajor_mut(n4m_matrix_view_t& v,
                                      MatrixOut& out) noexcept {
    const n4m_status_t s = ::n4m::core::validate_nonnull_view(v);
    if (s != N4M_OK) return s;
    if (v.dtype != N4M_DTYPE_F64) return N4M_ERR_DTYPE_MISMATCH;
    if (v.col_stride != 1) return N4M_ERR_STRIDE_INVALID;
    if (v.rows > 0 && v.cols > 0 && v.row_stride != v.cols) {
        return N4M_ERR_STRIDE_INVALID;
    }
    out.data = static_cast<double*>(v.data);
    out.rows = v.rows;
    out.cols = v.cols;
    return N4M_OK;
}

n4m_status_t require_same_shape(const MatrixIn& a, const MatrixIn& b) noexcept {
    return (a.rows == b.rows && a.cols == b.cols) ? N4M_OK : N4M_ERR_SHAPE_MISMATCH;
}

n4m_status_t require_out_shape(const MatrixIn& x, const MatrixOut& out) noexcept {
    return (x.rows == out.rows && x.cols == out.cols) ? N4M_OK : N4M_ERR_SHAPE_MISMATCH;
}

std::size_t to_index(std::int64_t value) noexcept {
    return static_cast<std::size_t>(value);
}

std::size_t row_major(std::size_t row, std::size_t cols, std::size_t col) noexcept {
    return row * cols + col;
}

template <typename Row, typename Col>
double at(const MatrixIn& m, Row i, Col j) noexcept {
    return m.data[row_major(static_cast<std::size_t>(i), to_index(m.cols),
                            static_cast<std::size_t>(j))];
}

n4m_strided_t rows_of(const double* data, std::size_t cols) noexcept {
    return {data, static_cast<std::int64_t>(cols), 1};
}

n4m_strided_t columns_of(const double* data, std::size_t cols) noexcept {
    return {data, 1, static_cast<std::int64_t>(cols)};
}

// out (m x n) += A B, for operands with `depth` inner elements.
void add_product(std::size_t m, std::size_t n, std::size_t depth, n4m_strided_t A, n4m_strided_t B,
                 double* out, std::size_t stride, int part = N4M_WHOLE) {
    if (n4m_multiply_add(static_cast<std::int64_t>(m), static_cast<std::int64_t>(n),
                         static_cast<std::int64_t>(depth), 1.0, A, B, out,
                         static_cast<std::int64_t>(stride), part) != N4M_OK) {
        throw std::bad_alloc();
    }
}

// Solves a x = b by elimination with pivoting for all the columns of b (n x q) at once.
bool solve_linear(std::vector<double> a, std::vector<double> b,
                  std::size_t n, std::size_t q, std::vector<double>& x) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        double best = std::fabs(a[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double v = std::fabs(a[i * n + k]);
            if (v > best) {
                best = v;
                pivot = i;
            }
        }
        if (best <= std::numeric_limits<double>::epsilon()) return false;
        if (pivot != k) {
            std::swap_ranges(a.data() + k * n + k, a.data() + (k + 1) * n, a.data() + pivot * n + k);
            std::swap_ranges(b.data() + k * q, b.data() + (k + 1) * q, b.data() + pivot * q);
        }
        const double* const ak = &a[k * n];
        const double* const bk = &b[k * q];
        for (std::size_t i = k + 1; i < n; ++i) {
            double* const ai = &a[i * n];
            double* const bi = &b[i * q];
            const double factor = ai[k] / ak[k];
            for (std::size_t j = k + 1; j < n; ++j) ai[j] -= factor * ak[j];
            for (std::size_t t = 0; t < q; ++t) bi[t] -= factor * bk[t];
        }
    }
    x = std::move(b);
    for (std::size_t i = n; i-- > 0; ) {
        const double* const ai = &a[i * n];
        double* const xi = &x[i * q];
        for (std::size_t j = i + 1; j < n; ++j) {
            const double* const xj = &x[j * q];
            for (std::size_t t = 0; t < q; ++t) xi[t] -= ai[j] * xj[t];
        }
        for (std::size_t t = 0; t < q; ++t) xi[t] /= ai[i];
    }
    return true;
}

std::vector<double> fit_ols(const MatrixIn& x, const MatrixIn& y,
                            bool intercept, double ridge) {
    const std::size_t p = to_index(x.cols) + (intercept ? 1 : 0);
    const std::size_t q = to_index(y.cols);
    std::vector<double> xtx(p * p, 0.0);
    std::vector<double> xty(p * q, 0.0);
    std::vector<double> coef;
    if (q == 0) return coef;

    const std::size_t n = to_index(x.rows);
    std::vector<double> design(n * p, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(x.data + i * to_index(x.cols), to_index(x.cols), design.data() + i * p);
    }
    add_product(p, p, n, columns_of(design.data(), p), rows_of(design.data(), p), xtx.data(), p,
                N4M_UPPER);
    add_product(p, q, n, columns_of(design.data(), p), rows_of(y.data, q), xty.data(), q);
    for (std::size_t a = 0; a < p; ++a) {
        for (std::size_t b = 0; b < a; ++b) xtx[a * p + b] = xtx[b * p + a];
        if (ridge > 0.0) xtx[a * p + a] += ridge;
    }
    std::vector<double> factor = xtx;
    bool positive = n4m_cholesky(factor.data(), static_cast<std::int64_t>(p)) == N4M_OK;
    for (std::size_t a = 0; positive && a < p; ++a) {
        const double pivot = factor[a * p + a];
        positive = pivot * pivot > std::numeric_limits<double>::epsilon();
    }
    if (positive) {
        const n4m_status_t st = n4m_cholesky_solve(factor.data(), static_cast<std::int64_t>(p),
                                                   xty.data(), static_cast<std::int64_t>(q));
        if (st != N4M_OK) throw st;
        return xty;
    }
    if (!solve_linear(xtx, xty, p, q, coef)) {
        double diag_scale = 0.0;
        for (std::size_t a = 0; a < p; ++a) diag_scale += std::fabs(xtx[a * p + a]);
        diag_scale = diag_scale > 0.0 ? diag_scale / static_cast<double>(p) : 1.0;
        const double jitter = (ridge > 0.0 ? ridge * 1e-8 : 1e-12) * diag_scale;
        for (std::size_t a = 0; a < p; ++a) xtx[a * p + a] += jitter;
        if (!solve_linear(std::move(xtx), std::move(xty), p, q, coef)) {
            throw N4M_ERR_NUMERICAL_FAILURE;
        }
    }
    return coef;
}

double quantile_sorted(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    if (q <= 0.0) return values.front();
    if (q >= 1.0) return values.back();
    const double pos = q * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

std::vector<std::pair<std::int64_t, std::int64_t>> intervals(std::int64_t cols,
                                                             std::int64_t width,
                                                             std::int64_t step) {
    width = std::max<std::int64_t>(1, width);
    step = std::max<std::int64_t>(1, step);
    std::vector<std::pair<std::int64_t, std::int64_t>> out;
    for (std::int64_t lo = 0; lo < cols; lo += step) {
        out.emplace_back(lo, std::min(cols, lo + width));
    }
    return out;
}

bool scatter_bands(std::int64_t cols, std::int32_t width, std::int32_t segments,
                   std::vector<std::pair<std::int64_t, std::int64_t>>& out) {
    if (segments == 0) {
        out = intervals(cols, width, width);
        return true;
    }
    if (segments > cols / 2) return false;
    out.clear();
    const std::int64_t base = cols / segments;
    const std::int64_t extra = cols % segments;
    std::int64_t start = 0;
    for (std::int32_t i = 0; i < segments; ++i) {
        const auto end = start + base + (i < extra ? 1 : 0);
        out.emplace_back(start, end);
        start = end;
    }
    return true;
}

double shift_sample(const double* row, std::int64_t cols, std::int64_t j,
                    int shift) {
    const double pos = static_cast<double>(j) - static_cast<double>(shift);
    if (pos <= 0.0) return row[0];
    if (pos >= static_cast<double>(cols - 1)) return row[cols - 1];
    const std::int64_t lo = static_cast<std::int64_t>(std::floor(pos));
    const double frac = pos - static_cast<double>(lo);
    return row[lo] * (1.0 - frac) + row[lo + 1] * frac;
}

// Fitted-state serialization (core/estimator/advanced_state.hpp). Reads a
// rows x cols array, refusing any other stored length.
bool read_f64s(n4m_state_reader_t* r, std::int64_t rows, std::int64_t cols,
               std::vector<double>& out) {
    std::int64_t n = 0;
    if (!n4m_state_peek_array_length(r, std::numeric_limits<std::int64_t>::max(), &n) ||
        cols < 1 || n % cols != 0 || n / cols != rows) {
        return false;
    }
    out.resize(to_index(n));
    return n4m_state_read_f64_array(r, out.data(), n) != 0;
}

void write_f64s(n4m_state_writer_t* w, const std::vector<double>& v) {
    n4m_state_write_f64_array(w, v.data(), static_cast<std::int64_t>(v.size()));
}

struct DSState {
    bool fit_intercept = true;
    double ridge = 0.0;
    bool fitted = false;
    std::int64_t features = 0;
    std::vector<double> coef;
};

// Minimum-norm least-squares DS map (Wang, Veltkamp and Kowalski 1991, as
// pycaltransfer ds_pc_transfer_fit with every component of the source):
// F = pinv(Xs) Xt on column-centred rows when an intercept is fitted, with
// the offset mean(Xt) - F' mean(Xs). The pseudo-inverse keeps the singular
// values above max(n, p) * eps * norm(Xs), Xs before centring because the
// rounding of the centring follows it. So fewer pairs than channels + 1 give
// the minimum-norm map instead of an arbitrary exact fit.
// `normal_equations_hold` tells whether the normal equations, intercept
// included, have full numerical rank by the same convention.
n4m_status_t fit_min_norm(const MatrixIn& source, const MatrixIn& target,
                           bool fit_intercept, std::vector<double>& coef,
                           bool* normal_equations_hold = nullptr) {
    const std::size_t n = to_index(source.rows);
    const std::size_t p = to_index(source.cols);
    const std::size_t q = to_index(target.cols);
    std::vector<double> mean_s(p, 0.0), mean_t(q, 0.0);
    if (fit_intercept) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < p; ++j) {
                mean_s[j] += at(source, i, j);
            }
            for (std::size_t j = 0; j < q; ++j) {
                mean_t[j] += at(target, i, j);
            }
        }
        for (std::size_t j = 0; j < p; ++j) {
            mean_s[j] /= static_cast<double>(n);
        }
        for (std::size_t j = 0; j < q; ++j) {
            mean_t[j] /= static_cast<double>(n);
        }
    }
    // Decompose the centred source (n x p) through its transpose when it is
    // wide, so the one-sided Jacobi sweep runs over min(n, p) columns.
    const bool wide = n < p;
    const std::size_t m = wide ? p : n;
    const std::size_t c = wide ? n : p;
    const std::size_t k = std::min(n, p);
    std::vector<double> a(m * c);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            const double v = at(source, i, j) - mean_s[j];
            if (wide) a[row_major(j, c, i)] = v; else a[row_major(i, c, j)] = v;
        }
    }
    std::vector<double> u(m * k), sv(k), vt(k * c);
    const n4m_status_t st = n4m_svd_compact(a.data(), static_cast<std::int64_t>(m),
                                            static_cast<std::int64_t>(c), u.data(),
                                            sv.data(), vt.data());
    if (st != N4M_OK) return st;
    double sumsq = 0.0;
    for (std::size_t i = 0; i < n * p; ++i) sumsq += source.data[i] * source.data[i];
    const double eps_n = static_cast<double>(std::max(n, p)) *
                         std::numeric_limits<double>::epsilon();
    const double tol = eps_n * std::sqrt(sumsq);
    std::size_t rank = 0;
    while (rank < k && sv[rank] > tol) ++rank;
    if (normal_equations_hold != nullptr) {
        const double ones = fit_intercept ? static_cast<double>(n) : 0.0;
        *normal_equations_hold = n >= p + (fit_intercept ? 1U : 0U) &&
            sv[k - 1] * sv[k - 1] > eps_n * (sumsq + ones);
    }
    // W = diag(1/s) U_r' Xt_c (rank x q); F = V_r W. The left (sample) vectors are the
    // columns of u, or the rows of vt when the source is wide. The right (channel)
    // vectors are the others.
    std::vector<double> centred(target.data, target.data + n * q);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < q; ++j) centred[i * q + j] -= mean_t[j];
    }
    std::vector<double> w(rank * q, 0.0);
    add_product(rank, q, n, wide ? rows_of(vt.data(), c) : columns_of(u.data(), k),
                rows_of(centred.data(), q), w.data(), q);
    for (std::size_t r = 0; r < rank; ++r) {
        for (std::size_t j = 0; j < q; ++j) w[row_major(r, q, j)] /= sv[r];
    }
    const std::size_t params = p + (fit_intercept ? 1U : 0U);
    coef.assign(params * q, 0.0);
    add_product(p, q, rank, wide ? rows_of(u.data(), k) : columns_of(vt.data(), c),
                rows_of(w.data(), q), coef.data(), q);
    if (fit_intercept) {
        double* const offset = coef.data() + p * q;
        std::copy(mean_t.begin(), mean_t.end(), offset);
        for (std::size_t a_i = 0; a_i < p; ++a_i) {
            for (std::size_t j = 0; j < q; ++j) {
                offset[j] -= coef[row_major(a_i, q, j)] * mean_s[a_i];
            }
        }
    }
    return N4M_OK;
}

// Least squares by the normal equations while these have full rank, else the
// minimum-norm map. A ridge always has a unique solution.
n4m_status_t fit_transfer(const MatrixIn& source, const MatrixIn& target,
                          bool fit_intercept, double ridge, std::vector<double>& coef) {
    if (!(ridge > 0.0)) {
        bool full_rank = false;
        const n4m_status_t st = fit_min_norm(source, target, fit_intercept, coef, &full_rank);
        if (st != N4M_OK || !full_rank) return st;
    }
    coef = fit_ols(source, target, fit_intercept, ridge);
    return N4M_OK;
}

n4m_status_t ds_fit(DSState& s, const n4m_matrix_view_t& source_v,
                    const n4m_matrix_view_t& target_v) {
    MatrixIn source, target;
    n4m_status_t st = require_f64_rowmajor(source_v, source);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor(target_v, target);
    if (st != N4M_OK) return st;
    st = require_same_shape(source, target);
    if (st != N4M_OK) return st;
    if (source.rows < 1 || source.cols < 1) return N4M_ERR_INVALID_ARGUMENT;
    if (s.ridge > 0.0) {
        s.coef = fit_ols(source, target, s.fit_intercept, s.ridge);
    } else {
        st = fit_min_norm(source, target, s.fit_intercept, s.coef);
        if (st != N4M_OK) return st;
    }
    s.features = source.cols;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t ds_transform(const DSState& s, const n4m_matrix_view_t& x_v,
                          n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    if (x.cols != s.features || out.rows != x.rows || out.cols != s.features) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const std::size_t x_cols = to_index(x.cols);
    const std::size_t out_cols = to_index(out.cols);
    const std::size_t features = to_index(s.features);
    for (std::size_t i = 0; i < to_index(x.rows); ++i) {
        std::fill_n(out.data + row_major(i, out_cols, 0), features, 0.0);
    }
    add_product(to_index(x.rows), features, x_cols, rows_of(x.data, x_cols),
                rows_of(s.coef.data(), features), out.data, out_cols);
    if (s.fit_intercept) {
        const double* const offset = s.coef.data() + x_cols * features;
        for (std::size_t i = 0; i < to_index(x.rows); ++i) {
            for (std::size_t j = 0; j < features; ++j) {
                out.data[row_major(i, out_cols, j)] += offset[j];
            }
        }
    }
    return N4M_OK;
}

n4m_status_t ds_save(const DSState& s, n4m_state_writer_t* w) {
    write_f64s(w, s.coef);
    return N4M_OK;
}

n4m_status_t ds_load(DSState& s, n4m_state_reader_t* r, std::int64_t n_features) {
    if (!read_f64s(r, n_features + (s.fit_intercept ? 1 : 0), n_features, s.coef)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    s.features = n_features;
    s.fitted = true;
    return N4M_OK;
}

struct PDSState {
    std::int32_t window = 5;
    bool fit_intercept = true;
    double ridge = 0.0;
    bool fitted = false;
    std::int64_t features = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> windows;
    std::vector<std::vector<double>> coefs;
};

// Source window [j - window/2, j + window/2] regressed onto target column j.
void pds_set_windows(PDSState& s, std::int64_t cols) {
    s.features = cols;
    s.windows.clear();
    const std::int64_t half = s.window / 2;
    for (std::int64_t j = 0; j < cols; ++j) {
        s.windows.emplace_back(std::max<std::int64_t>(0, j - half),
                               std::min<std::int64_t>(cols, j + half + 1));
    }
}

n4m_status_t pds_fit(PDSState& s, const n4m_matrix_view_t& source_v,
                     const n4m_matrix_view_t& target_v) {
    MatrixIn source, target;
    n4m_status_t st = require_f64_rowmajor(source_v, source);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor(target_v, target);
    if (st != N4M_OK) return st;
    st = require_same_shape(source, target);
    if (st != N4M_OK) return st;
    if (source.rows < 1 || source.cols < 1 || s.window < 1) return N4M_ERR_INVALID_ARGUMENT;
    pds_set_windows(s, source.cols);
    s.coefs.clear();
    for (std::int64_t j = 0; j < source.cols; ++j) {
        const auto [lo, hi] = s.windows[to_index(j)];
        std::vector<double> ycol(static_cast<std::size_t>(source.rows));
        MatrixIn y{ycol.data(), source.rows, 1};
        for (std::int64_t i = 0; i < source.rows; ++i) {
            ycol[static_cast<std::size_t>(i)] = at(target, i, j);
        }
        std::vector<double> window;
        window.reserve(to_index(source.rows * (hi - lo)));
        for (std::int64_t i = 0; i < source.rows; ++i) {
            const double* row = source.data + i * source.cols;
            window.insert(window.end(), row + lo, row + hi);
        }
        st = fit_transfer({window.data(), source.rows, hi - lo}, y, s.fit_intercept, s.ridge,
                          s.coefs.emplace_back());
        if (st != N4M_OK) return st;
    }
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t pds_transform(const PDSState& s, const n4m_matrix_view_t& x_v,
                           n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    if (x.cols != s.features || out.rows != x.rows || out.cols != s.features) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const std::size_t x_cols = to_index(x.cols);
    const std::size_t out_cols = to_index(out.cols);
    const std::size_t features = to_index(s.features);
    for (std::size_t i = 0; i < to_index(x.rows); ++i) {
        const double* row = x.data + row_major(i, x_cols, 0);
        double* dst = out.data + row_major(i, out_cols, 0);
        for (std::size_t j = 0; j < features; ++j) {
            const auto [lo, hi] = s.windows[j];
            const auto& coef = s.coefs[j];
            double value = 0.0;
            for (std::int64_t k = lo; k < hi; ++k) {
                value += row[k] * coef[static_cast<std::size_t>(k - lo)];
            }
            if (s.fit_intercept) value += coef[static_cast<std::size_t>(hi - lo)];
            dst[j] = value;
        }
    }
    return N4M_OK;
}

// One coefficient array per target column, each of its window width (plus
// the intercept).
n4m_status_t pds_save(const PDSState& s, n4m_state_writer_t* w) {
    for (const auto& coef : s.coefs) write_f64s(w, coef);
    return N4M_OK;
}

n4m_status_t pds_load(PDSState& s, n4m_state_reader_t* r, std::int64_t n_features) {
    if (s.window < 1) return N4M_ERR_CORRUPT_BUFFER;
    pds_set_windows(s, n_features);
    s.coefs.assign(to_index(n_features), {});
    for (std::size_t j = 0; j < s.coefs.size(); ++j) {
        const auto [lo, hi] = s.windows[j];
        if (!read_f64s(r, 1, hi - lo + (s.fit_intercept ? 1 : 0), s.coefs[j])) {
            return N4M_ERR_CORRUPT_BUFFER;
        }
    }
    s.fitted = true;
    return N4M_OK;
}

struct SAPSState {
    std::int32_t n_components = 5;
    double score_weight = 1.0;
    bool fit_intercept = true;
    double ridge = 0.0;
    bool fitted = false;
    std::int64_t features = 0;
    std::int64_t components = 0;
    std::vector<double> mean;
    std::vector<double> loadings;
    std::vector<double> coef;
};

std::int64_t saps_components(const SAPSState& s, std::int64_t cols) {
    return std::min<std::int64_t>(std::max<std::int32_t>(1, s.n_components), cols);
}

n4m_status_t fit_saps_components(SAPSState& s, const MatrixIn& x) {
    const std::size_t rows = to_index(x.rows);
    const std::size_t cols = to_index(x.cols);
    s.mean.assign(cols, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) s.mean[j] += at(x, i, j);
    }
    for (double& v : s.mean) v /= static_cast<double>(x.rows);
    s.components = saps_components(s, x.cols);
    const std::size_t components = to_index(s.components);
    s.loadings.assign(components * cols, 0.0);
    std::vector<double> centred(rows * cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) centred[i * cols + j] = at(x, i, j) - s.mean[j];
    }
    if (rows < cols && components < rows) {
        std::vector<double> u(rows * components), singular(components);
        return n4m_svd_truncated_dual_wide(centred.data(), x.rows, x.cols, s.components, u.data(),
                                           singular.data(), s.loadings.data());
    }
    std::vector<double> cov(cols * cols, 0.0);
    add_product(cols, cols, rows, columns_of(centred.data(), cols), rows_of(centred.data(), cols),
                cov.data(), cols);
    std::vector<double> eigenvalues(cols);
    std::vector<double> eigenvectors(cols * cols);
    const auto status = n4m_symmetric_eigh(cov.data(), x.cols,
                                           eigenvalues.data(), eigenvectors.data());
    if (status != N4M_OK) return status;
    std::vector<std::size_t> order(cols);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return eigenvalues[a] > eigenvalues[b];
    });
    for (std::size_t comp = 0; comp < components; ++comp) {
        for (std::size_t col = 0; col < cols; ++col) {
            s.loadings[row_major(comp, cols, col)] = eigenvectors[row_major(col, cols, order[comp])];
        }
    }
    return N4M_OK;
}

std::vector<double> augmented_matrix(const SAPSState& s, const MatrixIn& x,
                                     bool append_intercept = false) {
    const std::int64_t cols = x.cols + s.components + (append_intercept ? 1 : 0);
    const std::size_t rows_sz = to_index(x.rows);
    const std::size_t x_cols = to_index(x.cols);
    const std::size_t components = to_index(s.components);
    const std::size_t cols_sz = to_index(cols);
    std::vector<double> out(rows_sz * cols_sz, 0.0);
    for (std::size_t i = 0; i < rows_sz; ++i) {
        for (std::size_t j = 0; j < x_cols; ++j) {
            out[row_major(i, cols_sz, j)] = at(x, i, j);
        }
        for (std::size_t c = 0; c < components; ++c) {
            double score = 0.0;
            for (std::size_t j = 0; j < x_cols; ++j) {
                score += (at(x, i, j) - s.mean[j]) *
                         s.loadings[row_major(c, x_cols, j)];
            }
            out[row_major(i, cols_sz, x_cols + c)] = s.score_weight * score;
        }
        if (append_intercept) out[row_major(i, cols_sz, cols_sz - 1)] = 1.0;
    }
    return out;
}

n4m_status_t saps_fit(SAPSState& s, const n4m_matrix_view_t& source_v,
                      const n4m_matrix_view_t& target_v) {
    MatrixIn source, target;
    n4m_status_t st = require_f64_rowmajor(source_v, source);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor(target_v, target);
    if (st != N4M_OK) return st;
    st = require_same_shape(source, target);
    if (st != N4M_OK) return st;
    SAPSState next;
    next.n_components = s.n_components;
    next.score_weight = s.score_weight;
    next.fit_intercept = s.fit_intercept;
    next.ridge = s.ridge;
    st = fit_saps_components(next, source);
    if (st != N4M_OK) return st;
    // Centred scores are affine combinations of source channels, so the
    // unregularized normal equations can be structurally singular. Take the
    // minimum norm over the full design, including the intercept penalized
    // by SAPS ridge. This fixes the extension to held-out rows even when the
    // calibration pairs span only a subspace of the channel space.
    const bool append_intercept = next.ridge == 0.0 && next.fit_intercept;
    std::vector<double> aug = augmented_matrix(next, source, append_intercept);
    MatrixIn a{aug.data(), source.rows, source.cols + next.components + (append_intercept ? 1 : 0)};
    if (next.ridge == 0.0) {
        st = fit_min_norm(a, target, false, next.coef);
        if (st != N4M_OK) return st;
    } else {
        next.coef = fit_ols(a, target, next.fit_intercept, next.ridge);
    }
    next.features = source.cols;
    next.fitted = true;
    s = std::move(next);
    return N4M_OK;
}

n4m_status_t saps_transform(const SAPSState& s, const n4m_matrix_view_t& x_v,
                            n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    if (x.cols != s.features || out.rows != x.rows || out.cols != s.features) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> aug = augmented_matrix(s, x);
    const std::int64_t a_cols = x.cols + s.components;
    const std::size_t a_cols_sz = to_index(a_cols);
    const std::size_t features = to_index(s.features);
    const std::size_t out_cols = to_index(out.cols);
    for (std::size_t i = 0; i < to_index(x.rows); ++i) {
        std::fill_n(out.data + row_major(i, out_cols, 0), features, 0.0);
    }
    add_product(to_index(x.rows), features, a_cols_sz, rows_of(aug.data(), a_cols_sz),
                rows_of(s.coef.data(), features), out.data, out_cols);
    if (s.fit_intercept) {
        const double* const offset = s.coef.data() + a_cols_sz * features;
        for (std::size_t i = 0; i < to_index(x.rows); ++i) {
            for (std::size_t j = 0; j < features; ++j) {
                out.data[row_major(i, out_cols, j)] += offset[j];
            }
        }
    }
    return N4M_OK;
}

n4m_status_t saps_save(const SAPSState& s, n4m_state_writer_t* w) {
    write_f64s(w, s.mean);
    write_f64s(w, s.loadings);
    write_f64s(w, s.coef);
    return N4M_OK;
}

n4m_status_t saps_load(SAPSState& s, n4m_state_reader_t* r, std::int64_t n_features) {
    s.components = saps_components(s, n_features);
    const std::int64_t params = n_features + s.components + (s.fit_intercept ? 1 : 0);
    if (!read_f64s(r, 1, n_features, s.mean) ||
        !read_f64s(r, s.components, n_features, s.loadings) ||
        !read_f64s(r, params, n_features, s.coef)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    s.features = n_features;
    s.fitted = true;
    return N4M_OK;
}

struct SlopeBiasState {
    bool fitted = false;
    double slope = 1.0;
    double bias = 0.0;
};

n4m_status_t slope_fit(SlopeBiasState& s, const double* source,
                       const double* target, std::int64_t n) {
    if (source == nullptr || target == nullptr) return N4M_ERR_NULL_POINTER;
    if (n < 1) return N4M_ERR_INVALID_ARGUMENT;
    const double source_origin = source[0];
    const double target_origin = target[0];
    double source_sum = 0.0;
    double target_sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(source[i]) || !std::isfinite(target[i])) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        source_sum += source[i] - source_origin;
        target_sum += target[i] - target_origin;
    }
    const double source_offset = source_sum / static_cast<double>(n);
    const double target_offset = target_sum / static_cast<double>(n);
    double variance = 0.0;
    double covariance = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double x = (source[i] - source_origin) - source_offset;
        const double y = (target[i] - target_origin) - target_offset;
        variance += x * x;
        covariance += x * y;
    }
    if (!(variance > 0.0) || !std::isfinite(variance)) {
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    const double slope = covariance / variance;
    const double bias = std::fma(-slope, source_origin + source_offset, target_origin + target_offset);
    if (!std::isfinite(slope) || !std::isfinite(bias)) {
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    s.slope = slope;
    s.bias = bias;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t slope_save(const SlopeBiasState& s, n4m_state_writer_t* w) {
    n4m_state_write_f64(w, s.slope);
    n4m_state_write_f64(w, s.bias);
    return N4M_OK;
}

n4m_status_t slope_load(SlopeBiasState& s, n4m_state_reader_t* r, std::int64_t) {
    if (!n4m_state_read_f64(r, &s.slope) || !n4m_state_read_f64(r, &s.bias)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    s.fitted = true;
    return N4M_OK;
}

struct VectorWeightsState {
    bool fitted = false;
    bool has_initial = false;
    double eps = 1e-12;
    std::int32_t ddof = 0;
    std::vector<double> initial;
    std::vector<double> weights;
};

n4m_status_t normalize_weights(std::vector<double>& w) {
    double total = 0.0;
    for (double value : w) total += value;
    if (!(total > 0.0)) return N4M_ERR_INVALID_ARGUMENT;
    for (double& value : w) value /= total;
    return N4M_OK;
}

// Weighted SNV learns nothing from the data: its weights follow from the
// create-time weights (or uniform ones) and the input width.
n4m_status_t weighted_snv_init(VectorWeightsState& s, std::int64_t cols) {
    if (cols < 1) return N4M_ERR_INVALID_ARGUMENT;
    if (s.has_initial) {
        if (static_cast<std::int64_t>(s.initial.size()) != cols) return N4M_ERR_SHAPE_MISMATCH;
        s.weights = s.initial;
    } else {
        s.weights.assign(static_cast<std::size_t>(cols), 1.0);
    }
    const n4m_status_t st = normalize_weights(s.weights);
    if (st != N4M_OK) return st;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t weighted_snv_fit(VectorWeightsState& s, const n4m_matrix_view_t& x_v) {
    MatrixIn x;
    const n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    return weighted_snv_init(s, x.cols);
}

n4m_status_t vsn_fit(VectorWeightsState& s, const n4m_matrix_view_t& x_v) {
    MatrixIn x;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    const std::size_t rows = to_index(x.rows);
    const std::size_t cols = to_index(x.cols);
    std::vector<double> col_mean(cols, 0.0);
    std::vector<double> row_mean(rows, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const double value = at(x, i, j);
            col_mean[j] += value;
            row_mean[i] += value;
        }
    }
    for (double& v : col_mean) v /= static_cast<double>(x.rows);
    for (double& v : row_mean) v /= static_cast<double>(x.cols);
    double row_grand = 0.0;
    for (double v : row_mean) row_grand += v;
    row_grand /= static_cast<double>(x.rows);
    double row_norm = 0.0;
    for (double v : row_mean) row_norm += (v - row_grand) * (v - row_grand);
    row_norm = std::sqrt(row_norm);
    s.weights.assign(cols, s.eps);
    for (std::size_t j = 0; j < cols; ++j) {
        double dot = 0.0;
        double col_norm = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            const double xc = at(x, i, j) - col_mean[j];
            dot += xc * (row_mean[i] - row_grand);
            col_norm += xc * xc;
        }
        const double denom = std::sqrt(col_norm) * row_norm;
        if (denom > s.eps) s.weights[j] = std::fabs(dot / denom);
        if (s.weights[j] < s.eps) s.weights[j] = s.eps;
    }
    st = normalize_weights(s.weights);
    if (st != N4M_OK) return st;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t weighted_snv_transform(const VectorWeightsState& s,
                                    const n4m_matrix_view_t& x_v,
                                    n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    st = require_out_shape(x, out);
    if (st != N4M_OK) return st;
    if (static_cast<std::int64_t>(s.weights.size()) != x.cols) return N4M_ERR_SHAPE_MISMATCH;
    const std::size_t rows = to_index(x.rows);
    const std::size_t cols = to_index(x.cols);
    const std::size_t out_cols = to_index(out.cols);
    for (std::size_t i = 0; i < rows; ++i) {
        double mean = 0.0;
        for (std::size_t j = 0; j < cols; ++j) mean += at(x, i, j) * s.weights[j];
        double var = 0.0;
        for (std::size_t j = 0; j < cols; ++j) {
            const double c = at(x, i, j) - mean;
            var += c * c * s.weights[j];
        }
        if (s.ddof != 0 && x.cols > s.ddof) {
            var *= static_cast<double>(x.cols) / static_cast<double>(x.cols - s.ddof);
        }
        const double scale = std::sqrt(std::max(var, s.eps));
        for (std::size_t j = 0; j < cols; ++j) {
            out.data[row_major(i, out_cols, j)] = (at(x, i, j) - mean) / scale;
        }
    }
    return N4M_OK;
}

// VSN learns its weights from the data; weighted SNV rebuilds them from its
// parameters and the width, so it stores nothing.
n4m_status_t vsn_save(const VectorWeightsState& s, n4m_state_writer_t* w) {
    write_f64s(w, s.weights);
    return N4M_OK;
}

n4m_status_t vsn_load(VectorWeightsState& s, n4m_state_reader_t* r, std::int64_t n_features) {
    if (!read_f64s(r, 1, n_features, s.weights)) return N4M_ERR_CORRUPT_BUFFER;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t weighted_snv_save(const VectorWeightsState&, n4m_state_writer_t*) {
    return N4M_OK;
}

n4m_status_t weighted_snv_load(VectorWeightsState& s, n4m_state_reader_t*,
                               std::int64_t n_features) {
    return weighted_snv_init(s, n_features);
}

struct PiecewiseSNVState {
    bool fitted = false;
    std::int32_t window = 32;
    std::int32_t segments = 0;
    std::int32_t ddof = 0;
    double eps = 1e-12;
    std::int64_t features = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> bands;
};

n4m_status_t piecewise_snv_fit(PiecewiseSNVState& s, const n4m_matrix_view_t& x_v) {
    MatrixIn x;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    s.features = x.cols;
    if (!scatter_bands(x.cols, s.window, s.segments, s.bands)) return N4M_ERR_INVALID_ARGUMENT;
    s.fitted = true;
    return N4M_OK;
}

// Only the width is fitted; the bands follow from it as at fit.
n4m_status_t piecewise_snv_save(const PiecewiseSNVState&, n4m_state_writer_t*) {
    return N4M_OK;
}

n4m_status_t piecewise_snv_load(PiecewiseSNVState& s, n4m_state_reader_t*,
                                std::int64_t n_features) {
    s.features = n_features;
    if (!scatter_bands(n_features, s.window, s.segments, s.bands)) return N4M_ERR_CORRUPT_BUFFER;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t piecewise_snv_transform(const PiecewiseSNVState& s,
                                     const n4m_matrix_view_t& x_v,
                                     n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    st = require_out_shape(x, out);
    if (st != N4M_OK || x.cols != s.features) return N4M_ERR_SHAPE_MISMATCH;
    const std::size_t rows = to_index(x.rows);
    const std::size_t out_cols = to_index(out.cols);
    for (const auto& band : s.bands) {
        const std::int64_t lo = band.first;
        const std::int64_t hi = band.second;
        const std::size_t lo_sz = to_index(lo);
        const std::size_t hi_sz = to_index(hi);
        const double width = static_cast<double>(hi - lo);
        for (std::size_t i = 0; i < rows; ++i) {
            double mean = 0.0;
            for (std::size_t j = lo_sz; j < hi_sz; ++j) mean += at(x, i, j);
            mean /= width;
            double var = 0.0;
            for (std::size_t j = lo_sz; j < hi_sz; ++j) {
                const double c = at(x, i, j) - mean;
                var += c * c;
            }
            const double denom = (hi - lo - s.ddof) > 0 ? static_cast<double>(hi - lo - s.ddof) : width;
            const double scale = std::sqrt(std::max(var / denom, s.eps));
            for (std::size_t j = lo_sz; j < hi_sz; ++j) {
                out.data[row_major(i, out_cols, j)] = (at(x, i, j) - mean) / scale;
            }
        }
    }
    return N4M_OK;
}

struct MSCState {
    bool fitted = false;
    bool localized = false;
    bool has_reference = false;
    std::int32_t window = 32;
    std::int32_t segments = 0;
    bool exact_inverse_slope = false;
    double eps = 1e-12;
    std::int64_t features = 0;
    std::vector<double> initial_reference;
    std::vector<double> reference;
    std::vector<std::pair<std::int64_t, std::int64_t>> bands;
};

n4m_status_t msc_fit(MSCState& s, const n4m_matrix_view_t& x_v) {
    MatrixIn x;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    s.features = x.cols;
    if (s.has_reference) {
        if (static_cast<std::int64_t>(s.initial_reference.size()) != x.cols) {
            return N4M_ERR_SHAPE_MISMATCH;
        }
        s.reference = s.initial_reference;
    } else {
        const std::size_t rows = to_index(x.rows);
        const std::size_t cols = to_index(x.cols);
        s.reference.assign(cols, 0.0);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) s.reference[j] += at(x, i, j);
        }
        for (double& v : s.reference) v /= static_cast<double>(x.rows);
    }
    if (!scatter_bands(x.cols, s.window, s.segments, s.bands)) return N4M_ERR_INVALID_ARGUMENT;
    s.fitted = true;
    return N4M_OK;
}

void apply_msc_segment(const MatrixIn& x, MatrixOut& out, const MSCState& s,
                       std::int64_t row_idx, std::int64_t lo, std::int64_t hi,
                       std::int64_t write_lo, std::int64_t write_hi) {
    const double width = static_cast<double>(hi - lo);
    const std::size_t row_sz = to_index(row_idx);
    const std::size_t out_cols = to_index(out.cols);
    const std::size_t lo_sz = to_index(lo);
    const std::size_t hi_sz = to_index(hi);
    const std::size_t write_lo_sz = to_index(write_lo);
    const std::size_t write_hi_sz = to_index(write_hi);
    double ref_mean = 0.0;
    double row_mean = 0.0;
    for (std::size_t j = lo_sz; j < hi_sz; ++j) {
        ref_mean += s.reference[j];
        row_mean += at(x, row_idx, j);
    }
    ref_mean /= width;
    row_mean /= width;
    double denom = 0.0;
    double numer = 0.0;
    for (std::size_t j = lo_sz; j < hi_sz; ++j) {
        const double rc = s.reference[j] - ref_mean;
        denom += rc * rc;
        numer += (at(x, row_idx, j) - row_mean) * rc;
    }
    if (s.exact_inverse_slope) {
        const double ratio = denom / numer;
        const double factor = std::isfinite(ratio) ? ratio : 0.0;
        for (std::size_t j = write_lo_sz; j < write_hi_sz; ++j) {
            out.data[row_major(row_sz, out_cols, j)] = (at(x, row_idx, j) - row_mean) * factor + ref_mean;
        }
        return;
    }
    const double slope = numer / std::max(denom, s.eps);
    const double intercept = row_mean - slope * ref_mean;
    double scale = slope;
    if (!std::isfinite(scale) || std::fabs(scale) <= s.eps) {
        scale = scale < 0.0 ? -s.eps : s.eps;
    }
    for (std::size_t j = write_lo_sz; j < write_hi_sz; ++j) {
        out.data[row_major(row_sz, out_cols, j)] =
            (at(x, row_idx, j) - intercept) / scale;
    }
}

n4m_status_t msc_transform(const MSCState& s, const n4m_matrix_view_t& x_v,
                           n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    st = require_out_shape(x, out);
    if (st != N4M_OK || x.cols != s.features) return N4M_ERR_SHAPE_MISMATCH;
    if (s.localized) {
        const std::int64_t half = std::max<std::int64_t>(0, s.window / 2);
        for (std::int64_t row = 0; row < x.rows; ++row) {
            for (std::int64_t j = 0; j < x.cols; ++j) {
                const std::int64_t lo = std::max<std::int64_t>(0, j - half);
                const std::int64_t hi = std::min<std::int64_t>(x.cols, j + half + 1);
                apply_msc_segment(x, out, s, row, lo, hi, j, j + 1);
            }
        }
    } else {
        for (const auto& band : s.bands) {
            for (std::int64_t row = 0; row < x.rows; ++row) {
                apply_msc_segment(x, out, s, row, band.first, band.second, band.first, band.second);
            }
        }
    }
    return N4M_OK;
}

n4m_status_t msc_save(const MSCState& s, n4m_state_writer_t* w) {
    write_f64s(w, s.reference);
    return N4M_OK;
}

n4m_status_t msc_load(MSCState& s, n4m_state_reader_t* r, std::int64_t n_features) {
    // A given reference is stored as is.
    if (!read_f64s(r, 1, n_features, s.reference) ||
        (s.has_reference && s.reference != s.initial_reference)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    s.features = n_features;
    if (!scatter_bands(n_features, s.window, s.segments, s.bands)) return N4M_ERR_CORRUPT_BUFFER;
    s.fitted = true;
    return N4M_OK;
}

struct AlignState {
    bool fitted = false;
    bool interval_mode = false;
    bool dtw = false;
    bool cow = false;
    bool keep_last_interval = false;
    bool half_interval_lags = false;
    bool magnitude_peak = false;
    std::int32_t interval_size = 32;
    std::int32_t max_shift = 5;
    std::int64_t features = 0;
    std::vector<double> initial_reference;
    std::vector<double> reference;
};

// The authors' icoshift refuses an interval of max_shift points or fewer
// (the last, shorter interval included); so does the native.
bool icoshift_layout_valid(const AlignState& s, std::int64_t cols) {
    if (s.interval_size < 1 || s.max_shift < 0) return false;
    for (const auto& band : intervals(cols, s.interval_size, s.interval_size)) {
        if (s.keep_last_interval && band.second == cols) continue;
        if (s.half_interval_lags) continue;
        if (band.second - band.first <= s.max_shift) return false;
    }
    return true;
}

bool cow_layout_valid(const AlignState& s, std::int64_t n);

n4m_status_t align_fit(AlignState& s, const n4m_matrix_view_t& x_v) {
    MatrixIn x;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    if (s.interval_mode && !icoshift_layout_valid(s, x.cols)) return N4M_ERR_INVALID_ARGUMENT;
    if (s.cow && !cow_layout_valid(s, x.cols)) return N4M_ERR_INVALID_ARGUMENT;
    if (!s.initial_reference.empty()) {
        if (static_cast<std::int64_t>(s.initial_reference.size()) != x.cols) {
            return N4M_ERR_SHAPE_MISMATCH;
        }
        s.reference = s.initial_reference;
    } else {
        const std::size_t rows = to_index(x.rows);
        const std::size_t cols = to_index(x.cols);
        s.reference.assign(cols, 0.0);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) s.reference[j] += at(x, i, j);
        }
        for (double& v : s.reference) v /= static_cast<double>(x.rows);
    }
    s.features = x.cols;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t align_save(const AlignState& s, n4m_state_writer_t* w) {
    write_f64s(w, s.reference);
    return N4M_OK;
}

n4m_status_t align_load(AlignState& s, n4m_state_reader_t* r, std::int64_t n_features) {
    // A given reference is stored as is.
    if (!read_f64s(r, 1, n_features, s.reference) ||
        (!s.initial_reference.empty() && s.reference != s.initial_reference)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    if (s.interval_mode && !icoshift_layout_valid(s, n_features)) return N4M_ERR_INVALID_ARGUMENT;
    if (s.cow && !cow_layout_valid(s, n_features)) return N4M_ERR_INVALID_ARGUMENT;
    s.features = n_features;
    s.fitted = true;
    return N4M_OK;
}

void align_segment(const MatrixIn& x, MatrixOut& out, const AlignState& s,
                   std::int64_t row, std::int64_t lo, std::int64_t hi) {
    const std::size_t row_sz = to_index(row);
    const std::size_t x_cols = to_index(x.cols);
    const std::size_t out_cols = to_index(out.cols);
    const std::size_t lo_sz = to_index(lo);
    double ref_mean = 0.0;
    for (std::int64_t j = lo; j < hi; ++j) ref_mean += s.reference[to_index(j)];
    ref_mean /= static_cast<double>(hi - lo);
    const double* row_ptr = x.data + row_major(row_sz, x_cols, lo_sz);
    int best_shift = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int shift = -s.max_shift; shift <= s.max_shift; ++shift) {
        double shifted_mean = 0.0;
        for (std::int64_t j = 0; j < hi - lo; ++j) shifted_mean += shift_sample(row_ptr, hi - lo, j, shift);
        shifted_mean /= static_cast<double>(hi - lo);
        double score = 0.0;
        for (std::int64_t j = 0; j < hi - lo; ++j) {
            score += (shift_sample(row_ptr, hi - lo, j, shift) - shifted_mean)
                   * (s.reference[static_cast<std::size_t>(lo + j)] - ref_mean);
        }
        if (score > best_score) {
            best_score = score;
            best_shift = shift;
        }
    }
    for (std::int64_t j = 0; j < hi - lo; ++j) {
        out.data[row_major(row_sz, out_cols, to_index(lo + j))] =
            shift_sample(row_ptr, hi - lo, j, best_shift);
    }
}

// icoshift interval step (Savorani, Tomasi and Engelsen 2010; authors' icoshift
// 3.0 with explicit intervals, integer max shift and previous-point filling).
// For a candidate shift k in -max_shift..max_shift the score is the
// zero-padded cross-product sum_j x[lo + j + k] * ref[lo + j] over the indices
// inside the interval (the authors' FFT cross-correlation of the segments
// divided by their norms, which does not change the maximiser). The first
// maximum wins (the most negative shift on a tie; a zero segment gives
// -max_shift). The output is y[j] = x[lo + clamp(j + k, 0, len - 1)]: the
// content moves left for k > 0 and the vacated edge repeats the last point.
void icoshift_segment(const MatrixIn& x, MatrixOut& out, const AlignState& s,
                      std::int64_t row, std::int64_t lo, std::int64_t hi) {
    const std::int64_t len = hi - lo;
    const double* xr = x.data + row_major(to_index(row), to_index(x.cols), to_index(lo));
    const double* ref = s.reference.data() + lo;
    // pyicoshift whole-spectrum correlation defaults to half the spectrum
    // length on either side. Its manual interval lags use the same raw
    // cross-product ordering; the trapezoid normalizers are constant by lag.
    const std::int64_t max_shift = s.half_interval_lags ? len / 2 : s.max_shift;
    std::int64_t best_shift = -max_shift;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::int64_t k = -max_shift; k <= max_shift; ++k) {
        double score = 0.0;
        const std::int64_t j0 = std::max<std::int64_t>(0, -k);
        const std::int64_t j1 = std::min<std::int64_t>(len, len - k);
        for (std::int64_t j = j0; j < j1; ++j) score += xr[j + k] * ref[j];
        if (s.magnitude_peak && len == s.interval_size) score = std::abs(score);
        if (score > best_score) {
            best_score = score;
            best_shift = k;
        }
    }
    double* orow = out.data + row_major(to_index(row), to_index(out.cols), to_index(lo));
    for (std::int64_t j = 0; j < len; ++j) {
        orow[j] = xr[std::min<std::int64_t>(len - 1, std::max<std::int64_t>(0, j + best_shift))];
    }
}

void dtw_row(const MatrixIn& x, MatrixOut& out, const AlignState& s,
             std::int64_t row) {
    const std::int64_t n = x.cols;
    const std::size_t n_sz = to_index(n);
    const std::size_t stride = n_sz + 1U;
    const std::size_t row_sz = to_index(row);
    const std::size_t out_cols = to_index(out.cols);
    std::vector<double> cost(stride * stride, std::numeric_limits<double>::infinity());
    cost.at(0) = 0.0;
    for (std::size_t i = 1; i <= n_sz; ++i) {
        for (std::size_t j = 1; j <= n_sz; ++j) {
            const double d = std::fabs(s.reference[static_cast<std::size_t>(i - 1)] - at(x, row, j - 1));
            const double prev = std::min({
                cost[row_major(i - 1, stride, j)],
                cost[row_major(i, stride, j - 1)],
                cost[row_major(i - 1, stride, j - 1)],
            });
            cost[row_major(i, stride, j)] = d + prev;
        }
    }
    std::vector<double> sums(n_sz, 0.0);
    std::vector<std::int64_t> counts(n_sz, 0);
    std::size_t i = n_sz;
    std::size_t j = n_sz;
    while (i > 0 && j > 0) {
        sums[i - 1] += at(x, row, j - 1);
        counts[i - 1] += 1;
        const double diag = cost[row_major(i - 1, stride, j - 1)];
        const double up = cost[row_major(i - 1, stride, j)];
        const double left = cost[row_major(i, stride, j - 1)];
        if (diag <= up && diag <= left) {
            --i; --j;
        } else if (up <= left) {
            --i;
        } else {
            --j;
        }
    }
    for (std::size_t col = 0; col < n_sz; ++col) {
        out.data[row_major(row_sz, out_cols, col)] =
            counts[col] > 0
                ? sums[col] / static_cast<double>(counts[col])
                : at(x, row, col);
    }
}

// Correlation optimized warping (Nielsen, Carstensen and Smedsgaard 1998), as
// the authors' cow.m (Tomasi, van den Berg and Andersson 2004; WarpingTB
// 2007-08-21) with a scalar segment length, slack = max_shift, correlation
// power 1 and no band constraint. interval_size w is the segment length in
// intervals (Seg = w + 1 points): N = floor((n - 1) / w) segments share their
// boundary points and the remainder joins the last segment. Boundary i moves
// within slack * min(i, N - i) of its position; a segment of target length L
// takes L + k sample intervals, k in -slack..slack. Each candidate is
// linearly interpolated to L + 1 points and scored by its Pearson
// correlation with the target segment (0 when undefined); the dynamic
// program maximises the sum, keeping the first maximum (the shortest
// candidate) on a tie. The warped row interpolates each sample segment back
// onto its target segment. cow_layout_valid checks the authors' refusals.
struct CowLayout {
    std::vector<std::int64_t> length;    // target = sample segment lengths
    std::vector<std::int64_t> boundary;  // N + 1 shared boundary indices
};

CowLayout cow_layout(std::int64_t n, std::int64_t w) {
    CowLayout layout;
    const std::int64_t segments = (n - 1) / w;
    layout.length.assign(to_index(segments), w);
    layout.length.back() += (n - 1) % w;
    layout.boundary.assign(to_index(segments + 1), 0);
    for (std::int64_t k = 0; k < segments; ++k) {
        layout.boundary[to_index(k + 1)] = layout.boundary[to_index(k)] + layout.length[to_index(k)];
    }
    return layout;
}

// cow.m refuses a segment longer than the signal and a slack that leaves a
// segment of slack + 2 intervals or fewer; max_shift == 0 keeps the input.
bool cow_layout_valid(const AlignState& s, std::int64_t n) {
    if (s.interval_size < 1 || s.max_shift < 0) return false;
    if (s.max_shift == 0) return true;
    return static_cast<std::int64_t>(s.interval_size) + 1 <= n &&
           static_cast<std::int64_t>(s.interval_size) > static_cast<std::int64_t>(s.max_shift) + 2;
}

void cow_row(const MatrixIn& x, MatrixOut& out, const AlignState& s,
             std::int64_t row) {
    const std::int64_t n = x.cols;
    const double* xr = x.data + row_major(to_index(row), to_index(x.cols), 0);
    double* orow = out.data + row_major(to_index(row), to_index(out.cols), 0);
    if (s.max_shift == 0) {
        std::copy(xr, xr + n, orow);
        return;
    }
    const CowLayout layout = cow_layout(n, s.interval_size);
    const std::int64_t segments = static_cast<std::int64_t>(layout.length.size());
    const std::int64_t slack = s.max_shift;
    std::vector<std::int64_t> lo(to_index(segments + 1)), hi(to_index(segments + 1));
    for (std::int64_t i = 0; i <= segments; ++i) {
        const std::int64_t reach = slack * std::min(i, segments - i);
        lo[to_index(i)] = layout.boundary[to_index(i)] - reach;
        hi[to_index(i)] = layout.boundary[to_index(i)] + reach;
    }
    // value[i][P - lo[i]]: best summed correlation of a path ending at P;
    // pred[i]: its boundary i - 1.
    std::vector<std::vector<double>> value(to_index(segments + 1));
    std::vector<std::vector<std::int64_t>> pred(to_index(segments + 1));
    value.at(0).assign(1, 0.0);
    std::vector<double> target, sample;
    for (std::int64_t seg = 0; seg < segments; ++seg) {
        const std::int64_t len_t = layout.length[to_index(seg)];
        const std::int64_t points = len_t + 1;
        const std::int64_t t0 = layout.boundary[to_index(seg)];
        target.assign(s.reference.begin() + t0, s.reference.begin() + t0 + points);
        double t_mean = 0.0;
        for (double v : target) t_mean += v;
        t_mean /= static_cast<double>(points);
        double t_norm = 0.0;
        for (double& v : target) {
            v -= t_mean;
            t_norm += v * v;
        }
        t_norm = std::sqrt(t_norm);
        const std::int64_t nodes = hi[to_index(seg + 1)] - lo[to_index(seg + 1)] + 1;
        auto& next_value = value[to_index(seg + 1)];
        auto& next_pred = pred[to_index(seg + 1)];
        next_value.assign(to_index(nodes), -std::numeric_limits<double>::infinity());
        next_pred.assign(to_index(nodes), -1);
        sample.resize(to_index(points));
        for (std::int64_t node = 0; node < nodes; ++node) {
            const std::int64_t end = lo[to_index(seg + 1)] + node;
            bool any = false;
            double best = -std::numeric_limits<double>::infinity();
            std::int64_t best_start = -1;
            for (std::int64_t k = -slack; k <= slack; ++k) {
                const std::int64_t len_x = len_t + k;
                const std::int64_t start = end - len_x;
                if (start < lo[to_index(seg)] || start > hi[to_index(seg)]) continue;
                // cow.m InterpCoeff: p = j * len_x / len_t + 1 (1-based), left
                // point floor(p) capped at len_x, fraction p - left.
                double sum = 0.0, sum_sq = 0.0, dot = 0.0;
                for (std::int64_t j = 0; j < points; ++j) {
                    const double p = static_cast<double>(j * len_x) / static_cast<double>(len_t) + 1.0;
                    std::int64_t left = static_cast<std::int64_t>(std::floor(p));
                    if (p >= static_cast<double>(len_x + 1)) left = len_x;
                    const double frac = p - static_cast<double>(left);
                    const std::int64_t at_x = start + left - 1;
                    const double v = xr[at_x] + frac * (xr[at_x + 1] - xr[at_x]);
                    sample[to_index(j)] = v;
                    sum += v;
                    sum_sq += v * v;
                }
                const double mean = sum / static_cast<double>(points);
                for (std::int64_t j = 0; j < points; ++j) dot += target[to_index(j)] * sample[to_index(j)];
                double cc = dot / (t_norm * std::sqrt(sum_sq - static_cast<double>(points) * mean * mean));
                if (!std::isfinite(cc)) cc = 0.0;
                const double cost = value[to_index(seg)][to_index(start - lo[to_index(seg)])] + cc;
                if (!any || cost > best) {
                    best = cost;
                    best_start = start;
                    any = true;
                }
            }
            if (any) {
                next_value[to_index(node)] = best;
                next_pred[to_index(node)] = best_start;
            }
        }
    }
    std::vector<std::int64_t> warp(to_index(segments + 1));
    warp[to_index(segments)] = n - 1;
    for (std::int64_t i = segments; i > 0; --i) {
        warp[to_index(i - 1)] = pred[to_index(i)][to_index(warp[to_index(i)] - lo[to_index(i)])];
    }
    for (std::int64_t seg = 0; seg < segments; ++seg) {
        const std::int64_t len_t = layout.length[to_index(seg)];
        const std::int64_t start = warp[to_index(seg)];
        const std::int64_t len_x = warp[to_index(seg + 1)] - start;
        const std::int64_t t0 = layout.boundary[to_index(seg)];
        for (std::int64_t j = 0; j <= len_t; ++j) {
            // interp1(1:len_x + 1, x(start..), j / len_t * len_x + 1), linear.
            const double pos = static_cast<double>(j) / static_cast<double>(len_t) * static_cast<double>(len_x);
            std::int64_t left = static_cast<std::int64_t>(std::floor(pos));
            if (left > len_x - 1) left = len_x - 1;
            const double frac = pos - static_cast<double>(left);
            const double a = xr[start + left];
            orow[t0 + j] = a + frac * (xr[start + left + 1] - a);
        }
    }
}

n4m_status_t align_transform(const AlignState& s, const n4m_matrix_view_t& x_v,
                             n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    st = require_out_shape(x, out);
    if (st != N4M_OK || x.cols != s.features) return N4M_ERR_SHAPE_MISMATCH;
    if (s.dtw) {
        for (std::int64_t row = 0; row < x.rows; ++row) dtw_row(x, out, s, row);
    } else if (s.cow) {
        for (std::int64_t row = 0; row < x.rows; ++row) cow_row(x, out, s, row);
    } else if (s.interval_mode) {
        for (const auto& band : intervals(x.cols, s.interval_size, s.interval_size)) {
            for (std::int64_t row = 0; row < x.rows; ++row) {
                if (s.keep_last_interval && band.second == x.cols) {
                    const auto first = row_major(to_index(row), to_index(x.cols), to_index(band.first));
                    std::copy_n(x.data + first, band.second - band.first, out.data + first);
                } else {
                    icoshift_segment(x, out, s, row, band.first, band.second);
                }
            }
        }
    } else {
        for (std::int64_t row = 0; row < x.rows; ++row) {
            align_segment(x, out, s, row, 0, x.cols);
        }
    }
    return N4M_OK;
}

struct SelectorState {
    bool fitted = false;
    bool correlation = false;
    double threshold = 0.0;
    std::int32_t top_k = -1;
    std::int64_t features = 0;
    std::vector<std::int64_t> indices;
};

n4m_status_t variance_fit(SelectorState& s, const n4m_matrix_view_t& x_v,
                          const double* y, std::int64_t y_len) {
    MatrixIn x;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    if (s.correlation && (y == nullptr || y_len != x.rows)) return N4M_ERR_SHAPE_MISMATCH;
    const std::size_t rows = to_index(x.rows);
    const std::size_t cols = to_index(x.cols);
    std::vector<double> scores(cols, 0.0);
    if (s.correlation) {
        double y_mean = 0.0;
        for (std::size_t i = 0; i < rows; ++i) y_mean += y[i];
        y_mean /= static_cast<double>(x.rows);
        double y_norm = 0.0;
        for (std::size_t i = 0; i < rows; ++i) y_norm += (y[i] - y_mean) * (y[i] - y_mean);
        y_norm = std::sqrt(y_norm);
        for (std::size_t j = 0; j < cols; ++j) {
            double mean = 0.0;
            for (std::size_t i = 0; i < rows; ++i) mean += at(x, i, j);
            mean /= static_cast<double>(x.rows);
            double dot = 0.0;
            double norm = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                const double xc = at(x, i, j) - mean;
                dot += xc * (y[i] - y_mean);
                norm += xc * xc;
            }
            const double denom = std::sqrt(norm) * y_norm;
            scores[j] = denom > 0.0 ? std::fabs(dot / denom) : 0.0;
        }
    } else {
        for (std::size_t j = 0; j < cols; ++j) {
            double mean = 0.0;
            for (std::size_t i = 0; i < rows; ++i) mean += at(x, i, j);
            mean /= static_cast<double>(x.rows);
            double var = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                const double d = at(x, i, j) - mean;
                var += d * d;
            }
            scores[j] = var / static_cast<double>(x.rows);
        }
    }
    std::vector<std::int64_t> idx;
    if (s.top_k > 0) {
        idx.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) idx[j] = static_cast<std::int64_t>(j);
        std::stable_sort(idx.begin(), idx.end(), [&](std::int64_t a, std::int64_t b) {
            return scores[to_index(a)] < scores[to_index(b)];
        });
        const std::int64_t keep = std::min<std::int64_t>(s.top_k, x.cols);
        idx.erase(idx.begin(), idx.end() - static_cast<std::ptrdiff_t>(keep));
    } else {
        for (std::size_t j = 0; j < cols; ++j) {
            if (scores[j] > s.threshold) idx.push_back(static_cast<std::int64_t>(j));
        }
    }
    s.indices = idx;
    s.features = x.cols;
    s.fitted = true;
    return N4M_OK;
}

n4m_status_t selector_transform(const SelectorState& s,
                                const n4m_matrix_view_t& x_v,
                                n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    if (x.cols != s.features || out.rows != x.rows ||
        out.cols != static_cast<std::int64_t>(s.indices.size())) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const std::size_t rows = to_index(x.rows);
    const std::size_t out_cols = to_index(out.cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = 0; k < out_cols; ++k) {
            out.data[row_major(i, out_cols, k)] = at(x, i, s.indices[k]);
        }
    }
    return N4M_OK;
}

struct IntervalState {
    bool fitted = false;
    std::int32_t width = 32;
    std::int32_t step = 0;
    std::int64_t features = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> bands;
};

// The bands follow from the create-time width / step and the input width.
void interval_set_width(IntervalState& s, std::int64_t cols) {
    s.features = cols;
    const std::int64_t actual_step = s.step > 0 ? s.step : s.width;
    s.bands = intervals(cols, s.width, actual_step);
    s.fitted = true;
}

n4m_status_t interval_fit(IntervalState& s, const n4m_matrix_view_t& x_v) {
    MatrixIn x;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    interval_set_width(s, x.cols);
    return N4M_OK;
}

n4m_status_t interval_save(const IntervalState&, n4m_state_writer_t*) { return N4M_OK; }

n4m_status_t interval_load(IntervalState& s, n4m_state_reader_t*, std::int64_t n_features) {
    interval_set_width(s, n_features);
    return N4M_OK;
}

std::int64_t interval_output_cols(const IntervalState& s) {
    std::int64_t total = 0;
    for (const auto& band : s.bands) total += band.second - band.first;
    return total;
}

n4m_status_t interval_transform(const IntervalState& s,
                                const n4m_matrix_view_t& x_v,
                                n4m_matrix_view_t& out_v) {
    if (!s.fitted) return N4M_ERR_NOT_FITTED;
    MatrixIn x;
    MatrixOut out;
    n4m_status_t st = require_f64_rowmajor(x_v, x);
    if (st != N4M_OK) return st;
    st = require_f64_rowmajor_mut(out_v, out);
    if (st != N4M_OK) return st;
    if (x.cols != s.features || out.rows != x.rows || out.cols != interval_output_cols(s)) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const std::size_t rows = to_index(x.rows);
    const std::size_t out_cols = to_index(out.cols);
    std::size_t dst_col = 0;
    for (const auto& band : s.bands) {
        for (std::int64_t j = band.first; j < band.second; ++j, ++dst_col) {
            for (std::size_t i = 0; i < rows; ++i) {
                out.data[row_major(i, out_cols, dst_col)] = at(x, i, j);
            }
        }
    }
    return N4M_OK;
}

template <typename Handle, typename... Args>
n4m_status_t make_handle(Handle** out, Args&&... args) noexcept {
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    try {
        *out = new Handle{std::forward<Args>(args)...};
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

template <typename Fn>
n4m_status_t call_status(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (n4m_status_t s) {
        return s;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

}  // namespace

struct n4m_pp_direct_standardization_handle_t { DSState s; };
struct n4m_pp_robust_direct_standardization_handle_t {
    DSState s;
    double trim_quantile;
    std::int32_t max_iter;
};
struct n4m_pp_piecewise_direct_standardization_handle_t { PDSState s; };
struct n4m_pp_saps_handle_t { SAPSState s; };
struct n4m_pp_slope_bias_handle_t { SlopeBiasState s; };
struct n4m_pp_local_centering_handle_t {
    bool fitted = false;
    std::int64_t features = 0;
    std::vector<double> delta;
};
struct n4m_pp_weighted_snv_handle_t { VectorWeightsState s; };
struct n4m_pp_vsn_handle_t { VectorWeightsState s; };
struct n4m_pp_piecewise_snv_handle_t { PiecewiseSNVState s; };
struct n4m_pp_piecewise_msc_handle_t { MSCState s; };
struct n4m_pp_localized_msc_handle_t { MSCState s; };
struct n4m_pp_xcorr_align_handle_t { AlignState s; };
struct n4m_pp_icoshift_align_handle_t { AlignState s; };
struct n4m_pp_dtw_align_handle_t { AlignState s; };
struct n4m_pp_cow_align_handle_t { AlignState s; };
struct n4m_filter_variance_handle_t { SelectorState s; };
struct n4m_filter_correlation_handle_t { SelectorState s; };
struct n4m_interval_generator_handle_t { IntervalState s; };

void icoshift_align_configure(n4m_pp_icoshift_align_handle_t* h, bool keep_last_interval,
                             bool half_interval_lags, bool magnitude_peak) {
    h->s.keep_last_interval = keep_last_interval;
    h->s.half_interval_lags = half_interval_lags;
    h->s.magnitude_peak = magnitude_peak;
}

#define DEFINE_STATE_IO(name, HandleType, kernel) \
n4m_status_t name##_state_save(const HandleType* h, n4m_state_writer_t* w) { \
    return kernel##_save(h->s, w); \
} \
n4m_status_t name##_state_load(HandleType* h, n4m_state_reader_t* r, int64_t n_features) { \
    return kernel##_load(h->s, r, n_features); \
}

DEFINE_STATE_IO(direct_standardization, n4m_pp_direct_standardization_handle_t, ds)
DEFINE_STATE_IO(robust_direct_standardization, n4m_pp_robust_direct_standardization_handle_t, ds)
DEFINE_STATE_IO(piecewise_direct_standardization,
                n4m_pp_piecewise_direct_standardization_handle_t, pds)
DEFINE_STATE_IO(saps, n4m_pp_saps_handle_t, saps)
DEFINE_STATE_IO(weighted_snv, n4m_pp_weighted_snv_handle_t, weighted_snv)
DEFINE_STATE_IO(vsn, n4m_pp_vsn_handle_t, vsn)
DEFINE_STATE_IO(piecewise_snv, n4m_pp_piecewise_snv_handle_t, piecewise_snv)
DEFINE_STATE_IO(piecewise_msc, n4m_pp_piecewise_msc_handle_t, msc)
DEFINE_STATE_IO(localized_msc, n4m_pp_localized_msc_handle_t, msc)

void configure_segments(n4m_pp_piecewise_msc_handle_t* h, int32_t segments) {
    h->s.segments = segments;
}

void configure_segments(n4m_pp_piecewise_snv_handle_t* h, int32_t segments) {
    h->s.segments = segments;
}

void configure_slope_guard(n4m_pp_localized_msc_handle_t* h) {
    h->s.exact_inverse_slope = true;
}

DEFINE_STATE_IO(xcorr_align, n4m_pp_xcorr_align_handle_t, align)
DEFINE_STATE_IO(icoshift_align, n4m_pp_icoshift_align_handle_t, align)
DEFINE_STATE_IO(dtw_align, n4m_pp_dtw_align_handle_t, align)
DEFINE_STATE_IO(cow_align, n4m_pp_cow_align_handle_t, align)
DEFINE_STATE_IO(slope_bias, n4m_pp_slope_bias_handle_t, slope)
DEFINE_STATE_IO(interval_generator, n4m_interval_generator_handle_t, interval)

n4m_status_t local_centering_state_save(const n4m_pp_local_centering_handle_t* h,
                                        n4m_state_writer_t* w) {
    write_f64s(w, h->delta);
    return N4M_OK;
}

n4m_status_t local_centering_state_load(n4m_pp_local_centering_handle_t* h,
                                        n4m_state_reader_t* r, int64_t n_features) {
    if (!read_f64s(r, 1, n_features, h->delta)) return N4M_ERR_CORRUPT_BUFFER;
    h->features = n_features;
    h->fitted = true;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_create(
    n4m_pp_direct_standardization_handle_t** out, int fit_intercept, double ridge) {
    n4m_pp_direct_standardization_handle_t init;
    init.s.fit_intercept = fit_intercept != 0;
    init.s.ridge = ridge;
    return make_handle(out, init);
}

extern "C" N4M_API void n4m_domain_adaptation_direct_standardization_destroy(
    n4m_pp_direct_standardization_handle_t* h) { delete h; }

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_fit(
    n4m_pp_direct_standardization_handle_t* h, n4m_matrix_view_t source,
    n4m_matrix_view_t target) {
    return call_status([&] { return h ? ds_fit(h->s, source, target) : N4M_ERR_NULL_POINTER; });
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_transform(
    const n4m_pp_direct_standardization_handle_t* h, n4m_matrix_view_t x,
    n4m_matrix_view_t out) {
    return call_status([&] { return h ? ds_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_is_fitted(
    const n4m_pp_direct_standardization_handle_t* h, int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_create(
    n4m_pp_robust_direct_standardization_handle_t** out, int fit_intercept,
    double ridge, double trim_quantile, int32_t max_iter) {
    n4m_pp_robust_direct_standardization_handle_t init;
    init.s.fit_intercept = fit_intercept != 0;
    init.s.ridge = ridge;
    init.trim_quantile = trim_quantile;
    init.max_iter = max_iter;
    return make_handle(out, init);
}

extern "C" N4M_API void n4m_domain_adaptation_robust_direct_standardization_destroy(
    n4m_pp_robust_direct_standardization_handle_t* h) { delete h; }

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_fit(
    n4m_pp_robust_direct_standardization_handle_t* h, n4m_matrix_view_t source_v,
    n4m_matrix_view_t target_v) {
    return call_status([&] {
        if (!h) return N4M_ERR_NULL_POINTER;
        MatrixIn source, target;
        n4m_status_t st = require_f64_rowmajor(source_v, source);
        if (st != N4M_OK) return st;
        st = require_f64_rowmajor(target_v, target);
        if (st != N4M_OK) return st;
        st = require_same_shape(source, target);
        if (st != N4M_OK) return st;
        const std::size_t source_rows = to_index(source.rows);
        const std::size_t source_cols = to_index(source.cols);
        std::vector<std::int64_t> keep(source_rows);
        for (std::size_t i = 0; i < source_rows; ++i) keep[i] = static_cast<std::int64_t>(i);
        std::vector<double> coef;
        for (std::int32_t iter = 0; iter < std::max<std::int32_t>(1, h->max_iter); ++iter) {
            std::vector<double> kept_source, kept_target;
            for (const std::int64_t i : keep) {
                const double* s_row = source.data + i * source.cols;
                const double* t_row = target.data + i * target.cols;
                kept_source.insert(kept_source.end(), s_row, s_row + source.cols);
                kept_target.insert(kept_target.end(), t_row, t_row + target.cols);
            }
            const auto kept = static_cast<std::int64_t>(keep.size());
            st = fit_transfer({kept_source.data(), kept, source.cols},
                              {kept_target.data(), kept, target.cols},
                              h->s.fit_intercept, h->s.ridge, coef);
            if (st != N4M_OK) return st;
            DSState tmp = h->s;
            tmp.fitted = true;
            tmp.features = source.cols;
            tmp.coef = coef;
            std::vector<double> mapped(source_rows * source_cols);
            n4m_matrix_view_t out_v{mapped.data(), source.rows, source.cols, source.cols, 1, N4M_DTYPE_F64, 0};
            st = ds_transform(tmp, source_v, out_v);
            if (st != N4M_OK) return st;
            std::vector<double> residual(source_rows, 0.0);
            for (std::size_t i = 0; i < source_rows; ++i) {
                double sum = 0.0;
                for (std::size_t j = 0; j < source_cols; ++j) {
                    const double d = mapped[row_major(i, source_cols, j)] - at(target, i, j);
                    sum += d * d;
                }
                residual[i] = std::sqrt(sum);
            }
            const double cutoff = quantile_sorted(residual, h->trim_quantile);
            std::vector<std::int64_t> next;
            for (std::size_t i = 0; i < source_rows; ++i) {
                if (residual[i] <= cutoff) next.push_back(static_cast<std::int64_t>(i));
            }
            if (static_cast<std::int64_t>(next.size()) <= source.cols) {
                next.resize(source_rows);
                for (std::size_t i = 0; i < source_rows; ++i) next[i] = static_cast<std::int64_t>(i);
            }
            keep.swap(next);
        }
        h->s.coef = std::move(coef);
        h->s.features = source.cols;
        h->s.fitted = true;
        return N4M_OK;
    });
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_transform(
    const n4m_pp_robust_direct_standardization_handle_t* h, n4m_matrix_view_t x,
    n4m_matrix_view_t out) {
    return call_status([&] { return h ? ds_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_is_fitted(
    const n4m_pp_robust_direct_standardization_handle_t* h, int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_create(
    n4m_pp_piecewise_direct_standardization_handle_t** out, int32_t window_size,
    int fit_intercept, double ridge) {
    n4m_pp_piecewise_direct_standardization_handle_t init;
    init.s.window = window_size;
    init.s.fit_intercept = fit_intercept != 0;
    init.s.ridge = ridge;
    return make_handle(out, init);
}

extern "C" N4M_API void n4m_domain_adaptation_piecewise_direct_standardization_destroy(
    n4m_pp_piecewise_direct_standardization_handle_t* h) { delete h; }

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_fit(
    n4m_pp_piecewise_direct_standardization_handle_t* h, n4m_matrix_view_t source,
    n4m_matrix_view_t target) {
    return call_status([&] { return h ? pds_fit(h->s, source, target) : N4M_ERR_NULL_POINTER; });
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_transform(
    const n4m_pp_piecewise_direct_standardization_handle_t* h, n4m_matrix_view_t x,
    n4m_matrix_view_t out) {
    return call_status([&] { return h ? pds_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_is_fitted(
    const n4m_pp_piecewise_direct_standardization_handle_t* h, int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_transform_saps_create(
    n4m_pp_saps_handle_t** out, int32_t n_components, double score_weight,
    int fit_intercept, double ridge) {
    n4m_pp_saps_handle_t init;
    init.s.n_components = n_components;
    init.s.score_weight = score_weight;
    init.s.fit_intercept = fit_intercept != 0;
    init.s.ridge = ridge;
    return make_handle(out, init);
}

extern "C" N4M_API void n4m_transform_saps_destroy(n4m_pp_saps_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_transform_saps_fit(n4m_pp_saps_handle_t* h,
    n4m_matrix_view_t source, n4m_matrix_view_t target) {
    return call_status([&] { return h ? saps_fit(h->s, source, target) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_saps_transform(const n4m_pp_saps_handle_t* h,
    n4m_matrix_view_t x, n4m_matrix_view_t out) {
    return call_status([&] { return h ? saps_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_saps_is_fitted(const n4m_pp_saps_handle_t* h,
    int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_create(n4m_pp_slope_bias_handle_t** out) {
    return make_handle(out, n4m_pp_slope_bias_handle_t{});
}
extern "C" N4M_API void n4m_domain_adaptation_slope_bias_destroy(n4m_pp_slope_bias_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_fit(n4m_pp_slope_bias_handle_t* h,
    const double* source, const double* target, int64_t n) {
    return call_status([&] { return h ? slope_fit(h->s, source, target, n) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_transform(const n4m_pp_slope_bias_handle_t* h,
    const double* y, int64_t n, double* out) {
    if (!h || !y || !out) return N4M_ERR_NULL_POINTER;
    if (!h->s.fitted) return N4M_ERR_NOT_FITTED;
    for (int64_t i = 0; i < n; ++i) out[i] = h->s.slope * y[i] + h->s.bias;
    return N4M_OK;
}
extern "C" N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_is_fitted(const n4m_pp_slope_bias_handle_t* h,
    int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_transform_local_centering_create(n4m_pp_local_centering_handle_t** out) {
    return make_handle(out, n4m_pp_local_centering_handle_t{});
}
extern "C" N4M_API void n4m_transform_local_centering_destroy(n4m_pp_local_centering_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_transform_local_centering_fit(n4m_pp_local_centering_handle_t* h,
    n4m_matrix_view_t source_v, n4m_matrix_view_t target_v) {
    return call_status([&] {
        if (!h) return N4M_ERR_NULL_POINTER;
        MatrixIn source, target;
        n4m_status_t st = require_f64_rowmajor(source_v, source);
        if (st != N4M_OK) return st;
        st = require_f64_rowmajor(target_v, target);
        if (st != N4M_OK) return st;
        st = require_same_shape(source, target);
        if (st != N4M_OK) return st;
        h->features = source.cols;
        const std::size_t source_rows = to_index(source.rows);
        const std::size_t source_cols = to_index(source.cols);
        h->delta.assign(source_cols, 0.0);
        for (std::size_t i = 0; i < source_rows; ++i) {
            for (std::size_t j = 0; j < source_cols; ++j) {
                h->delta[j] += at(target, i, j) - at(source, i, j);
            }
        }
        for (double& v : h->delta) v /= static_cast<double>(source.rows);
        h->fitted = true;
        return N4M_OK;
    });
}
extern "C" N4M_API n4m_status_t n4m_transform_local_centering_transform(
    const n4m_pp_local_centering_handle_t* h, n4m_matrix_view_t x_v, n4m_matrix_view_t out_v) {
    return call_status([&] {
        if (!h) return N4M_ERR_NULL_POINTER;
        if (!h->fitted) return N4M_ERR_NOT_FITTED;
        MatrixIn x;
        MatrixOut out;
        n4m_status_t st = require_f64_rowmajor(x_v, x);
        if (st != N4M_OK) return st;
        st = require_f64_rowmajor_mut(out_v, out);
        if (st != N4M_OK) return st;
        st = require_out_shape(x, out);
        if (st != N4M_OK || x.cols != h->features) return N4M_ERR_SHAPE_MISMATCH;
        const std::size_t rows = to_index(x.rows);
        const std::size_t cols = to_index(x.cols);
        const std::size_t out_cols = to_index(out.cols);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                out.data[row_major(i, out_cols, j)] = at(x, i, j) + h->delta[j];
            }
        }
        return N4M_OK;
    });
}
extern "C" N4M_API n4m_status_t n4m_transform_local_centering_is_fitted(
    const n4m_pp_local_centering_handle_t* h, int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_transform_weighted_snv_create(
    n4m_pp_weighted_snv_handle_t** out, const double* weights, int64_t n_weights,
    int32_t ddof, double eps) {
    n4m_pp_weighted_snv_handle_t init;
    init.s.ddof = ddof;
    init.s.eps = eps;
    if (weights != nullptr && n_weights > 0) {
        init.s.has_initial = true;
        init.s.initial.assign(weights, weights + n_weights);
    }
    return make_handle(out, init);
}
extern "C" N4M_API void n4m_transform_weighted_snv_destroy(n4m_pp_weighted_snv_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_transform_weighted_snv_fit(n4m_pp_weighted_snv_handle_t* h,
    n4m_matrix_view_t x) {
    return call_status([&] { return h ? weighted_snv_fit(h->s, x) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_weighted_snv_transform(const n4m_pp_weighted_snv_handle_t* h,
    n4m_matrix_view_t x, n4m_matrix_view_t out) {
    return call_status([&] { return h ? weighted_snv_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_weighted_snv_is_fitted(const n4m_pp_weighted_snv_handle_t* h,
    int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_transform_vsn_create(n4m_pp_vsn_handle_t** out, double eps) {
    n4m_pp_vsn_handle_t init;
    init.s.eps = eps;
    return make_handle(out, init);
}
extern "C" N4M_API void n4m_transform_vsn_destroy(n4m_pp_vsn_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_transform_vsn_fit(n4m_pp_vsn_handle_t* h, n4m_matrix_view_t x) {
    return call_status([&] { return h ? vsn_fit(h->s, x) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_vsn_transform(const n4m_pp_vsn_handle_t* h,
    n4m_matrix_view_t x, n4m_matrix_view_t out) {
    return call_status([&] { return h ? weighted_snv_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_vsn_is_fitted(const n4m_pp_vsn_handle_t* h, int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_transform_piecewise_snv_create(
    n4m_pp_piecewise_snv_handle_t** out, int32_t window, int32_t ddof, double eps) {
    n4m_pp_piecewise_snv_handle_t init;
    init.s.window = window;
    init.s.ddof = ddof;
    init.s.eps = eps;
    return make_handle(out, init);
}
extern "C" N4M_API void n4m_transform_piecewise_snv_destroy(n4m_pp_piecewise_snv_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_transform_piecewise_snv_fit(n4m_pp_piecewise_snv_handle_t* h,
    n4m_matrix_view_t x) {
    return call_status([&] { return h ? piecewise_snv_fit(h->s, x) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_piecewise_snv_transform(const n4m_pp_piecewise_snv_handle_t* h,
    n4m_matrix_view_t x, n4m_matrix_view_t out) {
    return call_status([&] { return h ? piecewise_snv_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_transform_piecewise_snv_is_fitted(const n4m_pp_piecewise_snv_handle_t* h,
    int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}

#define DEFINE_MSC_API(prefix, HandleType, localized_flag) \
extern "C" N4M_API n4m_status_t prefix##_create(HandleType** out, const double* reference, int64_t n_reference, int32_t window, double eps) { \
    HandleType init; init.s.window = window; init.s.eps = eps; init.s.localized = localized_flag; \
    if (reference != nullptr && n_reference > 0) { init.s.has_reference = true; init.s.initial_reference.assign(reference, reference + n_reference); } \
    return make_handle(out, init); \
} \
extern "C" N4M_API void prefix##_destroy(HandleType* h) { delete h; } \
extern "C" N4M_API n4m_status_t prefix##_fit(HandleType* h, n4m_matrix_view_t x) { \
    return call_status([&] { return h ? msc_fit(h->s, x) : N4M_ERR_NULL_POINTER; }); \
} \
extern "C" N4M_API n4m_status_t prefix##_transform(const HandleType* h, n4m_matrix_view_t x, n4m_matrix_view_t out) { \
    return call_status([&] { return h ? msc_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; }); \
} \
extern "C" N4M_API n4m_status_t prefix##_is_fitted(const HandleType* h, int* out) { \
    if (!out) return N4M_ERR_NULL_POINTER; \
    *out = (h && h->s.fitted) ? 1 : 0; \
    return N4M_OK; \
}

DEFINE_MSC_API(n4m_transform_piecewise_msc, n4m_pp_piecewise_msc_handle_t, false)
DEFINE_MSC_API(n4m_transform_localized_msc, n4m_pp_localized_msc_handle_t, true)

#define DEFINE_ALIGN_API(prefix, HandleType, interval_flag, dtw_flag, cow_flag) \
extern "C" N4M_API n4m_status_t prefix##_create(HandleType** out, const double* reference, int64_t n_reference, int32_t interval_size, int32_t max_shift) { \
    HandleType init; init.s.interval_mode = interval_flag; init.s.dtw = dtw_flag; init.s.cow = cow_flag; init.s.interval_size = interval_size; init.s.max_shift = max_shift; \
    if (reference != nullptr && n_reference > 0) init.s.initial_reference.assign(reference, reference + n_reference); \
    return make_handle(out, init); \
} \
extern "C" N4M_API void prefix##_destroy(HandleType* h) { delete h; } \
extern "C" N4M_API n4m_status_t prefix##_fit(HandleType* h, n4m_matrix_view_t x) { \
    return call_status([&] { return h ? align_fit(h->s, x) : N4M_ERR_NULL_POINTER; }); \
} \
extern "C" N4M_API n4m_status_t prefix##_transform(const HandleType* h, n4m_matrix_view_t x, n4m_matrix_view_t out) { \
    return call_status([&] { return h ? align_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; }); \
} \
extern "C" N4M_API n4m_status_t prefix##_is_fitted(const HandleType* h, int* out) { \
    if (!out) return N4M_ERR_NULL_POINTER; \
    *out = (h && h->s.fitted) ? 1 : 0; \
    return N4M_OK; \
}

DEFINE_ALIGN_API(n4m_transform_xcorr_align, n4m_pp_xcorr_align_handle_t, false, false, false)
DEFINE_ALIGN_API(n4m_transform_icoshift_align, n4m_pp_icoshift_align_handle_t, true, false, false)
DEFINE_ALIGN_API(n4m_transform_cow_align, n4m_pp_cow_align_handle_t, false, false, true)
DEFINE_ALIGN_API(n4m_transform_dtw_align, n4m_pp_dtw_align_handle_t, false, true, false)

#define DEFINE_SELECTOR_CREATE(prefix, HandleType, corr_flag) \
extern "C" N4M_API n4m_status_t prefix##_create(HandleType** out, double threshold, int32_t top_k) { \
    HandleType init; init.s.correlation = corr_flag; init.s.threshold = threshold; init.s.top_k = top_k; return make_handle(out, init); \
} \
extern "C" N4M_API void prefix##_destroy(HandleType* h) { delete h; } \
extern "C" N4M_API n4m_status_t prefix##_transform(const HandleType* h, n4m_matrix_view_t x, n4m_matrix_view_t out) { \
    return call_status([&] { return h ? selector_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; }); \
} \
extern "C" N4M_API n4m_status_t prefix##_output_cols(const HandleType* h, int64_t* out) { \
    if (!out) return N4M_ERR_NULL_POINTER; \
    if (!h || !h->s.fitted) return N4M_ERR_NOT_FITTED; \
    *out = static_cast<int64_t>(h->s.indices.size()); \
    return N4M_OK; \
} \
extern "C" N4M_API n4m_status_t prefix##_is_fitted(const HandleType* h, int* out) { \
    if (!out) return N4M_ERR_NULL_POINTER; \
    *out = (h && h->s.fitted) ? 1 : 0; \
    return N4M_OK; \
}

DEFINE_SELECTOR_CREATE(n4m_feature_selection_variance, n4m_filter_variance_handle_t, false)
extern "C" N4M_API n4m_status_t n4m_feature_selection_variance_fit(n4m_filter_variance_handle_t* h,
    n4m_matrix_view_t x) {
    return call_status([&] { return h ? variance_fit(h->s, x, nullptr, 0) : N4M_ERR_NULL_POINTER; });
}

DEFINE_SELECTOR_CREATE(n4m_feature_selection_correlation, n4m_filter_correlation_handle_t, true)
extern "C" N4M_API n4m_status_t n4m_feature_selection_correlation_fit(n4m_filter_correlation_handle_t* h,
    n4m_matrix_view_t x, const double* y, int64_t n_y) {
    return call_status([&] { return h ? variance_fit(h->s, x, y, n_y) : N4M_ERR_NULL_POINTER; });
}

n4m_status_t variance_filter_selected(const n4m_filter_variance_handle_t* h,
                                     std::vector<std::int64_t>& out) {
    if (!h->s.fitted) return N4M_ERR_NOT_FITTED;
    out = h->s.indices;
    return N4M_OK;
}

n4m_status_t correlation_filter_selected(const n4m_filter_correlation_handle_t* h,
                                        std::vector<std::int64_t>& out) {
    if (!h->s.fitted) return N4M_ERR_NOT_FITTED;
    out = h->s.indices;
    return N4M_OK;
}

extern "C" N4M_API n4m_status_t n4m_feature_selection_interval_generator_create(
    n4m_interval_generator_handle_t** out, int32_t interval_size, int32_t step) {
    n4m_interval_generator_handle_t init;
    init.s.width = interval_size;
    init.s.step = step;
    return make_handle(out, init);
}
extern "C" N4M_API void n4m_feature_selection_interval_generator_destroy(n4m_interval_generator_handle_t* h) { delete h; }
extern "C" N4M_API n4m_status_t n4m_feature_selection_interval_generator_fit(n4m_interval_generator_handle_t* h,
    n4m_matrix_view_t x) {
    return call_status([&] { return h ? interval_fit(h->s, x) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_feature_selection_interval_generator_transform(
    const n4m_interval_generator_handle_t* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
    return call_status([&] { return h ? interval_transform(h->s, x, out) : N4M_ERR_NULL_POINTER; });
}
extern "C" N4M_API n4m_status_t n4m_feature_selection_interval_generator_output_cols(
    const n4m_interval_generator_handle_t* h, int64_t* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    if (!h || !h->s.fitted) return N4M_ERR_NOT_FITTED;
    *out = interval_output_cols(h->s);
    return N4M_OK;
}
extern "C" N4M_API n4m_status_t n4m_feature_selection_interval_generator_is_fitted(
    const n4m_interval_generator_handle_t* h, int* out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = (h && h->s.fitted) ? 1 : 0;
    return N4M_OK;
}
