// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Successive Projections Algorithm, following the authors' spa.m (gui_spa
// distribution of Araujo, Galvao et al.): phase 1 projections by QR with
// column pivoting, phase 2 MLR PRESS over every chain prefix, phase 3 the
// relevance-ranked elimination of Galvao et al. 2008.

#include "core/spa_selection.hpp"

#include "core/mse_cv_selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "core/common/distributions.hpp"
#include "core/common/linalg.h"
#include "core/common/matrix_view.hpp"
#include "core/common/status.hpp"

namespace n4m::core {
namespace {

using Index = std::size_t;

double read_value(const n4m_matrix_view_t& v, std::int64_t r, std::int64_t c) noexcept {
    const std::int64_t off = r * v.row_stride + c * v.col_stride;
    if (v.dtype == N4M_DTYPE_F64) return static_cast<const double*>(v.data)[off];
    return static_cast<double>(static_cast<const float*>(v.data)[off]);
}

n4m_status_t check_view(Context& ctx, const n4m_matrix_view_t& v, const char* name) {
    const n4m_status_t st = validate_nonnull_view(v);
    if (st != N4M_OK) {
        ctx.set_errorf("SPA %s matrix view is invalid: %s", name, status_to_string(st));
        return st;
    }
    if (v.dtype != N4M_DTYPE_F64 && v.dtype != N4M_DTYPE_F32) {
        ctx.set_errorf("SPA %s dtype must be f64 or f32", name);
        return N4M_ERR_DTYPE_MISMATCH;
    }
    return N4M_OK;
}

// Column-major copy of the given columns (rows x cols), refusing non-finite values.
n4m_status_t copy_columns(Context& ctx, const n4m_matrix_view_t& v,
                          const std::vector<std::int64_t>& columns, const char* name,
                          std::vector<double>& out) {
    const auto rows = static_cast<Index>(v.rows);
    out.assign(rows * columns.size(), 0.0);
    for (Index j = 0; j < columns.size(); ++j) {
        for (Index i = 0; i < rows; ++i) {
            const double x = read_value(v, static_cast<std::int64_t>(i), columns[j]);
            if (!std::isfinite(x)) {
                ctx.set_errorf("SPA %s contains NaN or Inf", name);
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out[j * rows + i] = x;
        }
    }
    return N4M_OK;
}

double nrm2(const double* x, Index n) noexcept {
    double s = 0.0;
    for (Index i = 0; i < n; ++i) s += x[i] * x[i];
    return std::sqrt(s);
}

// LAPACK dlapy2: sqrt(x^2 + y^2) without destructive overflow.
double lapy2(double x, double y) noexcept {
    const double xa = std::fabs(x);
    const double ya = std::fabs(y);
    const double w = std::max(xa, ya);
    const double z = std::min(xa, ya);
    if (z == 0.0) return w;
    return w * std::sqrt(1.0 + (z / w) * (z / w));
}

// Pivot order of Householder QR with column pivoting on the row-major
// rows x cols matrix A (LAPACK dgeqp3 through its unblocked dlaqp2: first
// largest partial norm, norms downdated and recomputed below sqrt(eps)),
// truncated to the first `count` pivots.
std::vector<std::int64_t> qr_pivot_order(std::vector<double> A, Index rows, Index cols,
                                         Index count) {
    auto at = [&](Index r, Index c) -> double& { return A[r * cols + c]; };
    std::vector<double> column(rows);
    // Norm of a column from row `first`.
    auto norm = [&](Index c, Index first) {
        for (Index r = first; r < rows; ++r) column[r] = at(r, c);
        return nrm2(&column[first], rows - first);
    };
    std::vector<std::int64_t> jpvt(cols);
    std::iota(jpvt.begin(), jpvt.end(), 0);
    std::vector<double> vn1(cols), vn2(cols), work(cols);
    for (Index j = 0; j < cols; ++j) vn1[j] = vn2[j] = norm(j, 0);
    const double tol3z = std::sqrt(std::numeric_limits<double>::epsilon() / 2.0);
    const Index mn = std::min({rows, cols, count});
    for (Index i = 0; i < mn; ++i) {
        Index pvt = i;
        for (Index j = i + 1; j < cols; ++j) {
            if (std::fabs(vn1[j]) > std::fabs(vn1[pvt])) pvt = j;
        }
        if (pvt != i) {
            for (Index r = 0; r < rows; ++r) std::swap(at(r, pvt), at(r, i));
            std::swap(jpvt[pvt], jpvt[i]);
            vn1[pvt] = vn1[i];
            vn2[pvt] = vn2[i];
        }
        // dlarfg on A(i:rows, i).
        double tau = 0.0;
        if (i + 1 < rows) {
            const double alpha = at(i, i);
            const double xnorm = norm(i, i + 1);
            if (xnorm != 0.0) {
                const double beta = -std::copysign(lapy2(alpha, xnorm), alpha);
                tau = (beta - alpha) / beta;
                const double scale = 1.0 / (alpha - beta);
                for (Index r = i + 1; r < rows; ++r) at(r, i) *= scale;
                at(i, i) = beta;
            }
        }
        // dlarf('Left') with v = [1; A(i+1:rows, i)] on A(i:rows, i+1:cols).
        if (i + 1 < cols && tau != 0.0) {
            const double aii = at(i, i);
            at(i, i) = 1.0;
            std::fill(work.begin(), work.end(), 0.0);
            for (Index r = i; r < rows; ++r) {
                const double* row = &A[r * cols];
                for (Index j = i + 1; j < cols; ++j) work[j] += row[j] * row[i];
            }
            for (Index j = i + 1; j < cols; ++j) work[j] *= -tau;
            for (Index r = i; r < rows; ++r) {
                double* row = &A[r * cols];
                for (Index j = i + 1; j < cols; ++j) row[j] += row[i] * work[j];
            }
            at(i, i) = aii;
        }
        for (Index j = i + 1; j < cols; ++j) {
            if (vn1[j] == 0.0) continue;
            double temp = std::fabs(at(i, j)) / vn1[j];
            temp = std::max(1.0 - temp * temp, 0.0);
            const double ratio = vn1[j] / vn2[j];
            const double temp2 = temp * ratio * ratio;
            if (temp2 <= tol3z) {
                if (i + 1 < rows) {
                    vn1[j] = norm(j, i + 1);
                    vn2[j] = vn1[j];
                } else {
                    vn1[j] = 0.0;
                    vn2[j] = 0.0;
                }
            } else {
                vn1[j] *= std::sqrt(temp);
            }
        }
    }
    jpvt.resize(mn);
    return jpvt;
}

// Least-squares solution of the column-major rows x cols system M b = y
// (rows >= cols): LU with partial pivoting when square, Householder QR
// otherwise. False when the system is numerically singular.
bool solve_least_squares(std::vector<double> M, Index rows, Index cols, std::vector<double> y,
                         std::vector<double>& b) {
    auto at = [&](Index r, Index c) -> double& { return M[c * rows + r]; };
    b.assign(cols, 0.0);
    if (rows == cols) {
        for (Index k = 0; k < cols; ++k) {
            Index piv = k;
            for (Index r = k + 1; r < rows; ++r) {
                if (std::fabs(at(r, k)) > std::fabs(at(piv, k))) piv = r;
            }
            if (at(piv, k) == 0.0) return false;
            if (piv != k) {
                for (Index c = 0; c < cols; ++c) std::swap(at(piv, c), at(k, c));
                std::swap(y[piv], y[k]);
            }
            for (Index r = k + 1; r < rows; ++r) {
                const double l = at(r, k) / at(k, k);
                at(r, k) = l;
                for (Index c = k + 1; c < cols; ++c) at(r, c) -= l * at(k, c);
                y[r] -= l * y[k];
            }
        }
    } else {
        for (Index k = 0; k < cols; ++k) {
            const double alpha = at(k, k);
            const double xnorm = nrm2(&M[k * rows + k + 1], rows - k - 1);
            if (xnorm == 0.0) {
                if (alpha == 0.0) return false;
                continue;
            }
            const double beta = -std::copysign(lapy2(alpha, xnorm), alpha);
            const double tau = (beta - alpha) / beta;
            const double scale = 1.0 / (alpha - beta);
            for (Index r = k + 1; r < rows; ++r) at(r, k) *= scale;
            at(k, k) = 1.0;
            for (Index c = k + 1; c < cols; ++c) {
                double w = 0.0;
                for (Index r = k; r < rows; ++r) w += at(r, c) * at(r, k);
                w *= tau;
                for (Index r = k; r < rows; ++r) at(r, c) -= w * at(r, k);
            }
            double w = 0.0;
            for (Index r = k; r < rows; ++r) w += y[r] * at(r, k);
            w *= tau;
            for (Index r = k; r < rows; ++r) y[r] -= w * at(r, k);
            at(k, k) = beta;
        }
    }
    for (Index k = cols; k-- > 0;) {
        if (at(k, k) == 0.0) return false;
        double s = y[k];
        for (Index c = k + 1; c < cols; ++c) s -= at(k, c) * b[c];
        b[k] = s / at(k, k);
    }
    return true;
}

struct Data {
    Index n_cal{0};
    Index n_val{0};
    Index n_cols{0};
    std::vector<double> xcal;  // column-major n_cal x n_cols
    std::vector<double> ycal;
    std::vector<double> xval;  // column-major n_val x n_cols
    std::vector<double> yval;
};

// MLR with intercept on the calibration columns `sel`; prediction errors on
// the validation set, or leave-one-out over the calibration rows. False when
// a fit is singular.
bool validation_errors(const Data& d, const std::vector<std::int64_t>& sel,
                       std::vector<double>& e) {
    const Index m = sel.size();
    std::vector<double> b;
    if (d.n_val > 0) {
        std::vector<double> M(d.n_cal * (m + 1));
        std::fill(M.begin(), M.begin() + static_cast<std::ptrdiff_t>(d.n_cal), 1.0);
        for (Index j = 0; j < m; ++j) {
            std::copy_n(&d.xcal[static_cast<Index>(sel[j]) * d.n_cal], d.n_cal,
                        &M[(j + 1) * d.n_cal]);
        }
        if (!solve_least_squares(std::move(M), d.n_cal, m + 1, d.ycal, b)) return false;
        e.assign(d.n_val, 0.0);
        for (Index i = 0; i < d.n_val; ++i) {
            double yhat = b[0];
            for (Index j = 0; j < m; ++j) {
                yhat += d.xval[static_cast<Index>(sel[j]) * d.n_val + i] * b[j + 1];
            }
            e[i] = d.yval[i] - yhat;
        }
        return true;
    }
    const Index n = d.n_cal - 1;
    e.assign(d.n_cal, 0.0);
    std::vector<double> M(n * (m + 1));
    std::vector<double> y(n);
    for (Index out = 0; out < d.n_cal; ++out) {
        for (Index r = 0, i = 0; i < d.n_cal; ++i) {
            if (i == out) continue;
            M[r] = 1.0;
            for (Index j = 0; j < m; ++j) {
                M[(j + 1) * n + r] = d.xcal[static_cast<Index>(sel[j]) * d.n_cal + i];
            }
            y[r++] = d.ycal[i];
        }
        if (!solve_least_squares(M, n, m + 1, y, b)) return false;
        double yhat = b[0];
        for (Index j = 0; j < m; ++j) {
            yhat += d.xcal[static_cast<Index>(sel[j]) * d.n_cal + out] * b[j + 1];
        }
        e[out] = d.ycal[out] - yhat;
    }
    return true;
}

double sum_squares(const std::vector<double>& e) noexcept {
    double s = 0.0;
    for (const double v : e) s += v * v;
    return s;
}

// Sum of the squared errors of validation_errors for the first `first` variables of
// sel, then for each longer start of it. One factorization holds all of them: the
// orthonormal basis of the first columns does not depend on the next ones. Leaving
// sample i out changes its residual r to r / (1 - h), h its leverage. False when a fit
// is singular.
bool chain_press(const Data& d, const std::vector<std::int64_t>& sel, Index first,
                 std::vector<double>& press) {
    const Index n = d.n_cal, m = sel.size();
    press.assign(m, std::numeric_limits<double>::infinity());
    std::vector<double> errors;
    const auto refit = [&](Index count) {
        const std::vector<std::int64_t> start(
            sel.begin(), sel.begin() + static_cast<std::ptrdiff_t>(count));
        if (!validation_errors(d, start, errors)) return false;
        press[count - 1] = sum_squares(errors);
        return true;
    };
    // A square system has no residual.
    Index last = m;
    while (last >= first && last + 1 >= n - (d.n_val > 0 ? 0 : 1)) {
        if (!refit(last)) return false;
        --last;
    }
    if (last < first) return true;
    const Index cols = last + 1;
    std::vector<double> A(n * cols), tau(cols), y(d.ycal);
    for (Index i = 0; i < n; ++i) {
        A[i * cols] = 1.0;
        for (Index j = 0; j < last; ++j) {
            A[i * cols + j + 1] = d.xcal[static_cast<Index>(sel[j]) * n + i];
        }
    }
    const auto rows64 = static_cast<std::int64_t>(n), cols64 = static_cast<std::int64_t>(cols);
    if (n4m_householder_qr(A.data(), rows64, cols64, tau.data()) != N4M_OK ||
        n4m_apply_qt(A.data(), rows64, cols64, tau.data(), y.data()) != N4M_OK) {
        throw std::bad_alloc();
    }
    for (Index k = 0; k < cols; ++k) {
        if (A[k * cols + k] == 0.0) return false;
    }
    if (d.n_val > 0) {
        std::vector<double> b(cols);
        errors.resize(d.n_val);
        for (Index count = first; count <= last; ++count) {
            for (Index k = count + 1; k-- > 0;) {
                double s = y[k];
                for (Index c = k + 1; c <= count; ++c) s -= A[k * cols + c] * b[c];
                b[k] = s / A[k * cols + k];
            }
            std::fill(errors.begin(), errors.end(), b[0]);
            for (Index j = 0; j < count; ++j) {
                const double* x = &d.xval[static_cast<Index>(sel[j]) * d.n_val];
                for (Index i = 0; i < d.n_val; ++i) errors[i] += x[i] * b[j + 1];
            }
            for (Index i = 0; i < d.n_val; ++i) errors[i] = d.yval[i] - errors[i];
            press[count - 1] = sum_squares(errors);
        }
        return true;
    }
    std::vector<double> Q(n * cols), residuals(y), unit(n);  // the first columns of Q
    for (Index k = 0; k < cols; ++k) {
        Q[k * cols + k] = 1.0;
        residuals[k] = 0.0;
    }
    if (n4m_apply_q_block(A.data(), rows64, cols64, tau.data(), Q.data(), cols64) != N4M_OK ||
        n4m_apply_q(A.data(), rows64, cols64, tau.data(), residuals.data()) != N4M_OK) {
        throw std::bad_alloc();
    }
    std::vector<double> sums(last + 1, 0.0);
    bool exact = true;
    for (Index i = 0; i < n; ++i) {
        const double* row = &Q[i * cols];
        double residual = residuals[i], outside = 1.0;  // the residual and 1 - h
        for (Index k = 0; k < cols; ++k) outside -= row[k] * row[k];
        if (outside < 0.1) {
            // Near 1 the leverage loses the digits of 1 - h: sum the squares outside the fit.
            std::fill(unit.begin(), unit.end(), 0.0);
            unit[i] = 1.0;
            if (n4m_apply_qt(A.data(), rows64, cols64, tau.data(), unit.data()) != N4M_OK) {
                throw std::bad_alloc();
            }
            outside = 0.0;
            for (Index k = n; k-- > cols;) outside += unit[k] * unit[k];
        }
        for (Index count = last;; --count) {
            exact = exact && outside > 0.0;
            const double e = residual / outside;
            sums[count] += e * e;
            if (count == first) break;
            residual += row[count] * y[count];
            outside += row[count] * row[count];
        }
    }
    if (!exact) return false;
    for (Index count = first; count <= last; ++count) press[count - 1] = sums[count];
    return true;
}

n4m_status_t singular(Context& ctx, const char* phase) {
    ctx.set_errorf("SPA %s: a multiple linear regression subset is numerically singular", phase);
    return N4M_ERR_NUMERICAL_FAILURE;
}

}  // namespace

n4m_status_t select_by_spa(Context& ctx,
                           const n4m_matrix_view_t& Xcal,
                           const n4m_matrix_view_t& ycal,
                           const n4m_matrix_view_t* Xval,
                           const n4m_matrix_view_t* yval,
                           const std::vector<std::int64_t>& columns_in,
                           const SpaParams& params,
                           MethodResult& out) {
    try {
        n4m_status_t st = check_view(ctx, Xcal, "X");
        if (st == N4M_OK) st = check_view(ctx, ycal, "Y");
        if (st != N4M_OK) return st;
        if ((Xval == nullptr) != (yval == nullptr)) {
            ctx.set_error("SPA X_val and Y_val must both be given or both be null");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (Xval != nullptr) {
            st = check_view(ctx, *Xval, "X_val");
            if (st == N4M_OK) st = check_view(ctx, *yval, "Y_val");
            if (st != N4M_OK) return st;
        }
        if (ycal.cols != 1 || (yval != nullptr && yval->cols != 1)) {
            ctx.set_error("SPA is univariate: Y must have one column");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (Xcal.rows != ycal.rows ||
            (Xval != nullptr && (Xval->rows != yval->rows || Xval->cols != Xcal.cols))) {
            ctx.set_error("SPA X/Y rows or calibration/validation columns do not match");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (Xval != nullptr && Xval->rows < 1) {
            ctx.set_error("SPA validation set is empty");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<std::int64_t> columns = columns_in;
        if (columns.empty()) {
            columns.resize(static_cast<Index>(Xcal.cols));
            std::iota(columns.begin(), columns.end(), 0);
        }
        for (const std::int64_t c : columns) {
            if (c < 0 || c >= Xcal.cols) {
                ctx.set_error("SPA column index out of range");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        const bool cv = Xval == nullptr;
        Data d;
        d.n_cal = static_cast<Index>(Xcal.rows);
        d.n_val = cv ? 0 : static_cast<Index>(Xval->rows);
        d.n_cols = columns.size();
        const auto N = static_cast<std::int64_t>(d.n_cal);
        const auto K = static_cast<std::int64_t>(d.n_cols);
        const std::int64_t limit = std::min(cv ? N - 2 : N - 1, K);
        const std::int64_t m_max = params.m_max == 0 ? limit : params.m_max;
        if (limit < 1 || m_max < 1 || m_max > limit) {
            ctx.set_errorf("SPA m_max must be in [1, %lld] (min(N - %d, K)); got %lld",
                           static_cast<long long>(limit), cv ? 2 : 1,
                           static_cast<long long>(m_max));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (params.m_min < 1 || params.m_min > m_max) {
            ctx.set_errorf("SPA m_min must be in [1, m_max = %lld]; got %d",
                           static_cast<long long>(m_max), static_cast<int>(params.m_min));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = copy_columns(ctx, Xcal, columns, "X", d.xcal);
        if (st == N4M_OK) st = copy_columns(ctx, ycal, {0}, "Y", d.ycal);
        if (st == N4M_OK && !cv) st = copy_columns(ctx, *Xval, columns, "X_val", d.xval);
        if (st == N4M_OK && !cv) st = copy_columns(ctx, *yval, {0}, "Y_val", d.yval);
        if (st != N4M_OK) return st;

        // Phase 1: projections on the mean-centred (autoscaled) calibration columns.
        const Index n = d.n_cal;
        const Index k_cols = d.n_cols;
        const auto M = static_cast<Index>(m_max);
        std::vector<double> xn(n * k_cols);  // row-major
        std::vector<double> norms(k_cols, 0.0);
        for (Index j = 0; j < k_cols; ++j) {
            std::vector<double> x(d.xcal.begin() + static_cast<std::ptrdiff_t>(j * n),
                                  d.xcal.begin() + static_cast<std::ptrdiff_t>((j + 1) * n));
            double mean = 0.0;
            for (Index i = 0; i < n; ++i) mean += x[i];
            mean /= static_cast<double>(n);
            double factor = 1.0;
            if (params.autoscaling) {
                double ss = 0.0;
                for (Index i = 0; i < n; ++i) ss += (x[i] - mean) * (x[i] - mean);
                factor = std::sqrt(ss / static_cast<double>(n - 1));
            }
            for (Index i = 0; i < n; ++i) x[i] = (x[i] - mean) / factor;
            for (Index i = 0; i < n; ++i) norms[j] += x[i] * x[i];
            for (Index i = 0; i < n; ++i) xn[i * k_cols + j] = x[i];
            if (!(norms[j] > 0.0) || !std::isfinite(norms[j])) {
                ctx.set_error("SPA needs non-constant calibration columns");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        const double norm_max = *std::max_element(norms.begin(), norms.end());
        std::vector<std::int64_t> chains(M * k_cols);  // chains[m * K + k]
        for (Index k = 0; k < k_cols; ++k) {
            std::vector<double> A(xn);
            for (Index i = 0; i < n; ++i) {
                A[i * k_cols + k] = A[i * k_cols + k] * 2.0 * norm_max / norms[k];
            }
            const std::vector<std::int64_t> chain = qr_pivot_order(std::move(A), n, k_cols, M);
            for (Index m = 0; m < M; ++m) chains[m * k_cols + k] = chain[m];
        }

        // Phase 2: PRESS of every chain prefix of m_min..m_max variables.
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<double> press(M * k_cols, inf);
        const auto m_min = static_cast<Index>(params.m_min);
        std::vector<double> chain;
        for (Index k = 0; k < k_cols; ++k) {
            std::vector<std::int64_t> sel(M);
            for (Index m = 0; m < M; ++m) sel[m] = chains[m * k_cols + k];
            if (!chain_press(d, sel, m_min, chain)) return singular(ctx, "phase 2");
            for (Index m = 0; m < M; ++m) press[m * k_cols + k] = chain[m];
        }
        Index k_sel = 0;
        Index m_sel = 0;
        double best = inf;
        for (Index k = 0; k < k_cols; ++k) {
            Index m_k = 0;
            for (Index m = 1; m < M; ++m) {
                if (press[m * k_cols + k] < press[m_k * k_cols + k]) m_k = m;
            }
            if (k == 0 || press[m_k * k_cols + k] < best) {
                best = press[m_k * k_cols + k];
                k_sel = k;
                m_sel = m_k;
            }
        }
        std::vector<std::int64_t> phase2;
        for (Index m = 0; m <= m_sel; ++m) phase2.push_back(chains[m * k_cols + k_sel]);

        // Phase 3: relevance-ranked elimination with the F-test criterion.
        const Index m2 = phase2.size();
        std::vector<double> design(n * (m2 + 1), 1.0);
        for (Index j = 0; j < m2; ++j) {
            std::copy_n(&d.xcal[static_cast<Index>(phase2[j]) * n], n, &design[(j + 1) * n]);
        }
        std::vector<double> b;
        if (!solve_least_squares(design, n, m2 + 1, d.ycal, b)) return singular(ctx, "phase 3");
        std::vector<double> relevance(m2);
        for (Index j = 0; j < m2; ++j) {
            const double* x = &d.xcal[static_cast<Index>(phase2[j]) * n];
            double mean = 0.0;
            for (Index i = 0; i < n; ++i) mean += x[i];
            mean /= static_cast<double>(n);
            double ss = 0.0;
            for (Index i = 0; i < n; ++i) ss += (x[i] - mean) * (x[i] - mean);
            relevance[j] = std::fabs(b[j + 1] * std::sqrt(ss / static_cast<double>(n - 1)));
        }
        std::vector<Index> order(m2);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](Index a, Index c) { return relevance[a] < relevance[c]; });
        std::reverse(order.begin(), order.end());
        std::vector<double> press_scree;
        std::vector<std::int64_t> ranked;
        for (const Index i : order) ranked.push_back(phase2[i]);
        if (!chain_press(d, ranked, 1, press_scree)) return singular(ctx, "phase 3");
        const auto dof = static_cast<double>(cv ? d.n_cal : d.n_val);
        const double f_crit = distributions::f_quantile(0.25, dof, dof, true);
        if (!std::isfinite(f_crit)) {
            ctx.set_error("SPA F quantile is outside its supported domain");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        const double press_crit =
            *std::min_element(press_scree.begin(), press_scree.end()) * f_crit;
        Index i_crit = m2;
        for (Index i = 0; i < m2; ++i) {
            if (press_scree[i] < press_crit) {
                i_crit = i + 1;
                break;
            }
        }
        i_crit = std::max(static_cast<Index>(params.m_min), i_crit);

        auto original = [&](std::int64_t local) { return columns[static_cast<Index>(local)]; };
        std::vector<std::int64_t> selected;
        if (params.elimination) {
            for (Index i = 0; i < i_crit; ++i) selected.push_back(original(ranked[i]));
        } else {
            for (const std::int64_t v : phase2) selected.push_back(original(v));
        }
        std::sort(selected.begin(), selected.end());
        std::vector<std::int64_t> phase2_out, ranked_out;
        for (const std::int64_t v : phase2) phase2_out.push_back(original(v));
        for (const std::int64_t v : ranked) ranked_out.push_back(original(v));
        std::vector<double> chain_values(chains.size());
        for (Index i = 0; i < chains.size(); ++i) {
            chain_values[i] = static_cast<double>(original(chains[i]));
        }
        const auto selected_count = static_cast<double>(selected.size());
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_int64_vector("phase2_indices", std::move(phase2_out));
        out.set_int64_vector("elimination_order", std::move(ranked_out));
        out.set_double_matrix("chains", std::move(chain_values), m_max, K);
        out.set_double_matrix("press", std::move(press), m_max, K);
        out.set_double_matrix("relevance", std::move(relevance), 1,
                              static_cast<std::int64_t>(m2));
        out.set_double_matrix("press_scree", std::move(press_scree), 1,
                              static_cast<std::int64_t>(m2));
        out.set_scalar("press_critical", press_crit);
        out.set_scalar("f_critical", f_crit);
        out.set_scalar("start_index", static_cast<double>(original(static_cast<std::int64_t>(k_sel))));
        out.set_scalar("n_selected", selected_count);
        out.set_scalar("n_selected_phase2", static_cast<double>(m2));
        out.set_scalar("n_eliminated_kept", static_cast<double>(i_crit));
        out.set_scalar("m_min", static_cast<double>(params.m_min));
        out.set_scalar("m_max", static_cast<double>(m_max));
        out.set_scalar("autoscaling", params.autoscaling ? 1.0 : 0.0);
        out.set_scalar("elimination", params.elimination ? 1.0 : 0.0);
        out.set_scalar("n_calibration", static_cast<double>(d.n_cal));
        out.set_scalar("n_validation", static_cast<double>(d.n_val));
        out.set_scalar("n_features", static_cast<double>(Xcal.cols));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running SPA selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core

namespace n4m::core::mse_cv {

n4m_status_t spa(Context& ctx, const Matrix& X, const Matrix& Y, const Indices& columns,
                 Index top_k, PlsOptions options, MethodResult& out, bool first_remaining) {
    const auto p = columns.size();
    if (top_k < 1 || size(top_k) >= p) {
        ctx.set_error("SPA fixed-length PLS needs top_k in [1, candidate columns - 1]");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto n = size(X.rows);
    std::vector<double> raw(n * p);
    for (std::size_t col = 0; col < p; ++col) {
        for (Index row = 0; row < X.rows; ++row) {
            raw[col * n + size(row)] = X.at(row, columns[col]);
        }
    }

    Indices best;
    double best_mse = std::numeric_limits<double>::infinity();
    std::vector<double> mse_by_start(p, best_mse);
    for (std::size_t seed = 0; seed < p; ++seed) {
        auto residual = raw;
        std::vector<bool> used(p, false);
        std::size_t current = seed;
        Indices chain;
        for (Index step = 0; step < top_k; ++step) {
            used[current] = true;
            chain.push_back(columns[current]);
            if (step + 1 == top_k) break;

            double* direction = residual.data() + current * n;
            const double norm = nrm2(direction, n);
            if (!(norm > 0.0) || !std::isfinite(norm)) {
                // All subsequent projected distances are NaN. NumPy argmax
                // takes the first remaining column at every step.
                if (first_remaining && norm == 0.0) {
                    for (std::size_t j = 0; j < p && chain.size() < size(top_k); ++j)
                        if (!used[j]) chain.push_back(columns[j]);
                }
                break;
            }
            for (std::size_t row = 0; row < n; ++row) direction[row] /= norm;
            double best_norm = -1.0;
            for (std::size_t col = 0; col < p; ++col) {
                if (used[col]) continue;
                double* remaining = residual.data() + col * n;
                double dot = 0.0;
                for (std::size_t row = 0; row < n; ++row) dot += remaining[row] * direction[row];
                for (std::size_t row = 0; row < n; ++row) remaining[row] -= dot * direction[row];
                const double distance = nrm2(remaining, n);
                if (distance > best_norm) {
                    best_norm = distance;
                    current = col;
                }
            }
        }
        if (chain.size() != size(top_k)) continue;
        double& mse = mse_by_start[seed];
        const auto status = cross_validate(ctx, selpls::select_columns(X, chain), Y, options, mse);
        if (status != N4M_OK) return status;
        if (mse < best_mse) {
            best_mse = mse;
            best = std::move(chain);
        }
    }
    if (best.empty()) {
        ctx.set_error("SPA fixed-length PLS found no finite projection chain and CV score");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    std::sort(best.begin(), best.end());
    out.set_int64_vector("selected_indices", std::move(best));
    out.set_double_matrix("cv_mse_by_start", std::move(mse_by_start), 1, static_cast<Index>(p));
    out.set_scalar("cv_mse", best_mse);
    return N4M_OK;
}

}  // namespace n4m::core::mse_cv
