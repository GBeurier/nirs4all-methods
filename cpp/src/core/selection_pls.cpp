// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/selection_pls.hpp"

#include "core/common/matrix_view.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <utility>

#include "core/common/dense.h"

namespace n4m::core::selpls {

namespace {

using Index = std::int64_t;

std::size_t sz(Index v) { return static_cast<std::size_t>(v); }

std::vector<double> column_means(const Matrix& X) {
    std::vector<double> m(sz(X.cols), 0.0);
    for (Index i = 0; i < X.rows; ++i) {
        for (Index j = 0; j < X.cols; ++j) m[sz(j)] += X.at(i, j);
    }
    for (double& v : m) v /= static_cast<double>(X.rows);
    return m;
}

// Dominant eigenvector of a symmetric matrix (cyclic Jacobi).
std::vector<double> dominant_eigenvector(Matrix S) {
    const Index n = S.rows;
    Matrix V(n, n);
    for (Index i = 0; i < n; ++i) V.at(i, i) = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (Index i = 0; i < n; ++i) {
            for (Index j = i + 1; j < n; ++j) off += S.at(i, j) * S.at(i, j);
        }
        if (off == 0.0) break;
        for (Index p = 0; p < n; ++p) {
            for (Index q = p + 1; q < n; ++q) {
                const double apq = S.at(p, q);
                if (apq == 0.0) continue;
                const double theta = (S.at(q, q) - S.at(p, p)) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                                 (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (Index k = 0; k < n; ++k) {
                    const double skp = S.at(k, p), skq = S.at(k, q);
                    S.at(k, p) = c * skp - s * skq;
                    S.at(k, q) = s * skp + c * skq;
                }
                for (Index k = 0; k < n; ++k) {
                    const double spk = S.at(p, k), sqk = S.at(q, k);
                    S.at(p, k) = c * spk - s * sqk;
                    S.at(q, k) = s * spk + c * sqk;
                }
                for (Index k = 0; k < n; ++k) {
                    const double vkp = V.at(k, p), vkq = V.at(k, q);
                    V.at(k, p) = c * vkp - s * vkq;
                    V.at(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }
    Index best = 0;
    for (Index i = 1; i < n; ++i) {
        if (S.at(i, i) > S.at(best, best)) best = i;
    }
    std::vector<double> out(sz(n));
    for (Index k = 0; k < n; ++k) out[sz(k)] = V.at(k, best);
    return out;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

void add_product(Index m, Index n, Index depth, n4m_strided_t A, n4m_strided_t B, Matrix& out) {
    if (n4m_multiply_add(m, n, depth, 1.0, A, B, out.v.data(), n, N4M_WHOLE) != N4M_OK) {
        throw std::bad_alloc();
    }
}

}  // namespace

Matrix times(const Matrix& A, const Matrix& B) {
    Matrix out(A.rows, B.cols);
    add_product(A.rows, B.cols, A.cols, {A.v.data(), A.cols, 1}, {B.v.data(), B.cols, 1}, out);
    return out;
}

Matrix cross_times(const Matrix& A, const Matrix& B) {
    Matrix out(A.cols, B.cols);
    add_product(A.cols, B.cols, A.rows, {A.v.data(), 1, A.cols}, {B.v.data(), B.cols, 1}, out);
    return out;
}

void times(const Matrix& X, const std::vector<double>& w, std::vector<double>& out) {
    n4m_multiply_vector(X.v.data(), X.rows, X.cols, X.cols, w.data(), out.data());
}

void cross_times(const Matrix& X, const std::vector<double>& u, std::vector<double>& out) {
    n4m_multiply_transposed_vector(X.v.data(), X.rows, X.cols, X.cols, u.data(), out.data());
}

void subtract_outer(Matrix& X, const std::vector<double>& t, const std::vector<double>& p) {
    for (Index i = 0; i < X.rows; ++i) {
        double* row = X.v.data() + i * X.cols;
        const double ti = t[sz(i)];
        for (Index j = 0; j < X.cols; ++j) row[j] -= ti * p[sz(j)];
    }
}

n4m_status_t read_dense(Context& ctx, const n4m_matrix_view_t& view, const char* name,
                        Matrix& out) {
    if (view.data == nullptr || view.rows <= 0 || view.cols <= 0 ||
        (view.dtype != N4M_DTYPE_F64 && view.dtype != N4M_DTYPE_F32)) {
        ctx.set_errorf("%s must be a non-empty f64 or f32 matrix", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = Matrix(view.rows, view.cols);
    if (copy_finite(view, out.v.data()) != out.v.size()) {
        ctx.set_errorf("%s contains NaN or Inf", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

Matrix select_columns(const Matrix& X, const std::vector<std::int64_t>& columns) {
    Matrix out(X.rows, static_cast<Index>(columns.size()));
    for (Index i = 0; i < X.rows; ++i) {
        for (std::size_t j = 0; j < columns.size(); ++j) {
            out.at(i, static_cast<Index>(j)) = X.at(i, columns[j]);
        }
    }
    return out;
}

Matrix select_rows(const Matrix& X, const std::vector<std::int64_t>& rows) {
    Matrix out(static_cast<Index>(rows.size()), X.cols);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (Index j = 0; j < X.cols; ++j) out.at(static_cast<Index>(i), j) = X.at(rows[i], j);
    }
    return out;
}

// r = w - sum over the former components k of (p_k'w) r_k.
static void rotate_weights(const Matrix& P, const Matrix& R, Index former,
                           const std::vector<double>& w, std::vector<double>& r) {
    std::vector<double> along(sz(former));
    n4m_multiply_vector(P.v.data(), former, P.cols, P.cols, w.data(), along.data());
    r = w;
    for (Index k = 0; k < former; ++k) {
        for (Index j = 0; j < R.cols; ++j) r[sz(j)] -= along[sz(k)] * R.at(k, j);
    }
}

KernelPls kernelpls_fit(const Matrix& Xin, const Matrix& Yin, std::int64_t ncomp) {
    const Index n = Xin.rows, p = Xin.cols, q = Yin.cols;
    KernelPls out;
    out.ncomp = ncomp;
    out.p = p;
    out.q = q;
    out.x_means = column_means(Xin);
    out.y_means = column_means(Yin);
    Matrix X = Xin, Y = Yin;
    for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < p; ++j) X.at(i, j) -= out.x_means[sz(j)];
        for (Index r = 0; r < q; ++r) Y.at(i, r) -= out.y_means[sz(r)];
    }
    Matrix R(ncomp, p), P(ncomp, p), tQ(ncomp, q);  // one component per row
    out.loading_weights = Matrix(p, ncomp);
    out.scores = Matrix(n, ncomp);
    Matrix XtY = cross_times(X, Y);
    Matrix B(p, q);
    std::vector<double> w(sz(p)), rv(sz(p)), t(sz(n)), pa(sz(p)), qa(sz(q));
    for (Index a = 0; a < ncomp; ++a) {
        if (q == 1) {
            double ss = 0.0;
            for (Index j = 0; j < p; ++j) ss += XtY.at(j, 0) * XtY.at(j, 0);
            const double nrm = std::sqrt(ss);
            for (Index j = 0; j < p; ++j) w[sz(j)] = XtY.at(j, 0) / nrm;
        } else if (q < p) {
            const std::vector<double> e = dominant_eigenvector(cross_times(XtY, XtY));
            double ss = 0.0;
            for (Index j = 0; j < p; ++j) {
                double s = 0.0;
                for (Index r = 0; r < q; ++r) s += XtY.at(j, r) * e[sz(r)];
                w[sz(j)] = s;
                ss += s * s;
            }
            const double nrm = std::sqrt(ss);
            for (double& v : w) v /= nrm;
        } else {
            Matrix S(p, p);
            for (Index j1 = 0; j1 < p; ++j1) {
                for (Index j2 = 0; j2 < p; ++j2) {
                    double s = 0.0;
                    for (Index r = 0; r < q; ++r) s += XtY.at(j1, r) * XtY.at(j2, r);
                    S.at(j1, j2) = s;
                }
            }
            w = dominant_eigenvector(S);
        }
        rotate_weights(P, R, a, w, rv);
        times(X, rv, t);
        const double tsq = dot(t, t);
        cross_times(X, t, pa);
        for (double& v : pa) v /= tsq;
        for (Index r = 0; r < q; ++r) {
            double s = 0.0;
            for (Index j = 0; j < p; ++j) s += XtY.at(j, r) * rv[sz(j)];
            qa[sz(r)] = s / tsq;
        }
        for (Index j = 0; j < p; ++j) {
            for (Index r = 0; r < q; ++r) XtY.at(j, r) -= (tsq * pa[sz(j)]) * qa[sz(r)];
        }
        for (Index j = 0; j < p; ++j) {
            R.at(a, j) = rv[sz(j)];
            P.at(a, j) = pa[sz(j)];
            out.loading_weights.at(j, a) = w[sz(j)];
        }
        for (Index r = 0; r < q; ++r) tQ.at(a, r) = qa[sz(r)];
        for (Index i = 0; i < n; ++i) out.scores.at(i, a) = t[sz(i)];
        for (Index j = 0; j < p; ++j) {
            for (Index r = 0; r < q; ++r) B.at(j, r) += rv[sz(j)] * qa[sz(r)];
        }
        out.coefficients.push_back(B);
    }
    out.y_loadings = Matrix(q, ncomp);
    for (Index r = 0; r < q; ++r) {
        for (Index a = 0; a < ncomp; ++a) out.y_loadings.at(r, a) = tQ.at(a, r);
    }
    return out;
}

namespace {

// (X - mean) C + the means of Y, for the columns of C grouped by target.
Matrix predict_centred(const KernelPls& fit, const Matrix& X, const Matrix& C) {
    Matrix centred = X;
    for (Index i = 0; i < X.rows; ++i) {
        for (Index j = 0; j < fit.p; ++j) centred.at(i, j) -= fit.x_means[sz(j)];
    }
    Matrix out = times(centred, C);
    for (Index i = 0; i < X.rows; ++i) {
        for (Index c = 0; c < C.cols; ++c) out.at(i, c) += fit.y_means[sz(c % fit.q)];
    }
    return out;
}

}  // namespace

Matrix kernelpls_predict(const KernelPls& fit, const Matrix& X, std::int64_t a) {
    return predict_centred(fit, X, fit.coefficients[sz(a - 1)]);
}

Matrix kernelpls_predict_path(const KernelPls& fit, const Matrix& X) {
    Matrix C(fit.p, fit.ncomp * fit.q);
    for (Index a = 0; a < fit.ncomp; ++a) {
        for (Index j = 0; j < fit.p; ++j) {
            for (Index r = 0; r < fit.q; ++r) {
                C.at(j, a * fit.q + r) = fit.coefficients[sz(a)].at(j, r);
            }
        }
    }
    return predict_centred(fit, X, C);
}

Matrix training_response(const Matrix& Y, const std::vector<std::int64_t>& rows) {
    Matrix out = select_rows(Y, rows);
    if (Y.cols == 1) out.v = training_response(std::move(out.v));
    return out;
}

std::vector<double> training_response(std::vector<double> y) {
    if (std::all_of(y.begin(), y.end(), [&](double v) { return v == y[0]; })) {
        y.assign(y.size(), std::numeric_limits<double>::quiet_NaN());
    }
    return y;
}

MvrCv mvr_cv(const Matrix& X, const Matrix& Y, std::int64_t ncomp,
             const std::vector<std::vector<std::int64_t>>& segments, bool adjust) {
    const Index n = X.rows, q = Y.cols;
    Index longest = 0;
    for (const auto& s : segments) longest = std::max<Index>(longest, static_cast<Index>(s.size()));
    MvrCv out;
    out.ncomp = std::min<Index>(ncomp, n - longest - 1);
    if (out.ncomp < 1) return out;
    Matrix pred_all(n, q * out.ncomp);  // row i, column a*q + r
    Matrix weighted_error(q, adjust ? out.ncomp : 0);
    for (const auto& seg : segments) {
        std::vector<bool> in_seg(sz(n), false);
        for (Index i : seg) in_seg[sz(i)] = true;
        std::vector<Index> train;
        for (Index i = 0; i < n; ++i) {
            if (!in_seg[sz(i)]) train.push_back(i);
        }
        const KernelPls fit =
            kernelpls_fit(select_rows(X, train), training_response(Y, train), out.ncomp);
        const Matrix pr = kernelpls_predict_path(fit, adjust ? X : select_rows(X, seg));
        for (Index a = 1; a <= out.ncomp; ++a) {
            for (std::size_t k = 0; k < seg.size(); ++k) {
                for (Index r = 0; r < q; ++r) {
                    pred_all.at(seg[k], (a - 1) * q + r) =
                        pr.at(adjust ? seg[k] : static_cast<Index>(k), (a - 1) * q + r);
                }
            }
            if (adjust) {
                for (Index r = 0; r < q; ++r) {
                    double squared_error = 0.0;
                    for (Index i = 0; i < n; ++i) {
                        const double error = pr.at(i, (a - 1) * q + r) - Y.at(i, r);
                        squared_error += error * error;
                    }
                    weighted_error.at(r, a - 1) += static_cast<double>(seg.size()) * squared_error;
                }
            }
        }
    }
    out.press = Matrix(q, out.ncomp);
    for (Index a = 0; a < out.ncomp; ++a) {
        for (Index r = 0; r < q; ++r) {
            double s = 0.0;
            for (Index i = 0; i < n; ++i) {
                const double e = pred_all.at(i, a * q + r) - Y.at(i, r);
                s += e * e;
            }
            out.press.at(r, a) = s;
        }
    }
    if (adjust) {
        const auto fit = kernelpls_fit(X, Y, out.ncomp);
        const auto rows = static_cast<double>(n);
        out.adjusted_msep = Matrix(q, out.ncomp);
        const Matrix fitted = kernelpls_predict_path(fit, X);
        for (Index a = 0; a < out.ncomp; ++a) {
            for (Index r = 0; r < q; ++r) {
                double train_error = 0.0;
                for (Index i = 0; i < n; ++i) {
                    const double error = fitted.at(i, a * q + r) - Y.at(i, r);
                    train_error += error * error;
                }
                out.adjusted_msep.at(r, a) =
                    out.press.at(r, a) / rows + train_error / rows -
                    weighted_error.at(r, a) / (rows * rows);
            }
        }
    }
    return out;
}

std::vector<std::vector<std::int64_t>> random_segments(std::int64_t n, std::int64_t k,
                                                       const std::vector<std::int64_t>& perm) {
    const Index length = (n + k - 1) / k;
    std::vector<std::vector<std::int64_t>> segs(sz(k));
    // matrix(c(perm, NA...), nrow = length, byrow = TRUE): column j holds
    // perm[i k + j] for i = 0..length-1 (the NA padding is dropped).
    for (Index j = 0; j < k; ++j) {
        for (Index i = 0; i < length; ++i) {
            const Index idx = i * k + j;
            if (idx < n) segs[sz(j)].push_back(perm[sz(idx)]);
        }
    }
    return segs;
}

std::vector<std::vector<std::int64_t>> loo_segments(std::int64_t n) {
    std::vector<std::vector<std::int64_t>> segs(sz(n));
    for (Index i = 0; i < n; ++i) segs[sz(i)].push_back(i);
    return segs;
}

std::vector<double> vip_scores(const KernelPls& fit, std::int64_t opt_comp) {
    const Index p = fit.p, A = fit.ncomp;
    const Matrix& W = fit.loading_weights;
    // apply(W, 2, sum(x^2)), recycled in column-major order as R does.
    std::vector<double> norms(sz(A), 0.0);
    for (Index a = 0; a < A; ++a) {
        for (Index j = 0; j < p; ++j) norms[sz(a)] += W.at(j, a) * W.at(j, a);
    }
    std::vector<double> q2tt(sz(opt_comp), 0.0);
    double total = 0.0;
    for (Index a = 0; a < opt_comp; ++a) {
        double q2 = 0.0;
        for (Index r = 0; r < fit.q; ++r) q2 += fit.y_loadings.at(r, a) * fit.y_loadings.at(r, a);
        double tt = 0.0;
        for (Index i = 0; i < fit.scores.rows; ++i) tt += fit.scores.at(i, a) * fit.scores.at(i, a);
        q2tt[sz(a)] = q2 * tt;
        total += q2tt[sz(a)];
    }
    std::vector<double> vip(sz(p), 0.0);
    for (Index j = 0; j < p; ++j) {
        double s = 0.0;
        for (Index a = 0; a < opt_comp; ++a) {
            const double ww = W.at(j, a) * W.at(j, a) / norms[sz((a * p + j) % A)];
            s += ww * q2tt[sz(a)];
        }
        vip[sz(j)] = std::sqrt(static_cast<double>(p) * s / total);
    }
    return vip;
}

std::int64_t which_min(const std::vector<double>& values) {
    Index best = -1;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (std::isnan(values[i])) continue;
        if (best < 0 || values[i] < values[sz(best)]) best = static_cast<Index>(i);
    }
    if (best < 0) throw NoValidScore();
    return best;
}

// ---- libPLS ----------------------------------------------------------------

Pretreated pretreat(const Matrix& X, Pretreat method) {
    std::vector<Index> rows(sz(X.rows));
    std::iota(rows.begin(), rows.end(), Index{0});
    return pretreat(X, rows, method);
}

Pretreated pretreat(const Matrix& X, const std::vector<std::int64_t>& rows, Pretreat method) {
    const auto n = static_cast<Index>(rows.size()), p = X.cols;
    Pretreated out;
    out.X = Matrix(n, p);
    out.para1.assign(sz(p), 0.0);
    out.para2.assign(sz(p), 1.0);
    for (Index i : rows) {
        for (Index j = 0; j < p; ++j) out.para1[sz(j)] += X.at(i, j);
    }
    for (double& v : out.para1) v /= static_cast<double>(n);
    for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < p; ++j) out.X.at(i, j) = X.at(rows[sz(i)], j) - out.para1[sz(j)];
    }
    // A column that is constant up to the rounding of its mean is constant.
    for (Index j = 0; j < p; ++j) {
        const double rounding = static_cast<double>(n) * std::numeric_limits<double>::epsilon() *
                                std::fabs(out.para1[sz(j)]);
        bool varies = false;
        for (Index i = 0; i < n && !varies; ++i) varies = std::fabs(out.X.at(i, j)) > rounding;
        for (Index i = 0; i < n && !varies; ++i) out.X.at(i, j) = 0.0;
    }
    if (method == Pretreat::autoscaling) {
        std::vector<double> ss(sz(p), 0.0);
        for (Index i = 0; i < n; ++i) {
            for (Index j = 0; j < p; ++j) ss[sz(j)] += out.X.at(i, j) * out.X.at(i, j);
        }
        for (Index j = 0; j < p; ++j) {
            // A constant column stays at 0, and so does its coefficient.
            if (ss[sz(j)] > 0.0) {
                out.para2[sz(j)] = std::sqrt(ss[sz(j)] / static_cast<double>(n - 1));
            }
        }
        for (Index i = 0; i < n; ++i) {
            for (Index j = 0; j < p; ++j) out.X.at(i, j) /= out.para2[sz(j)];
        }
    }
    return out;
}

namespace {

double norm2(const std::vector<double>& v) { return std::sqrt(dot(v, v)); }

double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

}  // namespace

Nipals plsnipals(Matrix X, std::vector<double> y, std::int64_t A) {
    const Index n = X.rows, p = X.cols;
    Matrix R(A, p), P(A, p);  // one component per row
    Nipals out;
    out.q.assign(sz(A), 0.0);
    std::vector<double> w(sz(p)), r(sz(p)), t(sz(n)), pv(sz(p));
    for (Index a = 0; a < A; ++a) {
        cross_times(X, y, w);
        const double norm = norm2(w);
        for (double& v : w) v /= norm;
        times(X, w, t);
        const double tt = dot(t, t);
        const double q = dot(y, t) / tt;
        rotate_weights(P, R, a, w, r);  // W (P'W)^-1, unit upper triangular
        std::copy(r.begin(), r.end(), R.v.begin() + a * p);
        out.q[sz(a)] = q;
        if (a + 1 == A) break;
        cross_times(X, t, pv);
        for (double& v : pv) v /= tt;
        std::copy(pv.begin(), pv.end(), P.v.begin() + a * p);
        subtract_outer(X, t, pv);
        for (Index i = 0; i < n; ++i) y[sz(i)] -= t[sz(i)] * q;
    }
    out.wstar = Matrix(p, A);
    for (Index j = 0; j < p; ++j) {
        for (Index a = 0; a < A; ++a) out.wstar.at(j, a) = R.at(a, j);
    }
    return out;
}

// C = ypara2 Wstar(:, 1:j) Q(1:j) ./ xpara2', then ypara1 - xpara1 C.
Matrix original_coefficients(const Nipals& m, const Pretreated& xs, double ymean, double yscale) {
    const Index p = m.wstar.rows, A = m.wstar.cols;
    Matrix coef(p + 1, A);
    std::vector<double> icpt(sz(A), 0.0);
    for (Index k = 0; k < p; ++k) {
        double b = 0.0;
        for (Index a = 0; a < A; ++a) {
            b += m.wstar.at(k, a) * m.q[sz(a)];
            const double c = yscale * b / xs.para2[sz(k)];
            coef.at(k, a) = c;
            icpt[sz(a)] += xs.para1[sz(k)] * c;
        }
    }
    for (Index a = 0; a < A; ++a) coef.at(p, a) = ymean - icpt[sz(a)];
    return coef;
}

Matrix predict_original(const Matrix& X, const Matrix& coefficients) {
    Matrix out(X.rows, coefficients.cols);
    add_product(X.rows, out.cols, X.cols, {X.v.data(), X.cols, 1},
                {coefficients.v.data(), out.cols, 1}, out);
    for (Index i = 0; i < X.rows; ++i) {
        for (Index a = 0; a < out.cols; ++a) out.at(i, a) += coefficients.at(X.cols, a);
    }
    return out;
}

RmsecvPls rmsecv_pls_fit(const Matrix& X, const std::vector<double>& y, std::int64_t A,
                  Pretreat method) {
    const Index n = X.rows, p = X.cols;
    RmsecvPls out;
    out.ncomp = std::min({n, p, A});
    const Pretreated xs = pretreat(X, method);
    std::vector<double> ys = training_response(y);
    const double ymean = mean_of(ys);
    for (double& v : ys) v -= ymean;
    const Nipals m = plsnipals(xs.X, ys, out.ncomp);
    out.regcoef_pretreat.assign(sz(p), 0.0);
    for (Index k = 0; k < p; ++k) {
        double b = 0.0;
        for (Index a = 0; a < out.ncomp; ++a) b += m.wstar.at(k, a) * m.q[sz(a)];
        out.regcoef_pretreat[sz(k)] = b;
    }
    const Matrix original = original_coefficients(m, xs, ymean, 1.0);
    out.regcoef_original.resize(sz(p + 1));
    for (Index k = 0; k <= p; ++k) out.regcoef_original[sz(k)] = original.at(k, out.ncomp - 1);
    return out;
}

RmsecvCv rmsecv_cv(const Matrix& Xin, const std::vector<double>& yin, std::int64_t A,
                   std::int64_t K, Pretreat method, int order,
                   const std::vector<std::int64_t>& perm) {
    const Index m = Xin.rows, p = Xin.cols;
    std::vector<Index> index(sz(m));
    std::iota(index.begin(), index.end(), Index{0});
    if (order == 0) {
        std::stable_sort(index.begin(), index.end(),
                         [&](Index a, Index b) { return yin[sz(a)] < yin[sz(b)]; });
    } else if (order == 1) {
        index.assign(perm.begin(), perm.end());
    }
    std::vector<double> y(sz(m));
    for (Index i = 0; i < m; ++i) y[sz(i)] = yin[sz(index[sz(i)])];
    RmsecvCv out;
    out.ncomp = std::min({m, p, A});
    const Index ncomp = out.ncomp;
    Matrix yr(m, ncomp);
    for (Index g = 0; g < K; ++g) {
        std::vector<Index> cal, test, cal_rows, test_rows;  // sorted positions, rows of Xin
        for (Index i = 0; i < m; ++i) (i % K == g ? test : cal).push_back(i);
        for (Index k : cal) cal_rows.push_back(index[sz(k)]);
        for (Index k : test) test_rows.push_back(index[sz(k)]);
        std::vector<double> ycal(cal.size());
        for (std::size_t i = 0; i < cal.size(); ++i) ycal[i] = y[sz(cal[i])];
        const Pretreated xs = pretreat(Xin, cal_rows, method);
        std::vector<double> ys = training_response(std::move(ycal));
        const double ymean = mean_of(ys);
        for (double& v : ys) v -= ymean;
        const Nipals nm = plsnipals(xs.X, ys, ncomp);
        const Matrix predicted =
            predict_original(select_rows(Xin, test_rows), original_coefficients(nm, xs, ymean, 1.0));
        for (std::size_t i = 0; i < test.size(); ++i) {
            for (Index j = 0; j < ncomp; ++j) yr.at(test[i], j) = predicted.at(static_cast<Index>(i), j);
        }
    }
    std::vector<double> mean_e2(sz(ncomp), 0.0), sd_e2(sz(ncomp), 0.0);
    for (Index j = 0; j < ncomp; ++j) {
        std::vector<double> e2(sz(m));
        double s = 0.0;
        for (Index i = 0; i < m; ++i) {
            const double e = yr.at(i, j) - y[sz(i)];
            e2[sz(i)] = e * e;
            s += e2[sz(i)];
        }
        mean_e2[sz(j)] = s / static_cast<double>(m);
        const double mu = mean_of(e2);
        double v = 0.0;
        for (double x : e2) v += (x - mu) * (x - mu);
        sd_e2[sz(j)] = std::sqrt(v / static_cast<double>(m - 1));
    }
    out.rmsecv.resize(sz(ncomp));
    for (Index j = 0; j < ncomp; ++j) out.rmsecv[sz(j)] = std::sqrt(mean_e2[sz(j)]);
    // An error that is NaN with one component is NaN with every count.
    const Index idx = std::isnan(out.rmsecv[0]) ? 0 : which_min(out.rmsecv);
    out.opt_lv = idx + 1;
    out.rmsecv_min = out.rmsecv[sz(idx)];
    const double emin = *std::min_element(mean_e2.begin(), mean_e2.end());
    Index sd_idx = 0;
    for (Index j = 0; j < ncomp; ++j) {
        if (mean_e2[sz(j)] <= emin + sd_e2[sz(idx)]) {
            sd_idx = j;
            break;
        }
    }
    out.opt_lv_1sd = sd_idx + 1;
    out.rmsecv_min_1sd = out.rmsecv[sz(sd_idx)];
    return out;
}

}  // namespace n4m::core::selpls
