// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/selection_pls.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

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

// Inverse of a small square matrix (Gauss-Jordan, partial pivoting).
Matrix inverse(Matrix A) {
    const Index n = A.rows;
    Matrix I(n, n);
    for (Index i = 0; i < n; ++i) I.at(i, i) = 1.0;
    for (Index c = 0; c < n; ++c) {
        Index piv = c;
        for (Index r = c + 1; r < n; ++r) {
            if (std::abs(A.at(r, c)) > std::abs(A.at(piv, c))) piv = r;
        }
        if (piv != c) {
            for (Index k = 0; k < n; ++k) {
                std::swap(A.at(c, k), A.at(piv, k));
                std::swap(I.at(c, k), I.at(piv, k));
            }
        }
        const double d = A.at(c, c);
        for (Index k = 0; k < n; ++k) {
            A.at(c, k) /= d;
            I.at(c, k) /= d;
        }
        for (Index r = 0; r < n; ++r) {
            if (r == c) continue;
            const double f = A.at(r, c);
            if (f == 0.0) continue;
            for (Index k = 0; k < n; ++k) {
                A.at(r, k) -= f * A.at(c, k);
                I.at(r, k) -= f * I.at(c, k);
            }
        }
    }
    return I;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

n4m_status_t read_dense(Context& ctx, const n4m_matrix_view_t& view, const char* name,
                        Matrix& out) {
    if (view.data == nullptr || view.rows <= 0 || view.cols <= 0 ||
        (view.dtype != N4M_DTYPE_F64 && view.dtype != N4M_DTYPE_F32)) {
        ctx.set_errorf("%s must be a non-empty f64 or f32 matrix", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out = Matrix(view.rows, view.cols);
    for (Index i = 0; i < view.rows; ++i) {
        for (Index j = 0; j < view.cols; ++j) {
            const Index off = i * view.row_stride + j * view.col_stride;
            const double v = view.dtype == N4M_DTYPE_F64
                                 ? static_cast<const double*>(view.data)[off]
                                 : static_cast<double>(static_cast<const float*>(view.data)[off]);
            if (!std::isfinite(v)) {
                ctx.set_errorf("%s contains NaN or Inf", name);
                return N4M_ERR_INVALID_ARGUMENT;
            }
            out.at(i, j) = v;
        }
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
    Matrix R(p, ncomp), P(p, ncomp), tQ(ncomp, q);
    out.loading_weights = Matrix(p, ncomp);
    out.scores = Matrix(n, ncomp);
    Matrix XtY(p, q);
    for (Index j = 0; j < p; ++j) {
        for (Index r = 0; r < q; ++r) {
            double s = 0.0;
            for (Index i = 0; i < n; ++i) s += X.at(i, j) * Y.at(i, r);
            XtY.at(j, r) = s;
        }
    }
    std::vector<double> w(sz(p)), rv(sz(p)), t(sz(n)), pa(sz(p)), qa(sz(q));
    for (Index a = 0; a < ncomp; ++a) {
        if (q == 1) {
            double ss = 0.0;
            for (Index j = 0; j < p; ++j) ss += XtY.at(j, 0) * XtY.at(j, 0);
            const double nrm = std::sqrt(ss);
            for (Index j = 0; j < p; ++j) w[sz(j)] = XtY.at(j, 0) / nrm;
        } else if (q < p) {
            Matrix S(q, q);
            for (Index r1 = 0; r1 < q; ++r1) {
                for (Index r2 = 0; r2 < q; ++r2) {
                    double s = 0.0;
                    for (Index j = 0; j < p; ++j) s += XtY.at(j, r1) * XtY.at(j, r2);
                    S.at(r1, r2) = s;
                }
            }
            const std::vector<double> e = dominant_eigenvector(S);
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
        rv = w;
        for (Index k = 0; k < a; ++k) {
            double pw = 0.0;
            for (Index j = 0; j < p; ++j) pw += P.at(j, k) * w[sz(j)];
            for (Index j = 0; j < p; ++j) rv[sz(j)] -= pw * R.at(j, k);
        }
        double tsq = 0.0;
        for (Index i = 0; i < n; ++i) {
            double s = 0.0;
            for (Index j = 0; j < p; ++j) s += X.at(i, j) * rv[sz(j)];
            t[sz(i)] = s;
            tsq += s * s;
        }
        for (Index j = 0; j < p; ++j) {
            double s = 0.0;
            for (Index i = 0; i < n; ++i) s += X.at(i, j) * t[sz(i)];
            pa[sz(j)] = s / tsq;
        }
        for (Index r = 0; r < q; ++r) {
            double s = 0.0;
            for (Index j = 0; j < p; ++j) s += XtY.at(j, r) * rv[sz(j)];
            qa[sz(r)] = s / tsq;
        }
        for (Index j = 0; j < p; ++j) {
            for (Index r = 0; r < q; ++r) XtY.at(j, r) -= (tsq * pa[sz(j)]) * qa[sz(r)];
        }
        for (Index j = 0; j < p; ++j) {
            R.at(j, a) = rv[sz(j)];
            P.at(j, a) = pa[sz(j)];
            out.loading_weights.at(j, a) = w[sz(j)];
        }
        for (Index r = 0; r < q; ++r) tQ.at(a, r) = qa[sz(r)];
        for (Index i = 0; i < n; ++i) out.scores.at(i, a) = t[sz(i)];
        Matrix B(p, q);
        for (Index j = 0; j < p; ++j) {
            for (Index r = 0; r < q; ++r) {
                double s = 0.0;
                for (Index k = 0; k <= a; ++k) s += R.at(j, k) * tQ.at(k, r);
                B.at(j, r) = s;
            }
        }
        out.coefficients.push_back(std::move(B));
    }
    out.y_loadings = Matrix(q, ncomp);
    for (Index r = 0; r < q; ++r) {
        for (Index a = 0; a < ncomp; ++a) out.y_loadings.at(r, a) = tQ.at(a, r);
    }
    return out;
}

KernelPls simpls1_fit(const Matrix& X, const Matrix& Y, std::int64_t ncomp) {
    KernelPls fit;
    fit.ncomp = ncomp;
    fit.p = X.cols;
    fit.q = 1;
    fit.x_means.resize(sz(X.cols));
    Matrix x = X;
    std::vector<double> y(sz(Y.rows));
    long double y_sum = 0.0;
    for (double value : Y.v) y_sum += value;
    fit.y_means = {static_cast<double>(y_sum / Y.rows)};
    for (Index i = 0; i < Y.rows; ++i) y[sz(i)] = Y.at(i, 0) - fit.y_means[0];

    std::vector<double> covariance(sz(X.cols));
    for (Index j = 0; j < X.cols; ++j) {
        long double sum = 0.0;
        for (Index i = 0; i < X.rows; ++i) sum += X.at(i, j);
        fit.x_means[sz(j)] = static_cast<double>(sum / X.rows);
        sum = 0.0;
        for (Index i = 0; i < X.rows; ++i) {
            x.at(i, j) -= fit.x_means[sz(j)];
            sum += static_cast<long double>(x.at(i, j)) * y[sz(i)];
        }
        covariance[sz(j)] = static_cast<double>(sum);
    }

    auto wide_dot = [](const std::vector<double>& left, const std::vector<double>& right) {
        long double sum = 0.0;
        for (std::size_t i = 0; i < left.size(); ++i) {
            sum += static_cast<long double>(left[i]) * right[i];
        }
        return static_cast<double>(sum);
    };
    std::vector<std::vector<double>> basis;
    Matrix coefficients(X.cols, 1);
    std::vector<double> score(sz(X.rows)), loadings(sz(X.cols));
    for (Index a = 0; a < ncomp; ++a) {
        long double score_sum = 0.0;
        for (Index i = 0; i < X.rows; ++i) {
            long double sum = 0.0;
            for (Index j = 0; j < X.cols; ++j) {
                sum += static_cast<long double>(x.at(i, j)) * covariance[sz(j)];
            }
            score[sz(i)] = static_cast<double>(sum);
            score_sum += score[sz(i)];
        }
        score_sum /= X.rows;
        for (double& value : score) value -= static_cast<double>(score_sum);
        const double norm = std::sqrt(wide_dot(score, score));
        if (!(norm > 0.0) || !std::isfinite(norm)) break;
        for (double& value : score) value /= norm;
        for (Index j = 0; j < X.cols; ++j) {
            long double sum = 0.0;
            for (Index i = 0; i < X.rows; ++i) {
                sum += static_cast<long double>(x.at(i, j)) * score[sz(i)];
            }
            loadings[sz(j)] = static_cast<double>(sum);
        }
        std::vector<double> projection;
        projection.reserve(basis.size());
        for (const auto& v : basis) projection.push_back(wide_dot(v, loadings));
        auto direction = loadings;
        for (Index j = 0; j < X.cols; ++j) {
            long double sum = 0.0;
            for (std::size_t b = 0; b < basis.size(); ++b) {
                sum += static_cast<long double>(basis[b][sz(j)]) * projection[b];
            }
            direction[sz(j)] -= static_cast<double>(sum);
        }
        const double direction_norm = std::sqrt(wide_dot(direction, direction));
        if (!(direction_norm > 0.0)) break;
        for (double& value : direction) value /= direction_norm;
        const double cross = wide_dot(direction, covariance);
        const double loading_y = wide_dot(y, score);
        for (Index j = 0; j < X.cols; ++j) {
            coefficients.at(j, 0) += (covariance[sz(j)] / norm) * loading_y;
            covariance[sz(j)] -= direction[sz(j)] * cross;
        }
        basis.push_back(std::move(direction));
        fit.coefficients.push_back(coefficients);
    }
    // Unresolved trailing components retain the last resolved prediction.
    fit.coefficients.resize(sz(ncomp), coefficients);
    return fit;
}

Matrix kernelpls_predict(const KernelPls& fit, const Matrix& X, std::int64_t a) {
    const Matrix& B = fit.coefficients[sz(a - 1)];
    Matrix out(X.rows, fit.q);
    for (Index i = 0; i < X.rows; ++i) {
        for (Index r = 0; r < fit.q; ++r) {
            double s = 0.0;
            for (Index j = 0; j < fit.p; ++j) s += (X.at(i, j) - fit.x_means[sz(j)]) * B.at(j, r);
            out.at(i, r) = s + fit.y_means[sz(r)];
        }
    }
    return out;
}

MvrCv mvr_cv(const Matrix& X, const Matrix& Y, std::int64_t ncomp,
             const std::vector<std::vector<std::int64_t>>& segments, bool adjust,
             KernelPls (*fit_model)(const Matrix&, const Matrix&, std::int64_t)) {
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
            fit_model(select_rows(X, train), select_rows(Y, train), out.ncomp);
        const Matrix Xtest = adjust ? Matrix{} : select_rows(X, seg);
        for (Index a = 1; a <= out.ncomp; ++a) {
            const Matrix pr = kernelpls_predict(fit, adjust ? X : Xtest, a);
            for (std::size_t k = 0; k < seg.size(); ++k) {
                for (Index r = 0; r < q; ++r) {
                    pred_all.at(seg[k], (a - 1) * q + r) =
                        pr.at(adjust ? seg[k] : static_cast<Index>(k), r);
                }
            }
            if (adjust) {
                for (Index r = 0; r < q; ++r) {
                    double squared_error = 0.0;
                    for (Index i = 0; i < n; ++i) {
                        const double error = pr.at(i, r) - Y.at(i, r);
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
        const auto fit = fit_model(X, Y, out.ncomp);
        const auto rows = static_cast<double>(n);
        out.adjusted_msep = Matrix(q, out.ncomp);
        for (Index a = 0; a < out.ncomp; ++a) {
            const Matrix fitted = kernelpls_predict(fit, X, a + 1);
            for (Index r = 0; r < q; ++r) {
                double train_error = 0.0;
                for (Index i = 0; i < n; ++i) {
                    const double error = fitted.at(i, r) - Y.at(i, r);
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

std::vector<double> plsvarsel_vip(const KernelPls& fit, std::int64_t opt_comp) {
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
    return best;
}

// ---- libPLS ----------------------------------------------------------------

namespace {

struct Pretreated {
    Matrix X;
    std::vector<double> para1, para2;
};

Pretreated pretreat(const Matrix& X, Pretreat method) {
    Pretreated out;
    out.X = X;
    const Index n = X.rows, p = X.cols;
    out.para1 = column_means(X);
    out.para2.assign(sz(p), 1.0);
    if (method == Pretreat::autoscaling) {
        for (Index j = 0; j < p; ++j) {
            double s = 0.0;
            for (Index i = 0; i < n; ++i) {
                const double d = X.at(i, j) - out.para1[sz(j)];
                s += d * d;
            }
            out.para2[sz(j)] = std::sqrt(s / static_cast<double>(n - 1));
        }
    }
    for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < p; ++j) {
            out.X.at(i, j) = (X.at(i, j) - out.para1[sz(j)]) / out.para2[sz(j)];
        }
    }
    return out;
}

double norm2(const std::vector<double>& v) { return std::sqrt(dot(v, v)); }

// plsnipals(X, y, A) for one response: Wstar (p x A) and Q (A).
struct Nipals {
    Matrix wstar;
    std::vector<double> q;
};

Nipals plsnipals(Matrix X, std::vector<double> y, Index A) {
    const Index n = X.rows, p = X.cols;
    Matrix W(p, A), P(p, A);
    std::vector<double> Q(sz(A), 0.0);
    std::vector<double> w(sz(p)), t(sz(n)), u, u1(sz(n)), pv(sz(p));
    for (Index a = 0; a < A; ++a) {
        u = y;
        double error = 1.0, q = 0.0;
        int niter = 0;
        while (error > 1e-8 && niter < 1000) {
            const double uu = dot(u, u);
            for (Index j = 0; j < p; ++j) {
                double s = 0.0;
                for (Index i = 0; i < n; ++i) s += X.at(i, j) * u[sz(i)];
                w[sz(j)] = s / uu;
            }
            const double nw = norm2(w);
            for (double& v : w) v /= nw;
            for (Index i = 0; i < n; ++i) {
                double s = 0.0;
                for (Index j = 0; j < p; ++j) s += X.at(i, j) * w[sz(j)];
                t[sz(i)] = s;
            }
            const double tt = dot(t, t);
            q = dot(y, t) / tt;
            for (Index i = 0; i < n; ++i) u1[sz(i)] = y[sz(i)] * q / (q * q);
            std::vector<double> diff(sz(n));
            for (Index i = 0; i < n; ++i) diff[sz(i)] = u1[sz(i)] - u[sz(i)];
            error = norm2(diff) / norm2(u);
            u = u1;
            ++niter;
        }
        const double tt = dot(t, t);
        for (Index j = 0; j < p; ++j) {
            double s = 0.0;
            for (Index i = 0; i < n; ++i) s += X.at(i, j) * t[sz(i)];
            pv[sz(j)] = s / tt;
        }
        for (Index i = 0; i < n; ++i) {
            for (Index j = 0; j < p; ++j) X.at(i, j) -= t[sz(i)] * pv[sz(j)];
            y[sz(i)] -= t[sz(i)] * q;
        }
        for (Index j = 0; j < p; ++j) {
            W.at(j, a) = w[sz(j)];
            P.at(j, a) = pv[sz(j)];
        }
        Q[sz(a)] = q;
    }
    Matrix PW(A, A);
    for (Index a = 0; a < A; ++a) {
        for (Index b = 0; b < A; ++b) {
            double s = 0.0;
            for (Index j = 0; j < p; ++j) s += P.at(j, a) * W.at(j, b);
            PW.at(a, b) = s;
        }
    }
    const Matrix inv = inverse(PW);
    Nipals out;
    out.wstar = Matrix(p, A);
    for (Index j = 0; j < p; ++j) {
        for (Index b = 0; b < A; ++b) {
            double s = 0.0;
            for (Index a = 0; a < A; ++a) s += W.at(j, a) * inv.at(a, b);
            out.wstar.at(j, b) = s;
        }
    }
    out.q = std::move(Q);
    return out;
}

// [C; ypara1 - xpara1 C] with C = ypara2 Wstar(:, 1:j) Q(1:j) ./ xpara2'.
std::vector<double> original_coefficients(const Nipals& m, const Pretreated& xs, double ymean,
                                          Index j) {
    const Index p = m.wstar.rows;
    std::vector<double> coef(sz(p + 1), 0.0);
    double icpt = 0.0;
    for (Index k = 0; k < p; ++k) {
        double b = 0.0;
        for (Index a = 0; a < j; ++a) b += m.wstar.at(k, a) * m.q[sz(a)];
        const double c = 1.0 * b / xs.para2[sz(k)];
        coef[sz(k)] = c;
        icpt += xs.para1[sz(k)] * c;
    }
    coef[sz(p)] = ymean - icpt;
    return coef;
}

double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

}  // namespace

LibPls libpls_fit(const Matrix& X, const std::vector<double>& y, std::int64_t A,
                  Pretreat method) {
    const Index n = X.rows, p = X.cols;
    LibPls out;
    out.ncomp = std::min({n, p, A});
    const Pretreated xs = pretreat(X, method);
    const double ymean = mean_of(y);
    std::vector<double> ys(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) ys[i] = y[i] - ymean;
    const Nipals m = plsnipals(xs.X, ys, out.ncomp);
    out.regcoef_pretreat.assign(sz(p), 0.0);
    for (Index k = 0; k < p; ++k) {
        double b = 0.0;
        for (Index a = 0; a < out.ncomp; ++a) b += m.wstar.at(k, a) * m.q[sz(a)];
        out.regcoef_pretreat[sz(k)] = b;
    }
    out.regcoef_original = original_coefficients(m, xs, ymean, out.ncomp);
    return out;
}

LibPlsCv libpls_cv(const Matrix& Xin, const std::vector<double>& yin, std::int64_t A,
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
    const Matrix X = select_rows(Xin, index);
    std::vector<double> y(sz(m));
    for (Index i = 0; i < m; ++i) y[sz(i)] = yin[sz(index[sz(i)])];
    LibPlsCv out;
    out.ncomp = std::min({m, p, A});
    const Index ncomp = out.ncomp;
    Matrix yr(m, ncomp);
    for (Index g = 0; g < K; ++g) {
        std::vector<Index> cal, test;
        for (Index i = 0; i < m; ++i) (i % K == g ? test : cal).push_back(i);
        const Matrix Xcal = select_rows(X, cal);
        std::vector<double> ycal(cal.size());
        for (std::size_t i = 0; i < cal.size(); ++i) ycal[i] = y[sz(cal[i])];
        const Pretreated xs = pretreat(Xcal, method);
        const double ymean = mean_of(ycal);
        std::vector<double> ys(ycal.size());
        for (std::size_t i = 0; i < ycal.size(); ++i) ys[i] = ycal[i] - ymean;
        const Nipals nm = plsnipals(xs.X, ys, ncomp);
        for (Index j = 1; j <= ncomp; ++j) {
            const std::vector<double> coef = original_coefficients(nm, xs, ymean, j);
            for (Index t : test) {
                double s = 0.0;
                for (Index k = 0; k < p; ++k) s += X.at(t, k) * coef[sz(k)];
                yr.at(t, j - 1) = s + coef[sz(p)];
            }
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
    const Index idx = which_min(out.rmsecv);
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
