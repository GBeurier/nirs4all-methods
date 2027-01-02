// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/segment_pls.hpp"

#include "core/common/dense.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace n4m::core::segment_pls {

namespace {

using Vec = std::vector<double>;

double norm(const Vec& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

Vec column(const Matrix& M, std::int64_t j) {
    Vec out(static_cast<std::size_t>(M.rows));
    for (std::int64_t i = 0; i < M.rows; ++i) out[static_cast<std::size_t>(i)] = M.at(i, j);
    return out;
}

// M' v (cols) and M v (rows).
Vec tmul(const Matrix& M, const Vec& v) {
    Vec out(static_cast<std::size_t>(M.cols), 0.0);
    n4m_multiply_transposed_vector(M.v.data(), M.rows, M.cols, M.cols, v.data(), out.data());
    return out;
}

Vec mul(const Matrix& M, const Vec& v) {
    Vec out(static_cast<std::size_t>(M.rows), 0.0);
    n4m_multiply_vector(M.v.data(), M.rows, M.cols, M.cols, v.data(), out.data());
    return out;
}

void scale(Vec& v, double f) {
    for (double& x : v) x *= f;
}

// sub_pls: weights, loadings, Y loadings and inner coefficients per component.
struct Fit {
    std::vector<Vec> W, P, Q;
    Vec bsco;
};

Fit sub_pls(Matrix X, Matrix Y, std::int64_t lv) {
    Fit fit;
    const std::int64_t q = Y.cols;
    for (std::int64_t a = 0; a < lv; ++a) {
        // plsonecomp
        Vec u;
        if (q == 1) {
            u = column(Y, 0);
        } else {
            std::int64_t yi = 0;
            double ymax = -1.0;
            for (std::int64_t j = 0; j < q; ++j) {
                double ss = 0.0;
                for (std::int64_t i = 0; i < Y.rows; ++i) ss += Y.at(i, j) * Y.at(i, j);
                if (ss > ymax) {
                    ymax = ss;
                    yi = j;
                }
            }
            u = column(Y, yi);
        }
        Vec t_old = column(X, 0);
        Vec w, t, qv;
        double t_difference = 100.0;
        int it_count = 1;
        while (t_difference > 1e-10) {
            ++it_count;
            w = tmul(X, u);
            scale(w, 1.0 / norm(w));
            t = mul(X, w);
            if (q == 1) {
                qv = Vec{1.0};
                break;
            }
            qv = tmul(Y, t);
            scale(qv, 1.0 / norm(qv));
            u = mul(Y, qv);
            Vec d(t.size());
            for (std::size_t i = 0; i < t.size(); ++i) d[i] = t_old[i] - t[i];
            t_difference = norm(d);
            t_old = t;
            if (it_count >= 1000) break;
        }
        Vec p = tmul(X, t);
        scale(p, 1.0 / dot(t, t));
        const double p_norm = norm(p);
        scale(t, p_norm);
        scale(w, p_norm);
        scale(p, 1.0 / p_norm);
        const double b = dot(u, t) / dot(t, t);
        for (std::int64_t i = 0; i < X.rows; ++i) {
            const double ti = t[static_cast<std::size_t>(i)];
            for (std::int64_t j = 0; j < X.cols; ++j) X.at(i, j) -= ti * p[static_cast<std::size_t>(j)];
            for (std::int64_t j = 0; j < q; ++j) Y.at(i, j) -= b * ti * qv[static_cast<std::size_t>(j)];
        }
        fit.W.push_back(std::move(w));
        fit.P.push_back(std::move(p));
        fit.Q.push_back(std::move(qv));
        fit.bsco.push_back(b);
    }
    return fit;
}

}  // namespace

std::vector<double> pls_val_rmse(const Matrix& X, const Matrix& Y, std::int64_t lv,
                                 const std::vector<std::vector<std::int64_t>>& segments, bool scale_x) {
    const std::int64_t n = X.rows;
    const std::int64_t m = X.cols;
    const std::int64_t q = Y.cols;
    // pred[a] is n x q for a = 0..lv components.
    std::vector<Matrix> pred(static_cast<std::size_t>(lv + 1), Matrix(n, q));
    std::vector<char> in_test(static_cast<std::size_t>(n));
    for (const auto& test : segments) {
        std::fill(in_test.begin(), in_test.end(), char{0});
        for (std::int64_t r : test) in_test[static_cast<std::size_t>(r)] = 1;
        std::vector<std::int64_t> cal;
        for (std::int64_t r = 0; r < n; ++r) {
            if (!in_test[static_cast<std::size_t>(r)]) cal.push_back(r);
        }
        Matrix Xs = selpls::select_rows(X, cal);
        Matrix Ys = selpls::training_response(Y, cal);
        const auto nc = static_cast<double>(cal.size());
        Vec mx(static_cast<std::size_t>(m), 0.0), my(static_cast<std::size_t>(q), 0.0),
            sy(static_cast<std::size_t>(q), 0.0);
        const auto width = static_cast<std::size_t>(m);
        for (std::size_t at = 0; at < Xs.v.size(); at += width) {
            for (std::size_t j = 0; j < width; ++j) mx[j] += Xs.v[at + j];
        }
        for (double& mean : mx) mean /= nc;
        for (std::size_t at = 0; at < Xs.v.size(); at += width) {
            for (std::size_t j = 0; j < width; ++j) Xs.v[at + j] -= mx[j];
        }
        for (std::int64_t j = 0; j < q; ++j) {
            double s = 0.0;
            for (std::int64_t i = 0; i < Ys.rows; ++i) s += Ys.at(i, j);
            const double mean = s / nc;
            double ss = 0.0;
            for (std::int64_t i = 0; i < Ys.rows; ++i) {
                const double d = Ys.at(i, j) - mean;
                ss += d * d;
            }
            const double sd = std::sqrt(ss / (nc - 1.0));
            my[static_cast<std::size_t>(j)] = mean;
            sy[static_cast<std::size_t>(j)] = sd;
            for (std::int64_t i = 0; i < Ys.rows; ++i) Ys.at(i, j) = (Ys.at(i, j) - mean) / sd;
        }

        Matrix Xp = selpls::select_rows(X, test);
        for (std::int64_t i = 0; i < Xp.rows; ++i) {
            for (std::int64_t j = 0; j < m; ++j) Xp.at(i, j) -= mx[static_cast<std::size_t>(j)];
        }
        if (scale_x) {
            for (std::int64_t j = 0; j < m; ++j) {
                double ss = 0;
                for (std::int64_t i = 0; i < Xs.rows; ++i) ss += Xs.at(i, j) * Xs.at(i, j);
                const double sd = ss > 0 ? std::sqrt(ss / (nc - 1)) : 1.0;
                for (std::int64_t i = 0; i < Xs.rows; ++i) Xs.at(i, j) /= sd;
                for (std::int64_t i = 0; i < Xp.rows; ++i) Xp.at(i, j) /= sd;
            }
        }
        const Fit fit = sub_pls(std::move(Xs), std::move(Ys), lv);
        Matrix acc(Xp.rows, q);
        for (std::int64_t i = 0; i < Xp.rows; ++i) {
            for (std::int64_t j = 0; j < q; ++j) pred[0].at(test[static_cast<std::size_t>(i)], j) = my[static_cast<std::size_t>(j)];
        }
        for (std::int64_t a = 0; a < lv; ++a) {
            const Vec& w = fit.W[static_cast<std::size_t>(a)];
            const Vec& p = fit.P[static_cast<std::size_t>(a)];
            const Vec& qv = fit.Q[static_cast<std::size_t>(a)];
            const double b = fit.bsco[static_cast<std::size_t>(a)];
            const Vec t_hat = mul(Xp, w);
            for (std::int64_t i = 0; i < Xp.rows; ++i) {
                const double ti = t_hat[static_cast<std::size_t>(i)];
                for (std::int64_t j = 0; j < m; ++j) Xp.at(i, j) -= ti * p[static_cast<std::size_t>(j)];
                for (std::int64_t j = 0; j < q; ++j) {
                    acc.at(i, j) += b * ti * qv[static_cast<std::size_t>(j)];
                    pred[static_cast<std::size_t>(a + 1)].at(test[static_cast<std::size_t>(i)], j) =
                        acc.at(i, j) * sy[static_cast<std::size_t>(j)] + my[static_cast<std::size_t>(j)];
                }
            }
        }
    }
    std::vector<double> rmse(static_cast<std::size_t>(lv + 1));
    for (std::int64_t a = 0; a <= lv; ++a) {
        double s = 0.0;
        for (std::int64_t j = 0; j < q; ++j) {
            for (std::int64_t i = 0; i < n; ++i) {
                const double d = pred[static_cast<std::size_t>(a)].at(i, j) - Y.at(i, j);
                s += d * d;
            }
        }
        rmse[static_cast<std::size_t>(a)] = std::sqrt(s / static_cast<double>(n * q));
    }
    return rmse;
}

FirstMinimum first_local_minimum(const std::vector<double>& rmse) {
    const auto lv = static_cast<std::int64_t>(rmse.size()) - 1;
    for (std::int64_t a = 1; a < lv; ++a) {
        if (rmse[static_cast<std::size_t>(a + 1)] - rmse[static_cast<std::size_t>(a)] > 0.0) {
            return {a, rmse[static_cast<std::size_t>(a)]};
        }
    }
    return {lv, rmse[static_cast<std::size_t>(lv)]};
}

std::vector<std::int64_t> equal_intervals(std::int64_t m, std::int32_t k) {
    std::vector<std::int64_t> out;
    const std::int64_t size = m / k;
    const std::int64_t extra = m % k;
    std::int64_t start = 0;
    for (std::int64_t i = 0; i < k; ++i) {
        const std::int64_t length = size + (i < extra ? 1 : 0);
        out.push_back(start);
        out.push_back(length);
        start += length;
    }
    return out;
}

n4m_status_t plan_segments(Context& ctx, const ValidationPlan& plan, std::int64_t n,
                           std::vector<std::vector<std::int64_t>>& out) {
    out.clear();
    std::vector<int> seen(static_cast<std::size_t>(n), 0);
    for (const auto& fold : plan.folds) {
        for (std::int64_t r : fold.test_indices) {
            if (r < 0 || r >= n || seen[static_cast<std::size_t>(r)]++ != 0) {
                ctx.set_error("the validation folds must test every row exactly once");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        out.push_back(fold.test_indices);
    }
    for (int s : seen) {
        if (s != 1) {
            ctx.set_error("the validation folds must test every row exactly once");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

std::vector<std::int64_t> interval_columns(const std::vector<std::int64_t>& intervals,
                                           const std::vector<std::int64_t>& active) {
    std::vector<std::int64_t> columns;
    for (std::int64_t i : active) {
        const std::int64_t start = intervals[static_cast<std::size_t>(2 * i)];
        const std::int64_t length = intervals[static_cast<std::size_t>(2 * i + 1)];
        for (std::int64_t c = start; c < start + length; ++c) columns.push_back(c);
    }
    return columns;
}

}  // namespace n4m::core::segment_pls
