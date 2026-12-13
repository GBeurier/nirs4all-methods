// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// PLS primitives of the published variable-selection implementations that
// the Methods selectors follow:
//   - R pls 2.8: kernelpls.fit (centred X and Y; the default plsr algorithm),
//     the mvrCv cross-validation over explicit segments, cvsegments of the
//     "random" type from a permutation, and the plsVarSel 0.10 VIP;
//   - libPLS 1.95 (Li et al.): pretreat ("center" / "autoscaling"),
//     plsnipals, pls (regression vector on the pretreated and original
//     scales) and plscv (K-fold CV with the libPLS fold assignment).
// Matrices are dense, row-major. Every routine is internal; the callers
// validate shapes and finiteness at their API boundary.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"

namespace n4m::core::selpls {

struct Matrix {
    std::int64_t rows{0};
    std::int64_t cols{0};
    std::vector<double> v;  // row-major

    Matrix() = default;
    Matrix(std::int64_t r, std::int64_t c) : rows(r), cols(c), v(static_cast<std::size_t>(r * c), 0.0) {}
    double& at(std::int64_t i, std::int64_t j) { return v[static_cast<std::size_t>(i * cols + j)]; }
    double at(std::int64_t i, std::int64_t j) const {
        return v[static_cast<std::size_t>(i * cols + j)];
    }
};

// Dense copy of a finite F64/F32 view with at least one row and column;
// N4M_ERR_INVALID_ARGUMENT (naming `name`) otherwise.
n4m_status_t read_dense(Context& ctx, const n4m_matrix_view_t& view, const char* name,
                        Matrix& out);

Matrix select_columns(const Matrix& X, const std::vector<std::int64_t>& columns);
Matrix select_rows(const Matrix& X, const std::vector<std::int64_t>& rows);

// ---- R pls -----------------------------------------------------------------

// pls::kernelpls.fit(X, Y, ncomp, center = TRUE).
struct KernelPls {
    std::int64_t ncomp{0};
    std::int64_t p{0};
    std::int64_t q{0};
    // coefficients[a] is p x q (row-major) for a + 1 components.
    std::vector<Matrix> coefficients;
    Matrix loading_weights;  // W, p x ncomp
    Matrix scores;           // T, n x ncomp
    Matrix y_loadings;       // q x ncomp
    std::vector<double> x_means;
    std::vector<double> y_means;
};
KernelPls kernelpls_fit(const Matrix& X, const Matrix& Y, std::int64_t ncomp);

// Coefficient prefixes of centred, single-response SIMPLS using the
// one-pass loading projection and score centering used by R pls.
KernelPls simpls1_fit(const Matrix& X, const Matrix& Y, std::int64_t ncomp);

// Predictions (rows x q) of a fit with `a` components (1-based).
Matrix kernelpls_predict(const KernelPls& fit, const Matrix& X, std::int64_t a);

// pls mvrCv over explicit 0-based segments: ncomp is reduced to
// min(ncomp, n - max segment length - 1); press is q x ncomp_used.
struct MvrCv {
    std::int64_t ncomp{0};
    Matrix press;
    Matrix adjusted_msep;
};
MvrCv mvr_cv(const Matrix& X, const Matrix& Y, std::int64_t ncomp,
             const std::vector<std::vector<std::int64_t>>& segments,
             bool adjust = false,
             KernelPls (*fit_model)(const Matrix&, const Matrix&, std::int64_t) = kernelpls_fit);

// pls::cvsegments(N, k, type = "random") with the permutation `perm`
// (0-based) returned by its sample(1:N) call.
std::vector<std::vector<std::int64_t>> random_segments(std::int64_t n, std::int64_t k,
                                                       const std::vector<std::int64_t>& perm);
// Leave-one-out segments.
std::vector<std::vector<std::int64_t>> loo_segments(std::int64_t n);

// plsVarSel::VIP(fit, opt.comp) (Wold VIP on the loading weights).
std::vector<double> plsvarsel_vip(const KernelPls& fit, std::int64_t opt_comp);

// Index of the first minimum (0-based); -1 for an empty vector.
std::int64_t which_min(const std::vector<double>& values);

// ---- libPLS 1.95 ---------------------------------------------------------

enum class Pretreat { center, autoscaling };

// libPLS pls(X, y, A, method): A is reduced to min(n, p, A).
struct LibPls {
    std::int64_t ncomp{0};
    std::vector<double> regcoef_pretreat;  // B on the pretreated scale (p)
    std::vector<double> regcoef_original;  // p coefficients + intercept, A components
};
LibPls libpls_fit(const Matrix& X, const std::vector<double>& y, std::int64_t A, Pretreat method);

// libPLS plscv(X, y, A, K, method, 0, order) for order 0 (rows sorted by
// y) or 2 (original order); order 1 passes the randperm(n) permutation
// (0-based) in `perm`.
struct LibPlsCv {
    std::int64_t ncomp{0};
    std::vector<double> rmsecv;  // per number of components 1..ncomp
    double rmsecv_min{0.0};
    std::int64_t opt_lv{0};      // 1-based
    double rmsecv_min_1sd{0.0};
    std::int64_t opt_lv_1sd{0};  // 1-based
};
LibPlsCv libpls_cv(const Matrix& X, const std::vector<double>& y, std::int64_t A, std::int64_t K,
                   Pretreat method, int order, const std::vector<std::int64_t>& perm);

}  // namespace n4m::core::selpls
