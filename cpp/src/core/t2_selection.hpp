// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Hotelling T2-PLS variable selection (Mehmood 2016) as implemented by R
// plsVarSel 0.10 T2_pls, on a calibration/test split of the rows.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

// Upper (1 - alpha) quantile of Beta(a, b), a, b >= 1/2, alpha in (0, 1):
// the x with P(X > x) = alpha. The small tail (upper for alpha <= 1/2, lower
// otherwise) is inverted in logarithms on the odds x / (1 - x), by bisection
// on the normal doubles, so neither tail is lost to a complement close to 1;
// relative accuracy of x about 1e-14 (continued fraction and Lanczos ln B;
// shared with the Hotelling T2 UCL, core/common/beta_quantile.h).
// A quantile below DBL_MIN / (1 + DBL_MIN) is returned as about DBL_MIN.
// False when the continued fraction did not converge.
[[nodiscard]] bool t2_beta_upper_quantile(double alpha, double a, double b, double& out) noexcept;

// R round(x, 2) (R >= 4.0.0 algorithm: the closer of the two candidates
// floor(100 x) / 100 and ceil(100 x) / 100, the even one on a tie).
[[nodiscard]] double r_round2(double x) noexcept;

struct T2Params {
    std::int32_t n_components{10};                      // ncomp
    std::vector<double> alpha{0.2, 0.15, 0.1, 0.05, 0.01};  // alpha
    double ratio{0.75};                                 // calibration fraction
};

// The rows are split by one permutation (R sample(n)): its first
// floor(n ratio) rows calibrate (in permutation order), the others, in row
// order, are the test set; then plsVarSel::T2_pls(ytr, Xtr, yts, Xts, ncomp,
// alpha), whose 1 + n_alpha plsr cross-validations each take the random
// 10-segment pls::cvsegments of one permutation of the calibration rows.
[[nodiscard]] n4m_status_t select_by_t2(Context& ctx, const n4m_matrix_view_t& X,
                                        const n4m_matrix_view_t& Y, const T2Params& params,
                                        DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
