// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// SCARS, stability competitive adaptive reweighted sampling (Zheng et al.,
// Chemometr. Intell. Lab. Syst. 112 (2012) 48-54). No implementation was
// published; this is a paper-derived algorithm written as a sibling of
// libPLS 1.95 carspls so that every shared piece is exactly libPLS:
//
//   A = min(m, p, A); n_sam = floor(m sample_ratio); b = log(1 / (2 / p)) /
//   (N - 1), a = exp(b) (the CARS constants a = (p/2)^(1/(N-1)), k = b);
//   Vsel = all variables. For loop i = 1..N:
//     M Monte Carlo draws: perm = randperm(m), calibration rows
//     perm(1:n_sam); B(s, Vsel) = libPLS pls(X(cal, Vsel), y(cal), A,
//     method) regression vector on the original scale;
//     stability c_j = |mean_s B(s, j)| / std_s(B(s, j)) (std with M - 1) for
//     j in Vsel, 0 elsewhere;
//     enforced wavelength selection: r_i = a exp(-b i), K = round(p r_i);
//     the variables outside the K largest c (stable descending order) get
//     weight 0;
//     adaptive reweighted sampling: Vsel = unique(randsample(p, p, true, c))
//     (Octave statistics randsample); Vsel is the subset of loop i.
//   Each loop's subset is cross-validated with libPLS plscv (fold, method,
//   order) and scored by its minimum RMSECV (lv_rule minimum) or the libPLS
//   one-standard-deviation choice; the selection is the subset of the first
//   minimum over the loops.
//
// Choices the paper leaves open (documented, chosen):
//   - schedule index: the paper/CARS formula r_i = a e^(-k i), i = 1..N, so
//     r_1 = 1 and r_N = 2/p (libPLS carspls uses i + 1, a one-step shift);
//   - the recorded subset of loop i is the ARS output of loop i (the paper
//     describes enforced selection and ARS, then RMSECV of each subset), so
//     the full set is not a candidate and the last subset follows r_N;
//   - coefficients on the original scale (as carspls; with centering they
//     equal the pretreated ones), y always centred (libPLS pls);
//   - n_sam = floor(m sample_ratio), as libPLS carspls/mcuvepls;
//   - all M fits of a loop use the same A; the CV phase runs after the loops
//     (so random CV permutations, order 1, follow the loop draws);
//   - ties in stability keep the lower variable index first (stable sort).
// Defaults: n_loops N = 50 (paper value unknown; libPLS carspls num = 50),
// n_monte_carlo M = 100 (Lin et al., J. Chemometrics 29 (2015) 87, "the
// number of MCS per loop was set to 100"), sample_ratio = 0.7 (Zhang et al.,
// Agronomy 12 (2022) 638, "MCS sampling ratio r = 0.7"; Lin et al. used
// 36 of 60, 0.6), n_components A = 2, n_folds = 5, pretreatment center,
// one_sd_rule (selectLV = 1) and order 0 are the libPLS carspls defaults
// (paper values unknown).

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

struct ScarsParams {
    std::int32_t n_components{2};                             // A
    std::int32_t n_folds{5};                                  // CV folds
    selpls::Pretreat pretreatment{selpls::Pretreat::center};  // X pretreatment
    std::int32_t n_loops{50};                                 // N
    std::int32_t n_monte_carlo{100};                          // M
    double sample_ratio{0.7};                                 // n_sam / m
    bool one_sd_rule{true};                                   // lv_rule: 1SD or minimum
    std::int32_t order{0};  // cv_order: 0 sorted by y, 1 random, 2 original
};

// One response. Outputs: selected_indices (0-based ascending),
// stability_by_loop (N x p), subset_mask_by_loop (N x p),
// n_variables_by_loop, rmsecv_by_loop, n_components_by_loop, ratio_by_loop
// (1 x N), best_loop (0-based), best_rmsecv, n_samples, n_components,
// n_loops, n_features.
// Random calls, in order: per loop, M permutation(m) (randperm(m)) then one
// choices(p, p, stability) (randsample(p, p, true, w)); then, for order 1,
// one permutation(m) per loop for plscv.
[[nodiscard]] n4m_status_t select_by_scars(Context& ctx, const n4m_matrix_view_t& X,
                                           const n4m_matrix_view_t& Y, const ScarsParams& params,
                                           DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
