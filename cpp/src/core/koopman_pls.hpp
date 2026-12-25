// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Koopman latent-mode PLS: the scores t of a PLS on a feature map psi(x) serve
// as the observables of an extended dynamic mode decomposition (Williams,
// Kevrekidis and Rowley 2015), t(s+1) = F t(s), fitted on pairs of rows one time
// step apart. y is linear in t, so F^h t predicts y h steps later.

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"

namespace n4m::core {

enum class KoopmanMap { Identity = 0, Polynomial = 1, Rbf = 2 };

struct KoopmanPlsOptions {
    std::int64_t n_components{2};
    bool standardize{true};
    KoopmanMap map{KoopmanMap::Identity};
    std::int64_t degree{2};
    bool include_original{true};
    std::int64_t n_random_features{100};
    double gamma{0.0};  // 0: 1 / n_features
    std::uint64_t seed{0};
    std::int64_t horizon{0};
};

struct KoopmanPlsModel {
    std::int64_t n_features{0};
    std::int64_t n_targets{0};
    std::int64_t n_components{0};
    std::int64_t n_mapped{0};  // width of psi(x)
    KoopmanMap map{KoopmanMap::Identity};
    std::int64_t degree{0};
    bool include_original{true};
    std::int64_t horizon{0};

    std::vector<double> x_mean, x_scale;    // p
    std::vector<double> frequencies;        // p x n_mapped (rbf)
    std::vector<double> offsets;            // n_mapped (rbf)
    std::vector<double> z_mean;             // n_mapped
    std::vector<double> rotation;           // n_mapped x r: T = (Z - z_mean) R
    std::vector<double> score_coefficients; // r x q, in the units of y
    std::vector<double> intercept;          // q
    std::vector<double> dynamics;           // r x r: t(s+1) = F t(s); empty without enough pairs
    std::int64_t n_pairs{0};
};

// Width of psi(x) for p input columns; 0 when the options leave no column.
[[nodiscard]] std::int64_t koopman_map_width(KoopmanMap map, std::int64_t p, std::int64_t degree,
                                             bool include_original,
                                             std::int64_t n_random_features) noexcept;

// Pairs (row, next row) of one time step. `series` (n entries) or nullptr: one
// series. `time` (n entries, counted in time steps, any order) or nullptr: the
// rows of a series follow each other in their order.
[[nodiscard]] n4m_status_t koopman_time_pairs(
    Context& ctx, std::int64_t n, const std::int64_t* series, const double* time,
    std::vector<std::pair<std::int64_t, std::int64_t>>& pairs);

[[nodiscard]] n4m_status_t fit_koopman_pls(Context& ctx, const KoopmanPlsOptions& options,
                                           const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                                           const std::int64_t* series, const double* time,
                                           KoopmanPlsModel& model);

// Latent scores of new rows, row-major n x r.
void koopman_pls_scores(const KoopmanPlsModel& model, const n4m_matrix_view_t& X,
                        std::vector<double>& scores);

// Predictions `horizon` time steps after each row, row-major n x q.
void predict_koopman_pls(const KoopmanPlsModel& model, const n4m_matrix_view_t& X,
                         std::vector<double>& out);

}  // namespace n4m::core
