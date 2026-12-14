// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include <memory>

#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/model.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core::mse_cv {

using Index = std::int64_t;
using Indices = std::vector<Index>;
using selpls::Matrix;

struct PlsOptions {
    Index components;
    Index folds;
    bool scale;
};

n4m_status_t read_data(Context&, const n4m_matrix_view_t&, const n4m_matrix_view_t&, Matrix&,
                       Matrix&);
n4m_status_t fit_pls(Context&, const Matrix&, const Matrix&, PlsOptions, std::unique_ptr<Model>&,
                     bool store_scores = false);
n4m_status_t cross_validate(Context&, const Matrix&, const Matrix&, PlsOptions, double& mse);

std::size_t size(Index value);
Indices indices(Index count);
double absolute_coefficient(const Model& model, std::size_t column);
Indices ascending_rank(const std::vector<double>& values);
Indices top(const std::vector<double>& values, Index count, bool partition = false);
Index cardinality(Index requested, Index width);

n4m_status_t spa(Context&, const Matrix&, const Matrix&, const Indices& columns, Index top_k,
                 PlsOptions, MethodResult&, bool first_remaining = false);

n4m_status_t vip_spa(Context&, const Matrix&, const Matrix&, Index top_k, double threshold,
                     PlsOptions, MethodResult&);

struct FrogOptions {
    PlsOptions pls;
    Index iterations;
    Index initial;
    Index top_k;
    Index window_width;
    double variance;
    Index expansion;
    double acceptance;
    bool positional_coefficients;
    bool interval;
    bool package_order = false;
};

// Initial choice; per iteration, Gaussian size, expansion choice when growing,
// and one uniform only for a strictly worse scored proposal.
n4m_status_t frog(Context&, const Matrix&, const Matrix&, FrogOptions, DrawSource&, MethodResult&);

struct CarsOptions {
    PlsOptions pls;
    Index top_k;
    Index cars_runs;
    Index sample_runs;
    double fit_ratio;
};

// Run seeds; each run records calibration choice, weighted distinct choice,
// and weighted replacement choice (including a zero-length replacement call).
n4m_status_t cars(Context&, const Matrix&, const Matrix&, CarsOptions, DrawSource&,
                  MethodResult&);

// One permutation per feature per round of weighted binary mask sampling.
n4m_status_t vissa(Context&, const Matrix&, const Matrix&, PlsOptions, Index top_k,
                   Index n_submodels, double ratio, Index max_iter, DrawSource&, MethodResult&, bool partition = false);

}  // namespace n4m::core::mse_cv
