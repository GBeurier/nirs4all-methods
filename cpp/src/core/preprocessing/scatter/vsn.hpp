// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include <vector>

#include "core/common/draws.hpp"
#include "n4m/transform/scatter.h"

namespace n4m::core {

enum class Normalization { spectral, matrix_reduction, sampled_pair, sampled_pair_integer };

struct VsnConfig {
    int q;
    int pairs;
    int iterations;
    double tolerance;
    double power;
    int correction;
    std::int32_t consensus_threshold;
    std::int32_t empty_consensus;
    std::int32_t polynomial_correction;
    std::uint64_t seed;
    std::vector<double> reference;
    Normalization normalization = Normalization::spectral;
    bool prompted = false;
};

struct VsnState {
    int q = 0;
    int pairs = 0;
    int iterations = 0;
    double tolerance = 0;
    double power = 1;
    int correction = N4M_VSN_CORRECTION_AUTO;
    std::vector<double> raw_weights;
    std::vector<double> effective_weights;
    std::vector<double> reference;
    Normalization normalization = Normalization::spectral;

    bool scalar_weight() const {
        return normalization == Normalization::matrix_reduction && pairs == 1;
    }
    bool sampled_pair() const {
        return normalization == Normalization::sampled_pair ||
               normalization == Normalization::sampled_pair_integer;
    }

    // Derived correction state (reconstructed from frequencies and reference).
    std::vector<double> probabilities;
    std::vector<double> basis;
    std::vector<double> coefficients;
    double weight_sum = 0;
};

n4m_status_t validate_vsn_config(const VsnConfig& config);
n4m_status_t prepare_vsn_correction(VsnState& state);
n4m_status_t fit_vsn(
    Context& ctx, const VsnConfig& config, n4m_matrix_view_t X, DrawSource& draws, VsnState& out);
n4m_status_t transform_vsn(const VsnState& state, n4m_matrix_view_t X, n4m_matrix_view_t out);
int vsn_correction(const VsnConfig& config, int q);

}  // namespace n4m::core
