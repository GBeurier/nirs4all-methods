// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Confidence interval of the difference between two models scored on the same
// samples, by a bootstrap that draws the units (samples, or complete groups of
// samples) with both models together.
#ifndef N4M_CORE_PAIRED_BOOTSTRAP_HPP
#define N4M_CORE_PAIRED_BOOTSTRAP_HPP

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

namespace n4m::core {

enum class PairedMetric { mean_score, rmse, mae, r2, accuracy };
enum class BootstrapInterval { bca, percentile, basic };

struct PairedBootstrap {
    double first = 0, second = 0;  // Metric of each model on all samples.
    double difference = 0;         // first - second.
    double lower = 0, upper = 0;
    double standard_error = 0;     // Sample standard deviation of `resampled`.
    std::vector<double> resampled; // Defined differences, in the order of the draws.
};

// `models` is row-major rows x 2. `reference` has one value per row, or is
// nullptr for mean_score. `unit` has the number of the unit of each row, from
// 0 to n_units - 1. Draw b takes the units
// numpy.random.default_rng(seed).integers(0, n_units, (n_resamples, n_units))[b],
// which are also those of scipy.stats.bootstrap.
n4m_status_t paired_bootstrap(n4m_context_t* ctx, const double* models, const double* reference,
                              const std::vector<std::int64_t>& unit, std::int64_t n_units,
                              PairedMetric metric, BootstrapInterval interval, double confidence,
                              std::int64_t n_resamples, std::uint64_t seed, PairedBootstrap& out);

}  // namespace n4m::core

#endif  // N4M_CORE_PAIRED_BOOTSTRAP_HPP
