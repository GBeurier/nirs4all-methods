// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Random concentrations of K components, one row per sample. The table holds one
// row of parameters per component:
//   Dirichlet        alpha                Gamma(alpha_k) divided by the row sum
//   uniform          low, high            independent
//   log-normal       mu, sigma            c = exp(mu + sigma g), g ~ N(0, R)
//   logistic-normal  mu, sigma            log-normal divided by the row sum
//                                         (Aitchison and Shen 1980, Biometrika 67)
// R is the correlation matrix of the logarithms, the identity when absent.
#pragma once

#include <cstdint>
#include <vector>

#include "core/common/rng_pcg64.h"

namespace n4m::core {

enum class ConcentrationLaw { kDirichlet = 0, kUniform = 1, kLognormal = 2, kLogisticNormal = 3 };

// Fills out (n x K, row-major). Draws row by row: the gamma, uniform or normal
// values of the K components. Returns the reason of a refusal, or null.
const char* sample_concentrations(ConcentrationLaw law,
                                  const double* table,
                                  std::int64_t n_components,
                                  std::int64_t table_cols,
                                  const std::vector<double>& correlation,
                                  std::int64_t n_samples,
                                  n4m_rng_pcg64* rng,
                                  double* out);

}  // namespace n4m::core
