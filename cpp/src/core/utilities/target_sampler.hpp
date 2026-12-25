// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Targets of a synthetic data set. The score of a sample is s = C w, the
// weighted sum of its concentrations.
//   linear      y = s
//   uniform     y = r / (n + 1), r the average rank of s among the n samples
//   normal      y = Phi^-1(r / (n + 1)), the scores of van der Waerden
//   lognormal   y = exp(shape Phi^-1(r / (n + 1)))
//   classes     the number of thresholds below s + e, e ~ N(0, noise^2)
//               (latent score of an ordered response, McCullagh 1980, JRSS B 42)
// A range maps the smallest and the largest y linearly to its ends. The noise
// N(0, noise^2) of a regression target is added after it.
#pragma once

#include <cstdint>
#include <vector>

#include "core/common/rng_pcg64.h"

namespace n4m::core {

enum class TargetLaw { kLinear = 0, kUniform = 1, kNormal = 2, kLognormal = 3, kClasses = 4 };

struct TargetOptions {
    TargetLaw law;
    std::vector<double> coefficients;   // w, one per component
    double lognormal_sigma;             // shape
    std::vector<double> range;          // empty, or low and high
    double noise_std;
    std::vector<double> thresholds;     // classes: the cuts of the score, or
    std::vector<double> class_weights;  // the share of each class
};

struct Targets {
    std::vector<double> clean;       // y without noise; the score for classes
    std::vector<double> noisy;       // y; the noisy score for classes
    std::vector<double> thresholds;  // classes
    std::vector<std::int64_t> labels;
};

// C is n x k, row-major. With class_weights the thresholds are the type-7
// quantiles of the noisy score at the cumulative shares. Returns the reason of
// a refusal, or null.
const char* sample_targets(const TargetOptions& options,
                           const double* C,
                           std::int64_t n,
                           std::int64_t k,
                           n4m_rng_pcg64* rng,
                           Targets& out);

}  // namespace n4m::core
