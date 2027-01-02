// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "reml.hpp"

namespace n4m::core::mixed {
// Each block spans consecutive random columns with a common incidence and
// optional relationship. The final block is the within-plot covariance.
size_t parameter_count(const Structure&);
Vector covariance_matrix(const Structure&, const Vector& parameters);
Vector rotated_loadings(const Structure&, const Vector& parameters);
double effect_covariance(
    const Data&, const Result&, size_t term, size_t level, size_t other, size_t other_level);
Vector block_multiply(const Result&, const Vector&);

// Only reduced rows enter the solve. For block sizes b_i and g rotated
// genotypes, storage is O(sum b_i^2 + g^2 + rows*(p+k) + k^2).
void fit_structured(const Data&, const Options&, const Constraints&, Result&);
}  // namespace n4m::core::mixed
