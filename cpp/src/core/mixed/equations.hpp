// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "reml.hpp"

namespace n4m::core::mixed {
// Restricted likelihood on the mixed model equations of Henderson (1975),
//   C = [X Z]'R^-1[X Z] + diag(0, G^-1),
// with a sparse factor. Same model and results as the covariance solver, for
// terms whose relationship has a sparse inverse. `result.reduced` is filled by
// reduce(). Traces use the entries of C^-1 on the structure of C only.
// With u = s v, s the standard deviation of a term, the equations in v keep
// the precision of the relationship as it is and stay regular when a variance
// goes to zero. Work and memory follow the entries of the factor.
// Throws status and sets the reason in the report. REML only.
void solve_equations(const Data&, const Options&, const Vector* variance, Result& result);

struct Contrast;
struct Estimates;
// Means, prediction errors and reliabilities of contrasts for such a fit. A
// level past the fitted ones is a new independent effect, refused for a
// relationship.
void equation_contrasts(const Data&, const Result&, const std::vector<Contrast>&, Estimates&);
// The same for each row alone, from the stored entries of the inverse. The
// reliability is that of the random part, whatever the fixed part.
struct RowEstimates {
    Vector value, error, reliability;  // prediction error variance
    std::vector<bool> estimable;
};
RowEstimates equation_rows(const Data&, const Result&, const std::vector<Contrast>&);
}  // namespace n4m::core::mixed
