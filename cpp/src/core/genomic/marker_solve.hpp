// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "prediction.hpp"
namespace n4m::core::genomic {
// Internal step within fit's exception boundary. Returns the marker factor
// needed to map the rotated dual back to raw marker slopes.
Vector marker_solve(const Calls&, const Coding&, mixed::Data, const FitOptions&, mixed::Result&);
}  // namespace n4m::core::genomic
