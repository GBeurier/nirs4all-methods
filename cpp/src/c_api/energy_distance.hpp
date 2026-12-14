// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "n4m/metrics.h"

n4m_status_t energy_distance_impl(
    bool strict,
    n4m_context_t* ctx, const n4m_matrix_view_t* X, const int64_t* group_codes,
    int32_t n_groups, int32_t n_permutations, uint64_t seed, double* energy,
    double* energy_bounds, double* mean_distances, double* out_five, int64_t* out_three);
