// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/mixed_effects.h"

#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstring>

static void emit(const double* values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        std::printf(" %016" PRIx64, bits);
    }
}

int main() {
    std::printf("REVISION %s\n", n4m_get_git_revision());
    if (!n4m_mixed_effects_backend_available_v1()) {
        std::puts("MIXED backend_off 0000000000000000");
        return 0;
    }
    const double offsets[] = {-2, .5, 1.5, -1, 2, 0};
    std::array<double, 48> x{};
    std::array<double, 24> y{};
    std::array<int64_t, 24> groups{};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 4; ++j) {
            const int row = i * 4 + j;
            x[row * 2] = 1;
            x[row * 2 + 1] = j - 1;
            y[row] = 3 + 2 * (j - 1) + offsets[i] + ((i * 3 + j * 5) % 7 - 3) / 8.0;
            groups[row] = INT64_C(9007199254740993) + i;
        }
    const n4m_matrix_view_t x_view{x.data(), 24, 2, 2, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t y_view{y.data(), 24, 1, 1, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t g_view{groups.data(), 24, 1, 1, 1, N4M_DTYPE_I64, 0};
    const char* names[] = {"ml", "reml", "rank_deficient"};
    for (int test = 0; test < 3; ++test) {
        if (test == 2)
            for (size_t i = 1; i < x.size(); i += 2) x[i] = 1;
        n4m_mixed_effects_options_v1_t options{};
        if (n4m_mixed_effects_options_init_v1(&options) != N4M_OK) return 1;
        options.reml = test != 0;
        double beta[2], covariance[4], se[2], variances[2];
        n4m_mixed_effects_summary_v1_t info{};
        info.struct_size = sizeof(info);
        if (n4m_mixed_effects_fit_v1(&x_view, &y_view, &g_view, &options, beta, 2,
                                     covariance, 4, se, 2, variances, 2, &info) != N4M_OK)
            return 2;
        if ((test < 2 && info.fit_state != N4M_MIXED_EFFECTS_FITTED) ||
            (test == 2 && info.fit_state != N4M_MIXED_EFFECTS_RANK_DEFICIENT))
            return 3;
        const double diagnostics[] = {
            double(info.fit_state), double(info.reason), double(info.converged), double(info.singular),
            double(info.boundary), double(info.optimizer_status), double(info.observations),
            double(info.fixed_effects), double(info.group_terms), double(info.design_rank),
            double(info.total_group_levels), double(info.evaluations), info.objective,
            info.log_likelihood, info.residual_df, info.condition_number};
        std::printf("MIXED %s", names[test]);
        emit(beta, 2);
        emit(covariance, 4);
        emit(se, 2);
        emit(variances, 2);
        emit(diagnostics, 16);
        std::puts("");
    }
}
