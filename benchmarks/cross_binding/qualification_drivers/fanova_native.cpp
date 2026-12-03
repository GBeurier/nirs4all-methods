// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/fanova.h"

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
    if (!n4m_fanova_backend_available_v1()) {
        std::puts("FANOVA backend_off 0000000000000000");
        return 0;
    }
    std::array<double, 64> x{};
    std::array<double, 32> y{};
    std::array<double, 8> val_x{0, 0, 0, 1, 1, 0, 1, 1};
    std::array<double, 4> val_y{};
    double levels[] = {0, 1, 0, 1};
    const uint32_t types[] = {0, 2};
    const n4m_matrix_view_t x_view{x.data(), 32, 2, 2, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t y_view{y.data(), 32, 1, 1, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t bounds{levels, 2, 2, 2, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t vx{val_x.data(), 4, 2, 2, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t vy{val_y.data(), 4, 1, 1, 1, N4M_DTYPE_F64, 0};
    const char* names[] = {"main_only", "interaction", "constant"};
    for (int test = 0; test < 3; ++test) {
        for (size_t i = 0; i < y.size(); ++i) {
            const double a = (i / 2) % 2, b = i % 2;
            x[i * 2] = a;
            x[i * 2 + 1] = b;
            y[i] = test == 0 ? 2 * a + b : test == 1 ? 2 * a + b + 3 * a * b : 2;
        }
        for (size_t i = 0; i < val_y.size(); ++i) val_y[i] = y[i];
        n4m_fanova_options_v1_t options{};
        if (n4m_fanova_options_init_v1(&options) != N4M_OK) return 1;
        options.num_trees = 12;
        options.max_order = test == 0 ? 1 : 2;
        options.seed = UINT64_C(9007199254740993);
        double main[4], pairs[8];
        n4m_fanova_summary_v1_t info{};
        info.struct_size = sizeof(info);
        if (n4m_fanova_fit_v1(&x_view, &y_view, &bounds, types, test < 2 ? &vx : nullptr,
                              test < 2 ? &vy : nullptr, &options, main, 4, pairs, 8, &info) != N4M_OK)
            return 2;
        if ((test < 2 && info.fit_state != N4M_FANOVA_FITTED) ||
            (test == 2 && info.fit_state != N4M_FANOVA_CONSTANT_RESPONSE))
            return 3;
        const double diagnostics[] = {
            double(info.fit_state), double(info.observations), double(info.features), double(info.trees),
            double(info.informative_trees), double(info.marginal_evaluations), info.mean_tree_variance,
            info.remainder_fraction, info.train_rmse, info.validation_rmse, info.validation_r2};
        std::printf("FANOVA %s", names[test]);
        emit(main, 4);
        emit(pairs, 8);
        emit(diagnostics, 11);
        std::puts("");
    }
}
