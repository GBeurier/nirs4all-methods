// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/explain.h"

#include <array>
#include <cinttypes>
#include <cmath>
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
    n4m_context_t* ctx = nullptr;
    if (n4m_context_create(&ctx) != N4M_OK) return 1;
    double x[] = {-1, 1, 0, 2, 1, 3, NAN, NAN};
    const n4m_matrix_view_t view{x, 4, 2, 2, 1, N4M_DTYPE_F64, 0};
    const int64_t offsets[] = {0, 3, 6}, features[] = {0, -1, -1, 1, -1, -1};
    const int64_t left[] = {1, -1, -1, 1, -1, -1}, right[] = {2, -1, -1, 2, -1, -1};
    const uint8_t defaults[] = {1, 0, 0, 0, 0, 0};
    const double threshold[] = {0, 0, 0, 2, 0, 0}, cover[] = {8, 2, 6, 8, 4, 4};
    const double values[] = {0, 0, 1, -2, 3, 4, 0, 0, -1, 2, 7, 6};
    const double base[] = {.25, -.5};
    const int64_t groups[] = {0, 0};
    for (int decision = 0; decision < 2; ++decision) {
        const int group_count = decision == 0 ? 2 : 1;
        double attributions[16], expected[8], predictions[8];
        const int64_t n_attr = 4 * group_count * 2;
        const auto status = n4m_explain_tree_path_dependent_v1(
            ctx, &view, 2, offsets, features, threshold, left, right, defaults, cover, values, 2,
            decision, base, .5, decision ? groups : nullptr, group_count, attributions, n_attr,
            expected, 8, predictions, 8);
        if (status != N4M_OK) {
            n4m_context_destroy(ctx);
            return 2;
        }
        std::printf("TREESHAP %s", decision ? "grouped_lt" : "features_le");
        emit(attributions, n_attr);
        emit(expected, 8);
        emit(predictions, 8);
        std::puts("");
    }
    n4m_context_destroy(ctx);
}
