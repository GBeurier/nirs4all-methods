// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/explain.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>

static void emit(const double* values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        std::printf(" %016" PRIx64, bits);
    }
}

int main() {
    std::printf("REVISION %s\n", n4m_get_git_revision());
    n4m_context_t* raw_ctx = nullptr;
    if (n4m_context_create(&raw_ctx) != N4M_OK) return 1;
    const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)>
        ctx(raw_ctx, &n4m_context_destroy);
    double x[] = {2, 3, 4, -1, 2, -3};
    double bg[] = {0, 0, 0, 1, 1, 1};
    const n4m_matrix_view_t x_view{x, 2, 3, 3, 1, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t bg_view{bg, 2, 3, 3, 1, N4M_DTYPE_F64, 0};
    const int64_t groups[] = {0, 0, 1};
    const char* names[] = {"exact", "permutation", "kernel"};
    n4m_explain_options_v1_t options{};
    if (n4m_explain_options_init_v1(&options) != N4M_OK) return 2;
    options.n_outputs = 2;
    options.n_permutations = 4;
    options.max_batch_rows = 3;
    options.seed = 19;
    for (int method = N4M_EXPLAIN_EXACT_SHAP; method <= N4M_EXPLAIN_KERNEL_SHAP; ++method) {
        options.method = method;
        n4m_explain_session_t* raw_session = nullptr;
        if (n4m_explain_session_create_v1(ctx.get(), &x_view, &bg_view, groups, 2, &options,
                                          &raw_session) != N4M_OK) return 3;
        const std::unique_ptr<n4m_explain_session_t, decltype(&n4m_explain_session_destroy)>
            session(raw_session, &n4m_explain_session_destroy);
        double batch[9], values[6];
        while (true) {
            int64_t rows;
            if (n4m_explain_session_next_batch_v1(ctx.get(), session.get(), batch, 3,
                                                  &rows) != N4M_OK) return 4;
            if (rows == 0) break;
            for (int64_t i = 0; i < rows; ++i) {
                const double* z = batch + i * 3;
                values[i * 2] = z[0] * z[2] + 2 * z[1] + 7;
                values[i * 2 + 1] = 3 * z[2] - 2 * z[0];
            }
            if (n4m_explain_session_submit_v1(ctx.get(), session.get(), values, rows) != N4M_OK)
                return 5;
        }
        double attributions[8], expected[4], predictions[4], se[8];
        const bool permutation = method == N4M_EXPLAIN_PERMUTATION_SHAP;
        if (n4m_explain_session_result_v1(ctx.get(), session.get(), attributions, 8, expected, 4,
                                          predictions, 4, permutation ? se : nullptr,
                                          permutation ? 8 : 0) != N4M_OK) return 6;
        std::printf("MODELSHAP %s", names[method]);
        emit(attributions, 8);
        emit(expected, 4);
        emit(predictions, 4);
        if (permutation) emit(se, 8);
        std::puts("");
    }
}
