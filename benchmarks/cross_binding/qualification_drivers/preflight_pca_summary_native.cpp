// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/n4m.h"

#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void emit(const double* values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        std::printf(" %016" PRIx64, bits);
    }
}

int main() {
    n4m_context_t* ctx = nullptr;
    if (n4m_context_create(&ctx) != N4M_OK)
        return 1;
    std::printf("REVISION %s\n", n4m_get_git_revision());
    std::array<double, 8> values{1, 2, 0, 3, 5, 6, 9, 12};
    for (bool wide : {false, true}) {
        const int rows = wide ? 2 : 4;
        const int cols = wide ? 4 : 2;
        const n4m_matrix_view_t x{values.data(), rows, cols, cols, 1, N4M_DTYPE_F64, 0};
        std::array<double, 8> scores{}, loadings{};
        std::array<double, 2> eigenvalues{}, moments{};
        double resolution = 0.0;
        std::array<uint8_t, 2> flags{};
        const n4m_matrix_view_t s{scores.data(), rows, 2, 2, 1, N4M_DTYPE_F64, 0};
        const n4m_matrix_view_t l{loadings.data(), 2, cols, cols, 1, N4M_DTYPE_F64, 0};
        if (n4m_preflight_pca_compute_resolved(ctx, &x, 2, &s, &l, eigenvalues.data(),
                                               moments.data(), &resolution, flags.data()) != N4M_OK) {
            n4m_context_destroy(ctx);
            return 2;
        }
        const double unresolved[] = {double(flags[0]), double(flags[1])};
        std::printf("PREFLIGHT %s", wide ? "pca_wide" : "pca_tall");
        emit(scores.data(), 2 * rows);
        emit(loadings.data(), 2 * cols);
        emit(eigenvalues.data(), 2);
        emit(moments.data(), 2);
        emit(&resolution, 1);
        emit(unresolved, 2);
        std::puts("");
    }
    const double data[] = {-4, NAN, 6, 9, 0};
    const uint8_t mask[] = {1, 0, 1, 0, 1};
    double summary[8];
    if (n4m_preflight_summary_compute(ctx, data, mask, 5, summary) != N4M_OK) {
        n4m_context_destroy(ctx);
        return 3;
    }
    std::printf("PREFLIGHT summary");
    emit(summary, 8);
    std::puts("");
    double spectra[] = {1, 2, 4, 6, 9, 2, 3, 5, 7, 11,
                        11, 12, 14, 17, 18, 12, 13, 16, 20, 21};
    const int64_t group[] = {0, 0, 1, 1};
    std::array<uint8_t, 20> valid;
    valid.fill(1);
    valid[17] = 0;
    const n4m_matrix_view_t x{spectra, 4, 5, 5, 1, N4M_DTYPE_F64, 0};
    std::array<double, 5> pooled{}, icc{};
    std::array<int64_t, 5> counts{};
    std::array<int32_t, 5> status{};
    const auto require = [&](n4m_status_t selected) {
        if (selected == N4M_OK) return;
        std::fprintf(stderr, "%s\n", n4m_context_last_error(ctx));
        n4m_context_destroy(ctx);
        std::exit(4);
    };
    require(n4m_preflight_repeatability_compute(
        ctx, &x, group, valid.data(), pooled.data(), icc.data(), counts.data(), status.data()));
    std::array<double, 5> double_counts{}, double_status{};
    for (size_t i = 0; i < counts.size(); ++i) {
        double_counts[i] = static_cast<double>(counts[i]);
        double_status[i] = static_cast<double>(status[i]);
    }
    std::printf("PREFLIGHT repeatability");
    emit(pooled.data(), 5);
    emit(icc.data(), 5);
    emit(double_counts.data(), 5);
    emit(double_status.data(), 5);
    std::puts("");
    std::array<double, 5> noise{};
    std::array<double, 2> pooled_noise{};
    require(n4m_preflight_noise_proxy_compute(
        ctx, &x, valid.data(), 3, 1, noise.data(), counts.data(), pooled_noise.data()));
    for (size_t i = 0; i < counts.size(); ++i)
        double_counts[i] = static_cast<double>(counts[i]);
    std::printf("PREFLIGHT noise_proxy");
    emit(noise.data(), 5);
    emit(double_counts.data(), 5);
    emit(pooled_noise.data(), 2);
    std::puts("");
    std::array<double, 10> normalized{};
    std::array<double, 2> bounds{};
    const n4m_matrix_view_t output{normalized.data(), 2, 5, 5, 1, N4M_DTYPE_F64, 0};
    require(n4m_preflight_snv_compute(ctx, &x, group, 2, &output, bounds.data()));
    std::printf("PREFLIGHT grouped_snv");
    emit(normalized.data(), normalized.size());
    emit(bounds.data(), bounds.size());
    std::puts("");
    n4m_context_destroy(ctx);
}
