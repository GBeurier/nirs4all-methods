// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/metrics.h"
#include "n4m/n4m_version.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::ifstream input(argv[1]);
    if (!input) return 2;
    n4m_context_t* raw_ctx = nullptr;
    if (n4m_context_create(&raw_ctx) != N4M_OK) return 3;
    const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> ctx(raw_ctx, &n4m_context_destroy);
    std::cout << "REVISION " << n4m_get_git_revision() << '\n';
    std::string name;
    int64_t rows, cols;
    int with_mask, with_clusters, draws;
    while (input >> name >> rows >> cols >> with_mask >> with_clusters >> draws) {
        std::vector<double> x(rows * cols), estimates(cols * 8), intervals(cols * 8);
        std::vector<int64_t> groups(rows), clusters(rows), valid(cols);
        std::vector<uint8_t> mask(rows * cols);
        std::vector<int32_t> status(cols);
        for (int64_t row = 0; row < rows; ++row) {
            input >> groups[row] >> clusters[row];
            for (int64_t col = 0; col < cols; ++col) {
                unsigned int flag;
                std::string value;
                if (!(input >> flag >> value)) return 4;
                mask[row * cols + col] = static_cast<uint8_t>(flag);
                x[row * cols + col] = std::stod(value);
            }
        }
        n4m_matrix_view_t matrix{};
        if (n4m_matrix_view_init_rowmajor(&matrix, x.data(), rows, cols, N4M_DTYPE_F64) != N4M_OK) return 5;
        auto* flags = with_mask ? mask.data() : nullptr;
        auto* units = with_clusters ? clusters.data() : nullptr;
        if (n4m_stats_variance_components_reml(ctx.get(), &matrix, groups.data(), flags, estimates.data(), status.data()) != N4M_OK ||
            n4m_stats_variance_components_intervals(ctx.get(), &matrix, groups.data(), units, flags, 0.95, draws,
                                                    9007199254740993ULL, intervals.data(), valid.data()) != N4M_OK) {
            std::cerr << n4m_context_last_error(ctx.get()) << '\n';
            return 6;
        }
        std::cout << "VARIANCE " << name;
        for (auto v : status) std::cout << ' ' << v;
        for (auto v : valid) std::cout << ' ' << v;
        for (const auto* output : {&estimates, &intervals}) {
            for (double v : *output) {
                uint64_t bits;
                std::memcpy(&bits, &v, sizeof(bits));
                std::cout << ' ' << std::hex << std::setfill('0') << std::setw(16) << bits << std::dec;
            }
        }
        std::cout << '\n';
    }
    return input.eof() ? 0 : 7;
}
