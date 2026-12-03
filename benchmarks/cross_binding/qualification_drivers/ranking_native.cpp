// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "n4m/ranking.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static void json_values(const double* values, size_t count) {
    std::cout << '[';
    for (size_t index = 0; index < count; ++index) {
        if (index != 0)
            std::cout << ',';
        if (std::isfinite(values[index]))
            std::cout << values[index];
        else
            std::cout << "null";
    }
    std::cout << ']';
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    std::ifstream fixture(argv[1]);
    if (!fixture)
        return 2;
    std::cout << "N4M_RANKING_NATIVE_REVISION " << n4m_get_git_revision() << '\n';
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::string id;
    int32_t method = 0, higher = 0;
    int64_t rows = 0, cols = 0;
    while (fixture >> id >> method >> higher >> rows >> cols) {
        if (rows < 1 || cols < 1 || rows > 32 || cols > 32)
            return 2;
        const double missing = std::numeric_limits<double>::quiet_NaN();
        const int64_t stride = cols + 1;
        std::vector<double> data(static_cast<size_t>(rows * stride), missing);
        std::vector<uint8_t> present(static_cast<size_t>(rows * cols));
        for (int64_t row = 0; row < rows; ++row)
            for (int64_t col = 0; col < cols; ++col)
                if (!(fixture >> data[static_cast<size_t>(row * stride + col)]))
                    return 2;
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                unsigned int value = 0;
                if (!(fixture >> value) || value > 1)
                    return 2;
                present[static_cast<size_t>(row * cols + col)] = static_cast<uint8_t>(value);
                if (value == 0)
                    data[static_cast<size_t>(row * stride + col)] = missing;
            }
        }
        const n4m_matrix_view_t scores{data.data(), rows, cols, stride, 1, N4M_DTYPE_F64, 0};
        n4m_ranking_options_v1_t options{};
        if (n4m_ranking_options_init_v1(&options) != N4M_OK)
            return 1;
        options.method = method;
        options.higher_is_better = higher;
        std::vector<double> candidates(static_cast<size_t>(cols * 10));
        std::array<double, 9> summary{};
        if (n4m_ranking_compute_v1(&scores, present.data(), &options, candidates.data(),
                                   static_cast<int64_t>(candidates.size()), summary.data(),
                                   static_cast<int64_t>(summary.size())) != N4M_OK)
            return 1;
        std::cout << "N4M_RANKING_ROUTE_ROW {\"id\":\"" << id << "\",\"candidates\":";
        json_values(candidates.data(), candidates.size());
        std::cout << ",\"summary\":";
        json_values(summary.data(), summary.size());
        std::cout << "}\n";
    }
    return fixture.eof() ? 0 : 2;
}
