#include "core/common/banded_solver.h"

#include <cstdio>

int run_banded_solver_penalty_tests();

int run_banded_solver_penalty_tests() {
    int failures = 0;
    for (int n = 3; n <= 7; ++n) {
        double difference[5][7]{};
        for (int row = 0; row < n - 2; ++row) {
            difference[row][row] = difference[row][row + 2] = 1.0;
            difference[row][row + 1] = -2.0;
        }
        double bands[3][7]{};
        n4m_second_diff_penalty_pent5(n, 1.0, bands[0], bands[1], bands[2]);
        for (int i = 0; i < n; ++i) {
            for (int offset = 0; offset <= 2; ++offset) {
                double expected = 0.0;
                for (int row = 0; i + offset < n && row < n - 2; ++row) {
                    expected += difference[row][i] * difference[row][i + offset];
                }
                if (bands[offset][i] != expected) {
                    std::fprintf(stderr, "D^T D mismatch at n=%d row=%d band=%d\n", n, i, offset);
                    ++failures;
                }
            }
        }
    }
    return failures;
}
