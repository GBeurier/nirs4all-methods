// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Measure which random streams of the fANOVA forest are portable across C++
// standard libraries. The engine (std::mt19937_64, fanova.cpp) is fully
// specified; the distributions the rfr backend draws through are not
// (regression_forest.hpp bootstrap, k_ary_tree.hpp feature shuffle,
// binary_split_one_feature_rss_loss.hpp split draws). Compile with g++
// (libstdc++) and em++ (libc++) and diff the output. The SPECIFIED_* lines use
// the generator the patched forest draws through (fanova_random.hpp); they must
// be identical in both builds and equal fanova_draw_oracle.py.
//
//   g++ -std=c++17 -O2 rng_portability_probe.cpp -o probe && ./probe
//   em++ -std=c++17 -O2 rng_portability_probe.cpp -o probe.js && node probe.js
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include "../../../cpp/src/core/component_analysis/fanova_random.hpp"

int main() {
    const uint64_t seed = UINT64_C(9007199254740993);  // the witness seed, 2^53 + 1
    std::mt19937_64 engine(seed);
    std::printf("ENGINE");
    for (int i = 0; i < 4; ++i) std::printf(" %016" PRIx64, static_cast<uint64_t>(engine()));
    std::puts("");
    // First tree bootstrap of the 32-row witness: uniform_int_distribution<unsigned>(0, 31).
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<unsigned> rows(0, 31);
    std::printf("BOOTSTRAP");
    for (int i = 0; i < 32; ++i) std::printf(" %u", rows(rng));
    std::puts("");
    std::vector<unsigned> features(8);
    std::iota(features.begin(), features.end(), 0u);
    std::shuffle(features.begin(), features.end(), rng);
    std::printf("SHUFFLE");
    for (unsigned f : features) std::printf(" %u", f);
    std::puts("");
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::bernoulli_distribution coin;
    std::printf("UNIFORM_REAL_BERNOULLI");
    for (int i = 0; i < 4; ++i) {
        const double u = unit(rng);
        uint64_t bits;
        std::memcpy(&bits, &u, sizeof bits);
        std::printf(" %016" PRIx64 ":%d", bits, static_cast<int>(coin(rng)));
    }
    std::puts("");
    n4m::fanova::SpecifiedRandom specified(seed);
    std::printf("SPECIFIED_BOOTSTRAP");
    for (int i = 0; i < 32; ++i) std::printf(" %u", static_cast<unsigned>(specified.uniform_index(32)));
    std::puts("");
    std::iota(features.begin(), features.end(), 0u);
    specified.shuffle(features.begin(), features.end());
    std::printf("SPECIFIED_SHUFFLE");
    for (unsigned f : features) std::printf(" %u", f);
    std::puts("");
    std::printf("SPECIFIED_UNIFORM_REAL_BERNOULLI");
    for (int i = 0; i < 4; ++i) {
        const double u = specified.uniform_unit();
        uint64_t bits;
        std::memcpy(&bits, &u, sizeof bits);
        std::printf(" %016" PRIx64 ":%d", bits, static_cast<int>(specified.fair_coin()));
    }
    std::puts("");
    n4m::fanova::SpecifiedRandom wide(seed);
    std::printf("SPECIFIED_REJECTION");
    for (int i = 0; i < 4; ++i)
        std::printf(" %" PRIu64, wide.uniform_index((UINT64_C(1) << 63) + 1));
    std::puts("");
}
