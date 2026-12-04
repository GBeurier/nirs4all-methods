// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
// Specified random draws of the fANOVA forest.
//
// The standard fully specifies the std::mt19937_64 engine, but not the
// algorithms of uniform_int_distribution, uniform_real_distribution,
// bernoulli_distribution or std::shuffle. libstdc++ and libc++ consume and map
// the same engine words differently, so the same seed grew different forests
// in native and WebAssembly builds. The vendored rfr headers obtain every draw
// through the members below (cpp/backends/rfr/README.md, patch 4), so a uint64
// seed determines one forest on every conforming C++17 implementation.
//
// The integer and floating-point algorithms use only exact operations.
#include <cstdint>
#include <iterator>
#include <random>
#include <utility>

namespace n4m::fanova {

class SpecifiedRandom {
 public:
    explicit SpecifiedRandom(uint64_t seed) : engine_(seed) {}

    // Next raw word of the standard MT19937-64 stream.
    uint64_t word() { return engine_(); }

    // Uniform integer in [0, n), for 1 <= n. Words below 2^64 mod n are
    // rejected, so x mod n is exactly uniform over the remaining words.
    uint64_t uniform_index(uint64_t n) {
        const uint64_t threshold = (0 - n) % n;  // 2^64 mod n
        for (;;) {
            const uint64_t x = word();
            if (x >= threshold)
                return x % n;
        }
    }

    // Fisher-Yates from the last position down: for i = n-1, ..., 1, swap
    // element i with element uniform_index(i + 1). Uses n - 1 index draws.
    template <class RandomIt>
    void shuffle(RandomIt first, RandomIt last) {
        const auto n = static_cast<uint64_t>(std::distance(first, last));
        for (uint64_t i = n; i > 1; --i) {
            const uint64_t j = uniform_index(i);
            if (j != i - 1) {
                using std::swap;
                swap(first[static_cast<std::ptrdiff_t>(i - 1)], first[static_cast<std::ptrdiff_t>(j)]);
            }
        }
    }

    // Uniform double in [0, 1): the top 53 bits of one word times 2^-53.
    // Both the conversion and the scaling are exact.
    double uniform_unit() { return static_cast<double>(word() >> 11) * 0x1.0p-53; }

    // Fair Bernoulli draw: true when uniform_unit() < 1/2, i.e. when the most
    // significant bit of one word is zero.
    bool fair_coin() { return uniform_unit() < 0.5; }

 private:
    std::mt19937_64 engine_;
};

}  // namespace n4m::fanova
