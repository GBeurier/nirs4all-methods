// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Random draws of a stochastic procedure, from the method's internal seeded
// stream or from an externally supplied draw sequence (the `draws` fit
// input). C++ wrapper of the C facade in draws.h, which documents the record
// kinds, the internal streams and the refusal rules; C kernels take the
// underlying n4m_draws* (c()).
//
// Selector vocabulary (records hold the semantic result of the call):
//   uniforms(n)             n values in [0, 1]
//   normals(n)              n finite values
//   permutation(n)          a permutation of 0..n-1
//   choices(k, n, weights)  k indices in [0, n) drawn with replacement,
//                           each with a positive weight
//   distinct(k, n, weights) k distinct indices in [0, n) with positive weight
// numpy vocabulary (records hold what the numpy Generator call returned):
//   uniform(low, high, n), normal(loc, scale, n), integers(low, high, n),
//   choice(pop, k, replace), beta(a, b, n) -- see draws.h.
// The SplitMix64 stream (selectors) draws uniforms as (w >> 11) 2^-53,
// normals by Box-Muller, permutations by Fisher-Yates and weighted choices
// by inversion of the cumulative weights; it is deterministic per seed.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.h"

namespace n4m::core {

class DrawSource {
  public:
    // Internal SplitMix64 stream started at `seed` (the selectors' stream).
    explicit DrawSource(std::uint64_t seed) noexcept { n4m_draws_init_splitmix64(&d_, seed); }
    // External records: `lengths[k]` values of record k, concatenated in
    // `values` (n_values = sum of lengths). Shapes are checked by validate().
    DrawSource(const double* values, std::int64_t n_values, const std::int64_t* lengths,
               std::int64_t n_records) noexcept {
        n4m_draws_init_external(&d_, values, n_values, lengths, n_records);
    }
    // numpy.random.default_rng(seed) stream.
    [[nodiscard]] static DrawSource pcg64(std::uint64_t seed) noexcept {
        DrawSource s(0);
        n4m_draws_init_pcg64(&s.d_, seed);
        return s;
    }
    // A method's own engine (state outlives the source).
    [[nodiscard]] static DrawSource custom(const n4m_draws_engine* engine, void* state) noexcept {
        DrawSource s(0);
        n4m_draws_init_custom(&s.d_, engine, state);
        return s;
    }
    // The `draws` fit input when given (lengths non-null), else `internal`.
    [[nodiscard]] static DrawSource external_or(const double* values, std::int64_t n_values,
                                                const std::int64_t* lengths,
                                                std::int64_t n_records,
                                                const DrawSource& internal) noexcept {
        return lengths != nullptr ? DrawSource(values, n_values, lengths, n_records) : internal;
    }

    [[nodiscard]] bool external() const noexcept { return n4m_draws_is_external(&d_) != 0; }
    // The C facade, for C kernels. Refusals go to the context set by bind().
    [[nodiscard]] n4m_draws* c() noexcept { return &d_; }
    void bind(Context& ctx) noexcept { d_.error_context = &ctx; }

    // External sequences only: lengths are >= 0 and add up to n_values.
    [[nodiscard]] n4m_status_t validate(Context& ctx);

    [[nodiscard]] n4m_status_t uniforms(Context& ctx, const char* site, std::size_t n,
                                        std::vector<double>& out);
    [[nodiscard]] n4m_status_t uniform(Context& ctx, const char* site, double& out);
    [[nodiscard]] n4m_status_t normals(Context& ctx, const char* site, std::size_t n,
                                       std::vector<double>& out);
    [[nodiscard]] n4m_status_t normal(Context& ctx, const char* site, double& out);
    [[nodiscard]] n4m_status_t permutation(Context& ctx, const char* site, std::size_t n,
                                           std::vector<std::int64_t>& out);
    // `weights` empty means uniform over [0, n).
    [[nodiscard]] n4m_status_t choices(Context& ctx, const char* site, std::size_t k,
                                       std::size_t n, const std::vector<double>& weights,
                                       std::vector<std::int64_t>& out);
    [[nodiscard]] n4m_status_t distinct(Context& ctx, const char* site, std::size_t k,
                                        std::size_t n, const std::vector<double>& weights,
                                        std::vector<std::int64_t>& out);

    // Refuses an external sequence with unconsumed records.
    [[nodiscard]] n4m_status_t finish(Context& ctx);

    // Records consumed so far (both modes).
    [[nodiscard]] std::int64_t calls() const noexcept { return d_.calls; }

  private:
    n4m_draws d_{};
};

}  // namespace n4m::core
