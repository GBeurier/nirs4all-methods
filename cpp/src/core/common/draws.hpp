// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Random draws of a stochastic procedure, from n4m's SplitMix64 stream or
// from an externally supplied draw sequence (the `draws` fit input).
//
// Every random call site of a procedure asks for one record of a declared
// kind and length; an external sequence supplies the records in call order
// (record k has length draw_lengths[k]; the values are concatenated). The
// value of a record is the semantic result of the call, never raw generator
// words:
//   uniforms(n)            n values in [0, 1]
//   normals(n)             n finite values
//   permutation(n)         a permutation of 0..n-1
//   choices(k, n, weights) k indices in [0, n) drawn with replacement,
//                          each with a positive weight
//   distinct(k, n, weights) k distinct indices in [0, n) with positive weight
// A record of the wrong length, outside its domain, a missing record and a
// record left unconsumed at the end are refused (N4M_ERR_INVALID_ARGUMENT,
// naming the call site and the record position). The internal stream draws
// the same objects from SplitMix64 words (uniform = (w >> 11) 2^-53, normal
// by Box-Muller, permutation by Fisher-Yates, weighted choices by inversion
// of the cumulative weights); it is deterministic per seed.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"

namespace n4m::core {

class DrawSource {
  public:
    // Internal SplitMix64 stream started at `seed`.
    explicit DrawSource(std::uint64_t seed) noexcept : state_(seed) {}
    // External records: `lengths[k]` values of record k, concatenated in
    // `values` (n_values = sum of lengths). Shapes are checked by validate().
    DrawSource(const double* values, std::int64_t n_values, const std::int64_t* lengths,
               std::int64_t n_records) noexcept
        : external_(true), values_(values), n_values_(n_values), lengths_(lengths),
          n_records_(n_records) {}

    [[nodiscard]] bool external() const noexcept { return external_; }

    // External sequences only: lengths are >= 0 and add up to n_values.
    [[nodiscard]] n4m_status_t validate(Context& ctx) const;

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
    [[nodiscard]] n4m_status_t finish(Context& ctx) const;

    // Records consumed so far (both modes).
    [[nodiscard]] std::int64_t calls() const noexcept { return calls_; }

  private:
    [[nodiscard]] n4m_status_t next_record(Context& ctx, const char* site, std::size_t n,
                                           const double*& out);
    std::uint64_t next_word() noexcept;
    double next_unit() noexcept;
    double next_normal() noexcept;
    std::uint64_t next_bounded(std::uint64_t upper) noexcept;

    bool external_{false};
    std::uint64_t state_{0};
    const double* values_{nullptr};
    std::int64_t n_values_{0};
    const std::int64_t* lengths_{nullptr};
    std::int64_t n_records_{0};
    std::int64_t offset_{0};
    std::int64_t calls_{0};
};

}  // namespace n4m::core
