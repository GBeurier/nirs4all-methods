// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The draw facade (draws.h) and its C++ wrapper (draws.hpp). The internal
// streams reproduce the pre-facade draws of each method bit for bit: the
// SplitMix64 functions are the selectors' former DrawSource code and the
// PCG64 functions call the same aug_rng_utils / rng_pcg64 primitives the
// augmenters and permutation tests called directly.

#include "core/common/draws.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <numeric>
#include <utility>

#include "core/augmentation/aug_rng_utils.h"

namespace {

using n4m::core::Context;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kUnit = 1.0 / 9007199254740992.0;  // 2^-53

Context* error_context(const n4m_draws* d) { return static_cast<Context*>(d->error_context); }

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
n4m_status_t refuse(const n4m_draws* d, n4m_status_t st, const char* fmt, ...) {
    if (Context* ctx = error_context(d)) {
        char buf[512];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buf, sizeof buf, fmt, args);
        va_end(args);
        ctx->set_error(buf);
    }
    return st;
}

bool is_index(double v, std::int64_t n) noexcept {
    return std::isfinite(v) && v >= 0.0 && v < static_cast<double>(n) && std::floor(v) == v;
}

bool pcg_kind(const n4m_draws* d) noexcept {
    return d->kind == N4M_DRAWS_PCG64 || d->kind == N4M_DRAWS_PCG64_BORROWED;
}

n4m_rng_pcg64* pcg(n4m_draws* d) noexcept {
    return d->kind == N4M_DRAWS_PCG64 ? &d->pcg : d->borrowed;
}

// ---- Internal engines ---------------------------------------------------

std::uint64_t sm_word(n4m_draws* d) noexcept {
    std::uint64_t z = (d->sm_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double engine_unit(n4m_draws* d) noexcept {
    switch (d->kind) {
        case N4M_DRAWS_SPLITMIX64: return static_cast<double>(sm_word(d) >> 11) * kUnit;
        case N4M_DRAWS_PCG64:
        case N4M_DRAWS_PCG64_BORROWED: return n4m_pcg64_engine_next_double(pcg(d));
        default: return d->engine->unit(d->engine_state);
    }
}

double engine_normal(n4m_draws* d) noexcept {
    switch (d->kind) {
        case N4M_DRAWS_SPLITMIX64: {
            double u1 = engine_unit(d);
            if (u1 < 1e-300) u1 = 1e-300;
            const double u2 = engine_unit(d);
            return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
        }
        case N4M_DRAWS_PCG64:
        case N4M_DRAWS_PCG64_BORROWED: return n4m_aug_rng_standard_normal(pcg(d));
        default: return d->engine->normal(d->engine_state);
    }
}

std::uint64_t engine_bounded(n4m_draws* d, std::uint64_t upper) noexcept {
    switch (d->kind) {
        case N4M_DRAWS_SPLITMIX64: return upper <= 1U ? 0U : sm_word(d) % upper;
        case N4M_DRAWS_PCG64:
        case N4M_DRAWS_PCG64_BORROWED: return n4m_aug_rng_integers(pcg(d), upper);
        default: return d->engine->bounded(d->engine_state, upper);
    }
}

n4m_status_t no_sampler(const n4m_draws* d, const char* site, const char* what) {
    return refuse(d, N4M_ERR_INTERNAL, "draws: the internal stream of %s has no %s sampler",
                  site, what);
}

// ---- External records ---------------------------------------------------

n4m_status_t take(n4m_draws* d, const char* site, std::int64_t n, const double*& out) {
    if (d->calls >= d->n_records) {
        return refuse(d, N4M_ERR_INVALID_ARGUMENT, "draws exhausted: call %lld (%s) has no record",
                      static_cast<long long>(d->calls), site);
    }
    const std::int64_t length = d->lengths[d->calls];
    if (length != n) {
        return refuse(d, N4M_ERR_SHAPE_MISMATCH,
                      "draws: record %lld (%s) has %lld values, expected %lld",
                      static_cast<long long>(d->calls), site, static_cast<long long>(length),
                      static_cast<long long>(n));
    }
    if (length > 0 && d->values == nullptr) {
        return refuse(d, N4M_ERR_NULL_POINTER, "draws: record %lld (%s) has no values",
                      static_cast<long long>(d->calls), site);
    }
    out = d->values + d->offset;
    d->offset += length;
    ++d->calls;
    return N4M_OK;
}

n4m_status_t bad_record(const n4m_draws* d, const char* site, const char* what) {
    return refuse(d, N4M_ERR_INVALID_ARGUMENT, "draws: record %lld (%s) %s",
                  static_cast<long long>(d->calls - 1), site, what);
}

}  // namespace

extern "C" {

void n4m_draws_init_splitmix64(n4m_draws* d, uint64_t seed) {
    *d = n4m_draws{};
    d->kind = N4M_DRAWS_SPLITMIX64;
    d->sm_state = seed;
}

void n4m_draws_init_pcg64(n4m_draws* d, uint64_t seed) {
    *d = n4m_draws{};
    d->kind = N4M_DRAWS_PCG64;
    n4m_pcg64_engine_seed(&d->pcg, seed);
}

void n4m_draws_init_pcg64_borrowed(n4m_draws* d, n4m_rng_pcg64* engine) {
    *d = n4m_draws{};
    d->kind = N4M_DRAWS_PCG64_BORROWED;
    d->borrowed = engine;
}

void n4m_draws_init_custom(n4m_draws* d, const n4m_draws_engine* engine, void* state) {
    *d = n4m_draws{};
    d->kind = N4M_DRAWS_CUSTOM;
    d->engine = engine;
    d->engine_state = state;
}

void n4m_draws_init_external(n4m_draws* d, const double* values, int64_t n_values,
                             const int64_t* lengths, int64_t n_records) {
    *d = n4m_draws{};
    d->kind = N4M_DRAWS_EXTERNAL;
    d->values = values;
    d->n_values = n_values;
    d->lengths = lengths;
    d->n_records = n_records;
}

void n4m_draws_set_context(n4m_draws* d, n4m_context_t* ctx) {
    d->error_context = static_cast<Context*>(ctx);
}

int n4m_draws_is_external(const n4m_draws* d) { return d->kind == N4M_DRAWS_EXTERNAL ? 1 : 0; }

int64_t n4m_draws_record_count(const n4m_draws* d) {
    return n4m_draws_is_external(d) ? d->n_records : 0;
}

n4m_status_t n4m_draws_validate(n4m_draws* d) {
    if (d->kind != N4M_DRAWS_EXTERNAL) return N4M_OK;
    if (d->n_records < 0 || d->n_values < 0 || (d->n_records > 0 && d->lengths == nullptr) ||
        (d->n_values > 0 && d->values == nullptr)) {
        return refuse(d, N4M_ERR_INVALID_ARGUMENT, "%s",
                      "draws: lengths and values must be given together");
    }
    std::int64_t total = 0;
    for (std::int64_t k = 0; k < d->n_records; ++k) {
        if (d->lengths[k] < 0 || d->lengths[k] > d->n_values - total) {
            return refuse(d, N4M_ERR_SHAPE_MISMATCH, "draws: record %lld has an invalid length",
                          static_cast<long long>(k));
        }
        total += d->lengths[k];
    }
    if (total != d->n_values) {
        return refuse(d, N4M_ERR_SHAPE_MISMATCH, "%s",
                      "draws: the record lengths must add up to the number of values");
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_finish(const n4m_draws* d) {
    if (d->kind == N4M_DRAWS_EXTERNAL && d->calls != d->n_records) {
        return refuse(d, N4M_ERR_INVALID_ARGUMENT,
                      "draws: %lld of %lld records were consumed; the sequence does not match "
                      "this procedure",
                      static_cast<long long>(d->calls), static_cast<long long>(d->n_records));
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_uniform(n4m_draws* d, const char* site, double low, double high,
                               double* out, size_t n) {
    if (d->kind != N4M_DRAWS_EXTERNAL) {
        if (pcg_kind(d)) {
            n4m_aug_rng_uniform_fill(pcg(d), low, high, out, n);
        } else {
            const double range = high - low;
            for (size_t i = 0; i < n; ++i) out[i] = low + range * engine_unit(d);
        }
        ++d->calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    const n4m_status_t st = take(d, site, static_cast<std::int64_t>(n), rec);
    if (st != N4M_OK) return st;
    const double lo = std::fmin(low, high), hi = std::fmax(low, high);
    for (size_t i = 0; i < n; ++i) {
        if (!(rec[i] >= lo && rec[i] <= hi)) {
            return refuse(d, N4M_ERR_INVALID_ARGUMENT,
                          "draws: record %lld (%s) holds a uniform outside [%g, %g]",
                          static_cast<long long>(d->calls - 1), site, lo, hi);
        }
        out[i] = rec[i];
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_normal(n4m_draws* d, const char* site, double loc, double scale,
                              double* out, size_t n) {
    if (d->kind != N4M_DRAWS_EXTERNAL) {
        if (pcg_kind(d)) {
            n4m_aug_rng_normal_fill(pcg(d), loc, scale, out, n);
        } else {
            if (d->kind == N4M_DRAWS_CUSTOM && d->engine->normal == nullptr)
                return no_sampler(d, site, "normal");
            const bool standard = loc == 0.0 && scale == 1.0;
            for (size_t i = 0; i < n; ++i) {
                const double z = engine_normal(d);
                out[i] = standard ? z : loc + scale * z;
            }
        }
        ++d->calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    const n4m_status_t st = take(d, site, static_cast<std::int64_t>(n), rec);
    if (st != N4M_OK) return st;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(rec[i])) return bad_record(d, site, "holds a non-finite normal");
        out[i] = rec[i];
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_integers(n4m_draws* d, const char* site, int64_t low, int64_t high,
                                int64_t* out, size_t n) {
    if (!(high > low)) {
        return refuse(d, N4M_ERR_INVALID_ARGUMENT, "draws: %s asks for integers in an empty range",
                      site);
    }
    const auto range = static_cast<std::uint64_t>(high - low);
    if (d->kind != N4M_DRAWS_EXTERNAL) {
        for (size_t i = 0; i < n; ++i)
            out[i] = low + static_cast<std::int64_t>(engine_bounded(d, range));
        ++d->calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    const n4m_status_t st = take(d, site, static_cast<std::int64_t>(n), rec);
    if (st != N4M_OK) return st;
    for (size_t i = 0; i < n; ++i) {
        const double v = rec[i] - static_cast<double>(low);
        if (!is_index(v, high - low))
            return bad_record(d, site, "holds an integer outside the sampled range");
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_permutation(n4m_draws* d, const char* site, int64_t n, int64_t* out) {
    if (d->kind != N4M_DRAWS_EXTERNAL) {
        if (pcg_kind(d)) {
            n4m_pcg64_engine_permutation(pcg(d), out, n);
        } else {
            for (std::int64_t i = 0; i < n; ++i) out[i] = i;
            for (std::int64_t i = n; i > 1; --i) {
                const auto j = static_cast<std::int64_t>(
                    engine_bounded(d, static_cast<std::uint64_t>(i)));
                std::swap(out[i - 1], out[j]);
            }
        }
        ++d->calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    const n4m_status_t st = take(d, site, n, rec);
    if (st != N4M_OK) return st;
    std::vector<bool> seen(static_cast<std::size_t>(n), false);
    for (std::int64_t i = 0; i < n; ++i) {
        if (!is_index(rec[i], n) || seen[static_cast<std::size_t>(rec[i])]) {
            return refuse(d, N4M_ERR_INVALID_ARGUMENT,
                          "draws: record %lld (%s) is not a permutation of 0..%lld",
                          static_cast<long long>(d->calls - 1), site,
                          static_cast<long long>(n == 0 ? 0 : n - 1));
        }
        seen[static_cast<std::size_t>(rec[i])] = true;
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_choice(n4m_draws* d, const char* site, int64_t pop, int64_t k,
                              int replace, int64_t* out) {
    if (pop < 0 || k < 0 || (!replace && k > pop) || (replace && k > 0 && pop == 0)) {
        return refuse(d, N4M_ERR_INVALID_ARGUMENT, "draws: %s asks for an impossible choice",
                      site);
    }
    if (d->kind != N4M_DRAWS_EXTERNAL) {
        if (replace) {
            for (std::int64_t i = 0; i < k; ++i)
                out[i] = static_cast<std::int64_t>(
                    engine_bounded(d, static_cast<std::uint64_t>(pop)));
        } else if (pcg_kind(d)) {
            if (n4m_aug_rng_choice_no_replace(pcg(d), pop, k, out) != 0)
                return refuse(d, N4M_ERR_OUT_OF_MEMORY, "draws: %s choice failed", site);
        } else {
            return no_sampler(d, site, "choice without replacement");
        }
        ++d->calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    const n4m_status_t st = take(d, site, k, rec);
    if (st != N4M_OK) return st;
    std::vector<bool> seen(replace ? 0 : static_cast<std::size_t>(pop), false);
    for (std::int64_t i = 0; i < k; ++i) {
        if (!is_index(rec[i], pop) || (!replace && seen[static_cast<std::size_t>(rec[i])]))
            return bad_record(d, site, "holds an index outside the sampled set");
        if (!replace) seen[static_cast<std::size_t>(rec[i])] = true;
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t n4m_draws_beta(n4m_draws* d, const char* site, double a, double b, double* out,
                            size_t n) {
    if (d->kind != N4M_DRAWS_EXTERNAL) {
        if (!pcg_kind(d)) return no_sampler(d, site, "beta");
        for (size_t i = 0; i < n; ++i) out[i] = n4m_aug_rng_beta(pcg(d), a, b);
        ++d->calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    const n4m_status_t st = take(d, site, static_cast<std::int64_t>(n), rec);
    if (st != N4M_OK) return st;
    for (size_t i = 0; i < n; ++i) {
        if (!(rec[i] >= 0.0 && rec[i] <= 1.0)) return bad_record(d, site, "holds a beta outside [0, 1]");
        out[i] = rec[i];
    }
    return N4M_OK;
}

}  // extern "C"

namespace n4m::core {

n4m_status_t DrawSource::validate(Context& ctx) {
    bind(ctx);
    return n4m_draws_validate(&d_);
}

n4m_status_t DrawSource::finish(Context& ctx) {
    bind(ctx);
    return n4m_draws_finish(&d_);
}

n4m_status_t DrawSource::uniforms(Context& ctx, const char* site, std::size_t n,
                                  std::vector<double>& out) {
    bind(ctx);
    out.assign(n, 0.0);
    return n4m_draws_uniform(&d_, site, 0.0, 1.0, out.data(), n);
}

n4m_status_t DrawSource::uniform(Context& ctx, const char* site, double& out) {
    bind(ctx);
    return n4m_draws_uniform(&d_, site, 0.0, 1.0, &out, 1);
}

n4m_status_t DrawSource::normals(Context& ctx, const char* site, std::size_t n,
                                 std::vector<double>& out) {
    bind(ctx);
    out.assign(n, 0.0);
    return n4m_draws_normal(&d_, site, 0.0, 1.0, out.data(), n);
}

n4m_status_t DrawSource::normal(Context& ctx, const char* site, double& out) {
    bind(ctx);
    return n4m_draws_normal(&d_, site, 0.0, 1.0, &out, 1);
}

n4m_status_t DrawSource::permutation(Context& ctx, const char* site, std::size_t n,
                                     std::vector<std::int64_t>& out) {
    bind(ctx);
    out.resize(n);
    return n4m_draws_permutation(&d_, site, static_cast<std::int64_t>(n), out.data());
}

n4m_status_t DrawSource::choices(Context& ctx, const char* site, std::size_t k, std::size_t n,
                                 const std::vector<double>& weights,
                                 std::vector<std::int64_t>& out) {
    bind(ctx);
    out.assign(k, 0);
    if (!external()) {
        if (weights.empty()) {
            for (auto& v : out) v = static_cast<std::int64_t>(engine_bounded(&d_, n));
        } else {
            std::vector<double> cum(weights);
            std::partial_sum(cum.begin(), cum.end(), cum.begin());
            const double total = cum.back();
            for (auto& v : out) {
                const double u = engine_unit(&d_) * total;
                std::size_t j = 0;
                while (j + 1 < n && (cum[j] <= u || weights[j] <= 0.0)) ++j;
                v = static_cast<std::int64_t>(j);
            }
        }
        ++d_.calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = take(&d_, site, static_cast<std::int64_t>(k), rec);
    if (st != N4M_OK) return st;
    for (std::size_t i = 0; i < k; ++i) {
        if (!is_index(rec[i], static_cast<std::int64_t>(n)) ||
            (!weights.empty() && !(weights[static_cast<std::size_t>(rec[i])] > 0.0))) {
            return bad_record(&d_, site, "holds an index outside the sampled set");
        }
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t DrawSource::distinct(Context& ctx, const char* site, std::size_t k, std::size_t n,
                                  const std::vector<double>& weights,
                                  std::vector<std::int64_t>& out) {
    bind(ctx);
    out.assign(k, 0);
    if (!external() && weights.empty()) {
        // With equal weights the draw is one of the remaining indices. `taken` holds
        // the drawn ones in order, so taken[i] - i indices remain below taken[i].
        std::vector<std::size_t> taken;
        for (std::size_t drawn = 0; drawn < k; ++drawn) {
            const std::size_t remaining = n - drawn;
            const auto rank = std::min(static_cast<std::size_t>(engine_unit(&d_) *
                                                                static_cast<double>(remaining)),
                                       remaining - 1);
            std::size_t low = 0, high = drawn;
            while (low < high) {
                const std::size_t middle = (low + high) / 2;
                if (taken[middle] - middle <= rank) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            const std::size_t index = rank + low;
            taken.insert(taken.begin() + static_cast<std::ptrdiff_t>(low), index);
            out[drawn] = static_cast<std::int64_t>(index);
        }
        ++d_.calls;
        return N4M_OK;
    }
    if (!external()) {
        std::vector<double> w = weights;
        for (auto& v : out) {
            double total = 0.0;
            for (double x : w) total += x;
            const double u = engine_unit(&d_) * total;
            double acc = 0.0;
            std::size_t j = 0;
            for (; j + 1 < n; ++j) {
                if (w[j] <= 0.0) continue;
                acc += w[j];
                if (u < acc) break;
            }
            while (w[j] <= 0.0 && j > 0) --j;
            v = static_cast<std::int64_t>(j);
            w[j] = 0.0;
        }
        ++d_.calls;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = take(&d_, site, static_cast<std::int64_t>(k), rec);
    if (st != N4M_OK) return st;
    std::vector<bool> seen(n, false);
    for (std::size_t i = 0; i < k; ++i) {
        if (!is_index(rec[i], static_cast<std::int64_t>(n)) ||
            seen[static_cast<std::size_t>(rec[i])] ||
            (!weights.empty() && !(weights[static_cast<std::size_t>(rec[i])] > 0.0))) {
            return bad_record(&d_, site, "is not a set of distinct sampled indices");
        }
        seen[static_cast<std::size_t>(rec[i])] = true;
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

}  // namespace n4m::core
