// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/common/draws.hpp"

#include <cmath>
#include <numeric>

namespace n4m::core {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kUnit = 1.0 / 9007199254740992.0;  // 2^-53

bool is_index(double v, std::size_t n) noexcept {
    return std::isfinite(v) && v >= 0.0 && v < static_cast<double>(n) && std::floor(v) == v;
}

}  // namespace

n4m_status_t DrawSource::validate(Context& ctx) const {
    if (!external_) return N4M_OK;
    if (n_records_ < 0 || n_values_ < 0 || (n_records_ > 0 && lengths_ == nullptr) ||
        (n_values_ > 0 && values_ == nullptr)) {
        ctx.set_error("draws: lengths and values must be given together");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::int64_t total = 0;
    for (std::int64_t k = 0; k < n_records_; ++k) {
        if (lengths_[k] < 0 || lengths_[k] > n_values_ - total) {
            ctx.set_errorf("draws: record %lld has an invalid length", static_cast<long long>(k));
            return N4M_ERR_SHAPE_MISMATCH;
        }
        total += lengths_[k];
    }
    if (total != n_values_) {
        ctx.set_error("draws: the record lengths must add up to the number of values");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    return N4M_OK;
}

n4m_status_t DrawSource::next_record(Context& ctx, const char* site, std::size_t n,
                                     const double*& out) {
    if (calls_ >= n_records_) {
        ctx.set_errorf("draws exhausted: call %lld (%s) has no record",
                       static_cast<long long>(calls_), site);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::int64_t length = lengths_[calls_];
    if (length != static_cast<std::int64_t>(n)) {
        ctx.set_errorf("draws: record %lld (%s) has %lld values, expected %llu",
                       static_cast<long long>(calls_), site, static_cast<long long>(length),
                       static_cast<unsigned long long>(n));
        return N4M_ERR_SHAPE_MISMATCH;
    }
    out = values_ + offset_;
    offset_ += length;
    ++calls_;
    return N4M_OK;
}

std::uint64_t DrawSource::next_word() noexcept {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double DrawSource::next_unit() noexcept { return static_cast<double>(next_word() >> 11) * kUnit; }

double DrawSource::next_normal() noexcept {
    double u1 = next_unit();
    if (u1 < 1e-300) u1 = 1e-300;
    const double u2 = next_unit();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
}

std::uint64_t DrawSource::next_bounded(std::uint64_t upper) noexcept {
    return upper <= 1U ? 0U : next_word() % upper;
}

n4m_status_t DrawSource::uniforms(Context& ctx, const char* site, std::size_t n,
                                  std::vector<double>& out) {
    out.assign(n, 0.0);
    if (!external_) {
        for (double& v : out) v = next_unit();
        ++calls_;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = next_record(ctx, site, n, rec);
    if (st != N4M_OK) return st;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(rec[i] >= 0.0 && rec[i] <= 1.0)) {
            ctx.set_errorf("draws: record %lld (%s) holds a uniform outside [0, 1]",
                           static_cast<long long>(calls_ - 1), site);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        out[i] = rec[i];
    }
    return N4M_OK;
}

n4m_status_t DrawSource::uniform(Context& ctx, const char* site, double& out) {
    std::vector<double> v;
    const n4m_status_t st = uniforms(ctx, site, 1, v);
    if (st == N4M_OK) out = v[0];
    return st;
}

n4m_status_t DrawSource::normals(Context& ctx, const char* site, std::size_t n,
                                 std::vector<double>& out) {
    out.assign(n, 0.0);
    if (!external_) {
        for (double& v : out) v = next_normal();
        ++calls_;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = next_record(ctx, site, n, rec);
    if (st != N4M_OK) return st;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(rec[i])) {
            ctx.set_errorf("draws: record %lld (%s) holds a non-finite normal",
                           static_cast<long long>(calls_ - 1), site);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        out[i] = rec[i];
    }
    return N4M_OK;
}

n4m_status_t DrawSource::normal(Context& ctx, const char* site, double& out) {
    std::vector<double> v;
    const n4m_status_t st = normals(ctx, site, 1, v);
    if (st == N4M_OK) out = v[0];
    return st;
}

n4m_status_t DrawSource::permutation(Context& ctx, const char* site, std::size_t n,
                                     std::vector<std::int64_t>& out) {
    out.resize(n);
    if (!external_) {
        std::iota(out.begin(), out.end(), std::int64_t{0});
        for (std::size_t i = n; i > 1; --i) {
            const auto j = static_cast<std::size_t>(next_bounded(i));
            std::swap(out[i - 1], out[j]);
        }
        ++calls_;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = next_record(ctx, site, n, rec);
    if (st != N4M_OK) return st;
    std::vector<bool> seen(n, false);
    for (std::size_t i = 0; i < n; ++i) {
        if (!is_index(rec[i], n) || seen[static_cast<std::size_t>(rec[i])]) {
            ctx.set_errorf("draws: record %lld (%s) is not a permutation of 0..%llu",
                           static_cast<long long>(calls_ - 1), site,
                           static_cast<unsigned long long>(n == 0 ? 0 : n - 1));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        seen[static_cast<std::size_t>(rec[i])] = true;
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t DrawSource::choices(Context& ctx, const char* site, std::size_t k, std::size_t n,
                                 const std::vector<double>& weights,
                                 std::vector<std::int64_t>& out) {
    out.assign(k, 0);
    if (!external_) {
        if (weights.empty()) {
            for (auto& v : out) v = static_cast<std::int64_t>(next_bounded(n));
        } else {
            std::vector<double> cum(n);
            std::partial_sum(weights.begin(), weights.end(), cum.begin());
            const double total = cum.empty() ? 0.0 : cum.back();
            for (auto& v : out) {
                const double u = next_unit() * total;
                std::size_t j = 0;
                while (j + 1 < n && (cum[j] <= u || weights[j] <= 0.0)) ++j;
                v = static_cast<std::int64_t>(j);
            }
        }
        ++calls_;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = next_record(ctx, site, k, rec);
    if (st != N4M_OK) return st;
    for (std::size_t i = 0; i < k; ++i) {
        if (!is_index(rec[i], n) ||
            (!weights.empty() && !(weights[static_cast<std::size_t>(rec[i])] > 0.0))) {
            ctx.set_errorf("draws: record %lld (%s) holds an index outside the sampled set",
                           static_cast<long long>(calls_ - 1), site);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t DrawSource::distinct(Context& ctx, const char* site, std::size_t k, std::size_t n,
                                  const std::vector<double>& weights,
                                  std::vector<std::int64_t>& out) {
    out.assign(k, 0);
    if (!external_) {
        std::vector<double> w = weights.empty() ? std::vector<double>(n, 1.0) : weights;
        for (auto& v : out) {
            double total = 0.0;
            for (double x : w) total += x;
            const double u = next_unit() * total;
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
        ++calls_;
        return N4M_OK;
    }
    const double* rec = nullptr;
    n4m_status_t st = next_record(ctx, site, k, rec);
    if (st != N4M_OK) return st;
    std::vector<bool> seen(n, false);
    for (std::size_t i = 0; i < k; ++i) {
        if (!is_index(rec[i], n) || seen[static_cast<std::size_t>(rec[i])] ||
            (!weights.empty() && !(weights[static_cast<std::size_t>(rec[i])] > 0.0))) {
            ctx.set_errorf("draws: record %lld (%s) is not a set of distinct sampled indices",
                           static_cast<long long>(calls_ - 1), site);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        seen[static_cast<std::size_t>(rec[i])] = true;
        out[i] = static_cast<std::int64_t>(rec[i]);
    }
    return N4M_OK;
}

n4m_status_t DrawSource::finish(Context& ctx) const {
    if (external_ && calls_ != n_records_) {
        ctx.set_errorf("draws: %lld of %lld records were consumed; the sequence does not match "
                       "this procedure",
                       static_cast<long long>(calls_), static_cast<long long>(n_records_));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

}  // namespace n4m::core
