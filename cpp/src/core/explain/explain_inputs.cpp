// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// What an explanation needs before its session: the rows of the background, the
// groups of columns, and the affine form of a model known by its predictions.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/explain/explain_internal.hpp"

namespace n4m::explain {

namespace {

constexpr int64_t kGroupWidth = 20;
constexpr int64_t kExactGroups = 16;

using Digest = std::array<std::uint32_t, 8>;

// SHA-256 (FIPS 180-4) of a text shorter than 56 bytes: one block.
Digest sha256(const std::string& text) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    std::uint32_t w[64] = {};
    for (std::size_t i = 0; i < text.size(); ++i)
        w[i / 4] |= static_cast<std::uint32_t>(static_cast<unsigned char>(text[i])) << (24 - 8 * (i % 4));
    w[text.size() / 4] |= std::uint32_t{0x80} << (24 - 8 * (text.size() % 4));
    w[15] = static_cast<std::uint32_t>(8 * text.size());
    const auto turn = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (int i = 16; i < 64; ++i) {
        const std::uint32_t a = w[i - 15], b = w[i - 2];
        w[i] = w[i - 16] + (turn(a, 7) ^ turn(a, 18) ^ (a >> 3)) + w[i - 7] +
               (turn(b, 17) ^ turn(b, 19) ^ (b >> 10));
    }
    const Digest start = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    Digest s = start;
    for (int i = 0; i < 64; ++i) {
        const std::uint32_t one = s[7] + (turn(s[4], 6) ^ turn(s[4], 11) ^ turn(s[4], 25)) +
                                  ((s[4] & s[5]) ^ (~s[4] & s[6])) + k[i] + w[i];
        const std::uint32_t two = (turn(s[0], 2) ^ turn(s[0], 13) ^ turn(s[0], 22)) +
                                  ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
        s = {one + two, s[0], s[1], s[2], s[3] + one, s[4], s[5], s[6]};
    }
    for (std::size_t i = 0; i < 8; ++i) s[i] += start[i];
    return s;
}

// The mean row of the background, and the move of each column: to the farthest
// value of the two tables, or by the size of the mean when all are equal.
n4m_status_t affine_design(n4m_context_t* ctx, const n4m_matrix_view_t* X,
                           const n4m_matrix_view_t* background, std::vector<double>& known,
                           std::vector<double>& center, std::vector<double>& moved) {
    n4m_status_t st = validate_f64_view(ctx, X, "X", 1);
    if (st == N4M_OK) st = validate_f64_view(ctx, background, "background", 1);
    if (st != N4M_OK) return st;
    if (background->cols != X->cols)
        return fail(ctx, N4M_ERR_SHAPE_MISMATCH,
                    "background must have the same number of columns as X");
    std::vector<double> rows;
    if (!copy_finite_rowmajor(*X, known) || !copy_finite_rowmajor(*background, rows))
        return fail(ctx, N4M_ERR_NUMERICAL_FAILURE, "X or background holds NaN or infinity");
    const auto p = static_cast<std::size_t>(X->cols);
    center.assign(p, 0.0);
    for (std::size_t i = 0; i < rows.size(); ++i) center[i % p] += rows[i];
    for (double& value : center) value /= static_cast<double>(background->rows);
    known.insert(known.end(), rows.begin(), rows.end());
    std::vector<double> step(p, 0.0);
    for (std::size_t i = 0; i < known.size(); ++i) {
        const double distance = known[i] - center[i % p];
        if (std::abs(distance) > std::abs(step[i % p])) step[i % p] = distance;
    }
    moved.resize(p);
    for (std::size_t j = 0; j < p; ++j)
        moved[j] = center[j] + (step[j] == 0.0 ? std::max(std::abs(center[j]), 1.0) : step[j]);
    return N4M_OK;
}

}  // namespace

n4m_status_t background_rows(n4m_context_t* ctx, const int64_t* rows, int64_t n_rows,
                             int64_t count, uint64_t seed, int64_t* out, int64_t out_size,
                             int64_t* out_count) {
    if (rows == nullptr || out == nullptr || out_count == nullptr)
        return fail(ctx, N4M_ERR_NULL_POINTER, "rows, out or out_count is NULL");
    if (n_rows < 1 || count < 1)
        return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "n_rows and count must be >= 1");
    const int64_t kept = std::min(count, n_rows);
    if (out_size < kept)
        return fail(ctx, N4M_ERR_SHAPE_MISMATCH, "out holds fewer rows than the draw");
    std::vector<std::pair<Digest, int64_t>> drawn;
    for (int64_t i = 0; i < n_rows; ++i) {
        if (rows[i] < 0) return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "a row number is negative");
        drawn.emplace_back(sha256(std::to_string(seed) + ":" + std::to_string(rows[i])), rows[i]);
    }
    std::sort(drawn.begin(), drawn.end());
    for (int64_t i = 0; i < kept; ++i) out[i] = drawn[static_cast<std::size_t>(i)].second;
    std::sort(out, out + kept);
    *out_count = kept;
    return N4M_OK;
}

n4m_status_t default_group_width(n4m_context_t* ctx, int32_t method, int64_t n_features,
                                 int64_t* out_width) {
    if (out_width == nullptr) return fail(ctx, N4M_ERR_NULL_POINTER, "out_width is NULL");
    if (n_features < 1) return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "n_features must be >= 1");
    if (method < N4M_EXPLAIN_LINEAR || method > N4M_EXPLAIN_GRADIENT)
        return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "unknown explanation method");
    if (method == N4M_EXPLAIN_LINEAR || method == N4M_EXPLAIN_GRADIENT)
        *out_width = 1;
    else if (method == N4M_EXPLAIN_EXACT_SHAP)
        *out_width = 1 + (n_features - 1) / kExactGroups;
    else
        *out_width = n_features > kGroupWidth ? kGroupWidth : 1;
    return N4M_OK;
}

n4m_status_t groups_by_source(n4m_context_t* ctx, int64_t n_features, int64_t width,
                              const int64_t* source_starts, int64_t n_sources,
                              int64_t* feature_group, int64_t feature_group_size,
                              int64_t* out_n_groups) {
    if (feature_group == nullptr || out_n_groups == nullptr ||
        (n_sources > 0 && source_starts == nullptr))
        return fail(ctx, N4M_ERR_NULL_POINTER, "feature_group, out_n_groups or source_starts is NULL");
    if (n_features < 1 || width < 1 || n_sources < 0)
        return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "n_features and width must be >= 1");
    if (feature_group_size < n_features)
        return fail(ctx, N4M_ERR_SHAPE_MISMATCH, "feature_group holds fewer than n_features codes");
    for (int64_t s = 0; s < n_sources; ++s) {
        const int64_t before = s == 0 ? 0 : source_starts[s - 1];
        if (source_starts[s] < before || source_starts[s] > n_features ||
            (s == 0 && source_starts[s] != 0))
            return fail(ctx, N4M_ERR_INVALID_ARGUMENT,
                        "source_starts must start at 0, never fall and stay within the columns");
    }
    int64_t group = 0;
    const int64_t sources = std::max<int64_t>(n_sources, 1);
    for (int64_t s = 0; s < sources; ++s) {
        const int64_t first = n_sources == 0 ? 0 : source_starts[s];
        const int64_t last = s + 1 < n_sources ? source_starts[s + 1] : n_features;
        for (int64_t j = first; j < last; ++j) feature_group[j] = group + (j - first) / width;
        if (last > first) group += 1 + (last - first - 1) / width;
    }
    *out_n_groups = group;
    return N4M_OK;
}

n4m_status_t affine_probes(n4m_context_t* ctx, const n4m_matrix_view_t* X,
                           const n4m_matrix_view_t* background, int64_t first, int64_t count,
                           double* out_rows, int64_t out_size) {
    std::vector<double> known, center, moved;
    const n4m_status_t st = affine_design(ctx, X, background, known, center, moved);
    if (st != N4M_OK) return st;
    if (out_rows == nullptr) return fail(ctx, N4M_ERR_NULL_POINTER, "out_rows is NULL");
    const int64_t p = X->cols;
    int64_t cells = 0;
    if (first < 0 || count < 1 || count > p + 1 - first)
        return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "there are n_features + 1 probes, from 0");
    if (!checked_mul(count, p, cells) || out_size < cells)
        return fail(ctx, N4M_ERR_SHAPE_MISMATCH, "out_rows holds fewer cells than the probes");
    for (int64_t i = 0; i < count; ++i) {
        std::copy(center.begin(), center.end(), out_rows + i * p);
        const int64_t column = first + i - 1;
        if (column >= 0) out_rows[i * p + column] = moved[static_cast<std::size_t>(column)];
    }
    return N4M_OK;
}

n4m_status_t affine_form(n4m_context_t* ctx, const n4m_matrix_view_t* X,
                         const n4m_matrix_view_t* background,
                         const n4m_matrix_view_t* probe_predictions,
                         const n4m_matrix_view_t* x_predictions,
                         const n4m_matrix_view_t* background_predictions, double tolerance,
                         double* coefficients, int64_t coefficients_size, double* intercept,
                         int64_t intercept_size, double* reference, int64_t reference_size,
                         int32_t* out_follows) {
    std::vector<double> known, center, moved;
    n4m_status_t st = affine_design(ctx, X, background, known, center, moved);
    if (st == N4M_OK) st = validate_f64_view(ctx, probe_predictions, "probe_predictions", 1);
    if (st == N4M_OK) st = validate_f64_view(ctx, x_predictions, "x_predictions", 1);
    if (st == N4M_OK)
        st = validate_f64_view(ctx, background_predictions, "background_predictions", 1);
    if (st != N4M_OK) return st;
    if (coefficients == nullptr || intercept == nullptr || reference == nullptr ||
        out_follows == nullptr)
        return fail(ctx, N4M_ERR_NULL_POINTER, "an output of the affine form is NULL");
    if (!std::isfinite(tolerance) || tolerance < 0.0)
        return fail(ctx, N4M_ERR_INVALID_ARGUMENT, "tolerance must be finite and >= 0");
    const int64_t p = X->cols, q = probe_predictions->cols;
    if (probe_predictions->rows != p + 1 || x_predictions->rows != X->rows ||
        background_predictions->rows != background->rows || x_predictions->cols != q ||
        background_predictions->cols != q)
        return fail(ctx, N4M_ERR_SHAPE_MISMATCH,
                    "each table of predictions needs one row for each row and the same outputs");
    int64_t cells = 0;
    if (!checked_mul(p, q, cells) || coefficients_size < cells || intercept_size < q ||
        reference_size < p)
        return fail(ctx, N4M_ERR_SHAPE_MISMATCH, "an output of the affine form is too small");
    for (int64_t j = 0; j < p; ++j) {
        const auto column = static_cast<std::size_t>(j);
        // The move that the probe row really holds, after rounding.
        const double step = moved[column] - center[column];
        reference[j] = center[column];
        for (int64_t o = 0; o < q; ++o)
            coefficients[j * q + o] =
                (view_at(*probe_predictions, j + 1, o) - view_at(*probe_predictions, 0, o)) / step;
    }
    const auto line = [&](const double* row, int64_t o) {
        double sum = 0.0;
        for (int64_t j = 0; j < p; ++j)
            sum += ((row ? row[j] : 0.0) - reference[j]) * coefficients[j * q + o];
        return view_at(*probe_predictions, 0, o) + sum;
    };
    bool follows = true;
    const int64_t n = X->rows + background->rows;
    for (int64_t o = 0; o < q; ++o) {
        const auto predicted = [&](int64_t i) {
            return i < X->rows ? view_at(*x_predictions, i, o)
                               : view_at(*background_predictions, i - X->rows, o);
        };
        double scale = 1.0;
        for (int64_t i = 0; i < n; ++i) scale = std::fmax(scale, std::abs(predicted(i)));
        for (int64_t i = 0; i < n && follows; ++i)
            follows = std::abs(line(known.data() + i * p, o) - predicted(i)) <= tolerance * scale;
        intercept[o] = line(nullptr, o);
    }
    *out_follows = follows ? 1 : 0;
    return N4M_OK;
}

}  // namespace n4m::explain
