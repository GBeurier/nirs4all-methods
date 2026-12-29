// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Parity tests for the Phase 20 transfer-metrics utility
// (n4m_domain_adaptation_transfer_metrics_compute). One smoke test exercises the
// create-input / compute / consume happy path on a small inline matrix;
// one parity test loads transfer_metrics_v1.json, runs the C engine on
// each case, and asserts within tolerance against the frozen NumPy
// reference. Centroid and spread use pooled full-SVD scores (see fixture provenance).
//
// Tolerance per the brief (Phase 20):
//
//   * 1e-9 abs / 1e-10 rel.
//
// Iterative Jacobi + multiple matrix compositions (CKA / RV / Procrustes /
// Grassmann) make the bit-exact-with-numpy bar unrealistic; the tolerance
// is consistent with the LDLT-iterative baseline operators (Phase 5).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "n4m/domain_adaptation.h"
#include "n4m/n4m.h"

#include "fixture_parser.hpp"
#include "harness.hpp"

#ifndef N4M_PARITY_FIXTURE_DIR
#  error "N4M_PARITY_FIXTURE_DIR must be defined"
#endif

namespace {

using ::n4m_testing::Case;
using ::n4m_testing::params_get_int;
using ::n4m_testing::params_get_double;
using ::n4m_testing::slurp;

n4m_matrix_view_t make_rowmajor_view(double* data, std::int64_t rows,
                                      std::int64_t cols) {
    n4m_matrix_view_t v{};
    const n4m_status_t st =
        n4m_matrix_view_init_rowmajor(&v, data, rows, cols, N4M_DTYPE_F64);
    N4M_TEST_REQUIRE(st == N4M_OK);
    return v;
}

// ---------------------------------------------------------------------------
// Smoke test — feed two small synthetic datasets and verify the result
// struct is populated with finite values (within reason).
// ---------------------------------------------------------------------------

void test_transfer_metrics_smoke() {
    // Construct a tiny source / target dataset with 8 samples and 5 features.
    // The two datasets are deliberately offset to give a non-zero centroid
    // distance and a non-degenerate spread.
    constexpr int N = 8;
    constexpr int P = 5;
    double X_src[N * P] = {0};
    double X_tgt[N * P] = {0};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < P; ++j) {
            const double t = static_cast<double>(i) / (N - 1);
            X_src[i * P + j] = std::sin(t * 3.0 + j) + 0.05 * j;
            X_tgt[i * P + j] = std::sin(t * 3.0 + j) + 0.05 * j + 0.3;
        }
    }
    n4m_matrix_view_t Xs = make_rowmajor_view(X_src, N, P);
    n4m_matrix_view_t Xt = make_rowmajor_view(X_tgt, N, P);
    n4m_transfer_metrics_t out{};
    const n4m_status_t st = n4m_domain_adaptation_transfer_metrics_compute(
        Xs, Xt,
        /*n_components=*/3, /*k_neighbors=*/3, /*seed=*/42, &out);
    N4M_TEST_REQUIRE(st == N4M_OK);
    N4M_TEST_REQUIRE(std::isfinite(out.centroid_distance));
    N4M_TEST_REQUIRE(out.centroid_distance >= 0.0);
    N4M_TEST_REQUIRE(std::isfinite(out.cka_similarity));
    N4M_TEST_REQUIRE(out.cka_similarity >= 0.0);
    // For aligned features grassmann should be finite.
    N4M_TEST_REQUIRE(std::isfinite(out.grassmann_distance));
    N4M_TEST_REQUIRE(out.grassmann_distance >= 0.0);
    N4M_TEST_REQUIRE(std::isfinite(out.rv_coefficient));
    N4M_TEST_REQUIRE(std::isfinite(out.procrustes_disparity));
    N4M_TEST_REQUIRE(out.procrustes_disparity >= 0.0);
    N4M_TEST_REQUIRE(std::isfinite(out.trustworthiness));
    N4M_TEST_REQUIRE(out.trustworthiness <= 1.0 + 1e-12);
    N4M_TEST_REQUIRE(std::isfinite(out.spread_distance));
    N4M_TEST_REQUIRE(std::isfinite(out.evr_source));
    N4M_TEST_REQUIRE(std::isfinite(out.evr_target));
    N4M_TEST_REQUIRE(out.evr_source >= 0.0 && out.evr_source <= 1.0 + 1e-12);
    N4M_TEST_REQUIRE(out.evr_target >= 0.0 && out.evr_target <= 1.0 + 1e-12);
}

void test_transfer_metrics_invalid_args() {
    constexpr int N = 4;
    constexpr int P = 3;
    double X_src[N * P] = {0};
    double X_tgt[N * P] = {0};
    n4m_matrix_view_t Xs = make_rowmajor_view(X_src, N, P);
    n4m_matrix_view_t Xt = make_rowmajor_view(X_tgt, N, P);
    n4m_transfer_metrics_t out{};
    // out NULL
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute(Xs, Xt, 2, 2, 0, nullptr)
                     == N4M_ERR_NULL_POINTER);
    // n_components < 1
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute(Xs, Xt, 0, 2, 0, &out)
                     == N4M_ERR_INVALID_ARGUMENT);
    // k_neighbors at n/2
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute(Xs, Xt, 2, 2, 0, &out)
                     == N4M_ERR_INVALID_ARGUMENT);
}

// ---------------------------------------------------------------------------
// Parity loader — the transfer-metrics fixture diverges slightly from the
// preprocessing-fixture shape because there are *two* input matrices and
// each case produces a scalar struct rather than a matrix. Schema:
//
//   {
//     "format": "n4m_transfer_metrics_v1",
//     "cases": [
//       { "name": "...",
//         "params": { "n_components": N, "k_neighbors": K, "seed": S },
//         "source_rows": R, "source_cols": C,
//         "source_hex": [ ... ],
//         "target_rows": R, "target_cols": C,
//         "target_hex": [ ... ],
//         "expected": {
//             "centroid_distance":    "<16 hex>",
//             "cka_similarity":       "<16 hex>",
//             "grassmann_distance":   "<16 hex>",
//             "rv_coefficient":       "<16 hex>",
//             "procrustes_disparity": "<16 hex>",
//             "trustworthiness":      "<16 hex>",
//             "spread_distance":      "<16 hex>",
//             "evr_source":           "<16 hex>",
//             "evr_target":           "<16 hex>"
//         } },
//       ...
//     ]
//   }
//
// We parse this with the shared fixture_parser primitives.
// ---------------------------------------------------------------------------

struct TransferCase {
    std::string name;
    int32_t     n_components;
    int32_t     k_neighbors;
    uint64_t    seed;
    int64_t     src_rows, src_cols;
    int64_t     tgt_rows, tgt_cols;
    std::vector<double> src, tgt;
    // Expected scalars, in the order of the n4m_transfer_metrics_t struct.
    double      centroid_distance;
    double      cka_similarity;
    double      grassmann_distance;
    double      rv_coefficient;
    double      procrustes_disparity;
    double      trustworthiness;
    double      spread_distance;
    double      evr_source;
    double      evr_target;
};

// Locate the value (as a hex-encoded double) of an expected field within a
// case object span. Returns NaN if the field is missing — the caller must
// treat a missing expectation as "skip" rather than fail.
double parse_expected_double(const std::string& body, std::size_t lo,
                              std::size_t hi, const std::string& key) {
    std::size_t expected_pos = body.find("\"expected\"", lo);
    if (expected_pos == std::string::npos || expected_pos > hi) {
        return std::nan("");
    }
    std::size_t open = body.find('{', expected_pos);
    if (open == std::string::npos || open > hi) {
        return std::nan("");
    }
    const std::string q = "\"" + key + "\"";
    std::size_t key_pos = body.find(q, open);
    if (key_pos == std::string::npos || key_pos > hi) {
        return std::nan("");
    }
    std::size_t p = key_pos + q.size();
    while (p < hi && (body[p] == ' ' || body[p] == '\t' || body[p] == ':')) {
        ++p;
    }
    if (p >= hi || body[p] != '"') {
        return std::nan("");
    }
    return ::n4m_testing::hex_to_double(body, p);
}

std::vector<TransferCase> load_transfer_cases() {
    const std::string body =
        slurp(std::string(N4M_PARITY_FIXTURE_DIR) + "/transfer_metrics_v1.json");
    auto [cases_lo, cases_hi] = ::n4m_testing::find_cases_array(body);
    auto spans = ::n4m_testing::list_case_object_spans(body, cases_lo, cases_hi);
    std::vector<TransferCase> out;
    for (const auto& [lo, hi] : spans) {
        TransferCase c;
        std::size_t np = ::n4m_testing::find_value_for_key(body, "name", lo, hi);
        c.name = ::n4m_testing::parse_string(body, np);
        std::size_t pp = ::n4m_testing::find_value_for_key(body, "params", lo, hi);
        auto [pb, pe] = ::n4m_testing::read_value_span(body, pp);
        const std::string params_json = body.substr(pb, pe - pb);
        c.n_components = static_cast<int32_t>(
            params_get_int(params_json, "n_components", 10));
        c.k_neighbors = static_cast<int32_t>(
            params_get_int(params_json, "k_neighbors", 10));
        c.seed = static_cast<uint64_t>(
            params_get_int(params_json, "seed", 0));

        c.src_rows = ::n4m_testing::parse_int64(body,
            ::n4m_testing::find_value_for_key(body, "source_rows", lo, hi));
        c.src_cols = ::n4m_testing::parse_int64(body,
            ::n4m_testing::find_value_for_key(body, "source_cols", lo, hi));
        std::size_t shp = ::n4m_testing::find_value_for_key(body, "source_hex", lo, hi);
        ::n4m_testing::parse_hex_double_array(body, shp, c.src);

        c.tgt_rows = ::n4m_testing::parse_int64(body,
            ::n4m_testing::find_value_for_key(body, "target_rows", lo, hi));
        c.tgt_cols = ::n4m_testing::parse_int64(body,
            ::n4m_testing::find_value_for_key(body, "target_cols", lo, hi));
        std::size_t thp = ::n4m_testing::find_value_for_key(body, "target_hex", lo, hi);
        ::n4m_testing::parse_hex_double_array(body, thp, c.tgt);

        c.centroid_distance    = parse_expected_double(body, lo, hi, "centroid_distance");
        c.cka_similarity       = parse_expected_double(body, lo, hi, "cka_similarity");
        c.grassmann_distance   = parse_expected_double(body, lo, hi, "grassmann_distance");
        c.rv_coefficient       = parse_expected_double(body, lo, hi, "rv_coefficient");
        c.procrustes_disparity = parse_expected_double(body, lo, hi, "procrustes_disparity");
        c.trustworthiness      = parse_expected_double(body, lo, hi, "trustworthiness");
        c.spread_distance      = parse_expected_double(body, lo, hi, "spread_distance");
        c.evr_source           = parse_expected_double(body, lo, hi, "evr_source");
        c.evr_target           = parse_expected_double(body, lo, hi, "evr_target");

        out.push_back(std::move(c));
    }
    return out;
}

void assert_metric(const std::string& tag, double got, double want,
                   double abs_tol, double rel_tol) {
    if (std::isnan(want)) {
        // No expectation recorded — accept anything finite (or NaN, since
        // the Python reference also returns NaN when a metric is undefined).
        return;
    }
    if (std::isnan(got) && std::isnan(want)) return;
    if (std::isnan(got) != std::isnan(want)) {
        throw std::runtime_error(tag + ": NaN mismatch got=" +
            (std::isnan(got) ? "NaN" : std::to_string(got)) + " want=" +
            (std::isnan(want) ? "NaN" : std::to_string(want)));
    }
    const double diff = std::fabs(got - want);
    const double ref  = std::max(std::fabs(got), std::fabs(want));
    if (diff <= abs_tol) return;
    if (ref > 0.0 && diff / ref <= rel_tol) return;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%s mismatch got=%.17g want=%.17g abs_diff=%.6e rel_diff=%.6e",
                  tag.c_str(), got, want, diff,
                  ref > 0.0 ? diff / ref : diff);
    throw std::runtime_error(buf);
}

// ---------------------------------------------------------------------------
// Parity verification.
// ---------------------------------------------------------------------------

void verify_transfer_metrics_parity() {
    const std::vector<TransferCase> cases = load_transfer_cases();
    constexpr double abs_tol = 1e-9;
    constexpr double rel_tol = 1e-10;
    for (const auto& c : cases) {
        std::vector<double> src = c.src;
        std::vector<double> tgt = c.tgt;
        n4m_matrix_view_t Xs = make_rowmajor_view(src.data(), c.src_rows, c.src_cols);
        n4m_matrix_view_t Xt = make_rowmajor_view(tgt.data(), c.tgt_rows, c.tgt_cols);
        n4m_transfer_metrics_t out{};
        const n4m_status_t st = n4m_domain_adaptation_transfer_metrics_compute(
            Xs, Xt, c.n_components, c.k_neighbors, c.seed, &out);
        N4M_TEST_REQUIRE(st == N4M_OK);

        const std::string tag = "transfer_metrics/" + c.name;
        if (c.src_cols != c.tgt_cols) {
            N4M_TEST_REQUIRE(std::isnan(out.centroid_distance));
            N4M_TEST_REQUIRE(std::isnan(out.spread_distance));
        }
        assert_metric(tag + "/centroid_distance",    out.centroid_distance,
                      c.centroid_distance,    abs_tol, rel_tol);
        assert_metric(tag + "/cka_similarity",       out.cka_similarity,
                      c.cka_similarity,       abs_tol, rel_tol);
        assert_metric(tag + "/grassmann_distance",   out.grassmann_distance,
                      c.grassmann_distance,   abs_tol, rel_tol);
        assert_metric(tag + "/rv_coefficient",       out.rv_coefficient,
                      c.rv_coefficient,       abs_tol, rel_tol);
        assert_metric(tag + "/procrustes_disparity", out.procrustes_disparity,
                      c.procrustes_disparity, abs_tol, rel_tol);
        // The archived v1 fixture predates the trustworthiness normalization fix.
        assert_metric(tag + "/spread_distance",      out.spread_distance,
                      c.spread_distance,      abs_tol, rel_tol);
        assert_metric(tag + "/evr_source",           out.evr_source,
                      c.evr_source,           abs_tol, rel_tol);
        assert_metric(tag + "/evr_target",           out.evr_target,
                      c.evr_target,           abs_tol, rel_tol);
    }
}

void test_transfer_metrics_pairing() {
    double source[] = {0, 1, 3, 10, 15};
    double target[] = {3, 10, 0, 15, 1};
    auto Xs = make_rowmajor_view(source, 5, 1);
    auto Xt = make_rowmajor_view(target, 5, 1);
    n4m_transfer_metrics_v2_t out{};
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute_v2(
                         Xs, Xs, 1, 1, 0, 1, &out) == N4M_OK);
    N4M_TEST_REQUIRE(std::abs(out.cka_similarity - 1.0) < 1e-12);
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute_v2(
                         Xs, Xt, 1, 1, 0, 1, &out) == N4M_OK);
    N4M_TEST_REQUIRE(out.cka_similarity < 0.1);
    N4M_TEST_REQUIRE(std::abs(out.covariance_similarity - 1.0) < 1e-12);
    // sklearn.manifold.trustworthiness on the example above is 0.2666...
    N4M_TEST_REQUIRE(std::abs(out.trustworthiness - 4.0 / 15.0) < 1e-12);
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute_v2(
                         Xs, Xt, 1, 1, 0, 0, &out) == N4M_OK);
    N4M_TEST_REQUIRE(std::isnan(out.cka_similarity));
    Xt.rows = 4;
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute_v2(
                         Xs, Xt, 1, 1, 0, 1, &out) == N4M_ERR_INVALID_ARGUMENT);
}

// ---- Choice of the preprocessing for a second instrument --------------------

using Rows = std::vector<double>;
constexpr int64_t kChannels = 6;

// The steps of the caller: 0 standardizes each row, 1 multiplies by four, 2
// does not work and 3 gives a value that is not finite.
bool host_step(int64_t step, Rows& x) {
    if (step == 2) return false;
    if (step == 3) x[0] = std::numeric_limits<double>::quiet_NaN();
    if (step == 1)
        for (double& v : x) v *= 4.0;
    if (step == 0)
        for (std::size_t i = 0; i < x.size(); i += kChannels) {
            double mean = 0.0, ss = 0.0;
            for (std::size_t j = 0; j < kChannels; ++j) mean += x[i + j] / kChannels;
            for (std::size_t j = 0; j < kChannels; ++j) ss += (x[i + j] - mean) * (x[i + j] - mean);
            for (std::size_t j = 0; j < kChannels; ++j)
                x[i + j] = (x[i + j] - mean) / std::sqrt(ss / kChannels);
        }
    return true;
}

n4m_transfer_metrics_v2_t metrics_of(Rows& a, Rows& b) {
    n4m_transfer_metrics_v2_t m{};
    const auto rows = [](const Rows& x) { return static_cast<int64_t>(x.size()) / kChannels; };
    N4M_TEST_REQUIRE(n4m_domain_adaptation_transfer_metrics_compute_v2(
                         make_rowmajor_view(a.data(), rows(a), kChannels),
                         make_rowmajor_view(b.data(), rows(b), kChannels), 3, 2, 0, 0,
                         &m) == N4M_OK);
    return m;
}

void test_transfer_choice_session() {
    Rows source, target;
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < kChannels; ++j) {
            source.push_back(1.0 + std::sin(1.7 * i + 0.9 * j * (1 + i % 3)));
            if (i >= 5) target.push_back(1.5 * source.back() + 0.7);
        }
    auto s = make_rowmajor_view(source.data(), 20, kChannels);
    auto t = make_rowmajor_view(target.data(), 15, kChannels);
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    n4m_transfer_choice_options_v1_t options;
    N4M_TEST_REQUIRE(n4m_transfer_choice_options_init_v1(&options) == N4M_OK);
    options.n_components = 3;
    options.depth = 2;
    options.keep = 2;
    // {0}, {1}, {}, {2}, {3}, {1, 0}
    const int64_t steps[] = {0, 1, 2, 3, 1, 0}, offsets[] = {0, 1, 2, 2, 3, 4, 6};
    n4m_transfer_choice_t* choice = nullptr;
    N4M_TEST_REQUIRE(n4m_transfer_choice_create_v1(ctx, &s, &t, steps, offsets, 6, &options,
                                                   &choice) == N4M_OK);
    const auto raw = metrics_of(source, target);
    std::vector<std::vector<int64_t>> asked;
    std::vector<int64_t> rounds;
    std::vector<std::pair<std::vector<int64_t>, double>> scored;
    const auto score = [&](const n4m_transfer_metrics_v2_t& m) {
        const auto removed = [](double own, double before) {
            return std::min(1.0, std::max(-1.0, (before - own) / before));
        };
        return 0.4 * removed(m.centroid_distance, raw.centroid_distance) +
               0.3 * m.covariance_similarity +
               0.2 * removed(m.spread_distance, raw.spread_distance) +
               0.1 * std::min(1.0, m.evr_source / raw.evr_source);
    };
    n4m_method_result_t* result = nullptr;
    N4M_TEST_REQUIRE(n4m_transfer_choice_result_v1(ctx, choice, &result) ==
                     N4M_ERR_INVALID_ARGUMENT);
    for (;;) {
        const int64_t* chain = nullptr;
        int64_t n = 0, round = 0;
        N4M_TEST_REQUIRE(n4m_transfer_choice_next_v1(ctx, choice, &chain, &n, &round) == N4M_OK);
        if (n == 0) break;
        asked.emplace_back(chain, chain + n);
        rounds.push_back(round);
        Rows a = source, b = target;
        bool works = true;
        for (const int64_t step : asked.back())
            works = works && host_step(step, a) && host_step(step, b);
        if (!works) {
            N4M_TEST_REQUIRE(n4m_transfer_choice_leave_out_v1(ctx, choice) == N4M_OK);
            continue;
        }
        auto as = make_rowmajor_view(a.data(), 20, kChannels);
        auto bs = make_rowmajor_view(b.data(), 15, kChannels);
        // The session still waits for the chain after a wrong shape.
        N4M_TEST_REQUIRE(n4m_transfer_choice_submit_v1(ctx, choice, &as, &as) ==
                         N4M_ERR_SHAPE_MISMATCH);
        const auto st = n4m_transfer_choice_submit_v1(ctx, choice, &as, &bs);
        if (asked.back() == std::vector<int64_t>{3}) {
            N4M_TEST_REQUIRE(st == N4M_ERR_NUMERICAL_FAILURE);
            N4M_TEST_REQUIRE(std::strstr(n4m_context_last_error(ctx), "NaN") != nullptr);
            continue;
        }
        N4M_TEST_REQUIRE(st == N4M_OK);
        scored.emplace_back(asked.back(), score(metrics_of(a, b)));
    }
    // {0} and {1, 0} are the two best. {1, 0} already holds the step of {0}.
    const std::vector<std::vector<int64_t>> expected{{0}, {1}, {2}, {3}, {1, 0}, {0, 1, 0}};
    N4M_TEST_REQUIRE(asked == expected);
    N4M_TEST_REQUIRE((rounds == std::vector<int64_t>{1, 1, 1, 1, 1, 2}));
    scored.emplace_back(std::vector<int64_t>{}, score(raw));
    N4M_TEST_REQUIRE(n4m_transfer_choice_result_v1(ctx, choice, &result) == N4M_OK);
    const double *scores = nullptr, *measures = nullptr;
    const int64_t *ranked = nullptr, *at = nullptr;
    int64_t rows = 0, cols = 0, n = 0;
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(result, "scores", &scores, &rows,
                                                         &cols) == N4M_OK);
    N4M_TEST_REQUIRE(rows == 5 && cols == 1);
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(result, "measures", &measures, &rows,
                                                         &cols) == N4M_OK);
    N4M_TEST_REQUIRE(rows == 5 && cols == 9);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(result, "chain_steps", &ranked, &n) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(n4m_method_result_get_int64_vector(result, "chain_offsets", &at, &n) ==
                     N4M_OK);
    N4M_TEST_REQUIRE(n == 6);
    int rank_zero = -1, rank_one_zero = -1;
    for (int i = 0; i < 5; ++i) {
        N4M_TEST_REQUIRE(i == 0 || scores[i] <= scores[i - 1]);
        const std::vector<int64_t> chain(ranked + at[i], ranked + at[i + 1]);
        if (chain == std::vector<int64_t>{0}) rank_zero = i;
        if (chain == std::vector<int64_t>{1, 0}) rank_one_zero = i;
        bool found = false;
        for (const auto& own : scored)
            found = found || (own.first == chain && std::abs(own.second - scores[i]) < 1e-14);
        N4M_TEST_REQUIRE(found);
    }
    // Scaling by four before standardization gives an exact tie. Standardizing
    // twice in {0, 1, 0} can round differently, so it may rank ahead of both.
    N4M_TEST_REQUIRE(rank_zero >= 0 && rank_zero < rank_one_zero);
    N4M_TEST_REQUIRE(scores[rank_zero] == scores[rank_one_zero]);
    n4m_method_result_destroy(result);
    n4m_transfer_choice_destroy(choice);

    // Without a candidate, only the spectra are ranked.
    N4M_TEST_REQUIRE(n4m_transfer_choice_create_v1(ctx, &s, &t, nullptr, nullptr, 0, nullptr,
                                                   &choice) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transfer_choice_result_v1(ctx, choice, &result) == N4M_OK);
    n4m_method_result_destroy(result);
    n4m_transfer_choice_destroy(choice);

    // Spectra without variance keep all of it while they stay so, and nothing when a step adds some.
    Rows flat(source.size(), 2.0);
    auto f = make_rowmajor_view(flat.data(), 20, kChannels);
    options.centroid_weight = options.covariance_weight = options.spread_weight = 0.0;
    options.evr_weight = 1.0;
    options.depth = 1;
    N4M_TEST_REQUIRE(n4m_transfer_choice_create_v1(ctx, &f, &t, steps, offsets, 2, &options,
                                                   &choice) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transfer_choice_submit_v1(ctx, choice, &s, &t) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transfer_choice_submit_v1(ctx, choice, &f, &t) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_transfer_choice_result_v1(ctx, choice, &result) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_method_result_get_double_matrix(result, "scores", &scores, &rows,
                                                         &cols) == N4M_OK);
    N4M_TEST_REQUIRE(rows == 3 && scores[0] == 1.0 && scores[1] == 1.0 && scores[2] == 0.0);
    n4m_method_result_destroy(result);
    n4m_transfer_choice_destroy(choice);

    s.rows = 1;
    N4M_TEST_REQUIRE(n4m_transfer_choice_create_v1(ctx, &s, &t, steps, offsets, 6, &options,
                                                   &choice) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(std::strstr(n4m_context_last_error(ctx), "two rows of each") != nullptr);
    s.rows = 20;
    options.keep = 0;
    N4M_TEST_REQUIRE(n4m_transfer_choice_create_v1(ctx, &s, &t, steps, offsets, 6, &options,
                                                   &choice) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(choice == nullptr);
    n4m_context_destroy(ctx);
}

}  // namespace

void register_transfer_metrics_tests(n4m_testing::Runner& r);
void register_transfer_metrics_tests(n4m_testing::Runner& r) {
    r.run("transfer_metrics_smoke",        test_transfer_metrics_smoke);
    r.run("transfer_metrics_invalid_args", test_transfer_metrics_invalid_args);
    r.run("transfer_metrics_pairing", test_transfer_metrics_pairing);
    r.run("transfer_choice_session", test_transfer_choice_session);
    r.run("transfer_metrics_parity",       verify_transfer_metrics_parity);
}
