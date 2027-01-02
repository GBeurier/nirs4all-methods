// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Qualification of the statistics, clustering and assignment procedure roles
// (diagnostics.adjusted_rand_index ... diagnostics.variance_components) run
// through n4m_procedure_run. Each role is compared bitwise with its dedicated
// C entry point on the same data, is deterministic, gives the same result on a
// column-major X, publishes group-indexed results under the ascending
// identifiers, and refuses missing or unused inputs. Refusals that come from
// the kernel (numerical domain, argument and limit errors) must carry the
// status and context message of the direct call.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/method_result.hpp"
#include "harness.hpp"
#include "n4m/n4m.h"

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) throw std::runtime_error(std::string(#expr) + " @" + current_); \
    } while (0)

namespace {

std::string current_;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

struct ResultDeleter {
    void operator()(n4m_method_result_t* r) const { n4m_method_result_destroy(r); }
};
using Result = std::unique_ptr<n4m_method_result_t, ResultDeleter>;

struct ParamsHandle {
    n4m_params_t* p = nullptr;
    ParamsHandle() = default;
    ParamsHandle(const ParamsHandle&) = delete;
    ParamsHandle& operator=(const ParamsHandle&) = delete;
    ~ParamsHandle() { n4m_params_destroy(p); }
};

n4m_matrix_view_t rowmajor(const std::vector<double>& v, int64_t rows, int64_t cols) {
    n4m_matrix_view_t view{};
    CHECK(n4m_matrix_view_init_rowmajor(&view, const_cast<double*>(v.data()), rows, cols,
                                        N4M_DTYPE_F64) == N4M_OK);
    return view;
}

std::vector<double> transposed(const std::vector<double>& v, int64_t rows, int64_t cols) {
    std::vector<double> t(v.size());
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            t[static_cast<size_t>(j * rows + i)] = v[static_cast<size_t>(i * cols + j)];
        }
    }
    return t;
}

n4m_matrix_view_t colmajor(const std::vector<double>& t, int64_t rows, int64_t cols) {
    n4m_matrix_view_t view{};
    CHECK(n4m_matrix_view_init_colmajor(&view, const_cast<double*>(t.data()), rows, cols,
                                        N4M_DTYPE_F64) == N4M_OK);
    return view;
}

// Deterministic values on a 1/1000 grid in [0.5, 1.5): no tiny gaps, so every
// numerical domain of the kernels holds.
double grid(int64_t a, int64_t b) {
    return 0.5 + static_cast<double>((a * 7919 + b * 104729 + 13 + a * b * 31) % 1000) / 1000.0;
}

std::vector<double> table(int64_t rows, int64_t cols, int64_t salt) {
    std::vector<double> v;
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) v.push_back(grid(i + salt, j + 3 * salt));
    }
    return v;
}

bool same_bits(const double* a, const double* b, size_t n) {
    return n == 0 || std::memcmp(a, b, n * sizeof(double)) == 0;
}

// Every named output of two results, bitwise.
bool same_result(const n4m_method_result_t& a, const n4m_method_result_t& b) {
    if (a.double_arrays.size() != b.double_arrays.size() || a.int_arrays != b.int_arrays ||
        a.int64_arrays != b.int64_arrays || a.double_shapes != b.double_shapes ||
        a.scalars.size() != b.scalars.size()) {
        return false;
    }
    for (const auto& [name, values] : a.double_arrays) {
        const auto it = b.double_arrays.find(name);
        if (it == b.double_arrays.end() || it->second.size() != values.size() ||
            !same_bits(values.data(), it->second.data(), values.size())) {
            return false;
        }
    }
    for (const auto& [name, value] : a.scalars) {
        const auto it = b.scalars.find(name);
        if (it == b.scalars.end() || !same_bits(&value, &it->second, 1)) return false;
    }
    return true;
}

bool scalar_is(const n4m_method_result_t& r, const char* name, double expected) {
    const auto it = r.scalars.find(name);
    return it != r.scalars.end() && same_bits(&it->second, &expected, 1);
}

bool doubles_are(const n4m_method_result_t& r, const char* name, int64_t rows, int64_t cols,
                 const std::vector<double>& expected) {
    const auto v = r.double_arrays.find(name);
    const auto s = r.double_shapes.find(name);
    return v != r.double_arrays.end() && s != r.double_shapes.end() && s->second.first == rows &&
           s->second.second == cols && v->second.size() == expected.size() &&
           same_bits(v->second.data(), expected.data(), expected.size());
}

bool ints_are(const n4m_method_result_t& r, const char* name, const std::vector<int64_t>& expected) {
    const auto it = r.int64_arrays.find(name);
    return it != r.int64_arrays.end() && it->second == expected;
}

// ---- Role invocation -----------------------------------------------------

struct Outcome {
    n4m_status_t status = N4M_OK;
    std::string message;
    Result result;
};

int32_t index_of(const char* id) {
    int32_t index = -1;
    CHECK(n4m_method_find(id, &index) == N4M_OK);
    return index;
}

void make_params(n4m_context_t* ctx, const char* id, ParamsHandle& params) {
    CHECK(n4m_params_create(ctx, index_of(id), &params.p) == N4M_OK);
}

n4m_fit_inputs_v1_t inputs_of(const n4m_matrix_view_t* X) {
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = X;
    return in;
}

Outcome run_role(n4m_context_t* ctx, const char* id, const ParamsHandle* params,
                 const n4m_fit_inputs_v1_t& in) {
    Outcome o;
    n4m_method_result_t* raw = nullptr;
    o.status = n4m_procedure_run(ctx, index_of(id), params != nullptr ? params->p : nullptr, &in,
                                 &raw);
    o.result.reset(raw);
    o.message = n4m_context_last_error(ctx);
    return o;
}

std::string message_of(n4m_context_t* ctx) { return n4m_context_last_error(ctx); }

// The role is refused with the status and context message of the direct call.
void same_refusal(const Outcome& role, n4m_status_t direct, const std::string& direct_message) {
    CHECK(role.status != N4M_OK && role.status == direct);
    CHECK(role.message == direct_message);
    CHECK(role.result == nullptr);
}

n4m_status_t not_ok(n4m_status_t status) { return status; }

struct Declared {
    const char* id;
    n4m_input_requirement_t y, labels, groups, target_domain;
};

// ---- Manifest ------------------------------------------------------------

void test_preflight(n4m_context_t* ctx) {
    const auto x = table(8, 6, 3), t = transposed(x, 8, 6), y = table(8, 1, 0);
    const auto X = rowmajor(x, 8, 6), T = colmajor(t, 8, 6), Y = rowmajor(y, 8, 1);
    const int64_t groups[] = {0, 0, 1, 1, 2, 2, 3, 3};
    for (const char* id : {"diagnostics.preflight_pca", "diagnostics.preflight_repeatability",
                            "diagnostics.preflight_noise_proxy", "diagnostics.preflight_snv",
                            "diagnostics.preflight_factor_association"}) {
        current_ = id;
        ParamsHandle params;
        make_params(ctx, id, params);
        auto in = inputs_of(&X);
        if (current_ == "diagnostics.preflight_noise_proxy") {
            CHECK(n4m_params_set_int(params.p, "window_length", 5) == N4M_OK);
            CHECK(n4m_params_set_int(params.p, "polyorder", 2) == N4M_OK);
        } else if (current_ == "diagnostics.preflight_factor_association") {
            in.Y = &Y;
            in.labels = groups;
            in.n_labels = 8;
        } else if (current_ != "diagnostics.preflight_pca") {
            in.groups = groups;
            in.n_groups = 8;
        }
        auto dense = run_role(ctx, id, &params, in);
        in.X = &T;
        auto strided = run_role(ctx, id, &params, in);
        CHECK(dense.status == N4M_OK && strided.status == N4M_OK);
        CHECK(same_result(*dense.result, *strided.result));
    }
}

void test_manifest(n4m_context_t*) {
    constexpr auto N = N4M_INPUT_NONE;
    constexpr auto R = N4M_INPUT_REQUIRED;
    constexpr auto O = N4M_INPUT_OPTIONAL;
    const Declared declared[] = {
        {"diagnostics.adjusted_rand_index", N, R, R, N},
        {"diagnostics.bh_adjust", N, N, N, N},
        {"diagnostics.classification_metrics", R, N, N, N},
        {"diagnostics.cluster_jaccard_matrix", N, R, R, N},
        {"diagnostics.correlation_test", R, N, N, N},
        {"diagnostics.energy_distance", N, N, R, N},
        {"diagnostics.factor_association_exact", R, R, N, N},
        {"diagnostics.group_means", N, N, R, N},
        {"diagnostics.hdbscan", N, N, N, N},
        {"diagnostics.holm_adjust", N, N, N, N},
        {"diagnostics.linear_sum_assignment", N, N, N, N},
        {"diagnostics.model_comparison", N, N, N, N},
        {"diagnostics.paired_bootstrap", O, N, O, N},
        {"diagnostics.pca_monitor", N, N, N, R},
        {"diagnostics.permanova", N, R, O, N},
        {"diagnostics.permdisp", N, N, R, N},
        {"diagnostics.regression_scores", R, N, N, N},
        {"diagnostics.preflight_pca", N, N, N, N},
        {"diagnostics.preflight_repeatability", N, N, R, N},
        {"diagnostics.preflight_snv", N, N, O, N},
        {"diagnostics.preflight_noise_proxy", N, N, N, N},
        {"diagnostics.preflight_factor_association", R, R, N, N},
        {"diagnostics.variance_components", N, N, R, N},
    };
    for (const Declared& d : declared) {
        current_ = d.id;
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index_of(d.id), &info) == N4M_OK);
        CHECK(info.kind == N4M_METHOD_PROCEDURE && info.roles == N4M_ROLE_GENERIC);
        CHECK(info.capabilities == 0 && std::strcmp(info.state_format, "") == 0);
        CHECK(info.inputs[N4M_FIT_INPUT_Y] == d.y);
        CHECK(info.inputs[N4M_FIT_INPUT_LABELS] == d.labels);
        CHECK(info.inputs[N4M_FIT_INPUT_GROUPS] == d.groups);
        CHECK(info.inputs[N4M_FIT_INPUT_TARGET_DOMAIN] == d.target_domain);
        for (const auto k : {N4M_FIT_INPUT_SAMPLE_WEIGHT, N4M_FIT_INPUT_FEATURE_GROUPS,
                             N4M_FIT_INPUT_BLOCKS, N4M_FIT_INPUT_AXIS, N4M_FIT_INPUT_FOLD_IDS,
                             N4M_FIT_INPUT_EXTERNAL_PARAMETER}) {
            CHECK(info.inputs[k] == N4M_INPUT_NONE);
        }
        // Procedures have no estimator form.
        n4m_estimator_t* est = nullptr;
    }
}

// Missing required and unused inputs are refused with a named message.
void check_input_contract(n4m_context_t* ctx, const char* id, const ParamsHandle* params,
                          const n4m_fit_inputs_v1_t& in, const std::vector<int64_t>& spare) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index_of(id), &info) == N4M_OK);
    auto refused = [&](const n4m_fit_inputs_v1_t& bad, const char* name) {
        const Outcome o = run_role(ctx, id, params, bad);
        CHECK(o.status == N4M_ERR_INVALID_ARGUMENT && o.result == nullptr);
        CHECK(o.message.find(name) != std::string::npos);
    };
    if (info.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_REQUIRED) {
        n4m_fit_inputs_v1_t bad = in;
        bad.Y = nullptr;
        refused(bad, "y");
    }
    if (info.inputs[N4M_FIT_INPUT_LABELS] == N4M_INPUT_REQUIRED) {
        n4m_fit_inputs_v1_t bad = in;
        bad.labels = nullptr;
        refused(bad, "labels");
    }
    if (info.inputs[N4M_FIT_INPUT_GROUPS] == N4M_INPUT_REQUIRED) {
        n4m_fit_inputs_v1_t bad = in;
        bad.groups = nullptr;
        refused(bad, "groups");
    }
    if (info.inputs[N4M_FIT_INPUT_TARGET_DOMAIN] == N4M_INPUT_REQUIRED) {
        n4m_fit_inputs_v1_t bad = in;
        bad.X_target = nullptr;
        refused(bad, "target_domain");
    }
    // fold_ids is declared by none of these roles.
    n4m_fit_inputs_v1_t extra = in;
    extra.fold_ids = spare.data();
    extra.n_fold_ids = static_cast<int64_t>(spare.size());
    refused(extra, "fold_ids");
    // A length that does not match the rows of X is a shape error.
    if (in.labels != nullptr) {
        n4m_fit_inputs_v1_t bad = in;
        bad.n_labels = in.n_labels - 1;
        const Outcome o = run_role(ctx, id, params, bad);
        CHECK(o.status == N4M_ERR_SHAPE_MISMATCH && o.message.find("labels") != std::string::npos);
    }
}

// Same inputs twice and on a column-major X give the same bits.
void check_repeatable(n4m_context_t* ctx, const char* id, const ParamsHandle* params,
                      const n4m_fit_inputs_v1_t& in, const std::vector<double>& x, int64_t rows,
                      int64_t cols, const Outcome& first) {
    CHECK(first.status == N4M_OK && first.result != nullptr);
    const Outcome again = run_role(ctx, id, params, in);
    CHECK(again.status == N4M_OK && same_result(*first.result, *again.result));
    const std::vector<double> t = transposed(x, rows, cols);
    const n4m_matrix_view_t Xc = colmajor(t, rows, cols);
    n4m_fit_inputs_v1_t strided = in;
    strided.X = &Xc;
    const Outcome other = run_role(ctx, id, params, strided);
    CHECK(other.status == N4M_OK && same_result(*first.result, *other.result));
}

// ---- Adjustments -----------------------------------------------------------

void test_adjustments(n4m_context_t* ctx) {
    const std::vector<double> p = {0.01, 0.04, 0.03, 0.2, 0.0, 1.0, 0.5, 0.04};
    const int64_t m = static_cast<int64_t>(p.size());
    const n4m_matrix_view_t X = rowmajor(p, m, 1);
    const std::vector<int64_t> spare(p.size(), 0);
    struct Case {
        const char* id;
        n4m_status_t (*direct)(n4m_context_t*, const double*, int64_t, double*);
    };
    const Case cases[] = {{"diagnostics.bh_adjust", n4m_stats_bh_adjust},
                          {"diagnostics.holm_adjust", n4m_preflight_holm_adjust}};
    for (const Case& c : cases) {
        current_ = c.id;
        std::vector<double> expected(p.size());
        CHECK(c.direct(ctx, p.data(), m, expected.data()) == N4M_OK);
        const n4m_fit_inputs_v1_t in = inputs_of(&X);
        const Outcome o = run_role(ctx, c.id, nullptr, in);
        CHECK(o.status == N4M_OK && o.result->double_arrays.size() == 1 &&
              o.result->scalars.empty());
        CHECK(doubles_are(*o.result, "adjusted", m, 1, expected));
        check_repeatable(ctx, c.id, nullptr, in, p, m, 1, o);
        check_input_contract(ctx, c.id, nullptr, in, spare);
        // A family with p-values outside [0, 1] or subnormal ones, and an X that is
        // not one column, are refused as the kernel (or the shape check) refuses.
        for (const double bad : {1.5, -0.1, kNaN, 1e-310}) {
            std::vector<double> q = p;
            q[2] = bad;
            const n4m_matrix_view_t Xq = rowmajor(q, m, 1);
            const n4m_status_t direct = c.direct(ctx, q.data(), m, expected.data());
            const std::string direct_message = message_of(ctx);
            CHECK(direct != N4M_OK);
            same_refusal(run_role(ctx, c.id, nullptr, inputs_of(&Xq)), direct, direct_message);
        }
        const std::vector<double> two = table(m, 2, 1);
        const n4m_matrix_view_t X2 = rowmajor(two, m, 2);
        const Outcome wide = run_role(ctx, c.id, nullptr, inputs_of(&X2));
        CHECK(wide.status == N4M_ERR_SHAPE_MISMATCH && wide.result == nullptr);
    }
    // R p.adjust oracle on one family: BH 0.01,0.03,0.04,0.2 -> 0.04,0.05333,0.05333,0.2.
    current_ = "bh oracle";
    const std::vector<double> family = {0.01, 0.04, 0.03, 0.2};
    const n4m_matrix_view_t Xf = rowmajor(family, 4, 1);
    const Outcome bh = run_role(ctx, "diagnostics.bh_adjust", nullptr, inputs_of(&Xf));
    const auto& adjusted = bh.result->double_arrays.at("adjusted");
    CHECK(std::fabs(adjusted[0] - 0.04) < 1e-15 && std::fabs(adjusted[1] - 0.16 / 3.0) < 1e-15 &&
          std::fabs(adjusted[2] - 0.16 / 3.0) < 1e-15 && adjusted[3] == 0.2);
}

// ---- Paired vectors ------------------------------------------------------------

void test_model_comparison(n4m_context_t* ctx) {
    current_ = "diagnostics.model_comparison";
    const std::vector<double> scores = {3, 5, 2, 1, 1, 4, 5, 1, 1, 6, 8, 2, 8, 1, 11, 3};
    const auto X = rowmajor(scores, 8, 2);
    auto in = inputs_of(&X);
    ParamsHandle params;
    make_params(ctx, current_.c_str(), params);
    CHECK(n4m_params_set_enum(params.p, "test", "wilcoxon") == N4M_OK);
    const auto o = run_role(ctx, current_.c_str(), &params, in);
    CHECK(o.status == N4M_OK);
    CHECK(o.result->scalars.at("p_value") == 0.3125);
    check_repeatable(ctx, current_.c_str(), &params, in, scores, 8, 2, o);
    CHECK(n4m_params_set_enum(params.p, "test", "corrected_t") == N4M_OK);
    CHECK(run_role(ctx, current_.c_str(), &params, in).status == N4M_ERR_INVALID_ARGUMENT);
}

void test_paired_bootstrap(n4m_context_t* ctx) {
    current_ = "diagnostics.paired_bootstrap";
    const std::vector<double> models = {1.0, 1.5, 2.0, 1.75, 3.25, 2.5, 3.75, 4.5, 5.5, 4.75, 6.0, 6.25};
    const std::vector<double> truth = {1, 2, 3, 4, 5, 6};
    const n4m_matrix_view_t X = rowmajor(models, 6, 2), Y = rowmajor(truth, 6, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.Y = &Y;
    ParamsHandle params;
    make_params(ctx, current_.c_str(), params);
    CHECK(n4m_params_set_enum(params.p, "metric", "rmse") == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "n_resamples", 199) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "seed", 9) == N4M_OK);
    const Outcome o = run_role(ctx, current_.c_str(), &params, in);
    CHECK(o.status == N4M_OK);
    // scipy.stats.bootstrap 1.17.1, paired=True, default_rng(9).
    const auto& interval = o.result->double_arrays.at("interval");
    CHECK(std::fabs(interval[0] + 0.28867513459481287) < 1e-14 &&
          std::fabs(interval[1] - 0.10213224560583888) < 1e-14);
    CHECK(std::fabs(o.result->scalars.at("standard_error") - 0.10482000418315196) < 1e-14);
    check_repeatable(ctx, current_.c_str(), &params, in, models, 6, 2, o);
    // One group for each row, with other codes in the same order: the same units.
    const std::vector<int64_t> codes = {-4, 0, 3, 8, 50, 1000};
    in.groups = codes.data();
    in.n_groups = 6;
    CHECK(same_result(*o.result, *run_role(ctx, current_.c_str(), &params, in).result));
}

void test_regression_scores(n4m_context_t* ctx) {
    current_ = "diagnostics.regression_scores";
    const int64_t n = 17;
    const std::vector<double> truth = table(n, 1, 2), predicted = table(n, 1, 5);
    const n4m_matrix_view_t X = rowmajor(predicted, n, 1), Y = rowmajor(truth, n, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.Y = &Y;
    double four[4];
    CHECK(n4m_stats_regression_scores(ctx, truth.data(), predicted.data(), n, four) == N4M_OK);
    const Outcome o = run_role(ctx, current_.c_str(), nullptr, in);
    CHECK(o.status == N4M_OK);
    CHECK(scalar_is(*o.result, "rmse", four[0]) && scalar_is(*o.result, "mae", four[1]));
    CHECK(scalar_is(*o.result, "r2_significand", four[2]) &&
          scalar_is(*o.result, "r2_exponent", four[3]));
    CHECK(four[3] == 0.0 && o.result->scalars.size() == 4);
    check_repeatable(ctx, current_.c_str(), nullptr, in, predicted, n, 1, o);
    check_input_contract(ctx, current_.c_str(), nullptr, in, std::vector<int64_t>(n, 0));
    // Constant targets support the finite, IEEE and historical NaN conventions.
    const std::vector<double> flat(n, 0.75);
    const n4m_matrix_view_t Yf = rowmajor(flat, n, 1);
    n4m_fit_inputs_v1_t constant = in;
    constant.Y = &Yf;
    CHECK(n4m_stats_regression_scores(ctx, flat.data(), predicted.data(), n, four) == N4M_OK);
    const Outcome finite = run_role(ctx, current_.c_str(), nullptr, constant);
    CHECK(finite.status == N4M_OK && scalar_is(*finite.result, "r2_significand", 0.0));
    CHECK(scalar_is(*finite.result, "rmse", four[0]));
    ParamsHandle convention;
    make_params(ctx, current_.c_str(), convention);
    CHECK(n4m_params_set_enum(convention.p, "constant_target", "undefined") == N4M_OK);
    const Outcome undefined = run_role(ctx, current_.c_str(), &convention, constant);
    CHECK(undefined.status == N4M_OK && std::isnan(undefined.result->scalars.at("r2_significand")));
    CHECK(n4m_params_set_enum(convention.p, "constant_target", "ieee") == N4M_OK);
    const Outcome ieee = run_role(ctx, current_.c_str(), &convention, constant);
    CHECK(ieee.status == N4M_OK &&
          ieee.result->scalars.at("r2_significand") == -std::numeric_limits<double>::infinity());
    // Outside the numerical domain: the kernel's refusal.
    std::vector<double> huge = predicted;
    huge[3] = 1e300;
    huge[4] = 1e-300;
    const n4m_matrix_view_t Xh = rowmajor(huge, n, 1);
    n4m_fit_inputs_v1_t out_of_domain = in;
    out_of_domain.X = &Xh;
    CHECK(n4m_stats_regression_scores(ctx, truth.data(), huge.data(), n, four) == N4M_OK);
    const Outcome scaled = run_role(ctx, current_.c_str(), nullptr, out_of_domain);
    CHECK(scaled.status == N4M_OK && scalar_is(*scaled.result, "rmse", four[0]) &&
          scalar_is(*scaled.result, "mae", four[1]) &&
          scalar_is(*scaled.result, "r2_significand", four[2]) &&
          scalar_is(*scaled.result, "r2_exponent", four[3]));
    // One column per operand.
    const std::vector<double> wide = table(n, 2, 1);
    const n4m_matrix_view_t Xw = rowmajor(wide, n, 2);
    n4m_fit_inputs_v1_t two_columns = in;
    two_columns.X = &Xw;
    CHECK(run_role(ctx, current_.c_str(), nullptr, two_columns).status == N4M_ERR_SHAPE_MISMATCH);
}

bool scalar_near(const n4m_method_result_t& r, const char* name, double expected) {
    const auto it = r.scalars.find(name);
    return it != r.scalars.end() &&
           std::fabs(it->second - expected) <= 1e-14 * std::max(1.0, std::fabs(expected));
}

// The expected values are derived by hand from the definitions.
void test_regression_metrics_descriptive(n4m_context_t* ctx) {
    const char* id = "diagnostics.regression_metrics";
    current_ = id;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const auto run = [&](const std::vector<double>& truth, const std::vector<double>& predicted,
                         const char* conventions) {
        const int64_t n = static_cast<int64_t>(truth.size());
        const n4m_matrix_view_t X = rowmajor(predicted, n, 1), Y = rowmajor(truth, n, 1);
        n4m_fit_inputs_v1_t in = inputs_of(&X);
        in.Y = &Y;
        ParamsHandle params;
        make_params(ctx, id, params);
        CHECK(n4m_params_set_enum(params.p, "conventions", conventions) == N4M_OK);
        return run_role(ctx, id, &params, in);
    };

    // Errors 1, 0, -1, 1, 2. SST 16, SSE 7, both rank vectors have one tie.
    const std::vector<double> truth = {1.0, 2.0, 2.0, 4.0, 6.0};
    const std::vector<double> predicted = {2.0, 2.0, 1.0, 5.0, 8.0};
    const Outcome o = run(truth, predicted, "descriptive");
    CHECK(o.status == N4M_OK && o.result->double_arrays.empty());
    const std::vector<std::pair<const char*, double>> scale_free = {
        {"explained_variance", 1.0 - 1.04 / 3.2},
        {"consistency", 1.0 - std::sqrt(7.0 / 16.0)},
        {"nrmse_range", std::sqrt(1.4) / 5.0},
        {"nmse", 7.0 / 16.0},
        {"nmae", 0.2},
        {"pearson_r", 22.0 / std::sqrt(16.0 * 33.2)},
        {"spearman_r", 29.0 / 38.0}};
    for (const auto& [name, value] : scale_free) CHECK(scalar_near(*o.result, name, value));
    CHECK(scalar_near(*o.result, "mse", 1.4) && scalar_near(*o.result, "max_error", 2.0));
    CHECK(scalar_near(*o.result, "median_ae", 1.0));
    CHECK(scalar_near(*o.result, "mape", (1.0 + 0.5 + 0.25 + 1.0 / 3.0) / 5.0));

    // The earlier conventions keep their outputs, and each contains the previous one.
    const Outcome standard = run(truth, predicted, "standard");
    const Outcome extended = run(truth, predicted, "extended");
    CHECK(standard.status == N4M_OK && extended.status == N4M_OK);
    CHECK(standard.result->scalars.size() == 8 && extended.result->scalars.size() == 17 &&
          o.result->scalars.size() == 28);
    for (const auto& [name, value] : standard.result->scalars)
        CHECK(scalar_is(*extended.result, name.c_str(), value));
    for (const auto& [name, value] : extended.result->scalars)
        CHECK(scalar_is(*o.result, name.c_str(), value));

    // A common offset leaves every centred statistic unchanged, bit for bit.
    std::vector<double> shifted_truth = truth, shifted = predicted;
    for (size_t i = 0; i < truth.size(); ++i) {
        shifted_truth[i] += 0x1p40;
        shifted[i] += 0x1p40;
    }
    const Outcome offset = run(shifted_truth, shifted, "descriptive");
    CHECK(offset.status == N4M_OK);
    for (const char* name : {"mse", "max_error", "median_ae", "explained_variance", "consistency",
                             "nmse", "nmae", "nrmse_range", "pearson_r", "spearman_r"})
        CHECK(scalar_is(*offset.result, name, o.result->scalars.at(name)));
    // Squared moments outside the double range keep the ratios.
    for (const double scale : {0x1p-600, 0x1p600}) {
        std::vector<double> t = truth, q = predicted;
        for (size_t i = 0; i < t.size(); ++i) {
            t[i] *= scale;
            q[i] *= scale;
        }
        const Outcome scaled = run(t, q, "descriptive");
        CHECK(scaled.status == N4M_OK);
        for (const auto& [name, value] : scale_free)
            CHECK(scalar_near(*scaled.result, name, value));
        CHECK(scalar_is(*scaled.result, "max_error", 2.0 * scale));
        CHECK(scalar_is(*scaled.result, "mse", scale > 1.0 ? kInf : 0.0));
    }
    // A target range that overflows.
    const Outcome wide = run({-1e308, 1e308}, {0.0, 1e308}, "descriptive");
    CHECK(wide.status == N4M_OK && scalar_near(*wide.result, "nmae", 0.25) &&
          scalar_near(*wide.result, "nmse", 0.5) && scalar_near(*wide.result, "pearson_r", 1.0));

    const Outcome opposite = run({-1e308, 1e308}, {1e308, -1e308}, "descriptive");
    CHECK(opposite.status == N4M_OK && scalar_near(*opposite.result, "mape", 2.0) &&
          scalar_near(*opposite.result, "nrmse_range", 1.0) &&
          scalar_near(*opposite.result, "nmae", 1.0));
    const Outcome outlier = run({-1e308, 0.0, 0.0}, {1e308, 1.0, 3.0}, "descriptive");
    CHECK(outlier.status == N4M_OK && scalar_is(*outlier.result, "max_error", kInf) &&
          scalar_is(*outlier.result, "median_ae", 3.0));
    const Outcome large_ratio = run({1.0, -1.0}, {1e308, 1e308}, "descriptive");
    CHECK(large_ratio.status == N4M_OK && scalar_is(*large_ratio.result, "mape", 1e308));

    // Decreasing predictions keep their sign; an even count takes the median midpoint.
    const Outcome falling = run({1.0, 2.0, 3.0, 4.0}, {4.0, 3.0, 2.0, 0.0}, "descriptive");
    CHECK(falling.status == N4M_OK && scalar_near(*falling.result, "median_ae", 2.0));
    CHECK(scalar_near(*falling.result, "pearson_r", -6.5 / std::sqrt(43.75)) &&
          scalar_near(*falling.result, "spearman_r", -1.0));
    // A zero target divides by DBL_EPSILON = 2^-52.
    const Outcome zero = run({0.0, 2.0}, {0.5, 2.0}, "descriptive");
    CHECK(zero.status == N4M_OK && scalar_is(*zero.result, "mape", 0x1p50));

    // Constant target, constant prediction, perfect constant fit, one observation.
    const auto undefined = [](const Outcome& r) {
        return std::isnan(r.result->scalars.at("pearson_r")) &&
               std::isnan(r.result->scalars.at("spearman_r"));
    };
    const std::vector<double> flat(3, 0.1), varied = {1.0, 2.0, 4.0};
    const Outcome constant = run(flat, varied, "descriptive");
    CHECK(constant.status == N4M_OK && undefined(constant));
    CHECK(scalar_is(*constant.result, "explained_variance", 0.0) &&
          scalar_is(*constant.result, "consistency", 0.0) &&
          scalar_is(*constant.result, "nrmse_range", kInf) &&
          scalar_is(*constant.result, "nmse", kInf) && scalar_is(*constant.result, "nmae", kInf));
    const Outcome level = run(varied, flat, "descriptive");
    CHECK(level.status == N4M_OK && undefined(level));
    CHECK(scalar_near(*level.result, "explained_variance", 0.0));
    for (const auto& series : {flat, std::vector<double>{0.1}}) {
        const Outcome perfect = run(series, series, "descriptive");
        CHECK(perfect.status == N4M_OK && undefined(perfect));
        CHECK(scalar_is(*perfect.result, "explained_variance", 1.0) &&
              scalar_is(*perfect.result, "consistency", 0.0) &&
              scalar_is(*perfect.result, "nmse", kInf) &&
              scalar_is(*perfect.result, "nmae", kInf) && scalar_is(*perfect.result, "mape", 0.0));
    }

    // The conventions share the input validation, and the layout does not matter.
    const Outcome nonfinite = run({1.0, kNaN, 2.0}, varied, "descriptive");
    CHECK(nonfinite.status == N4M_ERR_INVALID_ARGUMENT && nonfinite.result == nullptr);
    std::vector<double> interleaved;
    for (const double value : predicted) {
        interleaved.push_back(value);
        interleaved.push_back(-1.0);
    }
    n4m_matrix_view_t X = rowmajor(predicted, 5, 1);
    X.data = interleaved.data();
    X.row_stride = 2;
    const n4m_matrix_view_t Y = rowmajor(truth, 5, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.Y = &Y;
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_enum(params.p, "conventions", "descriptive") == N4M_OK);
    int64_t index = -1, count = 0;
    CHECK(n4m_params_get_int(params.p, "conventions", &index, 1, &count) == N4M_OK);
    CHECK(count == 1 && index == 2);
    const Outcome strided = run_role(ctx, id, &params, in);
    CHECK(strided.status == N4M_OK && same_result(*o.result, *strided.result));
}

// The expected values are derived by hand from the class counts.
void test_classification_metrics(n4m_context_t* ctx) {
    const char* id = "diagnostics.classification_metrics";
    current_ = id;
    using Expected = std::vector<std::pair<const char*, double>>;
    const auto run = [&](const std::vector<double>& observed,
                         const std::vector<double>& predicted) {
        const int64_t n = static_cast<int64_t>(observed.size());
        const n4m_matrix_view_t X = rowmajor(predicted, n, 1), Y = rowmajor(observed, n, 1);
        n4m_fit_inputs_v1_t in = inputs_of(&X);
        in.Y = &Y;
        return run_role(ctx, id, nullptr, in);
    };
    const auto check = [](const Outcome& o, const Expected& expected) {
        CHECK(o.status == N4M_OK && o.result->double_arrays.empty());
        CHECK(o.result->scalars.size() == 17 && expected.size() == 17);
        for (const auto& [name, value] : expected) {
            const bool same = std::isnan(value) ? std::isnan(o.result->scalars.at(name))
                                                : scalar_near(*o.result, name, value);
            if (!same) throw std::runtime_error(std::string(name) + " @" + current_);
        }
    };

    // Unbalanced sparse codes. Label 7 is never observed and kTop is never predicted.
    // (support, predicted, correct): 3 (6, 5, 4), 7 (0, 1, 0), 10 (3, 4, 2), kTop (1, 0, 0).
    constexpr double kTop = 9007199254740991.0;
    const std::vector<double> observed = {3, 10, 3, 3, kTop, 3, 10, 3, 10, 3};
    const std::vector<double> predicted = {3, 10, 3, 10, 10, 7, 10, 3, 3, 3};
    const Outcome sparse = run(observed, predicted);
    check(sparse, {{"accuracy", 0.6},
                   {"balanced_accuracy", 4.0 / 9.0},
                   {"precision_weighted", 0.63},
                   {"recall_weighted", 0.6},
                   {"f1_weighted", (6.0 * 8.0 / 11.0 + 3.0 * 4.0 / 7.0) / 10.0},
                   {"jaccard_weighted", (6.0 * 4.0 / 7.0 + 3.0 * 2.0 / 5.0) / 10.0},
                   {"precision_macro", 1.3 / 4.0},
                   {"recall_macro", 1.0 / 3.0},
                   {"f1_macro", (8.0 / 11.0 + 4.0 / 7.0) / 4.0},
                   {"precision_micro", 0.6},
                   {"recall_micro", 0.6},
                   {"f1_micro", 0.6},
                   {"hamming_loss", 0.4},
                   {"matthews_corrcoef", 18.0 / std::sqrt(58.0 * 54.0)},
                   {"cohen_kappa", 18.0 / 58.0},
                   {"specificity_binary", kNaN},
                   {"specificity_macro", (3.0 / 4.0 + 9.0 / 10.0 + 5.0 / 7.0 + 1.0) / 4.0}});

    // Two tied classes. The lowest label is the negative one.
    check(run({5, 5, 5, 2, 2, 2}, {5, 5, 5, 2, 2, 5}),
          {{"accuracy", 5.0 / 6.0},
           {"balanced_accuracy", 5.0 / 6.0},
           {"precision_weighted", 7.0 / 8.0},
           {"recall_weighted", 5.0 / 6.0},
           {"f1_weighted", 29.0 / 35.0},
           {"jaccard_weighted", 17.0 / 24.0},
           {"precision_macro", 7.0 / 8.0},
           {"recall_macro", 5.0 / 6.0},
           {"f1_macro", 29.0 / 35.0},
           {"precision_micro", 5.0 / 6.0},
           {"recall_micro", 5.0 / 6.0},
           {"f1_micro", 5.0 / 6.0},
           {"hamming_loss", 1.0 / 6.0},
           {"matthews_corrcoef", 1.0 / std::sqrt(2.0)},
           {"cohen_kappa", 2.0 / 3.0},
           {"specificity_binary", 2.0 / 3.0},
           {"specificity_macro", 5.0 / 6.0}});

    // One label in both series: no negative row and no chance-corrected agreement.
    check(run({4, 4, 4}, {4, 4, 4}), {{"accuracy", 1.0},
                                      {"balanced_accuracy", 1.0},
                                      {"precision_weighted", 1.0},
                                      {"recall_weighted", 1.0},
                                      {"f1_weighted", 1.0},
                                      {"jaccard_weighted", 1.0},
                                      {"precision_macro", 1.0},
                                      {"recall_macro", 1.0},
                                      {"f1_macro", 1.0},
                                      {"precision_micro", 1.0},
                                      {"recall_micro", 1.0},
                                      {"f1_micro", 1.0},
                                      {"hamming_loss", 0.0},
                                      {"matthews_corrcoef", 0.0},
                                      {"cohen_kappa", kNaN},
                                      {"specificity_binary", kNaN},
                                      {"specificity_macro", 0.0}});

    // The negative label is only predicted: every ratio stays finite.
    const Outcome disjoint = run({1, 1}, {0, 0});
    CHECK(disjoint.status == N4M_OK);
    for (const auto& [name, value] : disjoint.result->scalars)
        CHECK(value == (name == "hamming_loss" ? 1.0 : 0.0));
    // A perfect multiclass prediction is exact.
    const Outcome perfect = run({0, 1, 2, 2, 1, 2}, {0, 1, 2, 2, 1, 2});
    CHECK(perfect.status == N4M_OK);
    CHECK(scalar_is(*perfect.result, "matthews_corrcoef", 1.0) &&
          scalar_is(*perfect.result, "cohen_kappa", 1.0) &&
          scalar_is(*perfect.result, "specificity_macro", 1.0));

    const int64_t n = static_cast<int64_t>(observed.size());
    const n4m_matrix_view_t X = rowmajor(predicted, n, 1), Y = rowmajor(observed, n, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.Y = &Y;
    check_repeatable(ctx, id, nullptr, in, predicted, n, 1, sparse);
    check_input_contract(ctx, id, nullptr, in, std::vector<int64_t>(observed.size(), 0));
    // Row strides are honoured: the skipped values are not class codes.
    std::vector<double> interleaved;
    for (const double value : predicted) {
        interleaved.push_back(value);
        interleaved.push_back(-1.0);
    }
    n4m_matrix_view_t Xs = X;
    Xs.data = interleaved.data();
    Xs.row_stride = 2;
    n4m_fit_inputs_v1_t strided = in;
    strided.X = &Xs;
    const Outcome skipped = run_role(ctx, id, nullptr, strided);
    CHECK(skipped.status == N4M_OK && same_result(*sparse.result, *skipped.result));

    // Non-finite, continuous, negative and ambiguous codes are refused in either series.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (const double bad : {kNaN, kInf, -kInf, 0.5, -1.0, kTop + 1.0}) {
        const Outcome in_predicted = run({0, 1, 1}, {0, 1, bad});
        CHECK(in_predicted.status == N4M_ERR_INVALID_ARGUMENT && in_predicted.result == nullptr);
        CHECK(in_predicted.message.find("(X)") != std::string::npos);
        const Outcome in_observed = run({0, bad, 1}, {0, 1, 1});
        CHECK(in_observed.status == N4M_ERR_INVALID_ARGUMENT && in_observed.result == nullptr);
        CHECK(in_observed.message.find("(y)") != std::string::npos);
    }
    // One column per series: a score matrix is not a label vector.
    const std::vector<double> two_columns(observed.size() * 2, 1.0);
    const n4m_matrix_view_t wide = rowmajor(two_columns, n, 2);
    n4m_fit_inputs_v1_t scores = in;
    scores.X = &wide;
    const Outcome refused = run_role(ctx, id, nullptr, scores);
    CHECK(refused.status == N4M_ERR_SHAPE_MISMATCH && refused.result == nullptr);
}

// The expected AUCs are pair counts (a tie counts one half) and the losses are explicit logarithms.
void test_classification_scores(n4m_context_t* ctx) {
    const char* id = "diagnostics.classification_metrics";
    current_ = std::string(id) + " scores";
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const double ln2 = std::log(2.0);
    const auto run_views = [&](const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                               const char* kind) {
        n4m_fit_inputs_v1_t in = inputs_of(&X);
        in.Y = &Y;
        ParamsHandle params;
        make_params(ctx, id, params);
        CHECK(n4m_params_set_enum(params.p, "prediction_kind", kind) == N4M_OK);
        return run_role(ctx, id, &params, in);
    };
    const auto run = [&](const std::vector<double>& observed, const std::vector<double>& x,
                         const char* kind) {
        const int64_t n = static_cast<int64_t>(observed.size());
        return run_views(rowmajor(x, n, static_cast<int64_t>(x.size()) / n),
                         rowmajor(observed, n, 1), kind);
    };
    const auto refused = [](const Outcome& o, n4m_status_t status) {
        return o.status == status && o.result == nullptr && !o.message.empty();
    };
    const auto auc_is = [](const Outcome& o, double expected) {
        return o.status == N4M_OK && scalar_near(*o.result, "roc_auc", expected);
    };
    const auto auc_undefined = [](const Outcome& o) {
        return o.status == N4M_OK && std::isnan(o.result->scalars.at("roc_auc"));
    };
    const auto loss_near = [](const Outcome& o, double expected) {
        return o.status == N4M_OK &&
               std::fabs(o.result->scalars.at("log_loss") - expected) <= 1e-14 * expected;
    };

    // Positives -1, 2, -1 against negatives -3, -1, 0.5: 1.5 + 3 + 1.5 pairs out of 9.
    const std::vector<double> y = {0, 0, 1, 1, 0, 1};
    const std::vector<double> scores = {-3.0, -1.0, -1.0, 2.0, 0.5, -1.0};
    const Outcome tied = run(y, scores, "binary_scores");
    CHECK(auc_is(tied, 2.0 / 3.0));
    CHECK(tied.result->scalars.size() == 1 && tied.result->double_arrays.empty());
    // Reversing the scores or the classes gives the complement.
    std::vector<double> reversed = scores, swapped = y;
    for (double& value : reversed) value = -value;
    for (double& value : swapped) value = 1.0 - value;
    CHECK(auc_is(run(y, reversed, "binary_scores"), 1.0 / 3.0));
    CHECK(auc_is(run(swapped, scores, "binary_scores"), 1.0 / 3.0));
    CHECK(auc_is(run({0, 1, 0, 1}, {-9, 5, -8, 4}, "binary_scores"), 1.0));
    CHECK(auc_is(run({0, 1, 0, 1}, {5, -9, 4, -8}, "binary_scores"), 0.0));
    CHECK(auc_is(run({0, 1, 0, 0}, {7, 7, 7, 7}, "binary_scores"), 0.5));
    CHECK(auc_undefined(run({1, 1}, {0.2, 0.4}, "binary_scores")));
    CHECK(auc_undefined(run({0, 0}, {0.2, 0.4}, "binary_scores")));

    // Two rankings share the labels obtained at 0.5, so only the probabilities separate them.
    const std::vector<double> truth = {0, 0, 1, 1}, hard = {0, 0, 0, 1};
    const std::vector<double> ordered = {0.1, 0.2, 0.3, 0.8}, shuffled = {0.3, 0.2, 0.1, 0.8};
    const Outcome good = run(truth, ordered, "probabilities");
    CHECK(auc_is(good, 1.0) && auc_is(run(truth, shuffled, "probabilities"), 0.5));
    CHECK(auc_is(run(truth, hard, "binary_scores"), 0.75));
    CHECK(good.result->scalars.size() == 2 && good.result->double_arrays.empty());
    CHECK(loss_near(good, -(std::log(0.9) + 2.0 * std::log(0.8) + std::log(0.3)) / 4.0));
    const Outcome labels = run(truth, hard, "labels");
    CHECK(labels.status == N4M_OK && labels.result->scalars.size() == 17 &&
          labels.result->scalars.count("roc_auc") == 0);
    CHECK(scalar_is(*labels.result, "accuracy", 0.75));
    // labels is the default: probabilities are never thresholded or recognised.
    const n4m_matrix_view_t Xh = rowmajor(hard, 4, 1), Xo = rowmajor(ordered, 4, 1),
                            Yt = rowmajor(truth, 4, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&Xh);
    in.Y = &Yt;
    const Outcome defaults = run_role(ctx, id, nullptr, in);
    CHECK(defaults.status == N4M_OK && same_result(*defaults.result, *labels.result));
    in.X = &Xo;
    CHECK(refused(run_role(ctx, id, nullptr, in), N4M_ERR_INVALID_ARGUMENT));

    // Two columns are classes 0 and 1 in that order. Swapping them reverses the ranking.
    std::vector<double> pair, swapped_pair;
    for (const double p : ordered) {
        pair.insert(pair.end(), {1.0 - p, p});
        swapped_pair.insert(swapped_pair.end(), {p, 1.0 - p});
    }
    const Outcome two = run(truth, pair, "probabilities");
    CHECK(auc_is(two, 1.0) && loss_near(two, good.result->scalars.at("log_loss")));
    CHECK(auc_is(run(truth, swapped_pair, "probabilities"), 0.0));

    // Certain predictions are clipped at 2^-52: two wrong rows cost 52 ln 2 each.
    constexpr double kEps = 0x1p-52;
    CHECK(loss_near(run({0, 1, 1, 0}, {0, 1, 0, 1}, "probabilities"), 26.0 * ln2));
    CHECK(loss_near(run({0, 1, 1, 0}, {1, 0, 0, 1, 1, 0, 0, 1}, "probabilities"), 26.0 * ln2));
    CHECK(loss_near(run({1}, {1e-300}, "probabilities"), 52.0 * ln2));
    for (const double p : {0.0, 1e-300}) CHECK(loss_near(run({0}, {p}, "probabilities"), kEps));
    CHECK(loss_near(run({1}, {1.0}, "probabilities"), kEps));
    // -ln(1 - p) = p + p^2/2 + ..., which 1 - p in binary64 would lose.
    CHECK(loss_near(run({0}, {1e-10}, "probabilities"), 1e-10 + 0.5e-20));

    // Supports 3, 2, 1 and 0. One-vs-rest AUCs 13/18, 3/4 and 9/10, whose plain mean differs.
    const std::vector<double> classes = {0, 0, 0, 1, 1, 2};
    const std::vector<double> matrix = {0.5,   0.25,  0.125,  0.125,   //
                                        0.25,  0.5,   0.125,  0.125,   //
                                        0.5,   0.125, 0.25,   0.125,   //
                                        0.5,   0.25,  0.125,  0.125,   //
                                        0.125, 0.75,  0.0625, 0.0625,  //
                                        0.25,  0.25,  0.25,   0.25};
    const Outcome weighted = run(classes, matrix, "probabilities");
    CHECK(auc_is(weighted, 137.0 / 180.0));
    CHECK(loss_near(weighted, (10.0 * ln2 - std::log(3.0)) / 6.0));
    // One observed class keeps its log loss.
    const Outcome single = run({1, 1}, {0.25, 0.5, 0.25, 0.5, 0.25, 0.25}, "probabilities");
    CHECK(auc_undefined(single) && loss_near(single, 1.5 * ln2));
    const Outcome single_binary = run({1, 1}, {0.5, 0.25}, "probabilities");
    CHECK(auc_undefined(single_binary) && loss_near(single_binary, 1.5 * ln2));

    // Layout and strides do not matter. The skipped values are not finite.
    const n4m_matrix_view_t X = rowmajor(matrix, 6, 4), Y = rowmajor(classes, 6, 1);
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_enum(params.p, "prediction_kind", "probabilities") == N4M_OK);
    int64_t index = -1, count = 0;
    CHECK(n4m_params_get_int(params.p, "prediction_kind", &index, 1, &count) == N4M_OK);
    CHECK(count == 1 && index == 2);
    in = inputs_of(&X);
    in.Y = &Y;
    check_repeatable(ctx, id, &params, in, matrix, 6, 4, weighted);
    std::vector<double> sparse_x(6 * 9, kNaN), sparse_y(6 * 3, kNaN);
    std::vector<float> single_precision;
    std::vector<int32_t> int_classes;
    for (const double value : matrix) single_precision.push_back(static_cast<float>(value));
    for (const double value : classes) int_classes.push_back(static_cast<int32_t>(value));
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < 4; ++j) sparse_x[i * 9 + j * 2] = matrix[i * 4 + j];
        sparse_y[i * 3] = classes[i];
    }
    n4m_matrix_view_t Xs = X, Ys = Y, Xf = X, Yi = Y;
    Xs.data = sparse_x.data();
    Xs.row_stride = 9;
    Xs.col_stride = 2;
    Ys.data = sparse_y.data();
    Ys.row_stride = 3;
    Xf.data = single_precision.data();
    Xf.dtype = N4M_DTYPE_F32;
    Yi.data = int_classes.data();
    Yi.dtype = N4M_DTYPE_I32;
    const Outcome strided = run_views(Xs, Ys, "probabilities");
    CHECK(strided.status == N4M_OK && same_result(*weighted.result, *strided.result));
    // Like every role, this one takes binary64 storage only.
    CHECK(refused(run_views(Xf, Y, "probabilities"), N4M_ERR_DTYPE_MISMATCH));
    CHECK(refused(run_views(X, Yi, "probabilities"), N4M_ERR_DTYPE_MISMATCH));
    CHECK(refused(run_views(Yi, Y, "binary_scores"), N4M_ERR_DTYPE_MISMATCH));
    // Widened binary32 thirds sum to 1 + 2^-25, inside the row tolerance.
    const double third = static_cast<double>(1.0F / 3.0F);
    CHECK(loss_near(run({2}, {third, third, third}, "probabilities"), -std::log(third)));

    // GaussianNB of scikit-learn on binary32 spectra: off by 2e-6, also as a mean over folds.
    CHECK(loss_near(run({1}, {0.3, 0.700002}, "probabilities"), -std::log(0.700002)));

    // Row sums are checked at sqrt(FLT_EPSILON) and an accepted row is not normalized.
    CHECK(loss_near(run({1}, {0.5, 0.5 + 5e-8}, "probabilities"), -std::log(0.5 + 5e-8)));
    CHECK(loss_near(run({0}, {0.3333335, 0.3333335, 0.3333335}, "probabilities"),
                    -std::log(0.3333335)));
    for (const double p : {0.5 + 4e-4, 0.5 - 4e-4, 0.0})
        CHECK(refused(run({1}, {0.5, p}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
    // Values in [0, 1] that do not sum to 1 are not multiclass probabilities.
    CHECK(refused(run({0}, {0.9, 0.8, 0.7}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
    for (const double bad : {kNaN, kInf, -kInf})
        CHECK(refused(run({0, 1}, {0.5, bad}, "binary_scores"), N4M_ERR_INVALID_ARGUMENT));
    for (const double bad : {kNaN, kInf, -0.1, 1.1}) {
        CHECK(refused(run({0, 1}, {0.5, bad}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
        CHECK(refused(run({0}, {1.0 - bad, bad}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
    }
    // Every observed code needs its class: 0 or 1 for one column, otherwise 0 to K-1.
    for (const double bad : {kNaN, kInf, -1.0, 0.5, 2.0}) {
        CHECK(refused(run({0, bad}, {0.5, 0.25}, "binary_scores"), N4M_ERR_INVALID_ARGUMENT));
        CHECK(refused(run({0, bad}, {0.5, 0.25}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
        CHECK(refused(run({bad}, {0.5, 0.5}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
    }
    CHECK(refused(run({3}, {0.5, 0.25, 0.25}, "probabilities"), N4M_ERR_INVALID_ARGUMENT));
    CHECK(refused(run({0, 1}, {0.5, 0.5, 0.5, 0.5}, "binary_scores"), N4M_ERR_SHAPE_MISMATCH));
    const n4m_matrix_view_t wide_y = rowmajor(classes, 3, 2), narrow_x = rowmajor(ordered, 3, 1);
    for (const char* kind : {"binary_scores", "probabilities"})
        CHECK(refused(run_views(narrow_x, wide_y, kind), N4M_ERR_SHAPE_MISMATCH));
    CHECK(n4m_params_set_enum(params.p, "prediction_kind", "scores") != N4M_OK);
}

void test_correlation_test(n4m_context_t* ctx) {
    const char* id = "diagnostics.correlation_test";
    current_ = id;
    const int64_t n = 14;
    const std::vector<double> x = table(n, 1, 1), y = table(n, 1, 9);
    const n4m_matrix_view_t X = rowmajor(x, n, 1), Y = rowmajor(y, n, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.Y = &Y;
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_enum(params.p, "method", "spearman") == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "n_permutations", 199) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "seed", 11) == N4M_OK);
    double five[5];
    int64_t two[2];
    CHECK(n4m_stats_correlation_test(ctx, x.data(), y.data(), n, 1, 199, 11, five, two) == N4M_OK);
    const Outcome o = run_role(ctx, id, &params, in);
    CHECK(o.status == N4M_OK);
    CHECK(scalar_is(*o.result, "coefficient", five[0]) &&
          scalar_is(*o.result, "distinct_x", five[1]) &&
          scalar_is(*o.result, "distinct_y", five[2]) &&
          scalar_is(*o.result, "log10_permutation_bound", five[3]) &&
          scalar_is(*o.result, "p_value", five[4]) &&
          scalar_is(*o.result, "exceedances", static_cast<double>(two[0])) &&
          scalar_is(*o.result, "permutations_executed", static_cast<double>(two[1])));
    CHECK(two[1] == 199 && o.result->scalars.size() == 7);
    check_repeatable(ctx, id, &params, in, x, n, 1, o);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(n, 0));
    // The defaults are Pearson, 999 permutations, seed 0.
    CHECK(n4m_stats_correlation_test(ctx, x.data(), y.data(), n, 0, 999, 0, five, two) == N4M_OK);
    const Outcome defaults = run_role(ctx, id, nullptr, in);
    CHECK(defaults.status == N4M_OK && scalar_is(*defaults.result, "p_value", five[4]));
    // No permutations: no test, the coefficient stays.
    ParamsHandle none;
    make_params(ctx, id, none);
    CHECK(n4m_params_set_int(none.p, "n_permutations", 0) == N4M_OK);
    const Outcome untested = run_role(ctx, id, &none, in);
    CHECK(untested.status == N4M_OK && std::isnan(untested.result->scalars.at("p_value")));
    CHECK(scalar_is(*untested.result, "permutations_executed", 0.0));
    // One unit: the kernel's refusal.
    const n4m_matrix_view_t X1 = rowmajor(x, 1, 1), Y1 = rowmajor(y, 1, 1);
    n4m_fit_inputs_v1_t single = inputs_of(&X1);
    single.Y = &Y1;
    const n4m_status_t direct =
        n4m_stats_correlation_test(ctx, x.data(), y.data(), 1, 1, 199, 11, five, two);
    const std::string message = message_of(ctx);
    CHECK(direct != N4M_OK);
    same_refusal(run_role(ctx, id, &params, single), direct, message);
    // Parameters are validated by the manifest.
    CHECK(n4m_params_set_int(params.p, "n_permutations", 1000001) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_enum(params.p, "method", "kendall") == N4M_ERR_INVALID_ARGUMENT);
}

void test_factor_association_exact(n4m_context_t* ctx) {
    const char* id = "diagnostics.factor_association_exact";
    current_ = id;
    const int64_t n = 9;
    const std::vector<double> filler = table(n, 2, 1);
    const std::vector<double> targets = {1.0, 2.5, 0.5, 3.0, 2.0, 4.0, 1.5, 3.5, 0.25};
    const std::vector<int64_t> factor = {kMin, kMin, kMin, 5, 5, 5, kMax, kMax, kMax};
    const n4m_matrix_view_t X = rowmajor(filler, n, 2), Y = rowmajor(targets, n, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.Y = &Y;
    in.labels = factor.data();
    in.n_labels = n;
    double four[4];
    CHECK(n4m_stats_factor_association_exact(ctx, factor.data(), targets.data(), n, 0, 1000000,
                                             four) == N4M_OK);
    const Outcome o = run_role(ctx, id, nullptr, in);
    CHECK(o.status == N4M_OK);
    CHECK(scalar_is(*o.result, "arrangements", four[0]) && scalar_is(*o.result, "p_value", four[1]) &&
          scalar_is(*o.result, "min_p_value", four[2]) &&
          scalar_is(*o.result, "max_statistic", four[3]));
    CHECK(o.result->scalars.size() == 4 && four[0] == 1680.0);
    check_repeatable(ctx, id, nullptr, in, filler, n, 2, o);
    check_input_contract(ctx, id, nullptr, in, std::vector<int64_t>(n, 0));
    // The arrangement limit is the kernel's.
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int(params.p, "max_arrangements", 100) == N4M_OK);
    const n4m_status_t direct =
        n4m_stats_factor_association_exact(ctx, factor.data(), targets.data(), n, 0, 100, four);
    const std::string message = message_of(ctx);
    CHECK(direct == N4M_ERR_UNSUPPORTED);
    same_refusal(run_role(ctx, id, &params, in), direct, message);
    CHECK(n4m_params_set_int(params.p, "max_arrangements", 0) == N4M_ERR_INVALID_ARGUMENT);
    // Categorical targets are class codes.
    const std::vector<double> classes = {0, 1, 0, 1, 1, 0, 2, 2, 0};
    const n4m_matrix_view_t Yc = rowmajor(classes, n, 1);
    n4m_fit_inputs_v1_t categorical = in;
    categorical.Y = &Yc;
    ParamsHandle cat;
    make_params(ctx, id, cat);
    CHECK(n4m_params_set_bool(cat.p, "categorical", 1) == N4M_OK);
    CHECK(n4m_stats_factor_association_exact(ctx, factor.data(), classes.data(), n, 1, 1000000,
                                             four) == N4M_OK);
    const Outcome c = run_role(ctx, id, &cat, categorical);
    CHECK(c.status == N4M_OK && scalar_is(*c.result, "p_value", four[1]));
}

// ---- Partitions ----------------------------------------------------------------

void test_adjusted_rand_index(n4m_context_t* ctx) {
    const char* id = "diagnostics.adjusted_rand_index";
    current_ = id;
    // Label values beyond 2^53 and noise (-1) are ordinary classes.
    const std::vector<int64_t> a = {kMin, kMin, 9, 9, 4, 4, 9, kMin};
    const std::vector<int64_t> b = {-1, kMax, -1, kMax, kMax, -1, kMax, -1};
    const int64_t n = static_cast<int64_t>(a.size());
    const std::vector<double> units = table(n, 1, 4);
    const n4m_matrix_view_t X = rowmajor(units, n, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.labels = a.data();
    in.n_labels = n;
    in.groups = b.data();
    in.n_groups = n;
    double ari = 0.0;
    CHECK(n4m_preflight_adjusted_rand_index(ctx, a.data(), b.data(), n, &ari) == N4M_OK);
    const Outcome o = run_role(ctx, id, nullptr, in);
    CHECK(o.status == N4M_OK && o.result->scalars.size() == 1 && scalar_is(*o.result, "ari", ari));
    check_repeatable(ctx, id, nullptr, in, units, n, 1, o);
    check_input_contract(ctx, id, nullptr, in, std::vector<int64_t>(n, 0));
    // Identical partitions: 1. The trivial partition pair is the kernel's NaN.
    n4m_fit_inputs_v1_t same = in;
    same.groups = a.data();
    CHECK(scalar_is(*run_role(ctx, id, nullptr, same).result, "ari", 1.0));
    const std::vector<int64_t> one(static_cast<size_t>(n), 3);
    n4m_fit_inputs_v1_t trivial = in;
    trivial.labels = one.data();
    trivial.groups = one.data();
    CHECK(std::isnan(run_role(ctx, id, nullptr, trivial).result->scalars.at("ari")));
}

void test_cluster_jaccard_matrix(n4m_context_t* ctx) {
    const char* id = "diagnostics.cluster_jaccard_matrix";
    current_ = id;
    const std::vector<int64_t> a = {0, 0, 1, 1, 2, 2, -1, 0, 1};
    const std::vector<int64_t> b = {0, 1, 1, 1, 0, -1, 0, 0, 1};
    const int64_t n = static_cast<int64_t>(a.size());
    const std::vector<double> units = table(n, 1, 6);
    const n4m_matrix_view_t X = rowmajor(units, n, 1);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.labels = a.data();
    in.n_labels = n;
    in.groups = b.data();
    in.n_groups = n;
    ParamsHandle params;
    make_params(ctx, id, params);
    // The cluster counts have no default.
    CHECK(run_role(ctx, id, nullptr, in).status == N4M_ERR_INVALID_ARGUMENT);
    CHECK(message_of(ctx).find("missing required parameter") != std::string::npos);
    CHECK(n4m_params_set_int(params.p, "n_clusters_a", 3) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "n_clusters_b", 2) == N4M_OK);
    std::vector<double> jaccard(6);
    std::vector<int64_t> intersections(6), sizes_a(3), sizes_b(2);
    CHECK(n4m_cluster_jaccard_matrix(ctx, a.data(), b.data(), n, 3, 2, jaccard.data(),
                                     intersections.data(), sizes_a.data(), sizes_b.data()) ==
          N4M_OK);
    const Outcome o = run_role(ctx, id, &params, in);
    CHECK(o.status == N4M_OK);
    CHECK(doubles_are(*o.result, "jaccard", 3, 2, jaccard));
    CHECK(doubles_are(*o.result, "intersections", 3, 2,
                      std::vector<double>(intersections.begin(), intersections.end())));
    CHECK(ints_are(*o.result, "sizes_a", sizes_a) && ints_are(*o.result, "sizes_b", sizes_b));
    check_repeatable(ctx, id, &params, in, units, n, 1, o);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(n, 0));
    // A cluster index outside [0, n_clusters): the kernel's message.
    CHECK(n4m_params_set_int(params.p, "n_clusters_a", 2) == N4M_OK);
    const n4m_status_t direct = n4m_cluster_jaccard_matrix(
        ctx, a.data(), b.data(), n, 2, 2, jaccard.data(), intersections.data(), sizes_a.data(),
        sizes_b.data());
    const std::string message = message_of(ctx);
    CHECK(direct == N4M_ERR_INVALID_ARGUMENT);
    same_refusal(run_role(ctx, id, &params, in), direct, message);
    // The cell limit is checked before any table is allocated.
    CHECK(n4m_params_set_int(params.p, "n_clusters_a", 100000) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "n_clusters_b", 100000) == N4M_OK);
    const Outcome huge = run_role(ctx, id, &params, in);
    CHECK(huge.status == N4M_ERR_UNSUPPORTED && huge.result == nullptr);
    CHECK(huge.message == "Jaccard matrix exceeds 100 million cells");
    CHECK(n4m_params_set_int(params.p, "n_clusters_a", -1) == N4M_ERR_INVALID_ARGUMENT);
}

void test_linear_sum_assignment(n4m_context_t* ctx) {
    const char* id = "diagnostics.linear_sum_assignment";
    current_ = id;
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> cost = {4, 1, 3, 2, 0, 5, 3, 2, 2, inf, 7, 1};  // 4 x 3
    const n4m_matrix_view_t X = rowmajor(cost, 4, 3);
    const n4m_fit_inputs_v1_t in = inputs_of(&X);
    for (const int maximize : {0, 1}) {
        ParamsHandle params;
        make_params(ctx, id, params);
        CHECK(n4m_params_set_bool(params.p, "maximize", maximize) == N4M_OK);
        std::vector<int64_t> rows(3), cols(3);
        int64_t assigned = 0;
        // +inf forbids a pair; maximizing it is not a finite cost.
        const n4m_status_t direct =
            n4m_linear_sum_assignment(ctx, &X, maximize, rows.data(), cols.data(), &assigned);
        const std::string message = message_of(ctx);
        const Outcome o = run_role(ctx, id, &params, in);
        if (direct != N4M_OK) {
            same_refusal(o, direct, message);
            continue;
        }
        CHECK(o.status == N4M_OK && assigned == 3);
        CHECK(ints_are(*o.result, "row_ind", rows) && ints_are(*o.result, "col_ind", cols));
        CHECK(scalar_is(*o.result, "n_assigned", 3.0));
        check_repeatable(ctx, id, &params, in, cost, 4, 3, o);
        check_input_contract(ctx, id, &params, in, std::vector<int64_t>(4, 0));
    }
    // Wide matrices pair min(rows, cols) rows.
    const std::vector<double> wide = {5, 1, 9, 2, 8, 3};
    const n4m_matrix_view_t Xw = rowmajor(wide, 2, 3);
    std::vector<int64_t> rows(2), cols(2);
    int64_t assigned = 0;
    CHECK(n4m_linear_sum_assignment(ctx, &Xw, 0, rows.data(), cols.data(), &assigned) == N4M_OK);
    const Outcome o = run_role(ctx, id, nullptr, inputs_of(&Xw));
    CHECK(o.status == N4M_OK && ints_are(*o.result, "row_ind", {0, 1}) &&
          ints_are(*o.result, "col_ind", cols) && assigned == 2);
    // NaN cost: the kernel's refusal.
    std::vector<double> bad = cost;
    bad[5] = kNaN;
    const n4m_matrix_view_t Xb = rowmajor(bad, 4, 3);
    std::vector<int64_t> r3(3), c3(3);
    const n4m_status_t direct = n4m_linear_sum_assignment(ctx, &Xb, 0, r3.data(), c3.data(), &assigned);
    const std::string message = message_of(ctx);
    CHECK(direct == N4M_ERR_INVALID_ARGUMENT);
    same_refusal(run_role(ctx, id, nullptr, inputs_of(&Xb)), direct, message);
}

// ---- Clustering ----------------------------------------------------------------

void test_hdbscan(n4m_context_t* ctx) {
    const char* id = "diagnostics.hdbscan";
    current_ = id;
    const int64_t n = 40;
    std::vector<double> points;
    for (int64_t i = 0; i < n; ++i) {
        const double centre = i < n / 2 ? 0.0 : 6.0;
        points.push_back(centre + 0.4 * (grid(i, 1) - 1.0));
        points.push_back(centre + 0.4 * (grid(i, 2) - 1.0));
    }
    const n4m_matrix_view_t X = rowmajor(points, n, 2);
    const n4m_fit_inputs_v1_t in = inputs_of(&X);
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int(params.p, "min_cluster_size", 6) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "min_samples", 4) == N4M_OK);
    CHECK(n4m_params_set_enum(params.p, "selection_method", "leaf") == N4M_OK);
    n4m_method_result_s expected_result;
    auto direct_run = [&](int64_t min_cluster_size, int64_t min_samples, int32_t method,
                          int32_t single, Outcome& expected_out) {
        std::vector<int64_t> labels(n), parent(n), size(n), tree_label(n);
        std::vector<double> membership(n), outlier(n), persistence(n), birth(n), death(n),
            stability(n);
        int64_t clusters = 0, nodes = 0;
        expected_out.status = n4m_cluster_hdbscan(
            ctx, &X, min_cluster_size, min_samples, method, single, labels.data(),
            membership.data(), outlier.data(), &clusters, persistence.data(), &nodes,
            parent.data(), size.data(), tree_label.data(), birth.data(), death.data(),
            stability.data());
        expected_out.message = message_of(ctx);
        if (expected_out.status != N4M_OK) return;
        persistence.resize(static_cast<size_t>(clusters));
        for (auto* v : {&parent, &size, &tree_label}) v->resize(static_cast<size_t>(nodes));
        for (auto* v : {&birth, &death, &stability}) v->resize(static_cast<size_t>(nodes));
        expected_result = {};
        expected_result.set_int64_vector("labels", labels);
        expected_result.set_double_matrix("membership", membership, n, 1);
        expected_result.set_double_matrix("outlier_scores", outlier, n, 1);
        expected_result.set_scalar("n_clusters", static_cast<double>(clusters));
        expected_result.set_double_matrix("persistence", persistence, clusters, 1);
        expected_result.set_scalar("n_tree_nodes", static_cast<double>(nodes));
        expected_result.set_int64_vector("tree_parent", parent);
        expected_result.set_int64_vector("tree_size", size);
        expected_result.set_int64_vector("tree_label", tree_label);
        expected_result.set_double_matrix("tree_lambda_birth", birth, nodes, 1);
        expected_result.set_double_matrix("tree_lambda_death", death, nodes, 1);
        expected_result.set_double_matrix("tree_stability", stability, nodes, 1);
    };
    Outcome expected;
    direct_run(6, 4, 1, 0, expected);
    CHECK(expected.status == N4M_OK);
    const Outcome o = run_role(ctx, id, &params, in);
    CHECK(o.status == N4M_OK && same_result(expected_result, *o.result));
    CHECK(o.result->scalars.at("n_clusters") == 2.0);
    check_repeatable(ctx, id, &params, in, points, n, 2, o);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(n, 0));
    // min_samples left unset is min_cluster_size (scikit-learn).
    ParamsHandle unset;
    make_params(ctx, id, unset);
    CHECK(n4m_params_set_int(unset.p, "min_cluster_size", 7) == N4M_OK);
    direct_run(7, 7, 0, 0, expected);
    const Outcome u = run_role(ctx, id, &unset, in);
    CHECK(u.status == N4M_OK && same_result(expected_result, *u.result));
    // The defaults: min_cluster_size 5, min_samples 5, EOM, no single cluster.
    direct_run(5, 5, 0, 0, expected);
    const Outcome d = run_role(ctx, id, nullptr, in);
    CHECK(d.status == N4M_OK && same_result(expected_result, *d.result));
    // min_samples above the number of rows: the kernel's refusal.
    ParamsHandle many;
    make_params(ctx, id, many);
    CHECK(n4m_params_set_int(many.p, "min_samples", n + 1) == N4M_OK);
    direct_run(5, n + 1, 0, 0, expected);
    CHECK(expected.status != N4M_OK);
    same_refusal(run_role(ctx, id, &many, in), expected.status, expected.message);
    CHECK(n4m_params_set_int(many.p, "min_cluster_size", 1) == N4M_ERR_INVALID_ARGUMENT);
}

// ---- Monitoring and group tests --------------------------------------------

void test_pca_monitor(n4m_context_t* ctx) {
    const char* id = "diagnostics.pca_monitor";
    current_ = id;
    const int64_t n_ref = 30, n_mon = 10, p = 4;
    const std::vector<double> reference = table(n_ref, p, 1);
    std::vector<double> monitored = table(n_mon, p, 8);
    for (double& v : monitored) v += 0.35;
    const n4m_matrix_view_t X = rowmajor(reference, n_ref, p), Xt = rowmajor(monitored, n_mon, p);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.X_target = &Xt;
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int(params.p, "max_components", 2) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "n_folds", 5) == N4M_OK);
    CHECK(n4m_params_set_double(params.p, "alpha", 0.1) == N4M_OK);
    std::vector<double> eigenvalues(2), ref_t2(n_ref), ref_q(n_ref), mon_t2(n_mon), mon_q(n_mon);
    int32_t effective = 0;
    int64_t counts[6];
    double t[13];
    CHECK(n4m_stats_pca_monitor(ctx, &X, &Xt, 2, 5, 0.1, eigenvalues.data(), ref_t2.data(),
                                ref_q.data(), mon_t2.data(), mon_q.data(), &effective, counts,
                                t) == N4M_OK);
    const Outcome o = run_role(ctx, id, &params, in);
    CHECK(o.status == N4M_OK);
    CHECK(doubles_are(*o.result, "eigenvalues", 2, 1, eigenvalues));
    CHECK(doubles_are(*o.result, "reference_t2", n_ref, 1, ref_t2) &&
          doubles_are(*o.result, "reference_q", n_ref, 1, ref_q));
    CHECK(doubles_are(*o.result, "monitored_t2", n_mon, 1, mon_t2) &&
          doubles_are(*o.result, "monitored_q", n_mon, 1, mon_q));
    CHECK(scalar_is(*o.result, "effective_components", static_cast<double>(effective)));
    CHECK(ints_are(*o.result, "above_counts", {counts[0], counts[1], counts[2]}));
    CHECK(ints_are(*o.result, "undetermined_counts", {counts[3], counts[4], counts[5]}));
    const char* const names[13] = {"t2_limit", "q_limit", "reference_variance",
                                   "monitored_variance", "centroid_distance",
                                   "centroid_in_subspace", "centroid_residual",
                                   "centroid_t2", "retained_fraction", "tolerance",
                                   "condition_number", "q_tolerance_scale", "eigenvalue_resolution"};
    for (int i = 0; i < 13; ++i) CHECK(scalar_is(*o.result, names[i], t[i]));
    CHECK(o.result->scalars.size() == 1 + 13);
    check_repeatable(ctx, id, &params, in, reference, n_ref, p, o);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(n_ref, 0));
    // The monitored rows share the columns of the reference rows.
    const std::vector<double> narrow = table(n_mon, p - 1, 8);
    const n4m_matrix_view_t Xn = rowmajor(narrow, n_mon, p - 1);
    n4m_fit_inputs_v1_t bad = in;
    bad.X_target = &Xn;
    const Outcome shape = run_role(ctx, id, &params, bad);
    CHECK(shape.status == N4M_ERR_SHAPE_MISMATCH && shape.message.find("target_domain") != std::string::npos);
    // More components than columns is refused before any buffer is sized from it.
    CHECK(n4m_params_set_int(params.p, "max_components", p + 1) == N4M_OK);
    const Outcome many = run_role(ctx, id, &params, in);
    CHECK(many.status == N4M_ERR_INVALID_ARGUMENT && many.result == nullptr);
    CHECK(n4m_params_set_double(params.p, "alpha", 1.5) == N4M_ERR_INVALID_ARGUMENT);
}

// Rows are labelled by arbitrary int64 term codes and strata.
struct Design {
    int64_t n = 24, k = 3;
    std::vector<double> x;
    std::vector<int64_t> term, strata, condition;
    Design() {
        x = table(n, k, 2);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t level = i % 3, stratum = i / 6;
            term.push_back(level == 0 ? kMin : level == 1 ? 7 : 1000000007);
            strata.push_back(stratum == 0 ? -5 : stratum == 1 ? 40 : stratum == 2 ? 41 : 1000);
            condition.push_back(i % 2 == 0 ? 3 : 8);
            // A term effect, so the test is not trivially null.
            for (int64_t j = 0; j < k; ++j) x[static_cast<size_t>(i * k + j)] += 0.3 * static_cast<double>(level);
        }
    }
};

void test_permanova(n4m_context_t* ctx) {
    const char* id = "diagnostics.permanova";
    current_ = id;
    const Design d;
    const n4m_matrix_view_t X = rowmajor(d.x, d.n, d.k);
    const char* const unrestricted_names[15] = {
        "ss_total", "ss_covariates", "ss_term", "ss_residual", "r_squared", "partial_r_squared",
        "pseudo_f", "df_term", "df_residual", "n_term_levels", "n_strata",
        "log10_permutation_bound", "p_value", "resolution_ratio", "numerically_unresolved"};
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int(params.p, "n_permutations", 99) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "seed", 5) == N4M_OK);
    auto check_fifteen = [&](const Outcome& o, const double (&v)[15], const int64_t (&two)[2],
                             int32_t exponent) {
        CHECK(o.status == N4M_OK);
        for (int i = 0; i < 15; ++i) CHECK(scalar_is(*o.result, unrestricted_names[i], v[i]));
        CHECK(scalar_is(*o.result, "ss_exponent", static_cast<double>(exponent)));
        CHECK(scalar_is(*o.result, "exceedances", static_cast<double>(two[0])) &&
              scalar_is(*o.result, "permutations_executed", static_cast<double>(two[1])));
        CHECK(o.result->scalars.size() == 18);
    };
    double v[15];
    int64_t two[2];
    int32_t exponent = 0;
    // Unrestricted: no strata.
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.labels = d.term.data();
    in.n_labels = d.n;
    CHECK(n4m_stats_permanova(ctx, &X, d.term.data(), nullptr, 99, 5, v, two, &exponent) == N4M_OK);
    const Outcome u = run_role(ctx, id, &params, in);
    check_fifteen(u, v, two, exponent);
    check_repeatable(ctx, id, &params, in, d.x, d.n, d.k, u);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(d.n, 0));
    CHECK(two[1] == 99);
    // Strata given with the unrestricted scheme are refused, not ignored.
    n4m_fit_inputs_v1_t extra = in;
    extra.groups = d.strata.data();
    extra.n_groups = d.n;
    const Outcome ignored = run_role(ctx, id, &params, extra);
    CHECK(ignored.status == N4M_ERR_INVALID_ARGUMENT && ignored.result == nullptr);
    CHECK(ignored.message.find("groups") != std::string::npos);
    // Stratified: groups are the strata.
    ParamsHandle stratified;
    make_params(ctx, id, stratified);
    CHECK(n4m_params_set_enum(stratified.p, "scheme", "stratified") == N4M_OK);
    CHECK(n4m_params_set_int(stratified.p, "n_permutations", 99) == N4M_OK);
    CHECK(n4m_params_set_int(stratified.p, "seed", 5) == N4M_OK);
    CHECK(n4m_stats_permanova(ctx, &X, d.term.data(), d.strata.data(), 99, 5, v, two, &exponent) ==
          N4M_OK);
    const Outcome s = run_role(ctx, id, &stratified, extra);
    check_fifteen(s, v, two, exponent);
    CHECK(v[10] == 4.0);
    check_repeatable(ctx, id, &stratified, extra, d.x, d.n, d.k, s);
    const Outcome missing = run_role(ctx, id, &stratified, in);
    CHECK(missing.status == N4M_ERR_INVALID_ARGUMENT && missing.result == nullptr);
    CHECK(missing.message.find("groups") != std::string::npos);
    // Freedman-Lane: groups are the one condition factor.
    ParamsHandle lane;
    make_params(ctx, id, lane);
    CHECK(n4m_params_set_enum(lane.p, "scheme", "freedman_lane") == N4M_OK);
    CHECK(n4m_params_set_int(lane.p, "n_permutations", 99) == N4M_OK);
    CHECK(n4m_params_set_int(lane.p, "seed", 5) == N4M_OK);
    double w[14];
    CHECK(n4m_stats_permanova_freedman_lane(ctx, &X, d.term.data(), d.condition.data(), 1, 99, 5, w,
                                            two, &exponent) == N4M_OK);
    n4m_fit_inputs_v1_t conditioned = in;
    conditioned.groups = d.condition.data();
    conditioned.n_groups = d.n;
    const Outcome f = run_role(ctx, id, &lane, conditioned);
    CHECK(f.status == N4M_OK);
    const char* const lane_names[14] = {"ss_total", "ss_covariates", "ss_term", "ss_residual",
                                        "r_squared", "partial_r_squared", "pseudo_f", "df_term",
                                        "df_residual", "reduced_rank", "log10_permutation_bound",
                                        "p_value", "resolution_ratio", "numerically_unresolved"};
    for (int i = 0; i < 14; ++i) CHECK(scalar_is(*f.result, lane_names[i], w[i]));
    CHECK(scalar_is(*f.result, "ss_exponent", static_cast<double>(exponent)));
    CHECK(f.result->scalars.size() == 17);
    check_repeatable(ctx, id, &lane, conditioned, d.x, d.n, d.k, f);
    CHECK(run_role(ctx, id, &lane, in).status == N4M_ERR_INVALID_ARGUMENT);
    // Outside the numerical domain: the kernel's refusal.
    std::vector<double> wide = d.x;
    wide[0] = 1e300;
    wide[1] = 1e-300;
    const n4m_matrix_view_t Xw = rowmajor(wide, d.n, d.k);
    n4m_fit_inputs_v1_t out_of_domain = in;
    out_of_domain.X = &Xw;
    const n4m_status_t direct =
        n4m_stats_permanova(ctx, &Xw, d.term.data(), nullptr, 99, 5, v, two, &exponent);
    const std::string message = message_of(ctx);
    CHECK(direct == N4M_ERR_UNSUPPORTED);
    same_refusal(run_role(ctx, id, &params, out_of_domain), direct, message);
    CHECK(n4m_params_set_enum(params.p, "scheme", "marginal") == N4M_ERR_INVALID_ARGUMENT);
}

void test_permdisp(n4m_context_t* ctx) {
    const char* id = "diagnostics.permdisp";
    current_ = id;
    const Design d;
    const n4m_matrix_view_t X = rowmajor(d.x, d.n, d.k);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.groups = d.term.data();
    in.n_groups = d.n;
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int(params.p, "n_permutations", 99) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "seed", 3) == N4M_OK);
    CHECK(n4m_params_set_bool(params.p, "bias_adjust", 0) == N4M_OK);
    std::vector<double> distances(d.n), means(d.n);
    double eight[8];
    int64_t two[2];
    int32_t exponent = 0;
    CHECK(n4m_stats_permdisp(ctx, &X, d.term.data(), 99, 3, distances.data(), means.data(), eight,
                             two, &exponent) == N4M_OK);
    const Outcome o = run_role(ctx, id, &params, in);
    CHECK(o.status == N4M_OK);
    CHECK(doubles_are(*o.result, "distances", d.n, 1, distances));
    CHECK(eight[3] == 3.0);
    CHECK(doubles_are(*o.result, "group_mean_distances", 3, 1, {means[0], means[1], means[2]}));
    CHECK(ints_are(*o.result, "group_ids", {kMin, 7, 1000000007}));
    const char* const names[8] = {"f", "df_between", "df_within", "n_groups",
                                  "log10_permutation_bound", "p_value", "resolution_ratio",
                                  "numerically_unresolved"};
    for (int i = 0; i < 8; ++i) CHECK(scalar_is(*o.result, names[i], eight[i]));
    CHECK(scalar_is(*o.result, "distance_exponent", static_cast<double>(exponent)));
    CHECK(scalar_is(*o.result, "exceedances", static_cast<double>(two[0])) &&
          scalar_is(*o.result, "permutations_executed", static_cast<double>(two[1])));
    CHECK(o.result->scalars.size() == 11);
    check_repeatable(ctx, id, &params, in, d.x, d.n, d.k, o);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(d.n, 0));
    // One group: the kernel reports an undefined F (or refuses); the role follows it.
    const std::vector<int64_t> one(static_cast<size_t>(d.n), 4);
    n4m_fit_inputs_v1_t single = in;
    single.groups = one.data();
    const n4m_status_t direct = n4m_stats_permdisp(ctx, &X, one.data(), 99, 3, distances.data(),
                                                   means.data(), eight, two, &exponent);
    const std::string message = message_of(ctx);
    const Outcome s = run_role(ctx, id, &params, single);
    if (direct == N4M_OK) {
        CHECK(s.status == N4M_OK && std::isnan(s.result->scalars.at("f")));
        CHECK(ints_are(*s.result, "group_ids", {4}));
    } else {
        same_refusal(s, direct, message);
    }
}

void test_energy_distance(n4m_context_t* ctx) {
    const char* id = "diagnostics.energy_distance";
    current_ = id;
    const int64_t n = 18, p = 2;
    const std::vector<double> x = table(n, p, 4);
    // Arbitrary identifiers: 5 < 100 < kMax, so the dense codes are 0, 1, 2.
    std::vector<int64_t> groups, dense;
    for (int64_t i = 0; i < n; ++i) {
        groups.push_back(i % 3 == 0 ? 100 : i % 3 == 1 ? kMax : 5);
        dense.push_back(i % 3 == 0 ? 1 : i % 3 == 1 ? 2 : 0);
    }
    const n4m_matrix_view_t X = rowmajor(x, n, p);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.groups = groups.data();
    in.n_groups = n;
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int(params.p, "n_permutations", 99) == N4M_OK);
    CHECK(n4m_params_set_int(params.p, "seed", 2) == N4M_OK);
    std::vector<double> energy(9), bounds(9), means(9);
    double five[5];
    int64_t three[3];
    CHECK(n4m_stats_energy_distance(ctx, &X, dense.data(), 3, 99, 2, energy.data(), bounds.data(),
                                    means.data(), five, three) == N4M_OK);
    const Outcome o = run_role(ctx, id, &params, in);
    CHECK(o.status == N4M_OK);
    CHECK(doubles_are(*o.result, "energy", 3, 3, energy) &&
          doubles_are(*o.result, "energy_bounds", 3, 3, bounds) &&
          doubles_are(*o.result, "mean_distances", 3, 3, means));
    CHECK(ints_are(*o.result, "group_ids", {5, 100, kMax}));
    const char* const names[5] = {"statistic", "statistic_bound", "log10_permutation_bound",
                                  "p_value", "conservative_p_value"};
    for (int i = 0; i < 5; ++i) CHECK(scalar_is(*o.result, names[i], five[i]));
    CHECK(scalar_is(*o.result, "exceedances", static_cast<double>(three[0])) &&
          scalar_is(*o.result, "permutations_executed", static_cast<double>(three[1])) &&
          scalar_is(*o.result, "undecidable", static_cast<double>(three[2])));
    CHECK(o.result->scalars.size() == 8);
    check_repeatable(ctx, id, &params, in, x, n, p, o);
    check_input_contract(ctx, id, &params, in, std::vector<int64_t>(n, 0));
    // One group is the kernel's refusal.
    const std::vector<int64_t> one(static_cast<size_t>(n), 42), zeros(static_cast<size_t>(n), 0);
    n4m_fit_inputs_v1_t single = in;
    single.groups = one.data();
    const n4m_status_t direct = n4m_stats_energy_distance(
        ctx, &X, zeros.data(), 1, 99, 2, energy.data(), bounds.data(), means.data(), five, three);
    const std::string message = message_of(ctx);
    CHECK(direct != N4M_OK);
    same_refusal(run_role(ctx, id, &params, single), direct, message);
    // More than 10 million group-table cells is refused before the tables exist.
    const int64_t many = 4000;
    const std::vector<double> big = table(many, 1, 2);
    std::vector<int64_t> distinct(many);
    for (int64_t i = 0; i < many; ++i) distinct[static_cast<size_t>(i)] = i * 3 - 5;
    const n4m_matrix_view_t Xb = rowmajor(big, many, 1);
    n4m_fit_inputs_v1_t table_limit = inputs_of(&Xb);
    table_limit.groups = distinct.data();
    table_limit.n_groups = many;
    const Outcome limited = run_role(ctx, id, &params, table_limit);
    CHECK(limited.status == N4M_ERR_UNSUPPORTED && limited.result == nullptr);
}

void test_group_means(n4m_context_t* ctx) {
    const char* id = "diagnostics.group_means";
    current_ = id;
    const int64_t n = 12, k = 3;
    const std::vector<double> x = table(n, k, 5);
    const std::vector<int64_t> groups = {30, 10, 30, 20, 10, 20, 30, 10, 20, 30, 10, 20};
    std::vector<int64_t> dense;
    for (const int64_t g : groups) dense.push_back(g == 10 ? 0 : g == 20 ? 1 : 2);
    const n4m_matrix_view_t X = rowmajor(x, n, k);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.groups = groups.data();
    in.n_groups = n;
    std::vector<double> means(9);
    std::vector<int64_t> counts(3);
    CHECK(n4m_stats_group_means(ctx, &X, dense.data(), 3, means.data(), counts.data()) == N4M_OK);
    const Outcome o = run_role(ctx, id, nullptr, in);
    CHECK(o.status == N4M_OK && o.result->scalars.empty());
    CHECK(doubles_are(*o.result, "means", 3, k, means));
    CHECK(ints_are(*o.result, "counts", counts) && ints_are(*o.result, "group_ids", {10, 20, 30}));
    check_repeatable(ctx, id, nullptr, in, x, n, k, o);
    check_input_contract(ctx, id, nullptr, in, std::vector<int64_t>(n, 0));
    // Outside the numerical domain: the kernel's refusal.
    std::vector<double> bad = x;
    bad[4] = 1e300;
    bad[5] = 1e-300;
    const n4m_matrix_view_t Xb = rowmajor(bad, n, k);
    n4m_fit_inputs_v1_t out_of_domain = in;
    out_of_domain.X = &Xb;
    const n4m_status_t direct = n4m_stats_group_means(ctx, &Xb, dense.data(), 3, means.data(), counts.data());
    const std::string message = message_of(ctx);
    CHECK(direct != N4M_OK);
    same_refusal(run_role(ctx, id, nullptr, out_of_domain), direct, message);
}

void test_variance_components(n4m_context_t* ctx) {
    const char* id = "diagnostics.variance_components";
    current_ = id;
    const int64_t n = 12, k = 3;
    std::vector<double> x = table(n, k, 7);
    const std::vector<int64_t> groups = {kMin, kMin, kMin, 2, 2, 2, 9, 9, 9, kMax, kMax, kMax};
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) x[static_cast<size_t>(i * k + j)] += 0.8 * static_cast<double>(i / 3 % 2);
    }
    const n4m_matrix_view_t X = rowmajor(x, n, k);
    n4m_fit_inputs_v1_t in = inputs_of(&X);
    in.groups = groups.data();
    in.n_groups = n;
    std::vector<double> out(static_cast<size_t>(k) * 8);
    std::vector<int32_t> band(static_cast<size_t>(k));
    CHECK(n4m_stats_variance_components_reml(ctx, &X, groups.data(), nullptr, out.data(), band.data()) ==
          N4M_OK);
    const char* const names[8] = {"between", "within", "icc", "log_likelihood",
                                  "groups", "observations", "candidates", "iterations"};
    auto compare = [&](const Outcome& o, const std::vector<double>& table8, const std::vector<int32_t>& status) {
        CHECK(o.status == N4M_OK);
        for (int c = 0; c < 8; ++c) {
            std::vector<double> column;
            for (int64_t j = 0; j < k; ++j) column.push_back(table8[static_cast<size_t>(j * 8 + c)]);
            CHECK(doubles_are(*o.result, names[c], k, 1, column));
        }
        const auto it = o.result->int_arrays.find("status");
        CHECK(it != o.result->int_arrays.end() && it->second == status);
        CHECK(o.result->double_arrays.size() == 8 && o.result->scalars.empty());
    };
    const Outcome o = run_role(ctx, id, nullptr, in);
    compare(o, out, band);
    check_repeatable(ctx, id, nullptr, in, x, n, k, o);
    check_input_contract(ctx, id, nullptr, in, std::vector<int64_t>(n, 0));
    // A validity mask (row-major, 0 = excluded) reaches the kernel.
    std::vector<int64_t> mask(static_cast<size_t>(n * k), 1);
    mask[4] = 0;
    std::vector<uint8_t> bytes(mask.begin(), mask.end());
    ParamsHandle params;
    make_params(ctx, id, params);
    CHECK(n4m_params_set_int_array(params.p, "valid_mask", mask.data(), n * k) == N4M_OK);
    std::vector<double> masked(static_cast<size_t>(k) * 8);
    std::vector<int32_t> masked_band(static_cast<size_t>(k));
    CHECK(n4m_stats_variance_components_reml(ctx, &X, groups.data(), bytes.data(), masked.data(),
                                             masked_band.data()) == N4M_OK);
    compare(run_role(ctx, id, &params, in), masked, masked_band);
    CHECK(n4m_params_set_double(params.p, "within_sd_confidence", 0.95) == N4M_OK);
    std::vector<double> intervals(static_cast<size_t>(k) * 8);
    std::vector<int64_t> replicates(static_cast<size_t>(k));
    CHECK(n4m_stats_variance_components_intervals(ctx, &X, groups.data(), nullptr, bytes.data(), 0.95, 0, 0,
                                                  intervals.data(), replicates.data()) == N4M_OK);
    const Outcome with_intervals = run_role(ctx, id, &params, in);
    CHECK(with_intervals.status == N4M_OK);
    for (int c = 0; c < 2; ++c) {
        std::vector<double> column;
        for (int64_t j = 0; j < k; ++j) column.push_back(intervals[static_cast<size_t>(j * 8 + c)]);
        CHECK(doubles_are(*with_intervals.result, c == 0 ? "within_sd_lower" : "within_sd_upper", k, 1, column));
    }
    CHECK(n4m_params_set_double(params.p, "within_sd_confidence", 1.0) == N4M_OK);
    const Outcome invalid_confidence = run_role(ctx, id, &params, in);
    CHECK(invalid_confidence.status == N4M_ERR_INVALID_ARGUMENT && invalid_confidence.result == nullptr);
    // A mask of the wrong size is refused.
    const std::vector<int64_t> short_mask(static_cast<size_t>(n * k - 1), 1);
    ParamsHandle wrong;
    make_params(ctx, id, wrong);
    CHECK(n4m_params_set_int_array(wrong.p, "valid_mask", short_mask.data(), n * k - 1) == N4M_OK);
    const Outcome bad = run_role(ctx, id, &wrong, in);
    CHECK(bad.status == N4M_ERR_INVALID_ARGUMENT && bad.result == nullptr);
    const std::vector<int64_t> not_a_mask(static_cast<size_t>(n * k), 2);
    CHECK(n4m_params_set_int_array(wrong.p, "valid_mask", not_a_mask.data(), n * k) ==
          N4M_ERR_INVALID_ARGUMENT);
    // Outside the numerical domain: the kernel's refusal.
    std::vector<double> far = x;
    far[0] = 1e300;
    far[1] = 1e-300;
    const n4m_matrix_view_t Xf = rowmajor(far, n, k);
    n4m_fit_inputs_v1_t out_of_domain = in;
    out_of_domain.X = &Xf;
    const n4m_status_t direct = n4m_stats_variance_components_reml(
        ctx, &Xf, groups.data(), nullptr, out.data(), band.data());
    const std::string message = message_of(ctx);
    CHECK(direct == N4M_ERR_UNSUPPORTED);
    same_refusal(run_role(ctx, id, nullptr, out_of_domain), direct, message);
}

// Keep the procedure context shared, and report each registered witness to
// the same named-case harness as the other native qualification suites.
struct ProcedureTests {
    n4m_context_t* ctx;
    n4m_testing::Runner cases{"statistics"};

    void run(const char* label, void (*test)(n4m_context_t*)) {
        cases.run(label, [&] {
            try {
                test(ctx);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string(e.what()) + " (" + message_of(ctx) + ")");
            }
        });
    }
};

}  // namespace

int main() {
    n4m_context_t* ctx = nullptr;
    if (n4m_context_create(&ctx) != N4M_OK) return 1;
    ProcedureTests r{ctx};
    r.run("manifest", test_manifest);
    r.run("preflight", test_preflight);
    r.run("adjustments", test_adjustments);
    r.run("regression_scores", test_regression_scores);
    r.run("model_comparison", test_model_comparison);
    r.run("paired_bootstrap", test_paired_bootstrap);
    r.run("regression_metrics_descriptive", test_regression_metrics_descriptive);
    r.run("classification_metrics", test_classification_metrics);
    r.run("classification_scores", test_classification_scores);
    r.run("correlation_test", test_correlation_test);
    r.run("factor_association_exact", test_factor_association_exact);
    r.run("adjusted_rand_index", test_adjusted_rand_index);
    r.run("cluster_jaccard_matrix", test_cluster_jaccard_matrix);
    r.run("linear_sum_assignment", test_linear_sum_assignment);
    r.run("hdbscan", test_hdbscan);
    r.run("pca_monitor", test_pca_monitor);
    r.run("permanova", test_permanova);
    r.run("permdisp", test_permdisp);
    r.run("energy_distance", test_energy_distance);
    r.run("group_means", test_group_means);
    r.run("variance_components", test_variance_components);
    n4m_context_destroy(ctx);
    return r.cases.finalize();
}
