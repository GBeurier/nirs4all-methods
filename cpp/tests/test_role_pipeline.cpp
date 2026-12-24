// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Role pipeline (n4m/estimator.h, ABI 2.14): recipe validation, fit routing
// (filters, supervised transformers, multi-target Y, label targets), the
// feature-identity check, and N4ME export / import with its refusals. Each
// fitted pipeline is compared bitwise with the same chain of estimators run
// by hand through n4m_estimator_*.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "n4m/n4m.h"

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) throw std::runtime_error(std::string(#expr) + " @" + current_); \
    } while (0)

namespace {

std::string current_;
n4m_context_t* ctx_ = nullptr;

constexpr int64_t kRows = 40;
constexpr int64_t kCols = 10;

n4m_matrix_view_t view(std::vector<double>& data, int64_t rows, int64_t cols) {
    n4m_matrix_view_t v{};
    CHECK(n4m_matrix_view_init_rowmajor(&v, data.data(), rows, cols, N4M_DTYPE_F64) == N4M_OK);
    return v;
}

struct Data {
    std::vector<double> x, y, y2;
    std::vector<int64_t> labels;
    Data() {
        for (int64_t i = 0; i < kRows; ++i) {
            const double a = std::sin(0.37 * static_cast<double>(i) + 0.11);
            const double b = std::cos(0.23 * static_cast<double>(i * i % 17));
            double t0 = 0.0;
            for (int64_t j = 0; j < kCols; ++j) {
                const double u = static_cast<double>(j) / kCols;
                const double v = 1.0 + a * std::exp(-8.0 * (u - 0.3) * (u - 0.3)) +
                                 b * std::exp(-10.0 * (u - 0.7) * (u - 0.7)) +
                                 0.05 * std::sin(static_cast<double>(i) * 1.7 + static_cast<double>(j));
                x.push_back(v);
                t0 += (j % 3 == 0 ? 1.5 : -0.4) * v;
            }
            // One gross outlier in y for the target filter.
            y.push_back(i == 7 ? 60.0 : t0);
            y2.push_back(t0);
            y2.push_back(a - 2.0 * b);
            labels.push_back(a > 0.3 ? 20 : (a > -0.3 ? 10 : 30));
        }
    }
};

std::string error_text() {
    const char* msg = n4m_context_last_error(ctx_);
    return msg != nullptr ? msg : "";
}

void expect_error(n4m_status_t st, n4m_status_t expected, const char* fragment) {
    if (st != expected || error_text().find(fragment) == std::string::npos) {
        throw std::runtime_error("expected status " + std::to_string(expected) + " with '" +
                                 fragment + "', got " + std::to_string(st) + ": " +
                                 error_text() + " @" + current_);
    }
}

n4m_params_t* params_for(const char* id) {
    int32_t index = -1;
    CHECK(n4m_method_find(id, &index) == N4M_OK);
    n4m_params_t* p = nullptr;
    CHECK(n4m_params_create(ctx_, index, &p) == N4M_OK);
    return p;
}

n4m_status_t create(std::vector<const char*> ids, std::vector<const n4m_params_t*> params,
                    n4m_role_pipeline_t** out) {
    if (params.empty()) params.assign(ids.size(), nullptr);
    return n4m_role_pipeline_create(ctx_, static_cast<int32_t>(ids.size()), ids.data(),
                                    params.data(), out);
}

n4m_role_pipeline_t* make(std::vector<const char*> ids,
                          std::vector<const n4m_params_t*> params = {}) {
    n4m_role_pipeline_t* p = nullptr;
    CHECK(create(ids, params, &p) == N4M_OK);
    return p;
}

n4m_fit_inputs_v1_t inputs(n4m_matrix_view_t* X, n4m_matrix_view_t* Y) {
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = X;
    in.Y = Y;
    return in;
}

// Fits one estimator by hand.
n4m_estimator_t* fit_one(const char* id, const n4m_params_t* params,
                         const n4m_fit_inputs_v1_t& in) {
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx_, id, params, &est) == N4M_OK);
    CHECK(n4m_estimator_fit(ctx_, est, &in) == N4M_OK);
    return est;
}

std::vector<double> transform_by(n4m_estimator_t* est, n4m_matrix_view_t X) {
    int64_t cols = 0;
    CHECK(n4m_estimator_transform_cols(est, &cols) == N4M_OK);
    std::vector<double> out(static_cast<size_t>(X.rows * cols));
    auto O = view(out, X.rows, cols);
    CHECK(n4m_estimator_transform(ctx_, est, &X, &O) == N4M_OK);
    return out;
}

std::vector<double> predict(const n4m_role_pipeline_t* p, n4m_matrix_view_t X) {
    int64_t q = 0;
    CHECK(n4m_role_pipeline_n_outputs(p, &q) == N4M_OK);
    std::vector<double> out(static_cast<size_t>(X.rows * q));
    auto O = view(out, X.rows, q);
    CHECK(n4m_role_pipeline_predict(ctx_, p, &X, &O) == N4M_OK);
    return out;
}

std::vector<unsigned char> export_state(const n4m_role_pipeline_t* p, int32_t state,
                                        uint32_t flags = 0) {
    size_t size = 0;
    CHECK(n4m_role_pipeline_export_state_size(ctx_, p, state, flags, &size) == N4M_OK);
    std::vector<unsigned char> bytes(size);
    size_t written = 0;
    CHECK(n4m_role_pipeline_export_state_to_buffer(ctx_, p, state, flags, bytes.data(), size,
                                                   &written) == N4M_OK);
    CHECK(written == size);
    return bytes;
}

n4m_status_t import(n4m_role_pipeline_t* p, const std::vector<std::vector<unsigned char>>& states) {
    std::vector<const void*> buffers;
    std::vector<size_t> sizes;
    for (const auto& s : states) {
        buffers.push_back(s.data());
        sizes.push_back(s.size());
    }
    return n4m_role_pipeline_import_states(ctx_, p, static_cast<int32_t>(states.size()),
                                           buffers.data(), sizes.data());
}

void test_recipe_refusals() {
    current_ = "recipe refusals";
    n4m_role_pipeline_t* p = nullptr;
    expect_error(create({}, {}, &p), N4M_ERR_INVALID_ARGUMENT, "at least one step");
    expect_error(create({"preprocessing.scatter.snv", "filters.y_outlier", "models.regularized.ridge"}, {}, &p),
                 N4M_ERR_INVALID_ARGUMENT, "step 1 (filters.y_outlier): sample filters come before");
    expect_error(create({"models.regularized.ridge", "models.regularized.ridge"}, {}, &p),
                 N4M_ERR_INVALID_ARGUMENT, "step 0 (models.regularized.ridge): only the last step");
    expect_error(create({"models.nope", "models.regularized.ridge"}, {}, &p),
                 N4M_ERR_INVALID_ARGUMENT, "unknown method 'models.nope'");
    expect_error(create({"splitters.kennard_stone", "models.regularized.ridge"}, {}, &p),
                 N4M_ERR_INVALID_ARGUMENT, "procedure");
    n4m_params_t* foreign = params_for("models.pls.cppls");
    expect_error(create({"preprocessing.scatter.snv", "models.regularized.ridge"}, {foreign, nullptr}, &p),
                 N4M_ERR_INVALID_ARGUMENT, "another method");
    n4m_params_destroy(foreign);
    CHECK(p == nullptr);

    // Role introspection: PLS plays transformer inside and regressor last.
    p = make({"filters.y_outlier", "models.pls.pls_regression", "models.pls.pls_regression"});
    int32_t n = 0;
    CHECK(n4m_role_pipeline_n_steps(p, &n) == N4M_OK && n == 3);
    CHECK(n4m_role_pipeline_n_states(p, &n) == N4M_OK && n == 2);
    const uint32_t roles[] = {N4M_ROLE_SAMPLE_FILTER, N4M_ROLE_TRANSFORMER, N4M_ROLE_REGRESSOR};
    const int32_t states[] = {-1, 0, 1};
    for (int32_t s = 0; s < 3; ++s) {
        n4m_role_pipeline_step_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_role_pipeline_step_info_v1(p, s, &info) == N4M_OK);
        CHECK(info.role == roles[s] && info.state_index == states[s]);
        CHECK(info.n_features_in == 0);
    }
    int32_t fitted = 1;
    CHECK(n4m_role_pipeline_is_fitted(p, &fitted) == N4M_OK && fitted == 0);
    std::vector<double> x(4);
    auto X = view(x, 2, 2);
    std::vector<double> o(2);
    auto O = view(o, 2, 1);
    CHECK(n4m_role_pipeline_predict(ctx_, p, &X, &O) == N4M_ERR_NOT_FITTED);
    n4m_role_pipeline_destroy(p);
}

// Filter (on y) -> SNV -> PLS scores -> ridge, against the same chain by hand.
void test_regression_chain(Data& d) {
    current_ = "regression chain";
    n4m_params_t* pls = params_for("models.pls.pls_regression");
    CHECK(n4m_params_set_int(pls, "n_components", 3) == N4M_OK);
    const char* ids[] = {"filters.y_outlier", "preprocessing.scatter.snv",
                         "models.pls.pls_regression", "models.regularized.ridge"};
    n4m_role_pipeline_t* p = make({ids[0], ids[1], ids[2], ids[3]}, {nullptr, nullptr, pls, nullptr});
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y, kRows, 1);
    auto in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);

    // By hand.
    n4m_estimator_t* filter = fit_one(ids[0], nullptr, in);
    std::vector<uint8_t> mask(kRows);
    CHECK(n4m_estimator_apply_mask(ctx_, filter, &X, &Y, mask.data(), kRows) == N4M_OK);
    CHECK(mask[7] == 0);
    std::vector<double> xs, ys;
    for (int64_t i = 0; i < kRows; ++i) {
        if (mask[static_cast<size_t>(i)] == 0) continue;
        xs.insert(xs.end(), d.x.begin() + i * kCols, d.x.begin() + (i + 1) * kCols);
        ys.push_back(d.y[static_cast<size_t>(i)]);
    }
    const auto n = static_cast<int64_t>(ys.size());
    auto Xs = view(xs, n, kCols);
    auto Ys = view(ys, n, 1);
    n4m_estimator_t* snv = fit_one(ids[1], nullptr, inputs(&Xs, nullptr));
    auto x1 = transform_by(snv, Xs);
    auto X1 = view(x1, n, kCols);
    n4m_estimator_t* scores = fit_one(ids[2], pls, inputs(&X1, &Ys));
    auto x2 = transform_by(scores, X1);
    auto X2 = view(x2, n, 3);
    n4m_estimator_t* ridge = fit_one(ids[3], nullptr, inputs(&X2, &Ys));

    auto t1 = transform_by(snv, X);
    auto T1 = view(t1, kRows, kCols);
    auto t2 = transform_by(scores, T1);
    auto T2 = view(t2, kRows, 3);
    std::vector<double> expected(kRows);
    auto E = view(expected, kRows, 1);
    CHECK(n4m_estimator_predict(ctx_, ridge, &T2, &E) == N4M_OK);
    CHECK(predict(p, X) == expected);

    // transform() = the terminal step's input.
    int64_t cols = 0;
    CHECK(n4m_role_pipeline_transform_cols(p, &cols) == N4M_OK && cols == 3);
    std::vector<double> tr(static_cast<size_t>(kRows * 3));
    auto TR = view(tr, kRows, 3);
    CHECK(n4m_role_pipeline_transform(ctx_, p, &X, &TR) == N4M_OK);
    CHECK(tr == t2);

    // Output views of the wrong width are refused before any write.
    std::vector<double> wide(static_cast<size_t>(kRows * 2));
    auto W = view(wide, kRows, 2);
    expect_error(n4m_role_pipeline_predict(ctx_, p, &X, &W), N4M_ERR_SHAPE_MISMATCH,
                 "output is 40x2; the operation writes 40x1");
    expect_error(n4m_role_pipeline_transform(ctx_, p, &X, &W), N4M_ERR_SHAPE_MISMATCH,
                 "output is 40x2; the operation writes 40x3");

    // Column-major input gives the same predictions (stride-aware).
    std::vector<double> xcm(d.x.size());
    for (int64_t i = 0; i < kRows; ++i)
        for (int64_t j = 0; j < kCols; ++j) xcm[static_cast<size_t>(j * kRows + i)] = d.x[static_cast<size_t>(i * kCols + j)];
    n4m_matrix_view_t Xcm{};
    CHECK(n4m_matrix_view_init_colmajor(&Xcm, xcm.data(), kRows, kCols, N4M_DTYPE_F64) == N4M_OK);
    CHECK(predict(p, Xcm) == expected);

    // Export / import round trip predicts bitwise identically.
    int32_t n_states = 0;
    CHECK(n4m_role_pipeline_n_states(p, &n_states) == N4M_OK && n_states == 3);
    std::vector<std::vector<unsigned char>> states;
    for (int32_t s = 0; s < n_states; ++s) states.push_back(export_state(p, s));
    n4m_role_pipeline_t* q = make({ids[0], ids[1], ids[2], ids[3]}, {nullptr, nullptr, pls, nullptr});
    CHECK(import(q, states) == N4M_OK);
    CHECK(predict(q, X) == expected);
    for (int32_t s = 0; s < n_states; ++s) CHECK(export_state(q, s) == states[static_cast<size_t>(s)]);

    // Import refusals.
    current_ = "import refusals";
    n4m_role_pipeline_t* r = make({ids[0], ids[1], ids[2], ids[3]}, {nullptr, nullptr, pls, nullptr});
    expect_error(import(r, {states[0], states[1]}), N4M_ERR_INVALID_ARGUMENT,
                 "3 stateful steps but 2 states");
    expect_error(import(r, {states[1], states[0], states[2]}), N4M_ERR_INVALID_ARGUMENT,
                 "state 0 (step 1 (preprocessing.scatter.snv)): the state was fitted by 'models.pls.pls_regression'");
    n4m_role_pipeline_destroy(r);
    // Recipe says 2 PLS components, the state holds 3.
    n4m_params_t* pls2 = params_for("models.pls.pls_regression");
    CHECK(n4m_params_set_int(pls2, "n_components", 2) == N4M_OK);
    r = make({ids[0], ids[1], ids[2], ids[3]}, {nullptr, nullptr, pls2, nullptr});
    expect_error(import(r, states), N4M_ERR_INVALID_ARGUMENT,
                 "parameter 'n_components' is 3 in the state but 2 in the recipe");
    int32_t fitted = 1;
    CHECK(n4m_role_pipeline_is_fitted(r, &fitted) == N4M_OK && fitted == 0);
    n4m_role_pipeline_destroy(r);
    n4m_params_destroy(pls2);
    // Width chain: ridge fitted on 3 scores cannot follow SNV directly.
    r = make({ids[1], ids[3]});
    expect_error(import(r, {states[0], states[2]}), N4M_ERR_SHAPE_MISMATCH,
                 "the state reads 3 columns but the previous step outputs 10");
    n4m_role_pipeline_destroy(r);

    for (auto* e : {filter, snv, scores, ridge}) n4m_estimator_destroy(e);
    n4m_role_pipeline_destroy(q);
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(pls);
}

// PLS(2) -> PLS(2) on a two-column Y: the supervised transformer sees both targets.
void test_multi_target(Data& d) {
    current_ = "multi-target";
    n4m_params_t* pls = params_for("models.pls.pls_regression");
    CHECK(n4m_params_set_int(pls, "n_components", 2) == N4M_OK);
    const char* id = "models.pls.pls_regression";
    n4m_role_pipeline_t* p = make({id, id}, {pls, pls});
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y2, kRows, 2);
    auto in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    int64_t q = 0;
    CHECK(n4m_role_pipeline_n_outputs(p, &q) == N4M_OK && q == 2);

    n4m_estimator_t* first = fit_one(id, pls, in);
    auto x1 = transform_by(first, X);
    auto X1 = view(x1, kRows, 2);
    n4m_estimator_t* last = fit_one(id, pls, inputs(&X1, &Y));
    std::vector<double> expected(static_cast<size_t>(kRows * 2));
    auto E = view(expected, kRows, 2);
    CHECK(n4m_estimator_predict(ctx_, last, &X1, &E) == N4M_OK);
    CHECK(predict(p, X) == expected);
    n4m_estimator_destroy(first);
    n4m_estimator_destroy(last);
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(pls);
}

// SNV -> PLS scores (fitted on the class ids) -> PLS-LDA on the labels.
void test_classification(Data& d) {
    current_ = "classification";
    const char* ids[] = {"preprocessing.scatter.snv", "models.pls.pls_regression",
                         "models.classification.pls_lda"};
    n4m_role_pipeline_t* p = make({ids[0], ids[1], ids[2]});
    auto X = view(d.x, kRows, kCols);
    n4m_fit_inputs_v1_t in = inputs(&X, nullptr);
    in.labels = d.labels.data();
    in.n_labels = kRows;
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);

    n4m_estimator_t* snv = fit_one(ids[0], nullptr, inputs(&X, nullptr));
    auto x1 = transform_by(snv, X);
    auto X1 = view(x1, kRows, kCols);
    std::vector<double> ids_as_y(d.labels.begin(), d.labels.end());
    auto Yl = view(ids_as_y, kRows, 1);
    n4m_estimator_t* pls = fit_one(ids[1], nullptr, inputs(&X1, &Yl));
    auto x2 = transform_by(pls, X1);
    int64_t k = 0;
    CHECK(n4m_estimator_transform_cols(pls, &k) == N4M_OK);
    auto X2 = view(x2, kRows, k);
    n4m_fit_inputs_v1_t lin = inputs(&X2, nullptr);
    lin.labels = d.labels.data();
    lin.n_labels = kRows;
    n4m_estimator_t* lda = fit_one(ids[2], nullptr, lin);
    std::vector<int64_t> expected(kRows), got(kRows);
    CHECK(n4m_estimator_predict_labels(ctx_, lda, &X2, expected.data(), kRows) == N4M_OK);
    CHECK(n4m_role_pipeline_predict_labels(ctx_, p, &X, got.data(), kRows) == N4M_OK);
    CHECK(got == expected);
    int64_t count = 0;
    CHECK(n4m_role_pipeline_classes(p, nullptr, 0, &count) == N4M_OK && count == 3);
    // A classifier has no regression predict.
    std::vector<double> o(kRows * 3);
    auto O = view(o, kRows, 3);
    expect_error(n4m_role_pipeline_predict(ctx_, p, &X, &O), N4M_ERR_UNSUPPORTED,
                 "step 2 (models.classification.pls_lda)");
    for (auto* e : {snv, pls, lda}) n4m_estimator_destroy(e);
    n4m_role_pipeline_destroy(p);
}

void test_input_routing(Data& d) {
    current_ = "input routing";
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y2, kRows, 1);
    n4m_role_pipeline_t* p = make({"preprocessing.scatter.snv", "models.regularized.ridge"});
    std::vector<int64_t> groups(kRows, 1);
    n4m_fit_inputs_v1_t in = inputs(&X, &Y);
    in.groups = groups.data();
    in.n_groups = kRows;
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_INVALID_ARGUMENT,
                 "not used by any step of the pipeline 'groups'");
    in = inputs(&X, nullptr);
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_INVALID_ARGUMENT,
                 "step 1 (models.regularized.ridge): missing required fit input 'y'");
    in = inputs(&X, &Y);
    std::vector<double> y_short(kRows - 1);
    auto Ys = view(y_short, kRows - 1, 1);
    in.Y = &Ys;
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_SHAPE_MISMATCH, "'y'");
    n4m_role_pipeline_destroy(p);
    // A column input cannot reach a step after the columns changed.
    std::vector<double> axis(kCols);
    for (int64_t j = 0; j < kCols; ++j) axis[static_cast<size_t>(j)] = 1000.0 + 2.0 * static_cast<double>(j);
    p = make({"preprocessing.scatter.snv", "preprocessing.resampling.resampler", "models.regularized.ridge"});
    in = inputs(&X, &Y);
    in.axis = axis.data();
    in.n_axis = kCols;
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_INVALID_ARGUMENT,
                 "step 1 (preprocessing.resampling.resampler): fit input 'axis' describes");
    n4m_role_pipeline_destroy(p);
}

void test_feature_names(Data& d) {
    current_ = "feature names";
    n4m_role_pipeline_t* p = make({"preprocessing.scatter.snv", "models.regularized.ridge"});
    std::vector<std::string> names;
    for (int64_t j = 0; j < kCols; ++j) names.push_back("nm" + std::to_string(1000 + 2 * j));
    std::vector<const char*> ptrs;
    for (auto& s : names) ptrs.push_back(s.c_str());
    std::vector<const char*> dup = ptrs;
    dup[3] = dup[1];
    expect_error(n4m_role_pipeline_set_feature_names(ctx_, p, dup.data(), kCols),
                 N4M_ERR_INVALID_ARGUMENT, "duplicate feature name 'nm1002'");
    const char* bad_utf8[] = {"\xC3\x28"};
    expect_error(n4m_role_pipeline_set_feature_names(ctx_, p, bad_utf8, 1),
                 N4M_ERR_INVALID_ARGUMENT, "not valid UTF-8");
    CHECK(n4m_role_pipeline_set_feature_names(ctx_, p, ptrs.data(), kCols - 1) == N4M_OK);
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y2, kRows, 1);
    auto in = inputs(&X, &Y);
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_SHAPE_MISMATCH,
                 "9 feature names for 10 input columns");
    CHECK(n4m_role_pipeline_set_feature_names(ctx_, p, ptrs.data(), kCols) == N4M_OK);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    expect_error(n4m_role_pipeline_set_feature_names(ctx_, p, ptrs.data(), kCols),
                 N4M_ERR_INVALID_ARGUMENT, "before fit or import");
    int64_t n = 0;
    const char* name = nullptr;
    CHECK(n4m_role_pipeline_n_feature_names(p, &n) == N4M_OK && n == kCols);
    CHECK(n4m_role_pipeline_feature_name(p, 4, &name) == N4M_OK && std::strcmp(name, "nm1008") == 0);

    CHECK(n4m_role_pipeline_check_features(ctx_, p, kCols, ptrs.data()) == N4M_OK);
    CHECK(n4m_role_pipeline_check_features(ctx_, p, kCols, nullptr) == N4M_OK);
    std::vector<const char*> swapped = ptrs;
    std::swap(swapped[2], swapped[5]);
    expect_error(n4m_role_pipeline_check_features(ctx_, p, kCols, swapped.data()),
                 N4M_ERR_INVALID_ARGUMENT, "input column 2 is 'nm1010', fitted at column 5");
    std::vector<const char*> renamed = ptrs;
    renamed[0] = "other";
    expect_error(n4m_role_pipeline_check_features(ctx_, p, kCols, renamed.data()),
                 N4M_ERR_INVALID_ARGUMENT, "fitted with 'nm1000' there");
    expect_error(n4m_role_pipeline_check_features(ctx_, p, kCols - 1, ptrs.data()),
                 N4M_ERR_SHAPE_MISMATCH, "9 columns; the pipeline was fitted on 10");
    std::vector<double> narrow(static_cast<size_t>(kRows * (kCols - 1)));
    auto Xn = view(narrow, kRows, kCols - 1);
    std::vector<double> o(kRows);
    auto O = view(o, kRows, 1);
    expect_error(n4m_role_pipeline_predict(ctx_, p, &Xn, &O), N4M_ERR_SHAPE_MISMATCH,
                 "X has 9 columns");
    n4m_role_pipeline_destroy(p);
}

void test_training_rows(Data& d) {
    current_ = "training rows";
    n4m_role_pipeline_t* p = make({"preprocessing.scatter.snv", "models.pls.kernel"});
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y2, kRows, 1);
    auto in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    n4m_role_pipeline_step_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_role_pipeline_step_info_v1(p, 1, &info) == N4M_OK);
    CHECK(info.contains_training_rows == 1 && info.state_index == 1 && info.n_features_out == 1);
    CHECK(n4m_role_pipeline_step_info_v1(p, 0, &info) == N4M_OK);
    CHECK(info.contains_training_rows == 0 && info.n_features_in == kCols);
    size_t size = 0;
    expect_error(n4m_role_pipeline_export_state_size(ctx_, p, 1, 0, &size),
                 N4M_ERR_INVALID_ARGUMENT,
                 "state 1 (step 1 (models.pls.kernel)): state retains training rows");
    CHECK(!export_state(p, 1, N4M_EXPORT_ALLOW_TRAINING_ROWS).empty());
    n4m_role_pipeline_destroy(p);
}

// Zero new rows give an empty output of the right width whatever the steps
// (no step runs); the width and the output shape are still checked.
void test_zero_rows(Data& d) {
    current_ = "zero rows";
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y2, kRows, 1);
    auto empty = view(d.x, 0, kCols);
    std::vector<double> none;
    for (std::vector<const char*> ids :
         {std::vector<const char*>{"models.regularized.ridge"},
          {"preprocessing.scatter.snv", "models.regularized.ridge"},
          {"preprocessing.scatter.snv", "models.pls.pls_regression", "models.regularized.ridge"}}) {
        n4m_role_pipeline_t* p = make(ids);
        auto in = inputs(&X, &Y);
        CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
        auto O = view(none, 0, 1);
        CHECK(n4m_role_pipeline_predict(ctx_, p, &empty, &O) == N4M_OK);
        int64_t cols = 0;
        CHECK(n4m_role_pipeline_transform_cols(p, &cols) == N4M_OK);
        auto T = view(none, 0, cols);
        CHECK(n4m_role_pipeline_transform(ctx_, p, &empty, &T) == N4M_OK);
        auto narrow = view(d.x, 0, kCols - 1);
        expect_error(n4m_role_pipeline_predict(ctx_, p, &narrow, &O), N4M_ERR_SHAPE_MISMATCH,
                     "fitted on 10");
        auto wide = view(none, 0, 2);
        expect_error(n4m_role_pipeline_predict(ctx_, p, &empty, &wide), N4M_ERR_SHAPE_MISMATCH,
                     "output is 0x2");
        n4m_role_pipeline_destroy(p);
    }
    n4m_role_pipeline_t* p = make({"preprocessing.scatter.snv", "models.pls.pls_regression",
                                   "models.classification.pls_lda"});
    n4m_fit_inputs_v1_t in = inputs(&X, nullptr);
    in.labels = d.labels.data();
    in.n_labels = kRows;
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    CHECK(n4m_role_pipeline_predict_labels(ctx_, p, &empty, nullptr, 0) == N4M_OK);
    int64_t label = -1;
    expect_error(n4m_role_pipeline_predict_labels(ctx_, p, &empty, &label, 1),
                 N4M_ERR_SHAPE_MISMATCH, "X has 0 rows");
    auto S = view(none, 0, 3);
    CHECK(n4m_role_pipeline_decision_function(ctx_, p, &empty, &S) == N4M_OK);
    n4m_role_pipeline_destroy(p);
}

void test_i32_narrowing_step(Data& d) {
    current_ = "MI32_ROLE_V1";
    std::puts(current_.c_str());
    auto X = view(d.x, kRows, kCols), Y = view(d.y, kRows, 1);
    for (int64_t value : {int64_t{2147483648}, int64_t{4294967296}}) {
        auto* params = params_for("preprocessing.scatter.snv");
        CHECK(n4m_params_set_int(params, "ddof", value) == N4M_OK);
        auto* pipeline =
            make({"preprocessing.scatter.snv", "models.regularized.ridge"}, {params, nullptr});
        n4m_params_destroy(params);
        auto in = inputs(&X, &Y);
        const auto st = n4m_role_pipeline_fit(ctx_, pipeline, &in);
        const auto message = error_text();
        std::vector<double> sentinel(static_cast<size_t>(kRows), -777.25);
        auto out = view(sentinel, kRows, 1);
        const auto predict_st = n4m_role_pipeline_predict(ctx_, pipeline, &X, &out);
        n4m_role_pipeline_destroy(pipeline);
        CHECK(st == N4M_ERR_INVALID_ARGUMENT);
        CHECK(message.find("step 0") != std::string::npos);
        CHECK(message.find("integer parameter exceeds int32") != std::string::npos);
        CHECK(predict_st == N4M_ERR_NOT_FITTED);
        for (double v : sentinel)
            CHECK(v == -777.25);
    }
}

std::vector<uint8_t> keep_mask(const n4m_role_pipeline_t* p, int64_t n) {
    std::vector<uint8_t> mask(static_cast<size_t>(n), 7);
    CHECK(n4m_role_pipeline_fit_keep_mask(ctx_, p, mask.data(), n) == N4M_OK);
    return mask;
}

std::vector<uint8_t> estimator_mask(const char* id, const n4m_params_t* params,
                                    n4m_matrix_view_t X, n4m_matrix_view_t* Y) {
    n4m_estimator_t* est = fit_one(id, params, inputs(&X, Y));
    std::vector<uint8_t> mask(static_cast<size_t>(X.rows));
    CHECK(n4m_estimator_apply_mask(ctx_, est, &X, Y, mask.data(), X.rows) == N4M_OK);
    n4m_estimator_destroy(est);
    return mask;
}

// ABI 2.27: the training keep mask of a fit, for recipes with a model and
// for recipes of sample filters only (retention recipes).
void test_fit_keep_mask(Data& d) {
    current_ = "fit keep mask";
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y, kRows, 1);
    n4m_params_t* lev = params_for("filters.high_leverage");
    CHECK(n4m_params_set_double(lev, "threshold_multiplier", 1.2) == N4M_OK);

    // Two filters then a model: the second filter is fitted on the rows the
    // first kept; the mask is over the original fit rows.
    n4m_role_pipeline_t* p =
        make({"filters.y_outlier", "filters.high_leverage", "models.regularized.ridge"},
             {nullptr, lev, nullptr});
    std::vector<uint8_t> none(kRows);
    expect_error(n4m_role_pipeline_fit_keep_mask(ctx_, p, none.data(), kRows), N4M_ERR_NOT_FITTED,
                 "not fitted");
    auto in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    const auto first = estimator_mask("filters.y_outlier", nullptr, X, &Y);
    CHECK(first[7] == 0);
    std::vector<double> xs;
    std::vector<size_t> rows;
    for (size_t i = 0; i < first.size(); ++i) {
        if (first[i] == 0) continue;
        rows.push_back(i);
        xs.insert(xs.end(), d.x.begin() + static_cast<long>(i * kCols),
                  d.x.begin() + static_cast<long>((i + 1) * kCols));
    }
    const auto second =
        estimator_mask("filters.high_leverage", lev, view(xs, static_cast<int64_t>(rows.size()), kCols), nullptr);
    std::vector<uint8_t> expected(kRows, 0);
    for (size_t k = 0; k < rows.size(); ++k) expected[rows[k]] = second[k];
    CHECK(std::count(second.begin(), second.end(), 0) > 0);
    CHECK(keep_mask(p, kRows) == expected);
    expect_error(n4m_role_pipeline_fit_keep_mask(ctx_, p, none.data(), kRows - 1),
                 N4M_ERR_SHAPE_MISMATCH, "39 entries; the pipeline was fitted on 40 rows");
    // Imported states carry no fit fact.
    auto state = export_state(p, 0);
    n4m_role_pipeline_t* restored =
        make({"filters.y_outlier", "filters.high_leverage", "models.regularized.ridge"},
             {nullptr, lev, nullptr});
    CHECK(import(restored, {state}) == N4M_OK);
    expect_error(n4m_role_pipeline_fit_keep_mask(ctx_, restored, none.data(), kRows),
                 N4M_ERR_UNSUPPORTED, "recorded by fit");
    n4m_role_pipeline_destroy(restored);
    n4m_role_pipeline_destroy(p);

    // No filter: every row kept.
    p = make({"models.regularized.ridge"});
    in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    CHECK(keep_mask(p, kRows) == std::vector<uint8_t>(kRows, 1));
    n4m_role_pipeline_destroy(p);

    // Retention recipe: the same filters without a model.
    p = make({"filters.y_outlier", "filters.high_leverage"}, {nullptr, lev});
    int32_t n_states = -1;
    CHECK(n4m_role_pipeline_n_states(p, &n_states) == N4M_OK && n_states == 0);
    in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    CHECK(keep_mask(p, kRows) == expected);
    std::vector<double> o(kRows);
    auto O = view(o, kRows, 1);
    expect_error(n4m_role_pipeline_predict(ctx_, p, &X, &O), N4M_ERR_UNSUPPORTED,
                 "sample filters only");
    std::vector<double> t(static_cast<size_t>(kRows * kCols));
    auto T = view(t, kRows, kCols);
    expect_error(n4m_role_pipeline_transform(ctx_, p, &X, &T), N4M_ERR_UNSUPPORTED,
                 "sample filters only");
    int64_t width = 0, count = 0;
    CHECK(n4m_role_pipeline_transform_cols(p, &width) == N4M_ERR_UNSUPPORTED);
    CHECK(n4m_role_pipeline_n_outputs(p, &width) == N4M_ERR_UNSUPPORTED);
    CHECK(n4m_role_pipeline_classes(p, nullptr, 0, &count) == N4M_ERR_UNSUPPORTED);
    double coef = 0.0, intercept = 0.0;
    expect_error(n4m_role_pipeline_input_affine_coefficients_v1(ctx_, p, &coef, 1, &intercept, 1),
                 N4M_ERR_UNSUPPORTED, "sample filters only");
    int64_t label = 0;
    expect_error(n4m_role_pipeline_predict_labels(ctx_, p, &X, &label, 1), N4M_ERR_UNSUPPORTED,
                 "sample filters only");
    expect_error(import(p, {}), N4M_ERR_UNSUPPORTED, "keeps no fitted state");
    n4m_role_pipeline_destroy(p);

    // Y also reaches a filter that only declares it optional, without a model.
    p = make({"filters.high_leverage"}, {lev});
    in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    CHECK(keep_mask(p, kRows) == estimator_mask("filters.high_leverage", lev, X, nullptr));
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(lev);

    // A filter that keeps a partially missing row: no model reads the rows.
    std::vector<double> holes = d.x;
    holes[3 * kCols + 1] = std::numeric_limits<double>::quiet_NaN();  // 1 of 10 values
    for (int64_t j = 0; j < 6; ++j) holes[static_cast<size_t>(5 * kCols + j)] = std::numeric_limits<double>::quiet_NaN();
    auto H = view(holes, kRows, kCols);
    n4m_params_t* quality = params_for("filters.spectral_quality");
    CHECK(n4m_params_set_double(quality, "max_nan_ratio", 0.25) == N4M_OK);
    p = make({"filters.spectral_quality"}, {quality});
    in = inputs(&H, nullptr);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    const auto kept = keep_mask(p, kRows);
    CHECK(kept == estimator_mask("filters.spectral_quality", quality, H, nullptr));
    CHECK(kept[3] == 1 && kept[5] == 0);
    n4m_role_pipeline_destroy(p);
    // The same filter before a model: the kept row reaches the model.
    p = make({"filters.spectral_quality", "models.regularized.ridge"}, {quality, nullptr});
    in = inputs(&H, &Y);
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_INVALID_ARGUMENT,
                 "step 1 (models.regularized.ridge)");
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(quality);
}

// The composite role combines the leverage and quality kernels exactly as
// the CompositeFilter handle API does.
void test_composite_filter(Data& d) {
    current_ = "composite filter";
    std::vector<double> x = d.x;
    for (int64_t j = 0; j < kCols; ++j) x[static_cast<size_t>(11 * kCols + j)] = 4.0;  // above max_value
    auto X = view(x, kRows, kCols);
    for (int32_t mode : {0, 1}) {
        n4m_params_t* params = params_for("filters.composite");
        CHECK(n4m_params_set_enum(params, "mode", mode == 0 ? "any" : "all") == N4M_OK);
        CHECK(n4m_params_set_double(params, "leverage_absolute_threshold", 0.3) == N4M_OK);
        CHECK(n4m_params_set_double(params, "quality_max_value", 3.0) == N4M_OK);
        CHECK(n4m_params_set_double(params, "quality_min_variance", 0.02) == N4M_OK);
        n4m_role_pipeline_t* p = make({"filters.composite"}, {params});
        auto in = inputs(&X, nullptr);
        CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);

        n4m_filter_leverage_handle_t* lev = nullptr;
        n4m_filter_quality_handle_t* quality = nullptr;
        n4m_filter_composite_handle_t* composite = nullptr;
        CHECK(n4m_outlier_detection_high_leverage_create(&lev, 0, 2.0, 1, 0.3, 0, 1) == N4M_OK);
        CHECK(n4m_outlier_detection_high_leverage_fit(lev, X) == N4M_OK);
        CHECK(n4m_outlier_detection_spectral_quality_create(&quality, 0.1, 0.5, 0.02, 1, 3.0, 0, 0.0, 1) == N4M_OK);
        CHECK(n4m_outlier_detection_composite_create(&composite, mode) == N4M_OK);
        CHECK(n4m_outlier_detection_composite_add_leverage(composite, lev) == N4M_OK);
        CHECK(n4m_outlier_detection_composite_add_quality(composite, quality) == N4M_OK);
        std::vector<uint8_t> expected(kRows);
        CHECK(n4m_outlier_detection_composite_apply(composite, X, expected.data(), nullptr) == N4M_OK);
        n4m_outlier_detection_composite_destroy(composite);
        n4m_outlier_detection_spectral_quality_destroy(quality);
        n4m_outlier_detection_high_leverage_destroy(lev);

        CHECK(keep_mask(p, kRows) == expected);
        CHECK(estimator_mask("filters.composite", params, X, nullptr) == expected);
        if (mode == 0) CHECK(expected[11] == 0);
        n4m_role_pipeline_destroy(p);
        n4m_params_destroy(params);
    }
}

}  // namespace

// Conditional input requirements: EPO declares y optional and required when
// differences = "regression" or "design". The descriptor and the JSON manifest export the
// rule, and the estimator and the pipelines enforce it from the parameters.
void test_conditional_inputs(Data& d) {
    current_ = "conditional inputs";
    auto X = view(d.x, kRows, kCols);
    int32_t index = -1;
    CHECK(n4m_method_find("preprocessing.orthogonalization.epo", &index) == N4M_OK);
    int32_t count = -1;
    CHECK(n4m_method_input_condition_count(index, &count) == N4M_OK && count == 2);
    n4m_input_condition_v1_t cond{};
    cond.struct_size = sizeof(cond);
    CHECK(n4m_method_input_condition_v1(index, 0, &cond) == N4M_OK);
    CHECK(cond.input == N4M_FIT_INPUT_Y && cond.n_values == 2);
    n4m_param_info_v1_t pi{};
    pi.struct_size = sizeof(pi);
    CHECK(n4m_method_param_info_v1(index, cond.param, &pi) == N4M_OK);
    CHECK(std::strcmp(pi.name, "differences") == 0);
    CHECK(std::strcmp(pi.choices[cond.values[0]], "regression") == 0);
    CHECK(std::strcmp(pi.choices[cond.values[1]], "design") == 0);
    CHECK(n4m_method_input_condition_v1(index, 1, &cond) == N4M_OK);
    CHECK(cond.input == N4M_FIT_INPUT_GROUPS && cond.n_values == 1);
    CHECK(std::strcmp(pi.choices[cond.values[0]], "groups") == 0);
    CHECK(n4m_method_input_condition_v1(index, 2, &cond) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(cond.values == nullptr);
    CHECK(n4m_method_input_condition_count(-1, &count) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_method_find("preprocessing.scatter.snv", &index) == N4M_OK);
    CHECK(n4m_method_input_condition_count(index, &count) == N4M_OK && count == 0);

    size_t size = 0;
    CHECK(n4m_method_manifest_json(nullptr, 0, &size) == N4M_OK);
    std::string json(size, '\0');
    CHECK(n4m_method_manifest_json(json.data(), size, &size) == N4M_OK);
    const auto epo = json.find("\"method_id\":\"preprocessing.orthogonalization.epo\"");
    CHECK(epo != std::string::npos);
    CHECK(json.find("\"required_when\":[{\"input\":\"y\",\"parameter\":\"differences\","
                    "\"values\":[\"regression\",\"design\"]},{\"input\":\"groups\",\"parameter\":\"differences\","
                    "\"values\":[\"groups\"]}]",
                    epo) < json.find('\n', epo));
    CHECK(json.find("\"required_when\":[]") != std::string::npos);

    // Regression mode (the default) refuses a fit without y; groups mode fits
    // without it.
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx_, "preprocessing.orthogonalization.epo", nullptr, &est) ==
          N4M_OK);
    auto bare = inputs(&X, nullptr);
    expect_error(n4m_estimator_fit(ctx_, est, &bare), N4M_ERR_INVALID_ARGUMENT,
                 "missing required fit input 'y'");
    n4m_estimator_destroy(est);

    n4m_params_t* groups_mode = params_for("preprocessing.orthogonalization.epo");
    CHECK(n4m_params_set_enum(groups_mode, "differences", "groups") == N4M_OK);
    std::vector<int64_t> groups(kRows);
    for (int64_t i = 0; i < kRows; ++i) groups[i] = i % 4;
    auto grouped = inputs(&X, nullptr);
    grouped.groups = groups.data();
    grouped.n_groups = kRows;
    CHECK(n4m_estimator_create(ctx_, "preprocessing.orthogonalization.epo", groups_mode, &est) ==
          N4M_OK);
    CHECK(n4m_estimator_fit(ctx_, est, &grouped) == N4M_OK);
    n4m_estimator_destroy(est);
    // In a pipeline, groups-mode EPO takes groups and leaves y to the model.
    auto Y = view(d.y, kRows, 1);
    grouped.Y = &Y;
    n4m_role_pipeline_t* p = make(
        {"preprocessing.orthogonalization.epo", "models.regularized.ridge"}, {groups_mode, nullptr});
    CHECK(n4m_role_pipeline_fit(ctx_, p, &grouped) == N4M_OK);
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(groups_mode);
}

// EPO regression uses the measured parameter at fit when supplied. All
// transform entry points apply the same projection.
void test_external_parameter(Data& d) {
    current_ = "external parameter";
    std::vector<double> param(kRows);
    for (int64_t i = 0; i < kRows; ++i) param[i] = 0.3 + 0.02 * static_cast<double>((i * 7) % 13);
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y, kRows, 1);
    std::vector<double> fresh(d.x.begin(), d.x.begin() + 5 * kCols);
    auto Xn = view(fresh, 5, kCols);
    const std::vector<double> fresh_d = {1.0, -0.2, 0.5, 0.75, 0.1};
    for (int scale : {0, 1}) {
        n4m_params_t* epo = params_for("preprocessing.orthogonalization.epo");
        CHECK(n4m_params_set_bool(epo, "scale", scale) == N4M_OK);
        n4m_role_pipeline_t* p = make({"preprocessing.orthogonalization.epo", "models.regularized.ridge"},
                                      {epo, nullptr});
        auto in = inputs(&X, &Y);
        in.external_parameter = param.data();
        in.n_external_parameter = kRows;
        CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);

        // Reference: the EPO handle fitted on d.
        n4m_pp_epo_handle_t* h = nullptr;
        CHECK(n4m_domain_adaptation_epo_create(&h, scale) == N4M_OK);
        CHECK(n4m_domain_adaptation_epo_fit(h, X, param.data(), kRows) == N4M_OK);
        std::vector<double> expected(5 * kCols), calibration(5 * kCols);
        auto E = view(expected, 5, kCols);
        auto C = view(calibration, 5, kCols);
        CHECK(n4m_domain_adaptation_epo_transform_with_d(h, Xn, fresh_d.data(), 5, E) == N4M_OK);
        CHECK(n4m_domain_adaptation_epo_transform(h, Xn, C) == N4M_OK);
        CHECK(expected == calibration);
        n4m_domain_adaptation_epo_destroy(h);

        auto rows = inputs(&Xn, nullptr);
        rows.external_parameter = fresh_d.data();
        rows.n_external_parameter = 5;
        std::vector<double> out(5 * kCols), plain(5 * kCols);
        auto O = view(out, 5, kCols);
        auto P = view(plain, 5, kCols);
        CHECK(n4m_role_pipeline_transform_with_inputs(ctx_, p, &rows, &O) == N4M_OK);
        CHECK(out == expected);
        auto* transform_only = make({"preprocessing.orthogonalization.epo"}, {epo});
        auto fit_transform = inputs(&X, &Y);
        fit_transform.external_parameter = param.data();
        fit_transform.n_external_parameter = kRows;
        CHECK(n4m_role_pipeline_fit(ctx_, transform_only, &fit_transform) == N4M_OK);
        std::int64_t width = 0;
        CHECK(n4m_role_pipeline_transform_cols(transform_only, &width) == N4M_OK && width == kCols);
        CHECK(n4m_role_pipeline_transform_with_inputs(ctx_, transform_only, &rows, &O) == N4M_OK);
        CHECK(out == expected);
        std::vector<double> no_prediction(5);
        auto NoPrediction = view(no_prediction, 5, 1);
        expect_error(n4m_role_pipeline_predict(ctx_, transform_only, &Xn, &NoPrediction),
                     N4M_ERR_UNSUPPORTED, "terminal regressor or classifier");
        n4m_role_pipeline_destroy(transform_only);
        auto bare = inputs(&Xn, nullptr);
        CHECK(n4m_role_pipeline_transform_with_inputs(ctx_, p, &bare, &P) == N4M_OK);
        CHECK(plain == calibration);
        CHECK(n4m_role_pipeline_transform(ctx_, p, &Xn, &P) == N4M_OK && plain == calibration);

        // Refusals: a response at transform time, a length, a missing value.
        rows.Y = &Y;
        expect_error(n4m_role_pipeline_transform_with_inputs(ctx_, p, &rows, &O),
                     N4M_ERR_INVALID_ARGUMENT, "is not a transform input 'y'");
        rows.Y = nullptr;
        rows.n_external_parameter = 4;
        expect_error(n4m_role_pipeline_transform_with_inputs(ctx_, p, &rows, &O),
                     N4M_ERR_SHAPE_MISMATCH, "'external_parameter'");
        std::vector<double> holed = fresh_d;
        holed[2] = std::nan("");
        rows.external_parameter = holed.data();
        rows.n_external_parameter = 5;
        expect_error(n4m_role_pipeline_transform_with_inputs(ctx_, p, &rows, &O),
                     N4M_ERR_INVALID_ARGUMENT, "not finite");
        n4m_role_pipeline_destroy(p);

        // Derived d: y alone still fits EPO on y, unchanged.
        p = make({"preprocessing.orthogonalization.epo", "models.regularized.ridge"}, {epo, nullptr});
        auto derived = inputs(&X, &Y);
        CHECK(n4m_role_pipeline_fit(ctx_, p, &derived) == N4M_OK);
        CHECK(n4m_domain_adaptation_epo_create(&h, scale) == N4M_OK);
        CHECK(n4m_domain_adaptation_epo_fit(h, X, d.y.data(), kRows) == N4M_OK);
        CHECK(n4m_domain_adaptation_epo_transform_with_d(h, Xn, fresh_d.data(), 5, E) == N4M_OK);
        n4m_domain_adaptation_epo_destroy(h);
        rows.external_parameter = fresh_d.data();
        CHECK(n4m_role_pipeline_transform_with_inputs(ctx_, p, &rows, &O) == N4M_OK);
        CHECK(out == expected);
        n4m_role_pipeline_destroy(p);
        n4m_params_destroy(epo);
    }

    // A fit length that differs from X, and a parameter no step declares.
    n4m_role_pipeline_t* p = make({"preprocessing.orthogonalization.epo", "models.regularized.ridge"});
    auto in = inputs(&X, &Y);
    in.external_parameter = param.data();
    in.n_external_parameter = kRows - 1;
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_SHAPE_MISMATCH, "'external_parameter'");
    n4m_role_pipeline_destroy(p);
    p = make({"preprocessing.scatter.snv", "models.regularized.ridge"});
    in.n_external_parameter = kRows;
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_INVALID_ARGUMENT,
                 "not used by any step of the pipeline 'external_parameter'");
    auto plain_in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &plain_in) == N4M_OK);
    auto rows = inputs(&Xn, nullptr);
    rows.external_parameter = fresh_d.data();
    rows.n_external_parameter = 5;
    std::vector<double> out(5 * kCols);
    auto O = view(out, 5, kCols);
    expect_error(n4m_role_pipeline_transform_with_inputs(ctx_, p, &rows, &O), N4M_ERR_INVALID_ARGUMENT,
                 "not used by any transformer");
    n4m_role_pipeline_destroy(p);

    // The standalone estimator takes the parameter too; a caller with the
    // shorter 2.27 struct passes it as absent (derived d from y).
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx_, "preprocessing.orthogonalization.epo", nullptr, &est) == N4M_OK);
    auto short_in = inputs(&X, &Y);
    short_in.external_parameter = param.data();
    short_in.n_external_parameter = kRows;
    short_in.struct_size = offsetof(n4m_fit_inputs_v1_t, external_parameter);
    CHECK(n4m_estimator_fit(ctx_, est, &short_in) == N4M_OK);
    n4m_estimator_destroy(est);

    // The method descriptor declares it; a 2.27 caller (9 inputs) gets that prefix.
    int32_t index = -1;
    CHECK(n4m_method_find("preprocessing.orthogonalization.epo", &index) == N4M_OK);
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    CHECK(info.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_OPTIONAL);
    CHECK(info.inputs[N4M_FIT_INPUT_EXTERNAL_PARAMETER] == N4M_INPUT_OPTIONAL);
    const std::size_t v227 = offsetof(n4m_method_info_v1_t, inputs) + 9 * sizeof(int32_t);
    n4m_method_info_v1_t older{};
    older.struct_size = static_cast<uint32_t>(v227);
    older.inputs[N4M_FIT_INPUT_EXTERNAL_PARAMETER] = -7;
    CHECK(n4m_method_info_v1(index, &older) == N4M_OK);
    CHECK(older.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_OPTIONAL);
    CHECK(older.inputs[N4M_FIT_INPUT_EXTERNAL_PARAMETER] == -7);
    older.struct_size = static_cast<uint32_t>(v227 - 1);
    CHECK(n4m_method_info_v1(index, &older) == N4M_ERR_INVALID_ARGUMENT);
}

// ABI 2.28: the spectral encoder transformer role equals the
// n4m_decomposition_spectral_* handle (LVSE and GCU), and its N4ME state
// replays the same component scores.
void test_spectral_encoder_role(Data& d) {
    current_ = "spectral encoder role";
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y2, kRows, 2);
    std::vector<double> fresh(d.x.begin() + 3 * kCols, d.x.begin() + 9 * kCols);
    auto Xn = view(fresh, 6, kCols);
    struct Case {
        const char* kind;
        int32_t native_kind, width, rank, iterations;
        double tolerance;
    };
    for (const Case& c : {Case{"lvse", 0, 4, 2, 60, 1e-3}, Case{"gcu", 1, 64, 1, 100, 1e-8}}) {
        n4m_params_t* enc = params_for("preprocessing.feature_selection.spectral_encoding");
        CHECK(n4m_params_set_enum(enc, "kind", c.kind) == N4M_OK);
        CHECK(n4m_params_set_int(enc, "width", c.width) == N4M_OK);
        CHECK(n4m_params_set_int(enc, "rank", c.rank) == N4M_OK);
        CHECK(n4m_params_set_int(enc, "max_iter", c.iterations) == N4M_OK);
        CHECK(n4m_params_set_double(enc, "tol", c.tolerance) == N4M_OK);
        n4m_role_pipeline_t* p =
            make({"preprocessing.feature_selection.spectral_encoding", "models.regularized.ridge"},
                 {enc, nullptr});
        auto in = inputs(&X, &Y);
        CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);

        n4m_spectral_encoder_t* h = nullptr;
        CHECK(n4m_decomposition_spectral_create(c.native_kind, c.width, c.rank, 0.0, 1, 0,
                                                c.iterations, c.tolerance, &h) == N4M_OK);
        CHECK(n4m_decomposition_spectral_fit(h, X) == N4M_OK);
        int64_t q = 0;
        CHECK(n4m_decomposition_spectral_output_cols(h, &q) == N4M_OK);
        std::vector<double> expected(static_cast<size_t>(6 * q));
        auto E = view(expected, 6, q);
        CHECK(n4m_decomposition_spectral_transform(h, Xn, E) == N4M_OK);
        n4m_decomposition_spectral_destroy(h);

        int64_t cols = 0;
        CHECK(n4m_role_pipeline_transform_cols(p, &cols) == N4M_OK && cols == q);
        std::vector<double> out(static_cast<size_t>(6 * q));
        auto O = view(out, 6, q);
        CHECK(n4m_role_pipeline_transform(ctx_, p, &Xn, &O) == N4M_OK);
        CHECK(out == expected);
        n4m_role_pipeline_step_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_role_pipeline_step_info_v1(p, 0, &info) == N4M_OK);
        CHECK(info.role == N4M_ROLE_TRANSFORMER && info.n_features_out == q && info.column_aligned == 0);

        n4m_role_pipeline_t* again =
            make({"preprocessing.feature_selection.spectral_encoding", "models.regularized.ridge"},
                 {enc, nullptr});
        CHECK(import(again, {export_state(p, 0), export_state(p, 1)}) == N4M_OK);
        std::fill(out.begin(), out.end(), 0.0);
        CHECK(n4m_role_pipeline_transform(ctx_, again, &Xn, &O) == N4M_OK);
        CHECK(out == expected);
        n4m_role_pipeline_destroy(again);
        n4m_role_pipeline_destroy(p);
        n4m_params_destroy(enc);
    }
    // The kernel's own refusal of SNV for GCU reaches the caller at fit.
    n4m_params_t* enc = params_for("preprocessing.feature_selection.spectral_encoding");
    CHECK(n4m_params_set_enum(enc, "kind", "gcu") == N4M_OK);
    CHECK(n4m_params_set_bool(enc, "snv", 1) == N4M_OK);
    n4m_role_pipeline_t* p =
        make({"preprocessing.feature_selection.spectral_encoding", "models.regularized.ridge"},
             {enc, nullptr});
    auto in = inputs(&X, &Y);
    expect_error(n4m_role_pipeline_fit(ctx_, p, &in), N4M_ERR_INVALID_ARGUMENT,
                 "step 0 (preprocessing.feature_selection.spectral_encoding)");
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(enc);
}

// The same state as release 1.10 wrote it: ABI minor 31 and its checksum (FNV-1a).
std::vector<unsigned char> written_by_1_10(std::vector<unsigned char> state) {
    state[12] = 31;
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::size_t i = 0; i + 8 < state.size(); ++i) {
        hash = (hash ^ state[i]) * UINT64_C(1099511628211);
    }
    for (std::size_t i = 0; i < 8; ++i) {
        state[state.size() - 8 + i] = static_cast<unsigned char>(hash >> (8 * i));
    }
    return state;
}

// A recipe of release 1.10 leaves the former defaults unset; its state holds them, except
// the centring of robust PLS, which the import names with a preset.
void test_former_defaults(Data& d) {
    current_ = "former defaults";
    const char* id = "models.regularized.robust_pls";
    auto X = view(d.x, kRows, kCols);
    auto Y = view(d.y, kRows, 1);
    n4m_params_t* former = params_for(id);
    CHECK(n4m_params_set_double(former, "huber_k", 1.345) == N4M_OK);
    CHECK(n4m_params_set_int(former, "max_irls_iter", 5) == N4M_OK);
    n4m_role_pipeline_t* fitted = make({id}, {former});
    auto in = inputs(&X, &Y);
    CHECK(n4m_role_pipeline_fit(ctx_, fitted, &in) == N4M_OK);
    const auto expected = predict(fitted, X);
    const std::vector<std::vector<unsigned char>> states = {
        written_by_1_10(export_state(fitted, 0))};
    n4m_params_t* preset = params_for(id);
    CHECK(n4m_params_set_double(preset, "huber_k", 1.345) == N4M_OK);
    CHECK(n4m_params_set_int(preset, "max_irls_iter", 5) == N4M_OK);
    CHECK(n4m_params_set_enum(preset, "preset", "chemometrics_1_4_4") == N4M_OK);
    n4m_role_pipeline_t* refit = make({id}, {preset});
    CHECK(n4m_role_pipeline_fit(ctx_, refit, &in) == N4M_OK);
    CHECK(predict(refit, X) != expected);

    n4m_role_pipeline_t* p = make({id});
    CHECK(import(p, states) == N4M_OK);
    CHECK(predict(p, X) == expected);
    // The present release writes the preset in the state, which loads again.
    const auto again = export_state(p, 0);
    CHECK(import(p, {again}) == N4M_OK);
    CHECK(predict(p, X) == expected);
    CHECK(export_state(p, 0) == again);
    // The recipe now holds these values: a new fit is the one of release 1.10.
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    CHECK(predict(p, X) == predict(refit, X));
    n4m_role_pipeline_destroy(refit);
    n4m_role_pipeline_destroy(p);
    n4m_params_destroy(preset);
    // A state of this release keeps its own centring.
    p = make({id});
    CHECK(import(p, {export_state(fitted, 0)}) == N4M_OK);
    CHECK(n4m_role_pipeline_fit(ctx_, p, &in) == N4M_OK);
    CHECK(predict(p, X) == expected);
    n4m_role_pipeline_destroy(p);

    // A written value still contradicts the state, also the present default.
    n4m_params_t* written = params_for(id);
    CHECK(n4m_params_set_int(written, "max_irls_iter", 30) == N4M_OK);
    p = make({id}, {written});
    expect_error(import(p, states), N4M_ERR_INVALID_ARGUMENT,
                 "parameter 'max_irls_iter' is 5 in the state but 30 in the recipe");
    n4m_role_pipeline_destroy(p);
    n4m_role_pipeline_destroy(fitted);

    // So does an unset parameter whose default never changed.
    CHECK(n4m_params_set_bool(former, "scale_x", 1) == N4M_OK);
    fitted = make({id}, {former});
    CHECK(n4m_role_pipeline_fit(ctx_, fitted, &in) == N4M_OK);
    p = make({id});
    expect_error(import(p, {export_state(fitted, 0)}), N4M_ERR_INVALID_ARGUMENT,
                 "parameter 'scale_x' is true in the state but false in the recipe");
    n4m_role_pipeline_destroy(p);
    n4m_role_pipeline_destroy(fitted);
    n4m_params_destroy(former);
    n4m_params_destroy(written);
}

int main() {
    if (n4m_context_create(&ctx_) != N4M_OK) return 1;
    int failures = 0;
    auto run = [&](auto&& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL %s (%s)\n", e.what(), n4m_context_last_error(ctx_));
            ++failures;
        }
    };
    Data d;
    run([&] { test_recipe_refusals(); });
    run([&] { test_regression_chain(d); });
    run([&] { test_multi_target(d); });
    run([&] { test_classification(d); });
    run([&] { test_input_routing(d); });
    run([&] { test_feature_names(d); });
    run([&] { test_training_rows(d); });
    run([&] { test_zero_rows(d); });
    run([&] { test_i32_narrowing_step(d); });
    run([&] { test_fit_keep_mask(d); });
    run([&] { test_composite_filter(d); });
    run([&] { test_external_parameter(d); });
    run([&] { test_conditional_inputs(d); });
    run([&] { test_spectral_encoder_role(d); });
    run([&] { test_former_defaults(d); });
    n4m_context_destroy(ctx_);
    std::printf("n4m_role_pipeline_tests: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
