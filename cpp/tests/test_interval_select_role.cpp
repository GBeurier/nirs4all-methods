// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// selection.interval_select is the selector role of
// n4m_feature_selection_interval_select. On the same inputs, configuration and
// validation plan the role returns exactly what the kernel returns: the same
// window, the same pooled RMSE of every window (bitwise), the same fit result
// after an N4ME round trip. The plan is the caller's fold_ids, otherwise cv
// contiguous folds of n / cv rows with the last absorbing the remainder, the
// plan of the legacy Selector. The kernel's own refusals reach the caller.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "n4m/n4m.h"

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) throw std::runtime_error(std::string(#expr) + " @" + current_); \
    } while (0)

namespace {

std::string current_;

constexpr int64_t kRows = 36;
constexpr int64_t kCols = 16;
constexpr int32_t kComponents = 2;
constexpr int32_t kWidth = 4;
constexpr int32_t kStep = 2;

// Deterministic spectra; the response is carried by columns 6..9.
struct Data {
    std::vector<double> x, y;
    Data() {
        for (int64_t i = 0; i < kRows; ++i) {
            for (int64_t j = 0; j < kCols; ++j) {
                x.push_back(std::sin(0.37 * static_cast<double>((i + 1) * (j + 2))) +
                            0.3 * std::cos(0.11 * static_cast<double>(i * j) + 0.5 * j));
            }
        }
        for (int64_t i = 0; i < kRows; ++i) {
            const double* r = &x[static_cast<size_t>(i * kCols)];
            y.push_back(2.0 * r[6] - 1.5 * r[7] + r[8] + 0.5 * r[9] +
                        0.01 * std::sin(3.1 * static_cast<double>(i)));
        }
    }
};

n4m_matrix_view_t rowmajor(std::vector<double>& v, int64_t rows, int64_t cols) {
    n4m_matrix_view_t view{};
    CHECK(n4m_matrix_view_init_rowmajor(&view, v.data(), rows, cols, N4M_DTYPE_F64) == N4M_OK);
    return view;
}

std::vector<int64_t> contiguous_folds(int64_t n, int64_t k) {
    std::vector<int64_t> fold(static_cast<size_t>(n));
    const int64_t size = std::max<int64_t>(1, n / k);
    for (int64_t i = 0; i < n; ++i) fold[static_cast<size_t>(i)] = std::min(i / size, k - 1);
    return fold;
}

struct Outcome {
    std::vector<int64_t> selected;
    std::vector<double> rmse, metrics;
    double best_start = -1, best_rmse = -1;
};

Outcome read(const n4m_method_result_t* result) {
    Outcome out;
    const int64_t* idx = nullptr;
    int64_t k = 0;
    CHECK(n4m_method_result_get_int64_vector(result, "selected_indices", &idx, &k) == N4M_OK);
    out.selected.assign(idx, idx + k);
    const double* data = nullptr;
    int64_t rows = 0, cols = 0;
    CHECK(n4m_method_result_get_double_matrix(result, "rmse", &data, &rows, &cols) == N4M_OK);
    out.rmse.assign(data, data + rows * cols);
    CHECK(n4m_method_result_get_double_matrix(result, "metrics_matrix", &data, &rows, &cols) ==
          N4M_OK);
    out.metrics.assign(data, data + rows * cols);
    CHECK(n4m_method_result_get_scalar(result, "best_start", &out.best_start) == N4M_OK);
    CHECK(n4m_method_result_get_scalar(result, "best_rmse", &out.best_rmse) == N4M_OK);
    return out;
}

bool same(const Outcome& a, const Outcome& b) {
    auto bits = [](const std::vector<double>& u, const std::vector<double>& v) {
        return u.size() == v.size() &&
               std::memcmp(u.data(), v.data(), u.size() * sizeof(double)) == 0;
    };
    return a.selected == b.selected && bits(a.rmse, b.rmse) && bits(a.metrics, b.metrics) &&
           a.best_start == b.best_start && a.best_rmse == b.best_rmse;
}

// The legacy Selector's kernel call: SIMPLS, centered X and y, unscaled.
Outcome kernel(n4m_context_t* ctx, Data& d, const std::vector<int64_t>& fold, int32_t components,
               int32_t width, int32_t step) {
    n4m_config_t* cfg = nullptr;
    CHECK(n4m_config_create(&cfg) == N4M_OK);
    CHECK(n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION) == N4M_OK);
    CHECK(n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS) == N4M_OK);
    CHECK(n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION) == N4M_OK);
    CHECK(n4m_config_set_n_components(cfg, components) == N4M_OK);
    CHECK(n4m_config_set_center_x(cfg, 1) == N4M_OK);
    CHECK(n4m_config_set_scale_x(cfg, 0) == N4M_OK);
    CHECK(n4m_config_set_center_y(cfg, 1) == N4M_OK);
    CHECK(n4m_config_set_scale_y(cfg, 0) == N4M_OK);
    CHECK(n4m_config_set_tol(cfg, 1e-6) == N4M_OK);
    CHECK(n4m_config_set_max_iter(cfg, 500) == N4M_OK);
    n4m_validation_plan_t* plan = nullptr;
    CHECK(n4m_validation_plan_create(&plan) == N4M_OK);
    CHECK(n4m_validation_plan_set_n_samples(plan, kRows) == N4M_OK);
    int64_t folds = 0;
    for (int64_t f : fold) folds = std::max(folds, f + 1);
    for (int64_t f = 0; f < folds; ++f) {
        std::vector<int64_t> train, test;
        for (int64_t i = 0; i < kRows; ++i) (fold[static_cast<size_t>(i)] == f ? test : train).push_back(i);
        CHECK(n4m_validation_plan_add_fold(plan, train.data(), static_cast<int64_t>(train.size()),
                                           test.data(), static_cast<int64_t>(test.size())) ==
              N4M_OK);
    }
    n4m_matrix_view_t X = rowmajor(d.x, kRows, kCols), Y = rowmajor(d.y, kRows, 1);
    n4m_method_result_t* result = nullptr;
    CHECK(n4m_feature_selection_interval_select(ctx, cfg, &X, &Y, plan, width, step, &result) ==
          N4M_OK);
    Outcome out = read(result);
    n4m_method_result_destroy(result);
    n4m_validation_plan_destroy(plan);
    n4m_config_destroy(cfg);
    return out;
}

struct Role {
    n4m_context_t* ctx;
    n4m_estimator_t* est = nullptr;
    Role(n4m_context_t* c, int64_t components, int64_t width, int64_t step, int64_t cv) : ctx(c) {
        int32_t index = -1;
        CHECK(n4m_method_find("selection.interval_select", &index) == N4M_OK);
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        CHECK(n4m_params_set_int(params, "n_components", components) == N4M_OK);
        CHECK(n4m_params_set_int(params, "interval_width", width) == N4M_OK);
        CHECK(n4m_params_set_int(params, "interval_step", step) == N4M_OK);
        CHECK(n4m_params_set_int(params, "cv", cv) == N4M_OK);
        CHECK(n4m_estimator_create(ctx, "selection.interval_select", params, &est) == N4M_OK);
        n4m_params_destroy(params);
    }
    ~Role() { n4m_estimator_destroy(est); }
    Role(const Role&) = delete;
    Role& operator=(const Role&) = delete;

    n4m_status_t fit(Data& d, const std::vector<int64_t>* fold, bool with_y = true) {
        n4m_matrix_view_t X = rowmajor(d.x, kRows, kCols), Y = rowmajor(d.y, kRows, 1);
        n4m_fit_inputs_v1_t in{};
        in.struct_size = sizeof(in);
        in.X = &X;
        if (with_y) in.Y = &Y;
        if (fold != nullptr) {
            in.fold_ids = fold->data();
            in.n_fold_ids = static_cast<int64_t>(fold->size());
        }
        return n4m_estimator_fit(ctx, est, &in);
    }
    Outcome outcome() const {
        const n4m_method_result_t* result = nullptr;
        CHECK(n4m_estimator_fit_result(est, &result) == N4M_OK && result != nullptr);
        Outcome out = read(result);
        std::vector<int64_t> indices(static_cast<size_t>(kCols));
        int64_t count = 0;
        CHECK(n4m_estimator_selected_indices(est, indices.data(), kCols, &count) == N4M_OK);
        indices.resize(static_cast<size_t>(count));
        CHECK(indices == out.selected);  // the role's selected columns are the kernel's
        return out;
    }
};

bool message_has(n4m_context_t* ctx, const char* text) {
    const char* message = n4m_context_last_error(ctx);
    return message != nullptr && std::strstr(message, text) != nullptr;
}

void default_plan_is_the_legacy_contiguous_plan(n4m_context_t* ctx, Data& d) {
    current_ = "default plan";
    const Outcome direct = kernel(ctx, d, contiguous_folds(kRows, 3), kComponents, kWidth, kStep);
    Role role(ctx, kComponents, kWidth, kStep, 3);
    CHECK(role.fit(d, nullptr) == N4M_OK);
    CHECK(same(role.outcome(), direct));
    // The window [6, 10) carries the response and starts on the step grid.
    CHECK(direct.best_start == 6 && direct.selected == std::vector<int64_t>({6, 7, 8, 9}));
    CHECK(direct.rmse.size() == 7);  // starts 0, 2, ..., 12
}

void cv_sets_the_contiguous_fold_count(n4m_context_t* ctx, Data& d) {
    current_ = "cv";
    const Outcome three = kernel(ctx, d, contiguous_folds(kRows, 3), kComponents, kWidth, kStep);
    const Outcome five = kernel(ctx, d, contiguous_folds(kRows, 5), kComponents, kWidth, kStep);
    CHECK(!same(three, five));  // the fold count changes the scores, so the check below bites
    Role role(ctx, kComponents, kWidth, kStep, 5);
    CHECK(role.fit(d, nullptr) == N4M_OK);
    CHECK(same(role.outcome(), five));
}

void fold_ids_replace_the_default_plan(n4m_context_t* ctx, Data& d) {
    current_ = "fold_ids";
    // Interleaved folds: not contiguous, not the default k.
    std::vector<int64_t> fold(static_cast<size_t>(kRows));
    for (int64_t i = 0; i < kRows; ++i) fold[static_cast<size_t>(i)] = i % 4;
    const Outcome interleaved = kernel(ctx, d, fold, kComponents, kWidth, kStep);
    const Outcome contiguous = kernel(ctx, d, contiguous_folds(kRows, 3), kComponents, kWidth, kStep);
    CHECK(!same(interleaved, contiguous));
    // cv is the fallback plan only: given fold_ids, it is not used (here it
    // would otherwise ask for two folds).
    for (int64_t cv : {3, 2}) {
        Role role(ctx, kComponents, kWidth, kStep, cv);
        CHECK(role.fit(d, &fold) == N4M_OK);
        CHECK(same(role.outcome(), interleaved));
    }
}

void fitted_state_round_trips(n4m_context_t* ctx, Data& d) {
    current_ = "round trip";
    Role role(ctx, kComponents, kWidth, kStep, 3);
    CHECK(role.fit(d, nullptr) == N4M_OK);
    size_t size = 0;
    CHECK(n4m_estimator_export_size(ctx, role.est, 0, &size) == N4M_OK && size > 0);
    std::vector<unsigned char> bytes(size);
    size_t written = 0;
    CHECK(n4m_estimator_export_to_buffer(ctx, role.est, 0, bytes.data(), bytes.size(), &written) ==
              N4M_OK &&
          written == size);
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    std::vector<int64_t> want(static_cast<size_t>(kCols)), got(static_cast<size_t>(kCols));
    int64_t n_want = 0, n_got = 0;
    CHECK(n4m_estimator_selected_indices(role.est, want.data(), kCols, &n_want) == N4M_OK);
    CHECK(n4m_estimator_selected_indices(back, got.data(), kCols, &n_got) == N4M_OK);
    CHECK(n_want == n_got && n_want == kWidth && want == got);
    // Held-out rows are projected on the window, in ascending column order.
    std::vector<double> rows(d.x.begin(), d.x.begin() + 3 * kCols), out(3 * kWidth, -1.0);
    n4m_matrix_view_t X = rowmajor(rows, 3, kCols), O = rowmajor(out, 3, kWidth);
    CHECK(n4m_estimator_transform(ctx, back, &X, &O) == N4M_OK);
    for (int64_t i = 0; i < 3; ++i) {
        for (int64_t j = 0; j < kWidth; ++j) {
            CHECK(out[static_cast<size_t>(i * kWidth + j)] == rows[static_cast<size_t>(i * kCols + 6 + j)]);
        }
    }
    n4m_estimator_destroy(back);
}

void refusals(n4m_context_t* ctx, Data& d) {
    current_ = "refusals";
    {  // The kernel's own bounds, with its message.
        Role role(ctx, kComponents, 17, kStep, 3);
        CHECK(role.fit(d, nullptr) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(message_has(ctx, "interval_width must be in [1, 16]"));
        Role components(ctx, 5, kWidth, kStep, 3);
        CHECK(components.fit(d, nullptr) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(message_has(ctx, "n_components must be in [1, interval_width]"));
    }
    {  // The response is required, never taken from elsewhere.
        Role role(ctx, kComponents, kWidth, kStep, 3);
        CHECK(role.fit(d, nullptr, false) != N4M_OK);
        int32_t fitted = 1;
        CHECK(n4m_estimator_is_fitted(role.est, &fitted) == N4M_OK && fitted == 0);
    }
    {  // A fold without rows is refused, not renumbered.
        std::vector<int64_t> fold = contiguous_folds(kRows, 3);
        for (int64_t& f : fold) f = f == 1 ? 2 : f;
        Role role(ctx, kComponents, kWidth, kStep, 3);
        CHECK(role.fit(d, &fold) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(message_has(ctx, "every fold must have test rows"));
    }
    // Parameter bounds of the manifest.
    int32_t index = -1;
    CHECK(n4m_method_find("selection.interval_select", &index) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    CHECK(n4m_params_set_int(params, "interval_step", 0) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params, "interval_width", 0) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params, "cv", 1) == N4M_ERR_INVALID_ARGUMENT);
    // The window generator's parameter names are not the selector's.
    CHECK(n4m_params_set_int(params, "step", 2) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params, "interval_size", 4) == N4M_ERR_INVALID_ARGUMENT);
    n4m_params_destroy(params);
}

void roles_stay_distinct(void) {
    current_ = "manifest";
    int32_t generator = -1, selector = -1;
    CHECK(n4m_method_find("selection.interval", &generator) == N4M_OK);
    CHECK(n4m_method_find("selection.interval_select", &selector) == N4M_OK);
    CHECK(generator != selector);
    n4m_method_info_v1_t g{}, s{};
    g.struct_size = s.struct_size = sizeof(g);
    CHECK(n4m_method_info_v1(generator, &g) == N4M_OK && n4m_method_info_v1(selector, &s) == N4M_OK);
    CHECK(g.roles == N4M_ROLE_TRANSFORMER && s.roles == N4M_ROLE_SELECTOR);
    CHECK(g.inputs[N4M_FIT_INPUT_Y] != N4M_INPUT_REQUIRED && s.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_REQUIRED);
    CHECK(g.inputs[N4M_FIT_INPUT_FOLD_IDS] == N4M_INPUT_NONE &&
          s.inputs[N4M_FIT_INPUT_FOLD_IDS] == N4M_INPUT_OPTIONAL);
}

}  // namespace

int main() {
    try {
        n4m_context_t* ctx = nullptr;
        CHECK(n4m_context_create(&ctx) == N4M_OK);
        Data data;
        default_plan_is_the_legacy_contiguous_plan(ctx, data);
        cv_sets_the_contiguous_fold_count(ctx, data);
        fold_ids_replace_the_default_plan(ctx, data);
        fitted_state_round_trips(ctx, data);
        refusals(ctx, data);
        roles_stay_distinct();
        n4m_context_destroy(ctx);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "n4m_interval_select_role_tests: %s\n", error.what());
        return 1;
    }
    std::printf("n4m_interval_select_role_tests: ok\n");
    return 0;
}
