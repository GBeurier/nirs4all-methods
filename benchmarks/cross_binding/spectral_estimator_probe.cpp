// Standalone estimator probe. The driver serializes test data as whitespace-separated
// text with round-trip float precision. Transfer and process startup are outside the clock.
#include <n4m/decomposition.h>
#include <n4m/domain_adaptation.h>
#include <n4m/estimator.h>
#include <n4m/estimators/multiblock.h>
#include <n4m/estimators/regression.h>
#include <n4m/explain.h>
#include <n4m/feature_selection.h>
#include <n4m/lowlevel.h>
#include <n4m/metrics.h>
#include <n4m/model_selection.h>
#include <n4m/outlier_detection.h>
#include <n4m/ranking.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "standalone_operator_clock.hpp"

namespace {

n4m_qualification::OperatorClock operator_clock;
bool include_estimator_fit = true;
bool excluded_estimator_fit = false;

struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class T>
T read() {
    T value{};
    if (!(std::cin >> value)) {
        throw std::runtime_error("Invalid or truncated probe input");
    }
    return value;
}

template <>
double read<double>() {
    const auto token = read<std::string>();
    char* end = nullptr;
    const auto value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0') {
        throw std::runtime_error("Invalid double in probe input: " + token);
    }
    return value;
}

void check(n4m_status_t status, const std::string& operation,
           const n4m_context_t* context = nullptr) {
    if (status != N4M_OK) {
        const auto* detail = context ? n4m_context_last_error(context) : "";
        throw std::runtime_error(operation + " returned status " + std::to_string(status) +
                                 ": " + detail);
    }
}

template <class T>
std::vector<T> read_vector(std::size_t count) {
    std::vector<T> result(count);
    for (auto& value : result) {
        value = read<T>();
    }
    return result;
}

struct Matrix {
    int64_t rows;
    int64_t cols;
    std::vector<double> values;

    n4m_matrix_view_t view() {
        n4m_matrix_view_t result{};
        check(n4m_matrix_view_init_rowmajor(&result, values.data(), rows, cols, N4M_DTYPE_F64),
              "n4m_matrix_view_init_rowmajor");
        return result;
    }
};

std::size_t matrix_size(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0 ||
        (cols != 0 && static_cast<uint64_t>(rows) >
                          std::vector<double>().max_size() / static_cast<uint64_t>(cols))) {
        throw std::runtime_error("Invalid probe matrix dimensions");
    }
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
}

Matrix read_matrix() {
    const auto rows = read<int64_t>();
    const auto cols = read<int64_t>();
    return {rows, cols, read_vector<double>(matrix_size(rows, cols))};
}

void read_param(n4m_params_t* params, int32_t method, int32_t count,
                std::string& declared_axis_unit) {
    const auto name = read<std::string>();
    n4m_param_info_v1_t info{};
    for (int32_t index = 0; index < count; ++index) {
        info.struct_size = sizeof(info);
        check(n4m_method_param_info_v1(method, index, &info), "n4m_method_param_info_v1");
        if (name == info.name) {
            break;
        }
    }
    if (info.name == nullptr || name != info.name) {
        throw std::runtime_error("Unknown estimator parameter " + name);
    }

    n4m_status_t status;
    switch (info.type) {
        case N4M_METHOD_PARAM_INT:
            status = n4m_params_set_int(params, name.c_str(), read<int64_t>());
            break;
        case N4M_METHOD_PARAM_DOUBLE:
            status = n4m_params_set_double(params, name.c_str(), read<double>());
            break;
        case N4M_METHOD_PARAM_BOOL:
            status = n4m_params_set_bool(params, name.c_str(), read<int32_t>());
            break;
        case N4M_METHOD_PARAM_ENUM: {
            const auto label = read<std::string>();
            if (name == "axis_unit" && label != "unspecified") {
                declared_axis_unit = label;
            }
            status = n4m_params_set_enum(params, name.c_str(), label.c_str());
            break;
        }
        case N4M_METHOD_PARAM_INT_ARRAY: {
            const auto values = read_vector<int64_t>(read<std::size_t>());
            status = n4m_params_set_int_array(params, name.c_str(), values.data(),
                                              static_cast<int64_t>(values.size()));
            break;
        }
        case N4M_METHOD_PARAM_DOUBLE_ARRAY: {
            const auto values = read_vector<double>(read<std::size_t>());
            status = n4m_params_set_double_array(params, name.c_str(), values.data(),
                                                 static_cast<int64_t>(values.size()));
            break;
        }
        default:
            throw Unsupported("Unsupported estimator parameter type for " + name);
    }
    check(status, "set parameter " + name);
}

// A declared axis_unit must come back as the fit result's unit label. The probe never
// reports a unit the recipe did not state, so nothing is checked when none was declared.
void verify_axis_unit(const n4m_estimator_t* estimator, const std::string& declared_axis_unit) {
    if (declared_axis_unit.empty()) {
        return;
    }
    const n4m_method_result_t* result = nullptr;
    check(n4m_estimator_fit_result(estimator, &result), "n4m_estimator_fit_result");
    const char* label = nullptr;
    int64_t bytes = 0;
    check(n4m_method_result_get_string_vector_entry(result, "fit_axis_unit", 0, &label, &bytes),
          "n4m_method_result_get_string_vector_entry(fit_axis_unit)");
    const std::string published(label, static_cast<std::size_t>(bytes));
    if (published != declared_axis_unit) {
        throw std::runtime_error("Fit axis unit " + published + " differs from declared axis_unit " +
                                 declared_axis_unit);
    }
}

void print_identity() {
    Dl_info library{};
    if (dladdr(reinterpret_cast<const void*>(&n4m_get_version_string), &library) == 0) {
        throw std::runtime_error("Cannot identify the loaded C ABI library");
    }
    std::cout << library.dli_fname << '\n';
    std::cout << n4m_get_git_revision() << '\n' << n4m_get_version_string() << '\n';
}

void write_result(const Matrix& output, std::chrono::steady_clock::time_point started,
                  const double* axis_values = nullptr, std::size_t axis_size = 0) {
    if (operator_clock.enabled && operator_clock.calls == 0) {
        throw Unsupported("This probe route has no declared operator clock");
    }
    if (!include_estimator_fit && !excluded_estimator_fit) {
        throw Unsupported("This probe route has no separable generic estimator fit");
    }
    const auto elapsed =
        operator_clock.enabled ? operator_clock.milliseconds() :
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    print_identity();
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << elapsed << ' '
              << output.rows << ' ' << output.cols << ' ' << axis_size << '\n';
    for (double value : output.values) {
        std::cout << value << '\n';
    }
    for (std::size_t index = 0; index < axis_size; ++index) {
        std::cout << axis_values[index] << '\n';
    }
}

void run_epo(Matrix& train, Matrix& evaluation, const Matrix& targets, const Matrix& eval_targets,
             std::size_t parameter_count) {
    if (targets.cols != 1 || eval_targets.cols != 1) {
        throw std::runtime_error(
            "EPO requires a single external parameter per train and evaluation row");
    }
    int scale = 1;
    if (parameter_count != 0) {
        if (parameter_count != 1 || read<std::string>() != "scale") {
            throw Unsupported("The dedicated EPO lifecycle accepts only the scale parameter");
        }
        scale = read<int>();
        if (scale != 0 && scale != 1) {
            throw std::runtime_error("EPO scale must be a boolean");
        }
    }

    auto train_view = train.view();
    auto eval_view = evaluation.view();
    const auto started = std::chrono::steady_clock::now();
    n4m_pp_epo_handle_t* raw_estimator = nullptr;
    check(n4m_domain_adaptation_epo_create(&raw_estimator, scale),
          "n4m_domain_adaptation_epo_create");
    const std::unique_ptr<n4m_pp_epo_handle_t, decltype(&n4m_domain_adaptation_epo_destroy)> estimator(
        raw_estimator, n4m_domain_adaptation_epo_destroy);
    check(operator_clock.call(n4m_domain_adaptation_epo_fit, estimator.get(), train_view, targets.values.data(),
                                       targets.rows),
          "n4m_domain_adaptation_epo_fit");
    Matrix output{evaluation.rows, evaluation.cols, std::vector<double>(evaluation.values.size())};
    check(operator_clock.call(n4m_domain_adaptation_epo_transform_with_d,
              estimator.get(), eval_view, eval_targets.values.data(), eval_targets.rows,
              output.view()),
          "n4m_domain_adaptation_epo_transform_with_d");
    write_result(output, started);
}

void run_encoder(Matrix& train, Matrix& evaluation, std::size_t parameter_count) {
    // The qualification profile uses the default preprocessing for both encoders.
    if (parameter_count != 5 || read<std::string>() != "kind") {
        throw Unsupported("Expected spectral encoder profile parameters");
    }
    const auto kind = read<int32_t>();
    if (read<std::string>() != "width") {
        throw Unsupported("Expected encoder width");
    }
    const auto width = read<int32_t>();
    if (read<std::string>() != "rank") {
        throw Unsupported("Expected encoder rank");
    }
    const auto rank = read<int32_t>();
    if (read<std::string>() != "max_iter") {
        throw Unsupported("Expected encoder iteration limit");
    }
    const auto iterations = read<int32_t>();
    if (read<std::string>() != "tol") {
        throw Unsupported("Expected encoder tolerance");
    }
    const auto tolerance = read<double>();

    const auto started = std::chrono::steady_clock::now();
    n4m_spectral_encoder_t* raw = nullptr;
    check(n4m_decomposition_spectral_create(kind, width, rank, 0.0, 1, 0, iterations, tolerance,
                                           &raw),
          "n4m_decomposition_spectral_create");
    const std::unique_ptr<n4m_spectral_encoder_t, decltype(&n4m_decomposition_spectral_destroy)>
        encoder(raw, n4m_decomposition_spectral_destroy);
    check(operator_clock.call(n4m_decomposition_spectral_fit, encoder.get(), train.view()),
          "n4m_decomposition_spectral_fit");
    int64_t columns = 0;
    check(n4m_decomposition_spectral_output_cols(encoder.get(), &columns),
          "n4m_decomposition_spectral_output_cols");
    Matrix output{evaluation.rows, columns,
                  std::vector<double>(matrix_size(evaluation.rows, columns))};
    check(operator_clock.call(n4m_decomposition_spectral_transform, encoder.get(), evaluation.view(), output.view()),
          "n4m_decomposition_spectral_transform");
    write_result(output, started);
}

template <class T>
T read_named(const char* parameter) {
    if (read<std::string>() != parameter) {
        throw Unsupported(std::string("Expected filter parameter ") + parameter);
    }
    return read<T>();
}

void run_composite(Matrix& train, Matrix& evaluation, std::size_t parameter_count) {
    if (parameter_count != 7) {
        throw Unsupported("Composite profile requires two filters with seven parameters");
    }
    const auto mode = read_named<std::string>("mode");
    if (mode != "any" && mode != "all") {
        throw Unsupported("Unknown composite mode");
    }
    const auto threshold = read_named<double>("absolute_threshold");
    const auto max_nan_ratio = read_named<double>("max_nan_ratio");
    const auto max_zero_ratio = read_named<double>("max_zero_ratio");
    const auto min_variance = read_named<double>("min_variance");
    const auto min_value = read_named<double>("min_value");
    const auto max_value = read_named<double>("max_value");

    const auto started = std::chrono::steady_clock::now();
    n4m_filter_leverage_handle_t* raw_leverage = nullptr;
    check(n4m_outlier_detection_high_leverage_create(&raw_leverage, 0, 2, 1, threshold, 0, 1),
          "n4m_outlier_detection_high_leverage_create");
    const std::unique_ptr<n4m_filter_leverage_handle_t,
                          decltype(&n4m_outlier_detection_high_leverage_destroy)>
        leverage(raw_leverage, n4m_outlier_detection_high_leverage_destroy);
    check(operator_clock.call(n4m_outlier_detection_high_leverage_fit, leverage.get(), train.view()),
          "n4m_outlier_detection_high_leverage_fit");

    n4m_filter_quality_handle_t* raw_quality = nullptr;
    check(n4m_outlier_detection_spectral_quality_create(
              &raw_quality, max_nan_ratio, max_zero_ratio, min_variance, 1, max_value, 1,
              min_value, 1),
          "n4m_outlier_detection_spectral_quality_create");
    const std::unique_ptr<n4m_filter_quality_handle_t,
                          decltype(&n4m_outlier_detection_spectral_quality_destroy)>
        quality(raw_quality, n4m_outlier_detection_spectral_quality_destroy);

    n4m_filter_composite_handle_t* raw_composite = nullptr;
    check(n4m_outlier_detection_composite_create(
              &raw_composite, mode == "any" ? N4M_COMPOSITE_ANY : N4M_COMPOSITE_ALL),
          "n4m_outlier_detection_composite_create");
    const std::unique_ptr<n4m_filter_composite_handle_t,
                          decltype(&n4m_outlier_detection_composite_destroy)>
        composite(raw_composite, n4m_outlier_detection_composite_destroy);
    check(n4m_outlier_detection_composite_add_leverage(composite.get(), leverage.get()),
          "n4m_outlier_detection_composite_add_leverage");
    check(n4m_outlier_detection_composite_add_quality(composite.get(), quality.get()),
          "n4m_outlier_detection_composite_add_quality");

    std::vector<uint8_t> mask(matrix_size(evaluation.rows, 1));
    n4m_filter_stats_t stats{};
    check(operator_clock.call(n4m_outlier_detection_composite_apply, composite.get(), evaluation.view(), mask.data(),
                                               &stats),
          "n4m_outlier_detection_composite_apply");
    const auto kept = std::count(mask.begin(), mask.end(), 1);
    if (stats.n_samples != evaluation.rows || stats.n_kept != kept ||
        stats.n_excluded != evaluation.rows - kept) {
        throw std::runtime_error("Composite filter counts do not match its mask");
    }
    write_result({evaluation.rows, 1, {mask.begin(), mask.end()}}, started);
}

void write_column_mask(const int64_t* indices, int64_t count, int64_t columns,
                       std::chrono::steady_clock::time_point started) {
    if (count < 1 || count > columns) {
        throw std::runtime_error("Invalid selected column count");
    }
    Matrix mask{1, columns, std::vector<double>(static_cast<std::size_t>(columns), 0.0)};
    for (int64_t position = 0; position < count; ++position) {
        const auto index = indices[position];
        if (index < 0 || index >= columns || mask.values[static_cast<std::size_t>(index)] != 0.0) {
            throw std::runtime_error("Invalid selected column index");
        }
        mask.values[static_cast<std::size_t>(index)] = 1.0;
    }
    write_result(mask, started);
}
void write_selection(n4m_estimator_t* estimator, int64_t columns,
                     std::chrono::steady_clock::time_point started) {
    int64_t count = 0;
    check(n4m_estimator_selected_indices(estimator, nullptr, 0, &count),
          "n4m_estimator_selected_indices(count)");
    if (count < 1 || count > columns) {
        throw std::runtime_error("Invalid selected column count");
    }
    std::vector<int64_t> indices(static_cast<std::size_t>(count), -1);
    int64_t required = 0;
    const auto refusal = n4m_estimator_selected_indices(estimator, indices.data(), count - 1,
                                                        &required);
    if (refusal != N4M_ERR_INVALID_ARGUMENT || required != count ||
        !std::all_of(indices.begin(), indices.end(), [](int64_t value) { return value == -1; })) {
        throw std::runtime_error("Selection did not reject short index storage");
    }
    check(n4m_estimator_selected_indices(estimator, indices.data(), count, &count),
          "n4m_estimator_selected_indices");
    write_column_mask(indices.data(), count, columns, started);
}

void run_interval_selection(n4m_context_t* context, Matrix& train, Matrix& targets,
                            std::size_t parameter_count) {
    if (parameter_count != 3 || read<std::string>() != "n_components") {
        throw Unsupported("Expected the supervised interval-scan parameters");
    }
    const auto components = read<int32_t>();
    if (read<std::string>() != "interval_width") {
        throw Unsupported("Expected interval_width");
    }
    const auto width = read<int32_t>();
    if (read<std::string>() != "interval_step") {
        throw Unsupported("Expected interval_step");
    }
    const auto step = read<int32_t>();
    if (read<std::size_t>() != 0 || read<std::size_t>() != 0) {
        throw Unsupported("Interval selection accepts continuous targets");
    }
    const auto fold_ids = read_vector<int64_t>(read<std::size_t>());
    if (fold_ids.size() != static_cast<std::size_t>(train.rows)) {
        throw Unsupported("Expected a fold ID for each calibration row");
    }

    auto x = train.view();
    auto y = targets.view();
    const auto started = std::chrono::steady_clock::now();
    n4m_config_t* raw_config = nullptr;
    check(n4m_config_create(&raw_config), "n4m_config_create");
    const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(
        raw_config, n4m_config_destroy);
    check(n4m_config_set_solver(config.get(), N4M_SOLVER_SIMPLS), "set SIMPLS solver");
    check(n4m_config_set_n_components(config.get(), components), "set component count");
    check(n4m_config_set_scale_x(config.get(), 0), "set X scale");
    check(n4m_config_set_scale_y(config.get(), 0), "set Y scale");

    n4m_validation_plan_t* raw_plan = nullptr;
    check(n4m_validation_plan_create(&raw_plan), "n4m_validation_plan_create");
    const std::unique_ptr<n4m_validation_plan_t, decltype(&n4m_validation_plan_destroy)> plan(
        raw_plan, n4m_validation_plan_destroy);
    check(n4m_validation_plan_set_n_samples(plan.get(), train.rows), "set plan sample count");
    for (int64_t fold = 0; fold < 3; ++fold) {
        std::vector<int64_t> calibration;
        std::vector<int64_t> validation;
        for (int64_t row = 0; row < train.rows; ++row) {
            (fold_ids[static_cast<std::size_t>(row)] == fold ? validation : calibration)
                .push_back(row);
        }
        check(n4m_validation_plan_add_fold(
                  plan.get(), calibration.data(), static_cast<int64_t>(calibration.size()),
                  validation.data(), static_cast<int64_t>(validation.size())),
              "n4m_validation_plan_add_fold");
    }
    n4m_method_result_t* raw_result = nullptr;
    check(operator_clock.call(n4m_feature_selection_interval_select, context, config.get(), &x, &y, plan.get(),
                                                width, step, &raw_result),
          "n4m_feature_selection_interval_select", context);
    const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)> result(
        raw_result, n4m_method_result_destroy);
    const int64_t* indices = nullptr;
    int64_t count = 0;
    check(n4m_method_result_get_int64_vector(result.get(), "selected_indices", &indices, &count),
          "n4m_method_result_get_int64_vector(selected_indices)");
    write_column_mask(indices, count, train.cols, started);
}

void write_split(n4m_method_result_t* result, int64_t rows,
                 std::chrono::steady_clock::time_point started) {
    int32_t folds = 0;
    check(n4m_method_result_get_n_folds(result, &folds), "n4m_method_result_get_n_folds");
    if (folds != 1) {
        throw Unsupported("This probe profile expects one train/test split");
    }
    const int64_t* train = nullptr;
    const int64_t* test = nullptr;
    int64_t n_train = 0;
    int64_t n_test = 0;
    const auto refusal = n4m_method_result_get_fold(result, folds, &train, &n_train, &test,
                                                    &n_test);
    if (refusal != N4M_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("Splitter did not refuse an out-of-range fold");
    }
    check(n4m_method_result_get_fold(result, 0, &train, &n_train, &test, &n_test),
          "n4m_method_result_get_fold");
    if (n_train < 1 || n_test < 1 || n_train + n_test != rows) {
        throw std::runtime_error("Split does not partition its input");
    }
    // Length prefix preserves the ordered train and test arrays in the probe response.
    Matrix output{1, rows + 1, {static_cast<double>(n_train)}};
    output.values.insert(output.values.end(), train, train + n_train);
    output.values.insert(output.values.end(), test, test + n_test);
    write_result(output, started);
}

void write_method_matrix(n4m_method_result_t* raw_result, const char* key,
                         std::chrono::steady_clock::time_point started) {
    const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
        result(raw_result, n4m_method_result_destroy);
    const double* values = nullptr;
    int64_t rows = 0;
    int64_t columns = 0;
    check(n4m_method_result_get_double_matrix(result.get(), key, &values, &rows, &columns),
          std::string("n4m_method_result_get_double_matrix(") + key + ")");
    write_result({rows, columns, {values, values + matrix_size(rows, columns)}}, started);
}

int32_t int_parameter(const n4m_params_t* params, const char* name) {
    int64_t count = 0;
    int64_t value = 0;
    check(n4m_params_get_int(params, name, &value, 1, &count), name);
    if (count != 1 || value < 0 || value > std::numeric_limits<int32_t>::max()) {
        throw Unsupported(std::string("Parameter must fit int32: ") + name);
    }
    return static_cast<int32_t>(value);
}

void run_on_pls_reconstruction(n4m_context_t* context, const n4m_params_t* params,
                               Matrix& train, const std::vector<int64_t>& widths,
                               std::chrono::steady_clock::time_point started) {
    auto x = train.view();
    std::vector<n4m_matrix_view_t> blocks;
    int64_t offset = 0;
    for (int64_t width : widths) {
        if (width <= 0 || width > train.cols - offset) {
            throw Unsupported("OnPLS block widths do not partition X");
        }
        auto block = x;
        block.data = train.values.data() + offset;
        block.cols = width;
        blocks.push_back(block);
        offset += width;
    }
    if (blocks.size() < 2 || offset != train.cols) {
        throw Unsupported("OnPLS block widths do not partition X");
    }

    int64_t count = 0;
    check(n4m_params_get_int(params, "n_unique_per_block", nullptr, 0, &count),
          "count n_unique_per_block");
    std::vector<int64_t> wide_unique(static_cast<std::size_t>(count));
    check(n4m_params_get_int(params, "n_unique_per_block", wide_unique.data(), count, &count),
          "n_unique_per_block");
    std::vector<int32_t> unique;
    for (int64_t value : wide_unique) {
        if (value < 0 || value > std::numeric_limits<int32_t>::max()) {
            throw Unsupported("OnPLS unique counts must fit int32");
        }
        unique.push_back(static_cast<int32_t>(value));
    }

    n4m_config_t* raw = nullptr;
    check(n4m_config_create(&raw), "n4m_config_create");
    const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(raw, n4m_config_destroy);
    check(n4m_config_set_solver(config.get(), N4M_SOLVER_NIPALS), "set NIPALS solver");
    n4m_method_result_t* result = nullptr;
    check(operator_clock.call(n4m_estimators_on_pls_fit, context, config.get(), blocks.data(),
                                  static_cast<int32_t>(blocks.size()),
                                  int_parameter(params, "n_joint"), unique.data(), count, &result),
          "n4m_estimators_on_pls_fit", context);
    write_method_matrix(result, "block_reconstruction_0", started);
}

void run_legacy_robust_fit(n4m_context_t* context, const n4m_params_t* params, Matrix& train,
                          Matrix& targets, std::chrono::steady_clock::time_point started) {
    auto x = train.view();
    auto y = targets.view();
    n4m_config_t* raw = nullptr;
    check(n4m_config_create(&raw), "n4m_config_create");
    const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(raw, n4m_config_destroy);
    check(n4m_config_set_n_components(config.get(), int_parameter(params, "n_components")),
          "set component count");
    check(n4m_config_set_robust_pls_legacy(config.get(), 1), "select legacy Huber robust PLS");
    double huber_k = 0;
    int64_t count = 0;
    check(n4m_params_get_double(params, "huber_k", &huber_k, 1, &count), "huber_k");
    n4m_method_result_t* result = nullptr;
    check(operator_clock.call(n4m_estimators_robust_pls_fit, context, config.get(), &x, &y, huber_k,
                                      int_parameter(params, "max_irls_iter"), &result),
          "n4m_estimators_robust_pls_fit", context);
    write_method_matrix(result, "predictions", started);
}

using MatrixOperation = decltype(&n4m_estimator_transform);

struct Operation {
    uint64_t capability;
    MatrixOperation execute;
    const char* symbol;
};

Operation operation_for(const std::string& role) {
    if (role == "transform") {
        return {N4M_CAP_TRANSFORM, n4m_estimator_transform, "n4m_estimator_transform"};
    }
    if (role == "predict" || role == "predict_with_coefficients") {
        return {N4M_CAP_PREDICT, n4m_estimator_predict, "n4m_estimator_predict"};
    }
    if (role == "decision_function") {
        return {N4M_CAP_DECISION_FUNCTION, n4m_estimator_decision_function,
                "n4m_estimator_decision_function"};
    }
    if (role == "predict_proba") {
        return {N4M_CAP_PREDICT_PROBA, n4m_estimator_predict_proba, "n4m_estimator_predict_proba"};
    }
    if (role == "predict_labels") {
        return {N4M_CAP_PREDICT_LABELS, nullptr, "n4m_estimator_predict_labels"};
    }
    if (role == "selected_indices") {
        return {N4M_CAP_SELECTED_INDICES, nullptr, "n4m_estimator_selected_indices"};
    }
    if (role == "split") {
        return {0, nullptr, "n4m_procedure_run"};
    }
    if (role == "on_pls_scores") {
        return {N4M_CAP_TRANSFORM, n4m_estimator_transform, "n4m_estimator_transform"};
    }
    if (role == "on_pls_reconstruction" || role == "legacy_robust_fit") {
        return {0, nullptr, nullptr};
    }
    throw Unsupported("Unknown estimator role " + role);
}

Matrix result_matrix(const n4m_method_result_t* result, const char* name);

void run_diagnostic(const std::string& method, Matrix& train, Matrix& targets,
                    Matrix& target_domain, Matrix& evaluation, std::size_t parameter_count) {
    n4m_context_t* raw_context = nullptr;
    check(n4m_context_create(&raw_context), "n4m_context_create");
    const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> context(
        raw_context, n4m_context_destroy);
    auto* ctx = context.get();
    const auto started = std::chrono::steady_clock::now();

    if (method == "diagnostics.bh_adjust" || method == "diagnostics.holm_adjust") {
        Matrix output{train.rows, 1, std::vector<double>(matrix_size(train.rows, 1))};
        const auto adjust = method == "diagnostics.bh_adjust"
                                ? n4m_stats_bh_adjust : n4m_preflight_holm_adjust;
        check(operator_clock.call(adjust, ctx, train.values.data(), train.rows, output.values.data()), method, ctx);
        write_result(output, started);
    } else if (method == "diagnostics.adjusted_rand_index") {
        if (parameter_count != 2) throw Unsupported("Expected two partition label arrays");
        const auto labels_a = read_vector<int64_t>(read_named<std::size_t>("labels_a"));
        const auto labels_b = read_vector<int64_t>(read_named<std::size_t>("labels_b"));
        if (labels_a.size() != labels_b.size() || labels_a.size() != matrix_size(train.rows, 1)) {
            throw Unsupported("Partition label arrays must match the observation count");
        }
        double score = 0.0;
        check(operator_clock.call(n4m_preflight_adjusted_rand_index, ctx, labels_a.data(), labels_b.data(),
                                               train.rows, &score), method, ctx);
        write_result({1, 1, {score}}, started);
    } else if (method == "diagnostics.cluster_jaccard_matrix") {
        if (parameter_count != 4) throw Unsupported("Expected label arrays and cluster counts");
        const auto labels_a = read_vector<int64_t>(read_named<std::size_t>("labels_a"));
        const auto labels_b = read_vector<int64_t>(read_named<std::size_t>("labels_b"));
        const auto clusters_a = read_named<int64_t>("clusters_a");
        const auto clusters_b = read_named<int64_t>("clusters_b");
        if (labels_a.size() != labels_b.size() || labels_a.size() != matrix_size(train.rows, 1)) {
            throw Unsupported("Partition label arrays must match the observation count");
        }
        const auto cells = matrix_size(clusters_a, clusters_b);
        std::vector<double> scores(cells);
        std::vector<int64_t> intersection(cells), sizes_a(matrix_size(clusters_a, 1)),
            sizes_b(matrix_size(clusters_b, 1));
        check(operator_clock.call(n4m_cluster_jaccard_matrix, ctx, labels_a.data(), labels_b.data(), train.rows,
                                       clusters_a, clusters_b, scores.data(), intersection.data(),
                                       sizes_a.data(), sizes_b.data()), method, ctx);
        // Encode an undefined Jaccard coefficient outside its valid [0, 1] range.
        for (auto& score : scores) {
            if (std::isnan(score)) score = -1;
        }
        scores.insert(scores.end(), intersection.begin(), intersection.end());
        scores.insert(scores.end(), sizes_a.begin(), sizes_a.end());
        scores.insert(scores.end(), sizes_b.begin(), sizes_b.end());
        const auto cols = static_cast<int64_t>(scores.size());
        write_result({1, cols, std::move(scores)}, started);
    } else if (method == "diagnostics.correlation_test") {
        if (parameter_count != 3 || train.cols != 1 || targets.cols != 1 ||
            train.rows != targets.rows) {
            throw Unsupported("Correlation requires paired vectors and a permutation profile");
        }
        const auto kind = read_named<std::string>("method");
        if (kind != "pearson" && kind != "spearman") {
            throw Unsupported("Unknown correlation coefficient");
        }
        const auto draws = read_named<int32_t>("permutations");
        const auto seed = read_named<uint64_t>("seed");
        int64_t counts[2]{};
        Matrix output{1, 7, std::vector<double>(7)};
        check(operator_clock.call(n4m_stats_correlation_test, ctx, train.values.data(), targets.values.data(), train.rows,
                                        kind == "pearson" ? 0 : 1, draws, seed,
                                        output.values.data(), counts), method, ctx);
        output.values[5] = static_cast<double>(counts[0]);
        output.values[6] = static_cast<double>(counts[1]);
        write_result(output, started);
    } else if (method == "diagnostics.group_means") {
        if (parameter_count != 2) throw Unsupported("Group means needs codes and a group count");
        const auto codes = read_vector<int64_t>(read_named<std::size_t>("codes"));
        const auto groups = read_named<int64_t>("n_groups");
        if (codes.size() != matrix_size(train.rows, 1) || groups <= 0) {
            throw Unsupported("Group codes must match the observation count");
        }
        auto x = train.view();
        std::vector<double> means(matrix_size(groups, train.cols));
        std::vector<int64_t> counts(matrix_size(groups, 1));
        check(operator_clock.call(n4m_stats_group_means, ctx, &x, codes.data(), groups, means.data(), counts.data()),
              method, ctx);
        Matrix output{groups, train.cols + 1, {}};
        output.values.reserve(matrix_size(output.rows, output.cols));
        for (int64_t row = 0; row < groups; ++row) {
            output.values.insert(output.values.end(), means.data() + row * train.cols,
                                 means.data() + (row + 1) * train.cols);
            output.values.push_back(static_cast<double>(counts[static_cast<std::size_t>(row)]));
        }
        write_result(output, started);
    } else if (method == "diagnostics.linear_sum_assignment") {
        if (parameter_count != 1) throw Unsupported("Assignment requires optimize direction");
        const auto maximize = read_named<int32_t>("maximize");
        std::vector<double> padded(2 * train.values.size());
        for (std::size_t index = 0; index < train.values.size(); ++index) {
            padded[2 * index] = train.values[index];
        }
        auto x = train.view();
        x.data = padded.data();
        x.row_stride *= 2;
        x.col_stride *= 2;
        const auto count = train.rows < train.cols ? train.rows : train.cols;
        std::vector<int64_t> rows(matrix_size(count, 1)), cols(matrix_size(count, 1));
        int64_t assigned = 0;
        check(operator_clock.call(n4m_linear_sum_assignment, ctx, &x, maximize, rows.data(), cols.data(), &assigned),
              method, ctx);
        if (assigned != count) throw std::runtime_error("Incomplete assignment");
        Matrix output{assigned, 2, {}};
        output.values.reserve(matrix_size(assigned, 2));
        for (std::size_t pair = 0; pair < rows.size(); ++pair) {
            output.values.push_back(static_cast<double>(rows[pair]));
            output.values.push_back(static_cast<double>(cols[pair]));
        }
        write_result(output, started);
    } else if (method == "model_selection.relative_gain") {
        if (train.cols != 3 || parameter_count != 0) {
            throw Unsupported("Relative gain expects baseline, candidate and variance columns");
        }
        std::vector<double> baseline(matrix_size(train.rows, 1));
        std::vector<double> candidate(baseline.size()), variances(baseline.size());
        for (std::size_t row = 0; row < baseline.size(); ++row) {
            baseline[row] = train.values[3 * row];
            candidate[row] = train.values[3 * row + 1];
            variances[row] = train.values[3 * row + 2];
        }
        const std::vector<uint8_t> present(baseline.size(), 1);
        Matrix output{1, 8, std::vector<double>(8)};
        check(operator_clock.call(n4m_ranking_relative_gain_v1, baseline.data(), candidate.data(), present.data(),
                                         variances.data(), train.rows, output.values.data(),
                                         output.cols), method);
        write_result(output, started);
    } else if (method == "models.multiblock.so_pls") {
        if (parameter_count != 2 || train.rows != targets.rows || train.cols != evaluation.cols) {
            throw Unsupported("SO-PLS requires matched calibration and query feature blocks");
        }
        const auto sizes = read_vector<int64_t>(read_named<std::size_t>("blocks"));
        const auto components = read_vector<int32_t>(
            read_named<std::size_t>("n_components_per_block"));
        if (sizes.empty() || sizes.size() != components.size()) {
            throw Unsupported("SO-PLS needs a component count for each block");
        }
        std::vector<n4m_matrix_view_t> blocks;
        int64_t offset = 0;
        for (const auto width : sizes) {
            if (width <= 0 || width > train.cols - offset) {
                throw Unsupported("SO-PLS block widths must partition the feature matrix");
            }
            auto block = train.view();
            block.data = train.values.data() + offset;
            block.cols = width;
            blocks.push_back(block);
            offset += width;
        }
        if (offset != train.cols) throw Unsupported("SO-PLS feature partition is incomplete");
        n4m_config_t* raw_config = nullptr;
        check(n4m_config_create(&raw_config), "n4m_config_create");
        const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(
            raw_config, n4m_config_destroy);
        auto y = targets.view();
        n4m_method_result_t* raw_result = nullptr;
        check(operator_clock.call(n4m_estimators_so_pls_fit, ctx, config.get(), blocks.data(),
                                       static_cast<int32_t>(blocks.size()), &y, components.data(),
                                       static_cast<int64_t>(components.size()), &raw_result),
              "n4m_estimators_so_pls_fit", ctx);
        const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
            result(raw_result, n4m_method_result_destroy);
        n4m_model_t* raw_model = nullptr;
        check(n4m_model_from_method_result(ctx, result.get(), &raw_model),
              "n4m_model_from_method_result", ctx);
        const std::unique_ptr<n4m_model_t, decltype(&n4m_model_destroy)> model(
            raw_model, n4m_model_destroy);
        auto query = evaluation.view();
        Matrix output{evaluation.rows, targets.cols,
                      std::vector<double>(matrix_size(evaluation.rows, targets.cols))};
        auto prediction = output.view();
        check(operator_clock.call(n4m_model_predict, ctx, model.get(), &query, &prediction), "n4m_model_predict", ctx);
        write_result(output, started);
    } else if (method == "models.specialized.missing_aware_nipals") {
        if (parameter_count != 1 || train.rows != targets.rows || train.cols != evaluation.cols) {
            throw Unsupported("Missing-aware fit requires paired calibration and matching query width");
        }
        const auto components = read_named<int32_t>("n_components");
        auto x = train.view();
        auto y = targets.view();
        auto query = evaluation.view();

        n4m_config_t* raw_config = nullptr;
        check(n4m_config_create(&raw_config), "n4m_config_create");
        const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(
            raw_config, n4m_config_destroy);
        check(n4m_config_set_n_components(config.get(), components), "n4m_config_set_n_components");
        n4m_method_result_t* raw_result = nullptr;
        check(operator_clock.call(n4m_estimators_missing_aware_nipals_fit, ctx, config.get(), &x, &y, &raw_result),
              "n4m_estimators_missing_aware_nipals_fit", ctx);
        const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
            result(raw_result, n4m_method_result_destroy);

        int32_t index = -1;
        check(n4m_method_find(method.c_str(), &index), "n4m_method_find");
        n4m_params_t* raw_params = nullptr;
        check(n4m_params_create(ctx, index, &raw_params), "n4m_params_create", ctx);
        const std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>
            params(raw_params, n4m_params_destroy);
        check(n4m_params_set_int(params.get(), "n_components", components),
              "n4m_params_set_int(n_components)", ctx);
        n4m_estimator_t* raw_model = nullptr;
        check(n4m_estimator_create(ctx, method.c_str(), params.get(), &raw_model),
              "n4m_estimator_create", ctx);
        const std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>
            model(raw_model, n4m_estimator_destroy);
        Matrix heldout{evaluation.rows, targets.cols,
                       std::vector<double>(matrix_size(evaluation.rows, targets.cols))};
        auto heldout_output = heldout.view();

        auto expect = [](n4m_status_t actual, n4m_status_t required, const char* operation) {
            if (actual != required) {
                throw std::runtime_error(std::string(operation) + " returned status " +
                                         std::to_string(actual) + " instead of " +
                                         std::to_string(required));
            }
        };
        expect(n4m_estimator_predict(ctx, model.get(), &query, &heldout_output),
               N4M_ERR_NOT_FITTED, "predict before fit");
        n4m_fit_inputs_v1_t fit{};
        fit.struct_size = sizeof(fit);
        fit.X = &x;
        expect(n4m_estimator_fit(ctx, model.get(), &fit), N4M_ERR_INVALID_ARGUMENT, "fit without Y");
        fit.Y = &y;
        check(operator_clock.call(n4m_estimator_fit, ctx, model.get(), &fit), "n4m_estimator_fit", ctx);

        auto wrong_query = query;
        --wrong_query.cols;
        expect(n4m_estimator_predict(ctx, model.get(), &wrong_query, &heldout_output),
               N4M_ERR_SHAPE_MISMATCH, "predict with wrong feature width");
        auto wrong_y = y;
        --wrong_y.rows;
        fit.Y = &wrong_y;
        expect(n4m_estimator_fit(ctx, model.get(), &fit), N4M_ERR_SHAPE_MISMATCH,
               "refit with unmatched target rows");
        check(operator_clock.call(n4m_estimator_predict, ctx, model.get(), &query, &heldout_output),
              "n4m_estimator_predict after refused refit", ctx);

        Matrix calibration{train.rows, targets.cols,
                           std::vector<double>(matrix_size(train.rows, targets.cols))};
        auto calibration_output = calibration.view();
        check(operator_clock.call(n4m_estimator_predict, ctx, model.get(), &x, &calibration_output),
              "n4m_estimator_predict on calibration", ctx);
        const auto dedicated = result_matrix(result.get(), "predictions");
        if (calibration.values != dedicated.values) {
            throw std::runtime_error("Dedicated fit and estimator disagree on calibration predictions");
        }
        for (const char* field : {"coefficients", "x_mean", "y_mean"}) {
            const auto part = result_matrix(result.get(), field);
            calibration.values.insert(calibration.values.end(), part.values.begin(), part.values.end());
        }
        calibration.values.insert(calibration.values.end(), heldout.values.begin(), heldout.values.end());
        calibration.rows = 1;
        calibration.cols = static_cast<int64_t>(calibration.values.size());
        write_result(calibration, started);
    } else if (method == "diagnostics.explain.linear_shap") {
        if (parameter_count != 3 || targets.rows != train.cols ||
            target_domain.cols != train.cols || target_domain.rows <= 0) {
            throw Unsupported("Linear SHAP needs affine coefficients and background rows");
        }
        const auto intercept = read_vector<double>(read_named<std::size_t>("intercept"));
        const auto grouping = read_vector<int64_t>(read_named<std::size_t>("feature_group"));
        const auto group_count = read_named<int64_t>("n_groups");
        if (intercept.size() != matrix_size(targets.cols, 1) ||
            (!grouping.empty() && grouping.size() != matrix_size(train.cols, 1))) {
            throw Unsupported("Linear SHAP intercept and groups must match the model");
        }
        std::vector<double> reference(matrix_size(train.cols, 1), 0);
        const auto columns = reference.size();
        for (std::size_t i = 0; i < target_domain.values.size(); ++i) {
            reference[i % columns] += target_domain.values[i];
        }
        for (auto& value : reference) value /= static_cast<double>(target_domain.rows);

        auto x = train.view();
        auto coefficients = targets.view();
        const auto row_columns = matrix_size(group_count, targets.cols);
        std::vector<double> scores(matrix_size(train.rows, static_cast<int64_t>(row_columns)));
        std::vector<double> expected(matrix_size(train.rows, targets.cols)), predicted(expected.size());
        check(operator_clock.call(n4m_explain_linear_v1, ctx, &x, &coefficients, intercept.data(), reference.data(),
                                   grouping.empty() ? nullptr : grouping.data(), group_count,
                                   scores.data(), static_cast<int64_t>(scores.size()),
                                   expected.data(), static_cast<int64_t>(expected.size()),
                                   predicted.data(), static_cast<int64_t>(predicted.size())),
              method, ctx);
        scores.insert(scores.end(), expected.begin(), expected.end());
        scores.insert(scores.end(), predicted.begin(), predicted.end());
        const auto cols = static_cast<int64_t>(scores.size());
        write_result({1, cols, std::move(scores)}, started);
    } else if (method == "diagnostics.factor_association_exact") {
        if (parameter_count != 3 || targets.cols != 1 || train.rows != targets.rows) {
            throw Unsupported("Exact association expects factor codes, a target and a budget");
        }
        const auto groups = read_vector<int64_t>(read_named<std::size_t>("groups"));
        const auto categorical = read_named<int32_t>("categorical");
        const auto maximum = read_named<int64_t>("max_arrangements");
        if (groups.size() != matrix_size(train.rows, 1)) {
            throw Unsupported("Factor codes must match observations");
        }
        Matrix output{1, 4, std::vector<double>(4)};
        check(operator_clock.call(n4m_stats_factor_association_exact, ctx, groups.data(), targets.values.data(), train.rows,
                                                categorical, maximum, output.values.data()),
              method, ctx);
        write_result(output, started);
    } else if (method == "diagnostics.pca_monitor") {
        if (parameter_count != 3) throw Unsupported("PCA monitoring requires rank, folds and alpha");
        const auto components = read_named<int32_t>("max_components");
        const auto folds = read_named<int32_t>("n_folds");
        const auto alpha = read_named<double>("alpha");
        std::vector<double> eigenvalues(matrix_size(components, 1));
        std::vector<double> ref_t2(matrix_size(train.rows, 1)), ref_q(ref_t2.size());
        std::vector<double> new_t2(matrix_size(target_domain.rows, 1)), new_q(new_t2.size());
        int32_t effective = 0;
        int64_t counts[6]{};
        double summary[13]{};
        auto x = train.view();
        auto monitored = target_domain.view();
        check(operator_clock.call(n4m_stats_pca_monitor, ctx, &x, &monitored, components, folds, alpha,
                                   eigenvalues.data(), ref_t2.data(), ref_q.data(),
                                   new_t2.data(), new_q.data(), &effective, counts, summary),
              method, ctx);
        for (const auto* values : {&ref_t2, &ref_q, &new_t2, &new_q}) {
            eigenvalues.insert(eigenvalues.end(), values->begin(), values->end());
        }
        eigenvalues.insert(eigenvalues.end(), summary, summary + 5);
        eigenvalues.insert(eigenvalues.end(), counts, counts + 6);
        eigenvalues.push_back(effective);
        const auto cols = static_cast<int64_t>(eigenvalues.size());
        write_result({1, cols, std::move(eigenvalues)}, started);
    } else if (method == "diagnostics.permanova") {
        if (parameter_count != 5) throw Unsupported("Expected PERMANOVA permutation profile");
        const auto scheme = read_named<std::string>("scheme");
        const auto codes = read_vector<int64_t>(read_named<std::size_t>("codes"));
        const auto strata = read_vector<int64_t>(read_named<std::size_t>("strata"));
        const auto draws = read_named<int32_t>("permutations");
        const auto seed = read_named<uint64_t>("seed");
        if (codes.size() != matrix_size(train.rows, 1) ||
            (!strata.empty() && strata.size() != codes.size())) {
            throw Unsupported("PERMANOVA codes must match observations");
        }
        int64_t counts[2]{};
        double summary[15]{};
        int32_t scale = 0;
        auto x = train.view();
        const bool conditional = scheme == "freedman_lane";
        const auto status = conditional
            ? operator_clock.call(n4m_stats_permanova_freedman_lane, ctx, &x, codes.data(), strata.data(), 1, draws, seed,
                                               summary, counts, &scale)
            : operator_clock.call(n4m_stats_permanova, ctx, &x, codes.data(), strata.empty() ? nullptr : strata.data(),
                                  draws, seed, summary, counts, &scale);
        check(status, method, ctx);
        Matrix output{1, 0, {}};
        for (int i = 0; i < 4; ++i) output.values.push_back(std::ldexp(summary[i], scale));
        output.values.insert(output.values.end(), summary + 6, summary + (conditional ? 10 : 11));
        output.values.push_back(summary[conditional ? 10 : 11]);
        output.values.push_back(summary[conditional ? 11 : 12]);
        output.values.insert(output.values.end(), counts, counts + 2);
        output.cols = static_cast<int64_t>(output.values.size());
        write_result(output, started);
    } else if (method == "diagnostics.permdisp") {
        if (parameter_count != 3) throw Unsupported("Expected PERMDISP permutation profile");
        const auto codes = read_vector<int64_t>(read_named<std::size_t>("codes"));
        const auto draws = read_named<int32_t>("permutations");
        const auto seed = read_named<uint64_t>("seed");
        if (codes.size() != matrix_size(train.rows, 1)) {
            throw Unsupported("PERMDISP codes must match observations");
        }
        std::vector<double> distances(codes.size()), means(codes.size());
        int64_t counts[2]{};
        double summary[8]{};
        int32_t scale = 0;
        auto x = train.view();
        check(operator_clock.call(n4m_stats_permdisp, ctx, &x, codes.data(), draws, seed, distances.data(),
                                means.data(), summary, counts, &scale), method, ctx);
        for (auto& distance : distances) distance = std::ldexp(distance, scale);
        for (std::size_t i = 0; i < static_cast<std::size_t>(summary[3]); ++i) {
            distances.push_back(std::ldexp(means[i], scale));
        }
        distances.insert(distances.end(), summary, summary + 6);
        distances.insert(distances.end(), counts, counts + 2);
        const auto cols = static_cast<int64_t>(distances.size());
        write_result({1, cols, std::move(distances)}, started);
    } else if (method == "diagnostics.energy_distance") {
        if (parameter_count != 4) throw Unsupported("Energy test needs codes, groups and permutation settings");
        const auto codes = read_vector<int64_t>(read_named<std::size_t>("codes"));
        const auto groups = read_named<int32_t>("n_groups");
        const auto draws = read_named<int32_t>("permutations");
        const auto seed = read_named<uint64_t>("seed");
        if (codes.size() != matrix_size(train.rows, 1)) {
            throw Unsupported("Group codes must match the observation count");
        }
        const auto cells = matrix_size(groups, groups);
        std::vector<double> energy(cells), bounds(cells), distances(cells);
        double summary[5]{};
        int64_t counts[3]{};
        auto x = train.view();
        check(operator_clock.call(n4m_stats_energy_distance, ctx, &x, codes.data(), groups, draws, seed,
                                        energy.data(), bounds.data(), distances.data(),
                                        summary, counts), method, ctx);
        energy.insert(energy.end(), distances.begin(), distances.end());
        energy.insert(energy.end(), {summary[0], summary[2], summary[3],
                                     static_cast<double>(counts[0]), static_cast<double>(counts[1])});
        const auto cols = static_cast<int64_t>(energy.size());
        write_result({1, cols, std::move(energy)}, started);
    } else if (method == "utilities.hotelling_t2" || method == "utilities.q_residuals") {
        if (parameter_count != 2) throw Unsupported("PCA diagnostic requires rank and alpha");
        const auto components = read_named<int32_t>("n_components");
        const auto alpha = read_named<double>("alpha");
        Matrix output{1, train.rows + 1, std::vector<double>(matrix_size(1, train.rows + 1))};
        const auto statistic = method == "utilities.hotelling_t2"
                                   ? n4m_outlier_detection_hotelling_t2
                                   : n4m_outlier_detection_q_residuals;
        check(operator_clock.call(statistic, train.view(), components, alpha, output.values.data(), train.rows,
                        &output.values.back()), method);
        write_result(output, started);
    } else if (method == "diagnostics.regression_metrics") {
        if (train.cols != 1 || targets.cols != 1 || train.rows != targets.rows) {
            throw Unsupported("Regression metrics need two matched vectors");
        }
        const decltype(&n4m_metrics_regression_metrics_rmse) metrics[]{
            n4m_metrics_regression_metrics_rmse, n4m_metrics_regression_metrics_mae,
            n4m_metrics_regression_metrics_bias, n4m_metrics_regression_metrics_sep,
            n4m_metrics_regression_metrics_rpd, n4m_metrics_regression_metrics_rpiq,
            n4m_metrics_regression_metrics_r2, n4m_metrics_regression_metrics_nrmse,
        };
        Matrix output{1, 8, std::vector<double>(8)};
        for (std::size_t i = 0; i < output.values.size(); ++i) {
            check(operator_clock.call(metrics[i], train.values.data(), targets.values.data(), train.rows,
                             &output.values[i]), method);
        }
        // Positive infinite RPD/RPIQ on perfect fits is encoded outside their range.
        for (const std::size_t i : {4u, 5u}) {
            if (std::isinf(output.values[i]) && output.values[i] > 0) output.values[i] = -1;
        }
        write_result(output, started);
    } else if (method == "model_selection.ranking") {
        if (parameter_count != 0 || train.rows < 2 || train.cols < 3) {
            throw Unsupported("Ranking comparison needs at least two blocks and three candidates");
        }
        const auto count = matrix_size(train.cols, 1);
        const std::vector<uint8_t> present(train.values.size(), 1);
        n4m_ranking_options_v1_t options{};
        check(n4m_ranking_options_init_v1(&options), "n4m_ranking_options_init_v1");
        options.method = N4M_RANKING_AVERAGE_RANK;
        auto x = train.view();
        std::vector<double> candidates(matrix_size(train.cols, 10));
        double summary[9]{};
        check(operator_clock.call(n4m_ranking_compute_v1, &x, present.data(), &options, candidates.data(),
                                     static_cast<int64_t>(candidates.size()), summary, 9), method, ctx);
        Matrix output{1, train.cols + 2, std::vector<double>(count + 2)};
        for (std::size_t i = 0; i < count; ++i) output.values[i] = candidates[i * 10 + 2];
        output.values[count] = summary[4];
        output.values[count + 1] = summary[8];
        write_result(output, started);
    } else if (method == "diagnostics.variance_components") {
        if (parameter_count != 1) throw Unsupported("Variance profiles require one group code per row");
        const auto groups = read_vector<int64_t>(read_named<std::size_t>("groups"));
        if (groups.size() != matrix_size(train.rows, 1)) {
            throw Unsupported("Variance group codes must match the sample count");
        }
        auto x = train.view();
        std::vector<double> estimates(matrix_size(train.cols, 8)), intervals(estimates.size());
        std::vector<int32_t> status(matrix_size(train.cols, 1));
        std::vector<int64_t> bootstrap_valid(status.size());
        check(operator_clock.call(n4m_stats_variance_components_reml, ctx, &x, groups.data(), nullptr,
                                                 estimates.data(), status.data()), method, ctx);
        if (std::any_of(status.begin(), status.end(), [](int32_t value) { return value != 0; })) {
            throw std::runtime_error("Expected a finite interior REML estimate for every feature");
        }
        check(operator_clock.call(n4m_stats_variance_components_intervals, ctx, &x, groups.data(), nullptr, nullptr,
                                                      0.95, 0, uint64_t{0}, intervals.data(), bootstrap_valid.data()), method, ctx);
        Matrix output{train.cols, 5, std::vector<double>(matrix_size(train.cols, 5))};
        for (std::size_t i = 0; i < status.size(); ++i) {
            std::copy_n(estimates.data() + i * 8, 3, output.values.data() + i * 5);
            std::copy_n(intervals.data() + i * 8, 2, output.values.data() + i * 5 + 3);
        }
        write_result(output, started);
    } else if (method == "diagnostics.regression_scores") {
        if (train.cols != 1 || targets.cols != 1 || train.rows != targets.rows) {
            throw Unsupported("Regression scores need two matched vectors");
        }
        Matrix output{1, 4, std::vector<double>(4)};
        check(operator_clock.call(n4m_stats_regression_scores, ctx, train.values.data(), targets.values.data(),
                                         train.rows, output.values.data()),
              method, ctx);
        write_result(output, started);
    } else {
        throw Unsupported("No native diagnostic profile for " + method);
    }
}

Matrix result_matrix(const n4m_method_result_t* result, const char* name) {
    const double* values = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    check(n4m_method_result_get_double_matrix(result, name, &values, &rows, &cols), name);
    return {rows, cols, {values, values + matrix_size(rows, cols)}};
}

void run_utility(const std::string& method, Matrix& train, Matrix& targets, Matrix& target_domain,
                 std::size_t parameter_count) {
    const auto started = std::chrono::steady_clock::now();
    if (method == "utilities.transfer_metrics") {
        if (parameter_count != 4) throw Unsupported("Expected transfer metric parameters");
        const auto components = read_named<int32_t>("n_components");
        const auto neighbors = read_named<int32_t>("k_neighbors");
        const auto seed = read_named<uint64_t>("seed");
        const auto paired = read_named<int32_t>("paired");
        n4m_transfer_metrics_v2_t metrics{};
        check(operator_clock.call(n4m_domain_adaptation_transfer_metrics_compute_v2, train.view(), target_domain.view(),
                                  components, neighbors, seed, paired, &metrics),
              "n4m_domain_adaptation_transfer_metrics_compute_v2");
        write_result({1, 7, {metrics.grassmann_distance, metrics.evr_source, metrics.evr_target,
                             metrics.cka_similarity, metrics.rv_coefficient, metrics.trustworthiness,
                             metrics.procrustes_disparity}}, started);
        return;
    }

    n4m_context_t* raw_context = nullptr;
    check(n4m_context_create(&raw_context), "n4m_context_create");
    const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> context(
        raw_context, n4m_context_destroy);
    auto* ctx = context.get();
    auto x = train.view();
    auto y = targets.view();

    n4m_method_result_t* raw_result = nullptr;
    if (method == "utilities.moments") {
        if (parameter_count == 0) {
            check(operator_clock.call(n4m_lowlevel_moments_compute, ctx, &x, &y, &raw_result), method, ctx);
        } else if (parameter_count == 1) {
            const auto indices = read_vector<int64_t>(read_named<std::size_t>("row_indices"));
            check(operator_clock.call(n4m_lowlevel_moments_subset_compute, ctx, &x, &y, indices.data(),
                                                      static_cast<int64_t>(indices.size()), &raw_result),
                  method, ctx);
        } else {
            throw Unsupported("Moments accepts only a row selection");
        }
        const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
            result(raw_result, n4m_method_result_destroy);
        Matrix output{1, 0, {}};
        for (const char* name : {"n_samples", "n_features", "n_targets"}) {
            double value = 0;
            check(n4m_method_result_get_scalar(result.get(), name, &value), name);
            output.values.push_back(value);
        }
        for (const char* name : {"x_sum", "y_sum", "xtx", "xty", "yty", "x_mean", "y_mean",
                                 "cxx", "cxy", "cyy"}) {
            auto values = result_matrix(result.get(), name).values;
            output.values.insert(output.values.end(), values.begin(), values.end());
        }
        output.cols = static_cast<int64_t>(output.values.size());
        write_result(output, started);
        return;
    }

    if (parameter_count != 3) throw Unsupported("Expected ridge sweep parameters");
    const auto folds = read_vector<int32_t>(read_named<std::size_t>("fold_ids"));
    const auto penalties = read_vector<double>(read_named<std::size_t>("ridge_lambdas"));
    const auto score_only = read_named<int32_t>("score_only");
    n4m_config_t* raw_config = nullptr;
    check(n4m_config_create(&raw_config), "n4m_config_create");
    const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(raw_config,
                                                                           n4m_config_destroy);
    check(n4m_config_set_center_x(config.get(), 0), "n4m_config_set_center_x");
    check(n4m_config_set_center_y(config.get(), 0), "n4m_config_set_center_y");
    check(n4m_config_set_scale_x(config.get(), 0), "n4m_config_set_scale_x");
    check(n4m_config_set_scale_y(config.get(), 0), "n4m_config_set_scale_y");
    check(n4m_config_set_aom_score_only(config.get(), score_only), "n4m_config_set_aom_score_only");
    constexpr int32_t ridge_head = 1;
    check(operator_clock.call(n4m_model_selection_sweep_run, ctx, config.get(), &x, &y, 0, folds.data(),
                                       static_cast<int64_t>(folds.size()), penalties.data(),
                                       static_cast<int64_t>(penalties.size()), nullptr, 0, ridge_head,
                                       &raw_result), method, ctx);
    const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
        result(raw_result, n4m_method_result_destroy);
    const auto candidates = result_matrix(result.get(), "candidate_scores");
    if (candidates.cols != 4 || matrix_size(candidates.rows, 1) != penalties.size()) {
        throw std::runtime_error("Ridge sweep returned an incompatible candidate matrix");
    }
    Matrix output{1, candidates.rows, {}};
    for (std::size_t index = 0; index < penalties.size(); ++index) {
        output.values.push_back(candidates.values[4 * index + 3]);
    }
    write_result(output, started);
}

bool intrinsic_procedure(const std::string& method) {
    return method == "diagnostics.local_density" || method == "diagnostics.pca_reference_qc" ||
           method == "diagnostics.spectral_events_qc" || method == "diagnostics.spectral_noise_proxy" ||
           method == "diagnostics.spectral_population_events_qc" ||
           method == "diagnostics.spectral_reference_qc" || method == "diagnostics.approximate_press" ||
           method == "diagnostics.model_selection" || method == "diagnostics.pls_diagnostics" ||
           method == "diagnostics.pls_monitoring";
}

Matrix intrinsic_outputs(const std::string& method, const n4m_method_result_t* result) {
    Matrix output{1, 0, {}};
    auto matrices = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            const auto part = result_matrix(result, name);
            output.values.insert(output.values.end(), part.values.begin(), part.values.end());
        }
    };
    auto scalars = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            double value = 0;
            check(n4m_method_result_get_scalar(result, name, &value), name);
            output.values.push_back(value);
        }
    };
    auto integers = [&](const char* name) {
        const int32_t* values = nullptr;
        int32_t count = 0;
        check(n4m_method_result_get_int_vector(result, name, &values, &count), name);
        output.values.insert(output.values.end(), values, values + count);
        return std::vector<int32_t>(values, values + count);
    };
    if (method == "diagnostics.local_density") {
        const auto status = integers("lof_status");
        if (std::find(status.begin(), status.end(), 0) != status.end()) {
            matrices({"lof_values"});
            scalars({"effective_neighbors"});
        }
    } else if (method == "diagnostics.pca_reference_qc") {
        matrices({"eigenvalues", "pca_q_values", "pca_t2_values"});
        integers("exact_full_moments_status");
    } else if (method == "diagnostics.spectral_events_qc") {
        matrices({"jump_count_values", "spike_count_values"});
        scalars({"global_jump_count", "global_spike_count", "global_jump_fraction",
                 "global_spike_fraction"});
        integers("declared_clip_count_status");
    } else if (method == "diagnostics.spectral_population_events_qc") {
        for (const std::string kind : {"jump", "spike"}) {
            integers((kind + "_eligible_counts").c_str());
            integers((kind + "_band_counts").c_str());
            integers((kind + "_band_evaluated").c_str());
            matrices({(kind + "_count_values").c_str(), (kind + "_fraction_values").c_str()});
            scalars({("global_" + kind + "_count").c_str(),
                     ("global_" + kind + "_eligible").c_str(),
                     ("global_" + kind + "_fraction").c_str()});
        }
    } else if (method == "diagnostics.spectral_reference_qc") {
        matrices({"rms_values", "affine_offset_values", "affine_gain_values",
                  "affine_residual_rms_values", "sam_values"});
        scalars({"rms_p95", "affine_abs_offset_p95"});
    } else if (method == "diagnostics.approximate_press") {
        matrices({"press_per_component", "rmse_per_component"});
        integers("selected_n_components");
    } else if (method == "diagnostics.model_selection") {
        matrices({"mean_rmse_per_component"});
        integers("best_n_components");
        integers("one_se_n_components");
        scalars({"one_se_standard_error", "one_se_threshold"});
    } else if (method == "diagnostics.pls_diagnostics") {
        matrices({"t2", "q", "dmodx"});
        scalars({"n_components", "n_latent_directions", "n_features", "dmodx_reference_degenerate"});
    } else if (method == "diagnostics.pls_monitoring") {
        matrices({"t2", "q", "t2_reference", "q_reference"});
        integers("t2_alarms");
        integers("q_alarms");
        integers("any_alarms");
        scalars({"t2_threshold", "q_threshold", "alpha"});
    } else {
        matrices({"noise_sigma_values"});
        scalars({"global_noise_sigma", "global_signal_noise_ratio", "global_signal_noise_db"});
    }
    output.cols = static_cast<int64_t>(output.values.size());
    return output;
}

void run(const char* method_id, int threads, const std::string& role) {
    const auto operation = operation_for(role);
    auto train = read_matrix();
    auto evaluation = read_matrix();
    auto targets = read_matrix();
    auto eval_targets = read_matrix();
    auto target_domain = read_matrix();
    const auto axis = read_vector<double>(read<std::size_t>());
    const bool output_axis = read<int>() != 0;
    const auto parameter_count = read<std::size_t>();

    if (eval_targets.cols != 0 && std::string(method_id) == "preprocessing.orthogonalization.epo") {
        if (role != "transform" || !axis.empty() || output_axis || !target_domain.values.empty()) {
            throw Unsupported("The probe has no dedicated C ABI for this evaluation-target profile");
        }
        run_epo(train, evaluation, targets, eval_targets, parameter_count);
        return;
    }

    if (std::string(method_id) == "preprocessing.feature_selection.spectral_encoding") {
        if (role != "transform" || !targets.values.empty() || !target_domain.values.empty() ||
            !axis.empty() || output_axis) {
            throw Unsupported("Spectral encoding uses only spectra");
        }
        run_encoder(train, evaluation, parameter_count);
        return;
    }

    const std::string method_name(method_id);
    const bool intrinsic = role == "transform" && intrinsic_procedure(method_name);
    if (role == "transform" &&
        ((method_name.rfind("diagnostics.", 0) == 0 && !intrinsic) ||
         method_name == "utilities.hotelling_t2" || method_name == "utilities.q_residuals" ||
         method_name == "model_selection.relative_gain" || method_name == "model_selection.ranking" ||
         method_name == "models.multiblock.so_pls" ||
         method_name == "models.specialized.missing_aware_nipals")) {
        run_diagnostic(method_id, train, targets, target_domain, evaluation, parameter_count);
        return;
    }

    if (role == "transform" &&
        (method_name == "utilities.moments" || method_name == "utilities.sweep" ||
         method_name == "utilities.transfer_metrics")) {
        run_utility(method_id, train, targets, target_domain, parameter_count);
        return;
    }

    if (std::string(method_id) == "filters.composite") {
        if (role != "transform" || !eval_targets.values.empty() || !axis.empty() ||
            output_axis || !target_domain.values.empty()) {
            throw Unsupported("The composite filter probe accepts only spectra");
        }
        run_composite(train, evaluation, parameter_count);
        return;
    }

    int32_t method_index = -1;
    if (n4m_method_find(method_id, &method_index) != N4M_OK) {
        throw Unsupported("Method is absent from the estimator manifest");
    }
    n4m_method_info_v1_t method{};
    method.struct_size = sizeof(method);
    check(n4m_method_info_v1(method_index, &method), "n4m_method_info_v1");
    const bool interval_scan =
        role == "selected_indices" &&
        (method_name == "selection.interval_select" || method_name == "selection.interval");
    const bool augmenter = role == "transform" && (method.roles & N4M_ROLE_AUGMENTER) != 0;
    const bool sample_filter = role == "transform" &&
                               (method.capabilities & N4M_CAP_APPLY_MASK) != 0;
    const bool splitter = role == "split" && (method.roles & N4M_ROLE_SPLITTER) != 0;
    const bool ragged_summary = role == "transform" &&
                                std::string(method_id) == "utilities.ragged_summary";
    const bool on_pls_reconstruction =
        role == "on_pls_reconstruction" && std::string(method_id) == "models.multiblock.on_pls";
    const bool legacy_robust_fit =
        role == "legacy_robust_fit" && std::string(method_id) == "models.regularized.robust_pls";
    if ((!intrinsic && !ragged_summary && !interval_scan && !augmenter && !sample_filter &&
         !splitter && !on_pls_reconstruction && !legacy_robust_fit &&
         !(method.capabilities & operation.capability)) ||
        (output_axis && role != "transform")) {
        throw Unsupported(std::string("Method has no generic capability for ") + role);
    }
    if (!sample_filter && !eval_targets.values.empty()) {
        throw Unsupported("Evaluation targets require a sample filter");
    }

    n4m_context_t* raw_context = nullptr;
    check(n4m_context_create(&raw_context), "n4m_context_create");
    const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> context(
        raw_context, n4m_context_destroy);
    if (threads > 0) {
        check(n4m_context_set_num_threads(context.get(), threads), "set context threads",
              context.get());
        int32_t effective = 0;
        check(n4m_context_get_num_threads(context.get(), &effective), "get context threads",
              context.get());
        if (effective != threads) {
            throw std::runtime_error("Context thread count differs from the requested value");
        }
    }
    if (interval_scan) {
        run_interval_selection(context.get(), train, targets, parameter_count);
        return;
    }
    n4m_params_t* raw_params = nullptr;
    check(n4m_params_create(context.get(), method_index, &raw_params), "n4m_params_create",
          context.get());
    const std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw_params,
                                                                            n4m_params_destroy);
    std::string declared_axis_unit;
    for (std::size_t index = 0; index < parameter_count; ++index) {
        read_param(params.get(), method_index, method.n_params, declared_axis_unit);
    }
    const auto labels = role == "transform"
                            ? std::vector<int64_t>{}
                            : read_vector<int64_t>(read<std::size_t>());
    const auto sample_weights = role == "transform"
                                    ? std::vector<double>{}
                                    : read_vector<double>(read<std::size_t>());
    const auto fold_ids = role == "selected_indices"
                              ? read_vector<int64_t>(read<std::size_t>())
                              : std::vector<int64_t>{};
    const auto feature_groups = role == "predict"
                                    ? read_vector<int64_t>(read<std::size_t>())
                                    : std::vector<int64_t>{};
    const auto block_sizes = (role == "predict" || role == "on_pls_scores" || on_pls_reconstruction)
                                 ? read_vector<int64_t>(read<std::size_t>())
                                 : std::vector<int64_t>{};
    check(n4m_params_validate(context.get(), params.get()), "n4m_params_validate", context.get());

    auto train_view = train.view();
    auto eval_view = evaluation.view();
    auto target_view = targets.view();
    auto target_domain_view = target_domain.view();
    n4m_fit_inputs_v1_t fit{};
    fit.struct_size = sizeof(fit);
    fit.X = &train_view;
    fit.Y = targets.values.empty() ? nullptr : &target_view;
    fit.X_target = target_domain.values.empty() ? nullptr : &target_domain_view;
    fit.labels = labels.empty() ? nullptr : labels.data();
    fit.n_labels = static_cast<int64_t>(labels.size());
    fit.sample_weight = sample_weights.empty() ? nullptr : sample_weights.data();
    fit.n_sample_weight = static_cast<int64_t>(sample_weights.size());
    fit.feature_groups = feature_groups.empty() ? nullptr : feature_groups.data();
    fit.n_feature_groups = static_cast<int64_t>(feature_groups.size());
    fit.block_sizes = block_sizes.empty() ? nullptr : block_sizes.data();
    fit.n_blocks = static_cast<int64_t>(block_sizes.size());
    fit.axis = axis.empty() ? nullptr : axis.data();
    fit.n_axis = static_cast<int64_t>(axis.size());
    fit.fold_ids = fold_ids.empty() ? nullptr : fold_ids.data();
    fit.n_fold_ids = static_cast<int64_t>(fold_ids.size());

    const auto started = std::chrono::steady_clock::now();
    if (on_pls_reconstruction) {
        run_on_pls_reconstruction(context.get(), params.get(), train, block_sizes, started);
        return;
    }
    if (legacy_robust_fit) {
        run_legacy_robust_fit(context.get(), params.get(), train, targets, started);
        return;
    }
    if (augmenter || splitter || ragged_summary || intrinsic) {
        if (output_axis) {
            throw Unsupported("This procedure does not publish an axis");
        }
        n4m_method_result_t* raw_result = nullptr;
        check(operator_clock.call(n4m_procedure_run, context.get(), method_index, params.get(), &fit, &raw_result),
              "n4m_procedure_run", context.get());
        const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
            result(raw_result, n4m_method_result_destroy);
        if (splitter) {
            write_split(result.get(), train.rows, started);
            return;
        }
        if (intrinsic) {
            write_result(intrinsic_outputs(method_id, result.get()), started);
            return;
        }
        if (ragged_summary) {
            auto output = result_matrix(result.get(), "features");
            const int64_t* presence = nullptr;
            int64_t count = 0;
            check(n4m_method_result_get_int64_vector(result.get(), "presence", &presence, &count),
                  "n4m_method_result_get_int64_vector(presence)");
            if (count != output.rows) throw std::runtime_error("Ragged presence length mismatch");
            // Publish the exact flags alongside the numerically compared features.
            output.values.insert(output.values.end(), presence, presence + count);
            output.rows = 1;
            output.cols = static_cast<int64_t>(output.values.size());
            write_result(output, started);
            return;
        }
        const double* values = nullptr;
        int64_t rows = 0;
        int64_t cols = 0;
        check(n4m_method_result_get_double_matrix(result.get(), "X", &values, &rows, &cols),
              "n4m_method_result_get_double_matrix(X)");
        if (rows != train.rows || cols != train.cols) {
            throw std::runtime_error("Augmentation changed the spectrum matrix shape");
        }
        if (targets.values.empty()) {
            write_result({rows, cols, {values, values + matrix_size(rows, cols)}}, started);
            return;
        }

        const double* mixed_y = nullptr;
        int64_t y_rows = 0;
        int64_t y_cols = 0;
        check(n4m_method_result_get_double_matrix(result.get(), "Y", &mixed_y, &y_rows, &y_cols),
              "n4m_method_result_get_double_matrix(Y)");
        if (y_rows != rows || y_cols != targets.cols) {
            throw std::runtime_error("Augmentation changed the target matrix shape");
        }
        Matrix combined{rows, cols + y_cols, {}};
        combined.values.reserve(matrix_size(rows, combined.cols));
        for (int64_t row = 0; row < rows; ++row) {
            combined.values.insert(combined.values.end(), values + row * cols,
                                   values + (row + 1) * cols);
            combined.values.insert(combined.values.end(), mixed_y + row * y_cols,
                                   mixed_y + (row + 1) * y_cols);
        }
        write_result(combined, started);
        return;
    }
    n4m_estimator_t* raw_estimator = nullptr;
    check(n4m_estimator_create(context.get(), method_id, params.get(), &raw_estimator),
          "n4m_estimator_create", context.get());
    const std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> estimator(
        raw_estimator, n4m_estimator_destroy);
    if (include_estimator_fit) {
        check(operator_clock.call(n4m_estimator_fit, context.get(), estimator.get(), &fit),
              "n4m_estimator_fit", context.get());
    } else {
        if (role != "transform") {
            throw Unsupported("The application-only clock requires the transform role");
        }
        check(n4m_estimator_fit(context.get(), estimator.get(), &fit), "n4m_estimator_fit", context.get());
        excluded_estimator_fit = true;
    }
    verify_axis_unit(estimator.get(), declared_axis_unit);
    if (role == "predict_labels") {
        std::vector<int64_t> output(matrix_size(evaluation.rows, 1));
        check(operator_clock.call(n4m_estimator_predict_labels, context.get(), estimator.get(), &eval_view,
                                          output.data(), evaluation.rows),
              operation.symbol, context.get());
        write_result({evaluation.rows, 1, {output.begin(), output.end()}}, started);
        return;
    }
    if (role == "selected_indices") {
        write_selection(estimator.get(), train.cols, started);
        return;
    }
    if (sample_filter) {
        auto y_view = eval_targets.view();
        std::vector<uint8_t> mask(matrix_size(evaluation.rows, 1));
        check(operator_clock.call(n4m_estimator_apply_mask, context.get(), estimator.get(), &eval_view,
                                       eval_targets.values.empty() ? nullptr : &y_view,
                                       mask.data(), evaluation.rows),
              "n4m_estimator_apply_mask", context.get());
        write_result({evaluation.rows, 1, {mask.begin(), mask.end()}}, started);
        return;
    }
    int64_t columns = 0;
    if (role == "transform" || role == "on_pls_scores") {
        check(n4m_estimator_transform_cols(estimator.get(), &columns),
              "n4m_estimator_transform_cols");
    } else {
        check(n4m_estimator_n_outputs(estimator.get(), &columns), "n4m_estimator_n_outputs");
    }
    Matrix output{evaluation.rows, columns,
                  std::vector<double>(matrix_size(evaluation.rows, columns))};
    auto output_view = output.view();
    check(operator_clock.call(operation.execute, context.get(), estimator.get(), &eval_view, &output_view),
          operation.symbol, context.get());

    if (role == "predict_with_coefficients") {
        const n4m_method_result_t* result = nullptr;
        check(n4m_estimator_fit_result(estimator.get(), &result), "n4m_estimator_fit_result");
        const auto coefficients = result_matrix(result, "coefficients");
        if (coefficients.rows != train.cols || coefficients.cols != columns) {
            throw std::runtime_error("Coefficient shape differs from fit dimensions");
        }
        output.rows += coefficients.rows;
        output.values.insert(output.values.end(), coefficients.values.begin(),
                             coefficients.values.end());
    }

    const double* axis_values = nullptr;
    int64_t axis_rows = 0;
    int64_t axis_columns = 0;
    if (output_axis) {
        const n4m_method_result_t* result = nullptr;
        check(n4m_estimator_fit_result(estimator.get(), &result), "n4m_estimator_fit_result");
        check(n4m_method_result_get_double_matrix(result, "axis", &axis_values, &axis_rows,
                                                  &axis_columns),
              "n4m_method_result_get_double_matrix(axis)");
    }
    write_result(output, started, axis_values, matrix_size(axis_rows, axis_columns));
}

void run_operator_trials(const char* method, int threads, const std::string& role,
                         const std::string& request, int trials, bool include_fit = true) {
    include_estimator_fit = include_fit;
    for (int trial = 0; trial < trials; ++trial) {
        std::istringstream input(request);
        auto* stdin_buffer = std::cin.rdbuf(input.rdbuf());
        operator_clock = {true};
        excluded_estimator_fit = false;
        try {
            run(method, threads, role);
        } catch (...) {
            std::cin.rdbuf(stdin_buffer);
            throw;
        }
        std::cin.rdbuf(stdin_buffer);
    }
}

void run_operator_session(const char* method, int threads, const std::string& role) {
    if (threads < 1) {
        throw std::runtime_error("Operator sessions require an explicit native context thread count");
    }
    for (std::string frame; std::getline(std::cin, frame);) {
        std::istringstream header(frame);
        int trials = 0;
        int include_fit = 0;
        std::size_t size = 0;
        std::string extra;
        if (!(header >> trials >> size >> include_fit) || trials < 1 || size == 0 || header >> extra ||
            (include_fit != 0 && include_fit != 1) ||
            size > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("Invalid operator request frame");
        }
        std::string request(size, '\0');
        if (!std::cin.read(request.data(), static_cast<std::streamsize>(size))) {
            throw std::runtime_error("Truncated operator request frame");
        }
        std::ostringstream response;
        auto* stdout_buffer = std::cout.rdbuf(response.rdbuf());
        try {
            run_operator_trials(method, threads, role, request, trials, include_fit == 1);
        } catch (...) {
            std::cout.rdbuf(stdout_buffer);
            throw;
        }
        std::cout.rdbuf(stdout_buffer);
        const auto output = response.str();
        std::cout << output.size() << '\n' << output << std::flush;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--identity") {
            print_identity();
            std::cout << n4m_get_build_info() << '\n';
            return 0;
        }
        if (argc < 2 || argc > 4) {
            throw std::runtime_error(
                "Usage: spectral_estimator_probe METHOD_ID [THREADS [ROLE]] < case.txt");
        }
        const int threads = argc >= 3 ? std::stoi(argv[2]) : 0;
        if (argc >= 3 && threads < 1) {
            throw std::runtime_error("Expected a positive context thread count");
        }
        const std::string role = argc == 4 ? argv[3] : "transform";
        if (std::getenv("N4M_PROBE_OPERATOR_SESSION") != nullptr) {
            run_operator_session(argv[1], threads, role);
            return 0;
        }
        const char* samples = std::getenv("N4M_PROBE_OPERATOR_TRIALS");
        if (samples == nullptr) {
            run(argv[1], threads, role);
        } else {
            const int trials = std::stoi(samples);
            if (trials < 2) throw std::runtime_error("Operator timing needs warm trials");
            std::ostringstream saved;
            saved << std::cin.rdbuf();
            run_operator_trials(argv[1], threads, role, saved.str(), trials);
        }
        return 0;
    } catch (const Unsupported& error) {
        std::cerr << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
