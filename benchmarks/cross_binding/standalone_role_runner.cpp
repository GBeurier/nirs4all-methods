// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Standalone C++ role runner over the public Methods C ABI.
//
// One JSON request per stdin line, one JSON response per stdout line. The
// first stdout line identifies the loaded library. The runner contains no
// numerical code: it creates, fits and queries manifest estimators, runs
// manifest procedures, imports N4ME states and calls the dedicated
// normalize-loss and HDBSCAN entry points, then prints every output with
// round-trip precision (%.17g). A non-OK ABI status is reported as a refusal
// with the status code, the operation and the context message.
//
//   n4m_standalone_role_runner [--identity] < requests.jsonl
//
// Request:  {"id", "op": "find"|"fit"|"import"|"procedure"|"normalize_loss"|"hdbscan"|"selection_pipeline",
//            "method_id", "params": {name: value}, "inputs": {X, Y, labels,
//            sample_weight, groups, feature_groups, blocks, axis, X_target,
//            fold_ids}, "eval": {"X", "Y"}, "roles": [...], "n4me_hex",
//            "values", "baselines"}
// Estimator roles: transform, predict, decision_function, predict_proba,
// predict_labels, classes, selected_indices, apply_mask, and fit_result (every
// named entry of n4m_estimator_fit_result, which needs no evaluation rows).
// Matrices are {"rows", "cols", "data": [row-major values]}.
// The selection pipeline takes the selector as method_id and a learner
// object with its own method_id and params.
// The hdbscan request takes inputs.X and the four integer params of
// n4m_cluster_hdbscan; its response lists the per-row arrays and the
// cluster and condensed-tree arrays cut to the lengths the call reports.
#include <n4m/component_analysis.h>
#include <n4m/ensemble.h>
#include <n4m/estimator.h>
#include <n4m/metrics.h>
#include <n4m/n4m.h>

#include "cereal/external/rapidjson/document.h"

#include <chrono>
#include "standalone_operator_clock.hpp"
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

n4m_qualification::OperatorClock operator_clock;
namespace json = CEREAL_RAPIDJSON_NAMESPACE;

// ---- Output ---------------------------------------------------------------

std::string quote(const std::string& text) {
    std::string out = "\"";
    for (const char character : text) {
        const auto c = static_cast<unsigned char>(character);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                out += buffer;
            } else {
                out += character;
            }
        }
    }
    return out + "\"";
}

std::string number(double value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value > 0 ? "Infinity" : "-Infinity";
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
}

template <class T>
std::string array(const T* values, int64_t count) {
    std::string out = "[";
    for (int64_t i = 0; i < count; ++i) {
        if (i) out += ",";
        if constexpr (std::is_floating_point_v<T>) {
            out += number(values[i]);
        } else {
            out += std::to_string(values[i]);
        }
    }
    return out + "]";
}

std::string matrix_json(const double* values, int64_t rows, int64_t cols) {
    return "{\"rows\":" + std::to_string(rows) + ",\"cols\":" + std::to_string(cols) +
           ",\"data\":" + array(values, rows * cols) + "}";
}

// ---- Errors ---------------------------------------------------------------

struct Refusal : std::runtime_error {
    int status;
    std::string operation;
    Refusal(int code, std::string op, const std::string& message)
        : std::runtime_error(message), status(code), operation(std::move(op)) {}
};

void check(n4m_status_t status, const std::string& operation,
           const n4m_context_t* ctx = nullptr) {
    if (status == N4M_OK) return;
    const char* detail = ctx ? n4m_context_last_error(ctx) : nullptr;
    throw Refusal(static_cast<int>(status), operation,
                  std::string(n4m_status_to_string(status)) +
                      (detail && *detail ? std::string(": ") + detail : ""));
}

// ---- Input ----------------------------------------------------------------

const json::Value* member(const json::Value& object, const char* key) {
    if (!object.IsObject() || !object.HasMember(key)) return nullptr;
    return &object[key];
}

double as_double(const json::Value& value) {
    if (!value.IsNumber()) throw std::runtime_error("expected a number");
    return value.GetDouble();
}

int64_t as_int(const json::Value& value) {
    if (value.IsBool()) return value.GetBool() ? 1 : 0;
    if (value.IsInt64()) return value.GetInt64();
    if (value.IsDouble() && std::floor(value.GetDouble()) == value.GetDouble()) {
        return static_cast<int64_t>(value.GetDouble());
    }
    throw std::runtime_error("expected an integer");
}

struct Matrix {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<double> data;
    n4m_matrix_view_t view() {
        n4m_matrix_view_t result{};
        check(n4m_matrix_view_init_rowmajor(&result, data.data(), rows, cols, N4M_DTYPE_F64),
              "n4m_matrix_view_init_rowmajor");
        return result;
    }
};

Matrix read_matrix(const json::Value& value) {
    Matrix out;
    out.rows = as_int(*member(value, "rows"));
    out.cols = as_int(*member(value, "cols"));
    const auto& data = (*member(value, "data"));
    if (!data.IsArray() || static_cast<int64_t>(data.Size()) != out.rows * out.cols) {
        throw std::runtime_error("matrix data does not match its shape");
    }
    for (const auto& entry : data.GetArray()) {
        out.data.push_back(entry.IsNull() ? std::numeric_limits<double>::quiet_NaN() : as_double(entry));
    }
    return out;
}

std::vector<int64_t> read_ints(const json::Value& value) {
    if (!value.IsArray()) throw std::runtime_error("expected an integer array");
    std::vector<int64_t> out;
    for (const auto& entry : value.GetArray()) out.push_back(as_int(entry));
    return out;
}

std::vector<double> read_doubles(const json::Value& value) {
    if (!value.IsArray()) throw std::runtime_error("expected a number array");
    std::vector<double> out;
    for (const auto& entry : value.GetArray()) out.push_back(as_double(entry));
    return out;
}

std::vector<unsigned char> read_hex(const std::string& text) {
    if (text.size() % 2) throw std::runtime_error("odd hex length");
    std::vector<unsigned char> out(text.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<unsigned char>(std::stoi(text.substr(2 * i, 2), nullptr, 16));
    }
    return out;
}

// ---- Method manifest ------------------------------------------------------

struct Method {
    int32_t index = -1;
    n4m_method_info_v1_t info{};
};

Method find_method(const std::string& method_id) {
    Method method;
    check(n4m_method_find(method_id.c_str(), &method.index), "n4m_method_find(" + method_id + ")");
    method.info.struct_size = sizeof(method.info);
    check(n4m_method_info_v1(method.index, &method.info), "n4m_method_info_v1");
    return method;
}

using Params = std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>;

Params build_params(n4m_context_t* ctx, const Method& method, const json::Value* values) {
    n4m_params_t* raw = nullptr;
    check(n4m_params_create(ctx, method.index, &raw), "n4m_params_create", ctx);
    Params params(raw, n4m_params_destroy);
    if (values == nullptr) {
        check(n4m_params_validate(ctx, params.get()), "n4m_params_validate", ctx);
        return params;
    }
    if (!values->IsObject()) throw std::runtime_error("params must be an object");
    for (const auto& entry : values->GetObject()) {
        const std::string name = entry.name.GetString();
        n4m_param_info_v1_t info{};
        bool found = false;
        for (int32_t i = 0; i < method.info.n_params; ++i) {
            info = {};
            info.struct_size = sizeof(info);
            check(n4m_method_param_info_v1(method.index, i, &info), "n4m_method_param_info_v1");
            if (name == info.name) {
                found = true;
                break;
            }
        }
        if (!found) throw Refusal(N4M_ERR_INVALID_ARGUMENT, "parameter lookup", "unknown parameter " + name);
        const auto& value = entry.value;
        n4m_status_t status = N4M_OK;
        switch (info.type) {
        case N4M_METHOD_PARAM_INT:
            status = n4m_params_set_int(params.get(), info.name, as_int(value));
            break;
        case N4M_METHOD_PARAM_DOUBLE:
            status = n4m_params_set_double(params.get(), info.name, as_double(value));
            break;
        case N4M_METHOD_PARAM_BOOL:
            status = n4m_params_set_bool(params.get(), info.name, static_cast<int32_t>(as_int(value)));
            break;
        case N4M_METHOD_PARAM_ENUM:
            if (!value.IsString()) throw std::runtime_error("enum parameter must be a string: " + name);
            status = n4m_params_set_enum(params.get(), info.name, value.GetString());
            break;
        case N4M_METHOD_PARAM_INT_ARRAY: {
            const auto values_i = read_ints(value);
            status = n4m_params_set_int_array(params.get(), info.name, values_i.data(),
                                              static_cast<int64_t>(values_i.size()));
            break;
        }
        case N4M_METHOD_PARAM_DOUBLE_ARRAY: {
            const auto values_d = read_doubles(value);
            status = n4m_params_set_double_array(params.get(), info.name, values_d.data(),
                                                 static_cast<int64_t>(values_d.size()));
            break;
        }
        default:
            throw std::runtime_error("unsupported parameter type for " + name);
        }
        check(status, "set parameter " + name, ctx);
    }
    check(n4m_params_validate(ctx, params.get()), "n4m_params_validate", ctx);
    return params;
}

// Owns the buffers behind n4m_fit_inputs_v1_t.
struct FitData {
    Matrix x, y, x_target;
    n4m_matrix_view_t x_view{}, y_view{}, x_target_view{};
    std::vector<int64_t> labels, groups, feature_groups, blocks, fold_ids;
    std::vector<double> sample_weight, axis, draws;
    std::vector<int64_t> draw_lengths;
    n4m_fit_inputs_v1_t inputs{};
};

void read_fit(const json::Value& object, FitData& fit) {
    fit.inputs = {};
    fit.inputs.struct_size = sizeof(fit.inputs);
    fit.x = read_matrix(*member(object, "X"));
    fit.x_view = fit.x.view();
    fit.inputs.X = &fit.x_view;
    if (const auto* y = member(object, "Y")) {
        fit.y = read_matrix(*y);
        fit.y_view = fit.y.view();
        fit.inputs.Y = &fit.y_view;
    }
    if (const auto* target = member(object, "X_target")) {
        fit.x_target = read_matrix(*target);
        fit.x_target_view = fit.x_target.view();
        fit.inputs.X_target = &fit.x_target_view;
    }
    const auto ints = [&](const char* key, std::vector<int64_t>& store, const int64_t*& ptr,
                          int64_t& count) {
        if (const auto* value = member(object, key)) {
            store = read_ints(*value);
            ptr = store.data();
            count = static_cast<int64_t>(store.size());
        }
    };
    ints("labels", fit.labels, fit.inputs.labels, fit.inputs.n_labels);
    ints("groups", fit.groups, fit.inputs.groups, fit.inputs.n_groups);
    ints("feature_groups", fit.feature_groups, fit.inputs.feature_groups,
         fit.inputs.n_feature_groups);
    ints("blocks", fit.blocks, fit.inputs.block_sizes, fit.inputs.n_blocks);
    ints("fold_ids", fit.fold_ids, fit.inputs.fold_ids, fit.inputs.n_fold_ids);
    if (const auto* records = member(object, "draws")) {
        if (!records->IsArray()) throw std::runtime_error("expected a draw record array");
        for (const auto& record : records->GetArray()) {
            const auto values = read_doubles(record);
            fit.draws.insert(fit.draws.end(), values.begin(), values.end());
            fit.draw_lengths.push_back(static_cast<int64_t>(values.size()));
        }
        fit.inputs.draws = fit.draws.data();
        fit.inputs.n_draws = static_cast<int64_t>(fit.draws.size());
        fit.inputs.draw_lengths = fit.draw_lengths.data();
        fit.inputs.n_draw_calls = static_cast<int64_t>(fit.draw_lengths.size());
    }
    if (const auto* weights = member(object, "sample_weight")) {
        fit.sample_weight = read_doubles(*weights);
        fit.inputs.sample_weight = fit.sample_weight.data();
        fit.inputs.n_sample_weight = static_cast<int64_t>(fit.sample_weight.size());
    }
    if (const auto* axis = member(object, "axis")) {
        fit.axis = read_doubles(*axis);
        fit.inputs.axis = fit.axis.data();
        fit.inputs.n_axis = static_cast<int64_t>(fit.axis.size());
    }
}

// ---- Results --------------------------------------------------------------

std::string result_entries(const n4m_method_result_t* result) {
    int32_t count = 0;
    check(n4m_method_result_entry_count(result, &count), "n4m_method_result_entry_count");
    std::string out = "{";
    for (int32_t i = 0; i < count; ++i) {
        const char* name = nullptr;
        int32_t kind = -1;
        check(n4m_method_result_entry(result, i, &name, &kind), "n4m_method_result_entry");
        if (i) out += ",";
        out += quote(name) + ":";
        switch (kind) {
        case N4M_RESULT_DOUBLE_MATRIX: {
            const double* data = nullptr;
            int64_t rows = 0, cols = 0;
            check(n4m_method_result_get_double_matrix(result, name, &data, &rows, &cols), name);
            out += "{\"kind\":\"double_matrix\",\"value\":" + matrix_json(data, rows, cols) + "}";
            break;
        }
        case N4M_RESULT_INT_VECTOR: {
            const int32_t* data = nullptr;
            int32_t size = 0;
            check(n4m_method_result_get_int_vector(result, name, &data, &size), name);
            out += "{\"kind\":\"int_vector\",\"value\":" + array(data, size) + "}";
            break;
        }
        case N4M_RESULT_INT64_VECTOR: {
            const int64_t* data = nullptr;
            int64_t size = 0;
            check(n4m_method_result_get_int64_vector(result, name, &data, &size), name);
            out += "{\"kind\":\"int64_vector\",\"value\":" + array(data, size) + "}";
            break;
        }
        case N4M_RESULT_SCALAR: {
            double value = 0;
            check(n4m_method_result_get_scalar(result, name, &value), name);
            out += "{\"kind\":\"scalar\",\"value\":" + number(value) + "}";
            break;
        }
        case N4M_RESULT_STRING_VECTOR: {
            int64_t size = 0;
            check(n4m_method_result_get_string_vector_size(result, name, &size), name);
            out += "{\"kind\":\"string_vector\",\"value\":[";
            for (int64_t j = 0; j < size; ++j) {
                const char* text = nullptr;
                int64_t bytes = 0;
                check(n4m_method_result_get_string_vector_entry(result, name, j, &text, &bytes), name);
                if (j) out += ",";
                out += quote(std::string(text, static_cast<std::size_t>(bytes)));
            }
            out += "]}";
            break;
        }
        default:
            throw std::runtime_error(std::string("unknown result kind for ") + name);
        }
    }
    return out + "}";
}

std::string folds_json(const n4m_method_result_t* result) {
    int32_t folds = 0;
    check(n4m_method_result_get_n_folds(result, &folds), "n4m_method_result_get_n_folds");
    std::string out = "[";
    for (int32_t fold = 0; fold < folds; ++fold) {
        const int64_t* train = nullptr;
        const int64_t* test = nullptr;
        int64_t n_train = 0, n_test = 0;
        check(n4m_method_result_get_fold(result, fold, &train, &n_train, &test, &n_test),
              "n4m_method_result_get_fold");
        if (fold) out += ",";
        out += "[" + array(train, n_train) + "," + array(test, n_test) + "]";
    }
    return out + "]";
}

using Estimator = std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>;

std::string estimator_roles(n4m_context_t* ctx, const n4m_estimator_t* est,
                            const json::Value& request) {
    const auto* roles = member(request, "roles");
    const auto* evaluation = member(request, "eval");
    std::string out;
    if (roles == nullptr || !roles->IsArray()) return out;
    Matrix x_eval, y_eval;
    n4m_matrix_view_t x_view{}, y_view{};
    if (evaluation) {
        x_eval = read_matrix(*member(*evaluation, "X"));
        x_view = x_eval.view();
        if (const auto* y = member(*evaluation, "Y")) {
            y_eval = read_matrix(*y);
            y_view = y_eval.view();
        }
    }
    for (const auto& role_value : roles->GetArray()) {
        const std::string role = role_value.GetString();
        std::string value;
        if (role == "transform" || role == "predict" || role == "decision_function" ||
            role == "predict_proba") {
            int64_t cols = 0;
            if (role == "transform") {
                check(n4m_estimator_transform_cols(est, &cols), "n4m_estimator_transform_cols");
            } else {
                check(n4m_estimator_n_outputs(est, &cols), "n4m_estimator_n_outputs");
            }
            Matrix output{x_eval.rows, cols, std::vector<double>(static_cast<std::size_t>(x_eval.rows * cols))};
            auto output_view = output.view();
            const auto call = role == "transform"         ? n4m_estimator_transform
                              : role == "predict"         ? n4m_estimator_predict
                              : role == "decision_function" ? n4m_estimator_decision_function
                                                          : n4m_estimator_predict_proba;
            check(operator_clock.call(call, ctx, est, &x_view, &output_view),
                  "n4m_estimator_" + role, ctx);
            value = matrix_json(output.data.data(), output.rows, output.cols);
        } else if (role == "predict_labels") {
            std::vector<int64_t> labels(static_cast<std::size_t>(x_eval.rows));
            check(operator_clock.call(n4m_estimator_predict_labels, ctx, est, &x_view, labels.data(), x_eval.rows),
                  "n4m_estimator_predict_labels", ctx);
            value = array(labels.data(), x_eval.rows);
        } else if (role == "classes" || role == "selected_indices") {
            const auto call = role == "classes" ? n4m_estimator_classes : n4m_estimator_selected_indices;
            int64_t count = 0;
            check(call(est, nullptr, 0, &count), "n4m_estimator_" + role + "(count)");
            std::vector<int64_t> values(static_cast<std::size_t>(count));
            check(call(est, values.data(), count, &count), "n4m_estimator_" + role);
            value = array(values.data(), count);
        } else if (role == "fit_result") {
            // The named entries the fitted estimator published (borrowed, owned by the estimator).
            const n4m_method_result_t* result = nullptr;
            check(n4m_estimator_fit_result(est, &result), "n4m_estimator_fit_result");
            value = result_entries(result);
        } else if (role == "apply_mask") {
            std::vector<uint8_t> mask(static_cast<std::size_t>(x_eval.rows));
            check(n4m_estimator_apply_mask(ctx, est, &x_view, y_eval.data.empty() ? nullptr : &y_view,
                                           mask.data(), x_eval.rows),
                  "n4m_estimator_apply_mask", ctx);
            std::vector<int64_t> wide(mask.begin(), mask.end());
            value = array(wide.data(), x_eval.rows);
        } else {
            throw std::runtime_error("unknown role " + role);
        }
        out += (out.empty() ? "" : ",") + quote(role) + ":" + value;
    }
    return out;
}

std::string method_json(const Method& method) {
    std::ostringstream out;
    out << "{\"index\":" << method.index << ",\"kind\":" << method.info.kind
        << ",\"roles\":" << method.info.roles << ",\"capabilities\":" << method.info.capabilities
        << ",\"n_params\":" << method.info.n_params << "}";
    return out.str();
}

// ---- Operations -----------------------------------------------------------

std::string selection_pipeline(n4m_context_t* ctx, const json::Value& request,
                               const std::string& method_id, const Method& method) {
    const auto& learner = *member(request, "learner");
    const auto learner_id = member(learner, "method_id")->GetString();
    const auto selector_params = build_params(ctx, method, member(request, "params"));
    const auto learner_params = build_params(ctx, find_method(learner_id), member(learner, "params"));
    const char* methods[] = {method_id.c_str(), learner_id};
    const n4m_params_t* params[] = {selector_params.get(), learner_params.get()};
    n4m_role_pipeline_t* raw = nullptr;
    check(n4m_role_pipeline_create(ctx, 2, methods, params, &raw), "n4m_role_pipeline_create", ctx);
    std::unique_ptr<n4m_role_pipeline_t, decltype(&n4m_role_pipeline_destroy)> pipeline(
        raw, n4m_role_pipeline_destroy);

    FitData fit;
    read_fit(*member(request, "inputs"), fit);
    const auto& features_json = *member(request, "features");
    std::vector<const char*> features;
    for (const auto& feature : features_json.GetArray()) features.push_back(feature.GetString());
    check(n4m_role_pipeline_set_feature_names(ctx, pipeline.get(), features.data(), static_cast<int64_t>(features.size())),
          "n4m_role_pipeline_set_feature_names", ctx);
    check(n4m_role_pipeline_fit(ctx, pipeline.get(), &fit.inputs), "n4m_role_pipeline_fit", ctx);

    n4m_role_pipeline_step_info_v1_t step{};
    step.struct_size = sizeof(step);
    check(n4m_role_pipeline_step_info_v1(pipeline.get(), 0, &step), "n4m_role_pipeline_step_info_v1");
    size_t bytes = 0;
    check(n4m_role_pipeline_export_state_size(ctx, pipeline.get(), step.state_index, 0, &bytes),
          "n4m_role_pipeline_export_state_size", ctx);
    std::vector<unsigned char> state(bytes);
    check(n4m_role_pipeline_export_state_to_buffer(ctx, pipeline.get(), step.state_index, 0,
                                                  state.data(), state.size(), &bytes),
          "n4m_role_pipeline_export_state_to_buffer", ctx);
    n4m_estimator_t* selector_raw = nullptr;
    check(n4m_estimator_import_from_buffer(ctx, state.data(), bytes, &selector_raw),
          "n4m_estimator_import_from_buffer", ctx);
    Estimator selector(selector_raw, n4m_estimator_destroy);
    int64_t count = 0;
    check(n4m_estimator_selected_indices(selector.get(), nullptr, 0, &count),
          "n4m_estimator_selected_indices(count)");
    std::vector<int64_t> selected(static_cast<std::size_t>(count));
    check(n4m_estimator_selected_indices(selector.get(), selected.data(), count, &count),
          "n4m_estimator_selected_indices");

    auto query = read_matrix(*member(*member(request, "eval"), "X"));
    const auto query_view = query.view();
    const auto output = [&](auto width, auto apply, const char* symbol) {
        int64_t cols = 0;
        check(width(pipeline.get(), &cols), symbol);
        Matrix result{query.rows, cols, std::vector<double>(static_cast<std::size_t>(query.rows * cols))};
        auto view = result.view();
        check(apply(ctx, pipeline.get(), &query_view, &view), symbol, ctx);
        return matrix_json(result.data.data(), result.rows, result.cols);
    };
    return "\"selected_indices\":" + array(selected.data(), count)
        + ",\"transform\":" + output(n4m_role_pipeline_transform_cols, n4m_role_pipeline_transform,
                                       "n4m_role_pipeline_transform")
        + ",\"predict\":" + output(n4m_role_pipeline_n_outputs, n4m_role_pipeline_predict,
                                     "n4m_role_pipeline_predict");
}

// HDBSCAN has no estimator manifest entry: its public C function is called directly, like normalize_loss. The runner
// only marshals the matrix and the four integer arguments and cuts the caller-owned arrays at the reported lengths.
std::string hdbscan(n4m_context_t* ctx, const json::Value& request) {
    const auto* inputs = member(request, "inputs");
    const auto* params = member(request, "params");
    const auto* x_json = inputs ? member(*inputs, "X") : nullptr;
    if (x_json == nullptr || params == nullptr) throw std::runtime_error("hdbscan needs inputs.X and params");
    const auto integer = [&](const char* name) {
        const auto* value = member(*params, name);
        if (value == nullptr) throw std::runtime_error(std::string("hdbscan parameter missing: ") + name);
        return as_int(*value);
    };
    const int64_t min_cluster_size = integer("min_cluster_size");
    const int64_t min_samples = integer("min_samples");
    const int64_t selection_method = integer("selection_method");
    const int64_t allow_single_cluster = integer("allow_single_cluster");
    auto x = read_matrix(*x_json);
    auto view = x.view();
    const auto rows = static_cast<std::size_t>(x.rows);
    std::vector<int64_t> labels(rows), parent(rows), size(rows), tree_label(rows);
    std::vector<double> membership(rows), scores(rows), persistence(rows), birth(rows), death(rows), stability(rows);
    int64_t clusters = 0;
    int64_t nodes = 0;
    const auto started = std::chrono::steady_clock::now();
    check(operator_clock.call(n4m_cluster_hdbscan, ctx, &view, min_cluster_size, min_samples, static_cast<int32_t>(selection_method),
                              static_cast<int32_t>(allow_single_cluster), labels.data(), membership.data(),
                              scores.data(), &clusters, persistence.data(), &nodes, parent.data(), size.data(),
                              tree_label.data(), birth.data(), death.data(), stability.data()),
          "n4m_cluster_hdbscan", ctx);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (clusters < 0 || nodes < 0 || clusters > x.rows || nodes > x.rows) {
        throw std::runtime_error("n4m_cluster_hdbscan reported lengths outside the caller-owned arrays");
    }
    return "\"symbols\":[\"n4m_cluster_hdbscan\"],\"elapsed_ms\":" + number(ms) + ",\"outputs\":{\"labels\":" +
           array(labels.data(), x.rows) + ",\"membership\":" + array(membership.data(), x.rows) +
           ",\"outlier_scores\":" + array(scores.data(), x.rows) + ",\"n_clusters\":" + std::to_string(clusters) +
           ",\"persistence\":" + array(persistence.data(), clusters) + ",\"n_tree_nodes\":" + std::to_string(nodes) +
           ",\"tree_parent\":" + array(parent.data(), nodes) + ",\"tree_size\":" + array(size.data(), nodes) +
           ",\"tree_label\":" + array(tree_label.data(), nodes) + ",\"tree_lambda_birth\":" +
           array(birth.data(), nodes) + ",\"tree_lambda_death\":" + array(death.data(), nodes) +
           ",\"tree_stability\":" + array(stability.data(), nodes) + "}";
}

std::string handle(n4m_context_t* ctx, const json::Value& request) {
    const std::string op = member(request, "op")->GetString();
    if (op == "hdbscan") return hdbscan(ctx, request);
    if (op == "linear_stack_compress") {
        const auto matrix = [&](const char* name) {
            const auto* input = member(request, name);
            if (input == nullptr) throw std::runtime_error(std::string("missing matrix ") + name);
            return read_matrix(*input);
        };
        auto base = matrix("base_coefficients");
        auto bias = matrix("base_intercepts");
        auto meta = matrix("meta_weights");
        auto offset = matrix("meta_intercept");
        Matrix coefficients{base.rows, meta.cols, std::vector<double>(static_cast<size_t>(base.rows * meta.cols))};
        Matrix intercept{1, meta.cols, std::vector<double>(static_cast<size_t>(meta.cols))};
        auto b = base.view(), i = bias.view(), m = meta.view(), o = offset.view();
        auto c = coefficients.view(), a = intercept.view();
        const auto started = std::chrono::steady_clock::now();
        check(n4m_ensemble_linear_stack_compress(&b, &i, &m, &o, &c, &a),
              "n4m_ensemble_linear_stack_compress");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        return "\"symbols\":[\"n4m_ensemble_linear_stack_compress\"],\"elapsed_ms\":" + number(ms) +
               ",\"outputs\":{\"coefficients\":" + matrix_json(coefficients.data.data(), coefficients.rows, coefficients.cols) +
               ",\"intercept\":" + matrix_json(intercept.data.data(), intercept.rows, intercept.cols) + "}";
    }
    if (op == "normalize_loss") {
        const auto values = read_doubles(*member(request, "values"));
        const auto baselines = read_doubles(*member(request, "baselines"));
        if (values.size() != baselines.size()) throw std::runtime_error("length mismatch");
        std::vector<double> output(values.size(), std::nan(""));
        const auto started = std::chrono::steady_clock::now();
        check(operator_clock.call(n4m_component_normalize_loss_v1, values.data(), baselines.data(),
                                               static_cast<int64_t>(values.size()), output.data()),
              "n4m_component_normalize_loss_v1");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        return "\"symbols\":[\"n4m_component_normalize_loss_v1\"],\"elapsed_ms\":" + number(ms) +
               ",\"outputs\":{\"normalized\":" + array(output.data(), static_cast<int64_t>(output.size())) + "}";
    }
    const std::string method_id = member(request, "method_id")->GetString();
    const Method method = find_method(method_id);
    if (op == "find") {
        return "\"method\":" + method_json(method);
    }
    const auto started = std::chrono::steady_clock::now();
    std::string outputs;
    std::string symbols;
    if (op == "selection_pipeline") {
        outputs = selection_pipeline(ctx, request, method_id, method);
        symbols = "\"n4m_role_pipeline_fit\",\"n4m_role_pipeline_transform\",\"n4m_role_pipeline_predict\"";
    } else if (op == "procedure") {
        auto params = build_params(ctx, method, member(request, "params"));
        FitData fit;
        read_fit(*member(request, "inputs"), fit);
        const auto* repeats = member(request, "operator_repetitions");
        if (repeats != nullptr && (!operator_clock.enabled || !repeats->IsUint() || repeats->GetUint() == 0)) {
            throw std::runtime_error("Operator repetitions require an enabled clock and a positive count");
        }
        const unsigned calls = repeats == nullptr ? 1 : repeats->GetUint();
        std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)> result(
            nullptr, n4m_method_result_destroy);
        for (unsigned trial = 0; trial < calls; ++trial) {
            n4m_method_result_t* raw = nullptr;
            check(operator_clock.call(n4m_procedure_run, ctx, method.index, params.get(), &fit.inputs, &raw),
                  "n4m_procedure_run", ctx);
            result.reset(raw);
        }
        outputs = "\"result\":" + result_entries(result.get());
        symbols = "\"n4m_procedure_run\",\"n4m_method_result_entry\"";
        if (method.info.roles & N4M_ROLE_SPLITTER) {
            outputs += ",\"folds\":" + folds_json(result.get());
            symbols += ",\"n4m_method_result_get_fold\"";
        }
    } else if (op == "fit" || op == "import") {
        n4m_estimator_t* raw = nullptr;
        if (op == "fit") {
            auto params = build_params(ctx, method, member(request, "params"));
            check(n4m_estimator_create(ctx, method_id.c_str(), params.get(), &raw),
                  "n4m_estimator_create", ctx);
        } else {
            const auto bytes = read_hex(member(request, "n4me_hex")->GetString());
            check(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &raw),
                  "n4m_estimator_import_from_buffer", ctx);
        }
        Estimator est(raw, n4m_estimator_destroy);
        if (op == "fit") {
            FitData fit;
            read_fit(*member(request, "inputs"), fit);
            check(operator_clock.call(n4m_estimator_fit, ctx, est.get(), &fit.inputs), "n4m_estimator_fit", ctx);
            symbols = "\"n4m_estimator_create\",\"n4m_estimator_fit\"";
        } else {
            int32_t index = -1;
            uint64_t caps = 0;
            check(n4m_estimator_info(est.get(), &index, &caps), "n4m_estimator_info");
            if (index != method.index) {
                throw Refusal(N4M_ERR_INVALID_ARGUMENT, "n4m_estimator_info",
                              "imported state belongs to another method");
            }
            symbols = "\"n4m_estimator_import_from_buffer\"";
        }
        outputs = estimator_roles(ctx, est.get(), request);
    } else {
        throw std::runtime_error("unknown op " + op);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return "\"method\":" + method_json(method) + ",\"symbols\":[" + symbols +
           "],\"elapsed_ms\":" + number(ms) + ",\"outputs\":{" + outputs + "}";
}

std::string identity() {
    Dl_info library{};
    if (dladdr(reinterpret_cast<const void*>(&n4m_get_version_string), &library) == 0) {
        throw std::runtime_error("Cannot identify the loaded C ABI library");
    }
    return "{\"identity\":{\"library_path\":" + quote(library.dli_fname) +
           ",\"git_revision\":" + quote(n4m_get_git_revision()) +
           ",\"version\":" + quote(n4m_get_version_string()) +
           ",\"build_info\":" + quote(n4m_get_build_info()) + "}}";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::cout << identity() << std::endl;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--identity") return 0;
    n4m_context_t* raw = nullptr;
    if (n4m_context_create(&raw) != N4M_OK) return 1;
    std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> ctx(raw, n4m_context_destroy);
    if (argc == 2 && std::string(argv[1]) == "--single-thread") {
        int32_t threads = 0;
        if (n4m_context_set_num_threads(ctx.get(), 1) != N4M_OK ||
            n4m_context_get_num_threads(ctx.get(), &threads) != N4M_OK || threads != 1) {
            std::cerr << "Cannot establish a single-threaded timing context\n";
            return 1;
        }
    }
    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) continue;
        json::Document request;
        request.Parse<json::kParseFullPrecisionFlag | json::kParseNanAndInfFlag>(line.c_str());
        std::string id = "null";
        std::string body;
        if (!request.HasParseError() && request.IsObject() && request.HasMember("id") &&
            request["id"].IsString()) {
            id = quote(request["id"].GetString());
        }
        operator_clock = {};
        try {
            if (request.HasParseError()) throw std::runtime_error("invalid JSON request");
            const auto* timed = member(request, "operator_clock");
            operator_clock = {timed != nullptr && timed->IsTrue()};
            n4m_context_clear_error(ctx.get());
            body = "\"status\":\"ok\"," + handle(ctx.get(), request);
        } catch (const Refusal& refusal) {
            body = "\"status\":\"refused\",\"abi_status\":" + std::to_string(refusal.status) +
                   ",\"operation\":" + quote(refusal.operation) + ",\"message\":" + quote(refusal.what());
        } catch (const std::exception& error) {
            body = "\"status\":\"error\",\"message\":" + quote(error.what());
        }
        if (operator_clock.enabled && operator_clock.calls != 0) {
            body += ",\"operator_ms\":" + number(operator_clock.milliseconds());
            body += ",\"operator_calls\":" + std::to_string(operator_clock.calls);
        }
        std::cout << "{\"id\":" << id << "," << body << "}" << std::endl;
    }
    return 0;
}
