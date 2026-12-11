// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <n4m/estimator.h>

#include "cereal/external/rapidjson/document.h"
#include "cereal/external/rapidjson/stringbuffer.h"
#include "cereal/external/rapidjson/writer.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace json = CEREAL_RAPIDJSON_NAMESPACE;

void check(n4m_status_t status, const char* operation, const n4m_context_t* ctx = nullptr) {
    if (status == N4M_OK) return;
    const char* detail = ctx ? n4m_context_last_error(ctx) : nullptr;
    throw std::runtime_error(std::string(operation) + " (status " +
                             std::to_string(status) + ")" +
                             (detail && *detail ? std::string(": ") + detail : ""));
}

const json::Value& field(const json::Value& object, const char* key) {
    if (!object.IsObject() || !object.HasMember(key)) throw std::runtime_error(key);
    return object[key];
}

struct Matrix {
    int64_t rows;
    int64_t cols;
    std::vector<double> data;

    n4m_matrix_view_t view() {
        n4m_matrix_view_t result{};
        check(n4m_matrix_view_init_rowmajor(&result, data.data(), rows, cols, N4M_DTYPE_F64),
              "matrix view");
        return result;
    }
};

double number(const json::Value& value) {
    if (!value.IsNumber()) throw std::runtime_error("expected a number");
    return value.GetDouble();
}

Matrix matrix(const json::Value& value, bool allow_vector = false) {
    if (!value.IsArray() || value.Empty()) throw std::runtime_error("expected a nonempty matrix");
    const bool vector = allow_vector && !value[0u].IsArray();
    const auto cols = vector ? 1u : (value[0u].IsArray() ? value[0u].Size() : 0u);
    if (!cols) throw std::runtime_error("expected nonempty rows");
    Matrix result{value.Size(), cols, {}};
    for (const auto& row : value.GetArray()) {
        if (vector) {
            result.data.push_back(number(row));
        } else {
            if (!row.IsArray() || row.Size() != cols) throw std::runtime_error("ragged matrix");
            for (const auto& entry : row.GetArray()) result.data.push_back(number(entry));
        }
    }
    return result;
}

void set_parameter(n4m_params_t* params, const n4m_param_info_v1_t& info,
                   const json::Value& value) {
    const char* name = info.name;
    switch (info.type) {
    case N4M_METHOD_PARAM_INT:
        if (value.IsInt64()) return check(n4m_params_set_int(params, name, value.GetInt64()), name);
        break;
    case N4M_METHOD_PARAM_DOUBLE:
        return check(n4m_params_set_double(params, name, number(value)), name);
    case N4M_METHOD_PARAM_BOOL:
        if (value.IsBool()) return check(n4m_params_set_bool(params, name, value.GetBool()), name);
        break;
    case N4M_METHOD_PARAM_ENUM:
        if (value.IsString()) return check(n4m_params_set_enum(params, name, value.GetString()), name);
        break;
    case N4M_METHOD_PARAM_INT_ARRAY:
        if (value.IsArray()) {
            std::vector<int64_t> entries;
            for (const auto& item : value.GetArray()) {
                if (!item.IsInt64()) throw std::runtime_error(name);
                entries.push_back(item.GetInt64());
            }
            return check(n4m_params_set_int_array(params, name, entries.data(),
                                                  static_cast<int64_t>(entries.size())), name);
        }
        break;
    case N4M_METHOD_PARAM_DOUBLE_ARRAY:
        if (value.IsArray()) {
            std::vector<double> entries;
            for (const auto& item : value.GetArray()) entries.push_back(number(item));
            return check(n4m_params_set_double_array(params, name, entries.data(),
                                                     static_cast<int64_t>(entries.size())), name);
        }
        break;
    }
    throw std::runtime_error(std::string("invalid parameter ") + name);
}

using Params = std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>;

Params configure(n4m_context_t* ctx, const char* method, const json::Value& values) {
    if (!values.IsObject()) throw std::runtime_error("expected a parameter object");
    int32_t index;
    check(n4m_method_find(method, &index), method);
    n4m_method_info_v1_t method_info{};
    method_info.struct_size = sizeof(method_info);
    check(n4m_method_info_v1(index, &method_info), method);
    n4m_params_t* raw = nullptr;
    check(n4m_params_create(ctx, index, &raw), method, ctx);
    Params params(raw, n4m_params_destroy);
    auto remaining = values.MemberCount();
    for (int32_t i = 0; i < method_info.n_params; ++i) {
        n4m_param_info_v1_t info{};
        info.struct_size = sizeof(info);
        check(n4m_method_param_info_v1(index, i, &info), method);
        if (values.HasMember(info.name)) {
            set_parameter(params.get(), info, values[info.name]);
            --remaining;
        }
    }
    if (remaining) throw std::runtime_error(std::string("unknown parameter for ") + method);
    return params;
}

Matrix fit(n4m_context_t* ctx, const json::Document& request) {
    const auto& steps = field(request, "steps");
    if (!steps.IsArray()) throw std::runtime_error("expected role recipe");
    std::vector<const char*> methods;
    std::vector<Params> owned_params;
    std::vector<const n4m_params_t*> params;
    for (const auto& step : steps.GetArray()) {
        const auto& method = field(step, "method_id");
        if (!method.IsString()) throw std::runtime_error("expected method ID");
        methods.push_back(method.GetString());
        owned_params.push_back(configure(ctx, methods.back(), field(step, "params")));
        params.push_back(owned_params.back().get());
    }
    n4m_role_pipeline_t* raw = nullptr;
    check(n4m_role_pipeline_create(ctx, static_cast<int32_t>(methods.size()), methods.data(),
                                   params.data(), &raw), "role create", ctx);
    std::unique_ptr<n4m_role_pipeline_t, decltype(&n4m_role_pipeline_destroy)>
        pipeline(raw, n4m_role_pipeline_destroy);
    auto x = matrix(field(request, "x"));
    auto y = matrix(field(request, "y"), true);
    auto query = matrix(field(request, "query"));
    const auto x_view = x.view();
    const auto y_view = y.view();
    const auto query_view = query.view();
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &x_view;
    inputs.Y = &y_view;
    check(n4m_role_pipeline_fit(ctx, pipeline.get(), &inputs), "role fit", ctx);
    int64_t width = 0;
    check(n4m_role_pipeline_n_outputs(pipeline.get(), &width), "prediction width");
    Matrix result{query.rows, width,
                  std::vector<double>(static_cast<size_t>(query.rows * width))};
    auto output = result.view();
    check(n4m_role_pipeline_predict(ctx, pipeline.get(), &query_view, &output), "role predict", ctx);
    return result;
}
}  // namespace

#ifndef N4M_STACK_ROLE_FIT_LIBRARY
int main() {
    n4m_context_t* raw = nullptr;
    if (n4m_context_create(&raw) != N4M_OK) return 1;
    std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> ctx(raw, n4m_context_destroy);
    for (std::string line; std::getline(std::cin, line);) {
        json::StringBuffer buffer;
        json::Writer<json::StringBuffer> response(buffer);
        response.StartObject();
        try {
            json::Document request;
            request.Parse<json::kParseFullPrecisionFlag>(line.c_str());
            if (request.HasParseError()) throw std::runtime_error("invalid JSON fit request");
            const auto result = fit(ctx.get(), request);
            response.Key("prediction");
            response.StartArray();
            auto entry = result.data.begin();
            for (int64_t row = 0; row < result.rows; ++row) {
                response.StartArray();
                for (int64_t col = 0; col < result.cols; ++col) response.Double(*entry++);
                response.EndArray();
            }
            response.EndArray();
        } catch (const std::exception& error) {
            response.Key("error");
            response.String(error.what());
        }
        response.EndObject();
        std::cout << buffer.GetString() << std::endl;
    }
}

#endif
