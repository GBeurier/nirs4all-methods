// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <algorithm>
#include <fstream>
#define N4M_STACK_ROLE_FIT_LIBRARY
#include "../../../../cpp/cli/qualify_stack_role_fit.cpp"
extern "C" {
#include "bridge.h"
}

static n4m_matrix_view_t matrix_view(StackMatrix input) {
    n4m_matrix_view_t view{};
    check(n4m_matrix_view_init_rowmajor(&view, const_cast<double*>(input.data),
          input.rows, input.columns, N4M_DTYPE_F64), "matrix");
    return view;
}

static int host_callback(void* user, int operation, const unsigned char* text, size_t text_size,
                         StackMatrix x, StackMatrix y, StackMatrix q, double* output, size_t count) {
    auto* ctx = static_cast<n4m_context_t*>(user);
    try {
        const auto train = matrix_view(x);
        n4m_fit_inputs_v1_t inputs{};
        inputs.struct_size = sizeof(inputs);
        inputs.X = &train;
        if (operation == 1) {
            int32_t method = 0;
            check(n4m_method_find("aom_pop.linear_ridge_grid", &method), "ridge grid");
            n4m_method_result_t* raw = nullptr;
            check(n4m_procedure_run(ctx, method, nullptr, &inputs, &raw), "ridge grid", ctx);
            std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
                result(raw, n4m_method_result_destroy);
            const double* values = nullptr;
            int64_t rows = 0, cols = 0;
            check(n4m_method_result_get_double_matrix(raw, "alphas", &values, &rows, &cols), "alpha grid");
            if (size_t(rows * cols) != count) throw std::runtime_error("Invalid grid shape");
            std::copy_n(values, count, output);
            return 0;
        }
        json::Document steps;
        steps.Parse<json::kParseFullPrecisionFlag>(reinterpret_cast<const char*>(text), text_size);
        if (steps.HasParseError() || !steps.IsArray()) throw std::runtime_error("Invalid rule steps");
        const auto responses = matrix_view(y);
        const auto query = matrix_view(q);
        inputs.Y = &responses;
        std::vector<const char*> methods;
        std::vector<Params> owned;
        std::vector<const n4m_params_t*> params;
        for (const auto& step : steps.GetArray()) {
            methods.push_back(field(step, "method_id").GetString());
            owned.push_back(configure(ctx, methods.back(), field(step, "params")));
            params.push_back(owned.back().get());
        }
        n4m_role_pipeline_t* raw = nullptr;
        check(n4m_role_pipeline_create(ctx, static_cast<int32_t>(methods.size()), methods.data(),
                                       params.data(), &raw), "role create", ctx);
        std::unique_ptr<n4m_role_pipeline_t, decltype(&n4m_role_pipeline_destroy)>
            pipeline(raw, n4m_role_pipeline_destroy);
        check(n4m_role_pipeline_fit(ctx, raw, &inputs), "role fit", ctx);
        int64_t width = 0;
        check(n4m_role_pipeline_n_outputs(raw, &width), "prediction width");
        if (size_t(width) != y.columns || q.rows * y.columns != count) throw std::runtime_error("Invalid prediction shape");
        auto target = matrix_view({output, q.rows, y.columns});
        check(n4m_role_pipeline_predict(ctx, raw, &query, &target), "role predict", ctx);
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream input(argv[1]);
    std::string recipe((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    n4m_context_t* raw = nullptr;
    if (!input || n4m_context_create(&raw) != N4M_OK) return 1;
    std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> ctx(raw, n4m_context_destroy);
    auto result = n4a_stack_run(reinterpret_cast<const unsigned char*>(recipe.data()), recipe.size(),
                                host_callback, raw, 1);
    std::cout.write(reinterpret_cast<const char*>(result.bytes), result.length);
    n4a_stack_reply_free(result);
    return 0;
}
