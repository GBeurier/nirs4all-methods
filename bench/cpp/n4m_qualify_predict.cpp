// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Native C ABI endpoint for the holdout qualification scenarios.
#include <n4m/n4m.h>
#include <n4m/estimators/multiblock.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
n4m_matrix_view_t read_matrix(std::vector<double>& storage, int64_t rows, int64_t cols,
                              int64_t padding) {
    storage.resize(static_cast<size_t>(rows * (cols + padding)));
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            if (!(std::cin >> storage[static_cast<size_t>(row * (cols + padding) + col)])) {
                throw std::runtime_error("incomplete matrix input");
            }
        }
    }
    return {storage.data(), rows, cols, cols + padding, 1, N4M_DTYPE_F64, 0};
}
}  // namespace

int main() {
    try {
        std::string method;
        int64_t n{}, p{}, q{}, n_eval{}, padding{};
        int32_t components{}, measurements{};
        if (!(std::cin >> method >> n >> p >> q >> n_eval >> padding >> components >> measurements) ||
            n <= 0 || p <= 0 || q <= 0 || n_eval <= 0 ||
            padding < 0 || measurements < 1) {
            throw std::runtime_error("invalid scenario header");
        }
        const bool standardized = method == "mb_pls_standardized_simpls";
        const bool mb_pls = standardized || method == "mb_pls";
        if (!mb_pls && method != "pls" && method != "pcr" && method != "aom_ridge") {
            throw std::runtime_error("unknown method");
        }
        std::vector<int64_t> block_sizes;
        if (mb_pls) {
            int64_t blocks{};
            if (!(std::cin >> blocks) || blocks < 1 || blocks > p) {
                throw std::runtime_error("invalid MB-PLS block count");
            }
            int64_t remaining = p;
            for (int64_t block = 0; block < blocks; ++block) {
                int64_t width{};
                if (!(std::cin >> width) || width < 1 || width > remaining) {
                    throw std::runtime_error("invalid MB-PLS block width");
                }
                block_sizes.push_back(width);
                remaining -= width;
            }
            if (remaining != 0) throw std::runtime_error("MB-PLS block widths do not cover X");
        }
        std::vector<double> x_bytes, y_bytes, eval_bytes;
        const auto x = read_matrix(x_bytes, n, p, padding);
        const auto y = read_matrix(y_bytes, n, q, padding);
        const auto eval = read_matrix(eval_bytes, n_eval, p, padding);
        std::vector<double> predictions(static_cast<size_t>(n_eval * q));
        n4m_matrix_view_t out{predictions.data(), n_eval, q, q, 1, N4M_DTYPE_F64, 0};

        n4m_context_t* raw_ctx = nullptr;
        n4m_config_t* raw_cfg = nullptr;
        if (n4m_context_create(&raw_ctx) != N4M_OK) {
            throw std::runtime_error("context allocation failed");
        }
        const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> ctx(
            raw_ctx, n4m_context_destroy);
        const auto check = [raw_ctx](n4m_status_t status, const char* operation) {
            if (status != N4M_OK) {
                throw std::runtime_error(std::string{"STATUS "} + std::to_string(status) + " " +
                                         operation + " " + n4m_context_last_error(raw_ctx));
            }
        };
        check(n4m_config_create(&raw_cfg), "create");
        const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> cfg(
            raw_cfg, n4m_config_destroy);
        const char* requested_threads = std::getenv("N4M_QUALIFICATION_THREADS");
        const int threads_requested = requested_threads ? std::stoi(requested_threads) : 1;
        if (threads_requested < 1) throw std::runtime_error("invalid qualification thread count");
        check(n4m_context_set_num_threads(raw_ctx, threads_requested), "threads");
        constexpr char kAomMethod[] = "aom_pop.calibration";
        std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>
            aom_params(nullptr, n4m_params_destroy);
        if (method == "aom_ridge") {
            int32_t method_index = 0;
            n4m_params_t* raw_params = nullptr;
            const double alphas[] = {0.01, 0.1, 1.0};
            check(n4m_method_find(kAomMethod, &method_index), "method_find");
            check(n4m_params_create(raw_ctx, method_index, &raw_params), "params_create");
            aom_params.reset(raw_params);
            check(n4m_params_set_enum(raw_params, "head", "ridge"), "head");
            check(n4m_params_set_double_array(raw_params, "alphas", alphas, 3), "alphas");
        } else {
            check(n4m_config_set_algorithm(raw_cfg, (method == "pls" || mb_pls) ? N4M_ALGO_PLS_REGRESSION
                                                                   : N4M_ALGO_PCR), "algorithm");
            const auto solver = method == "mb_pls" ? N4M_SOLVER_NIPALS
                : (method == "pls" || standardized) ? N4M_SOLVER_SIMPLS : N4M_SOLVER_SVD;
            check(n4m_config_set_solver(raw_cfg, solver), "solver");
            check(n4m_config_set_deflation(raw_cfg, N4M_DEFLATION_REGRESSION), "deflation");
            check(n4m_config_set_n_components(raw_cfg, components), "components");
            check(n4m_config_set_center_x(raw_cfg, 1), "center_x");
            check(n4m_config_set_center_y(raw_cfg, 1), "center_y");
            check(n4m_config_set_scale_x(raw_cfg, standardized ? 1 : 0), "scale_x");
            check(n4m_config_set_scale_y(raw_cfg, 0), "scale_y");
        }

        int32_t threads = 0;
        check(n4m_context_get_num_threads(raw_ctx, &threads), "threads");
        std::string build_info = n4m_get_build_info();
        std::replace(build_info.begin(), build_info.end(), '\n', ' ');
        std::cout << n4m_get_version_string() << '\n' << n4m_get_git_revision() << '\n'
                  << build_info << '\n';
#if defined(_MSC_FULL_VER)
        std::cout << "MSVC " << _MSC_FULL_VER << '\n';
#else
        std::cout << __VERSION__ << '\n';
#endif
        std::cout << threads << '\n' << std::setprecision(17);
        for (int32_t run = 0; run <= measurements; ++run) {
            n4m_model_t* raw_model = nullptr;
            std::unique_ptr<n4m_model_t, decltype(&n4m_model_destroy)> model(nullptr,
                                                                          n4m_model_destroy);
            std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> estimator(
                nullptr, n4m_estimator_destroy);
            const auto start = std::chrono::steady_clock::now();
            if (aom_params) {
                n4m_estimator_t* raw_estimator = nullptr;
                check(n4m_estimator_create(raw_ctx, kAomMethod, aom_params.get(), &raw_estimator),
                      "create");
                estimator.reset(raw_estimator);
                n4m_fit_inputs_v1_t input{};
                input.struct_size = sizeof(input);
                input.X = &x;
                input.Y = &y;
                check(n4m_estimator_fit(raw_ctx, raw_estimator, &input), "fit");
                check(n4m_estimator_predict(raw_ctx, raw_estimator, &eval, &out), "predict");
            } else if (mb_pls) {
                n4m_method_result_t* raw_result = nullptr;
                check(n4m_estimators_mb_pls_fit(raw_ctx, raw_cfg, &x, &y, block_sizes.data(),
                                               static_cast<int64_t>(block_sizes.size()),
                                               &raw_result), "MB-PLS fit");
                const std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
                    result(raw_result, n4m_method_result_destroy);
                check(n4m_model_from_method_result(raw_ctx, result.get(), &raw_model),
                      "promote MB-PLS affine predictor");
                model.reset(raw_model);
                check(n4m_model_predict(raw_ctx, raw_model, &eval, &out), "predict");
            } else {
                check(n4m_model_fit(raw_ctx, raw_cfg, &x, &y, &raw_model), "fit");
                model.reset(raw_model);
                check(n4m_model_predict(raw_ctx, raw_model, &eval, &out), "predict");
            }
            const std::chrono::duration<double, std::milli> elapsed =
                std::chrono::steady_clock::now() - start;
            std::cout << elapsed.count() << (run == measurements ? '\n' : ' ');
        }
        for (double value : predictions) {
            std::cout << value << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
