// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include <algorithm>
#include <array>
#include <memory>
#include <new>

#include "core/common/context.hpp"
#include "core/preprocessing/scatter/vsn.hpp"
#include "n4m/estimator.h"
#include "n4m/transform/scatter.h"

struct n4m_pp_vsn_v2_handle_t {
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> estimator{
        nullptr, n4m_estimator_destroy};
};

namespace {

constexpr char kMethod[] = "preprocessing.scatter.vsn";
constexpr std::array kCorrection{"auto", "weighted_snv", "weighted_emsc", "weighted_detrend_snv"};
constexpr std::array kConsensusThreshold{"strict", "inclusive"};
constexpr std::array kEmptyConsensus{"refuse", "all_variables"};
constexpr std::array kPolynomialCorrection{"weighted_emsc", "weighted_detrend_snv"};

n4m_status_t
create_with_config(n4m_context_t* ctx, n4m_estimator_t** out, const n4m_vsn_config_v2_t* c) {
    if (!c)
        return n4m_estimator_create(ctx, kMethod, nullptr, out);
    if (c->struct_size < sizeof(*c) || c->correction < 0
        || c->correction >= static_cast<int>(kCorrection.size())
        || c->consensus_threshold < 0
        || c->consensus_threshold >= static_cast<int>(kConsensusThreshold.size())
        || c->empty_consensus < 0
        || c->empty_consensus >= static_cast<int>(kEmptyConsensus.size())
        || c->polynomial_correction < 0
        || c->polynomial_correction >= static_cast<int>(kPolynomialCorrection.size())
        || c->seed < 0 || c->n_reference < 0
        || (c->n_reference > 0 && !c->reference))
        return N4M_ERR_INVALID_ARGUMENT;

    n4m::core::VsnConfig config{c->n_parameters,
                                c->n_pairs,
                                c->n_iterations,
                                c->tolerance,
                                c->weight_power,
                                c->correction,
                                c->consensus_threshold,
                                c->empty_consensus,
                                c->polynomial_correction,
                                static_cast<std::uint64_t>(c->seed),
                                {}};
    if (c->n_reference > 0)
        config.reference.assign(c->reference, c->reference + c->n_reference);
    auto st = n4m::core::validate_vsn_config(config);
    if (st != N4M_OK)
        return st;

    int32_t index = 0;
    st = n4m_method_find(kMethod, &index);
    if (st != N4M_OK)
        return st;
    n4m_params_t* raw = nullptr;
    st = n4m_params_create(ctx, index, &raw);
    if (st != N4M_OK)
        return st;
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw, n4m_params_destroy);
    if ((st = n4m_params_set_int(raw, "n_parameters", c->n_parameters)) != N4M_OK
        || (st = n4m_params_set_int(raw, "n_pairs", c->n_pairs)) != N4M_OK
        || (st = n4m_params_set_int(raw, "n_iterations", c->n_iterations)) != N4M_OK
        || (st = n4m_params_set_double(raw, "tolerance", c->tolerance)) != N4M_OK
        || (st = n4m_params_set_double(raw, "weight_power", c->weight_power)) != N4M_OK
        || (st = n4m_params_set_enum(
                raw, "correction", kCorrection[static_cast<std::size_t>(c->correction)]))
               != N4M_OK
        || (st = n4m_params_set_enum(
                raw, "consensus_threshold", kConsensusThreshold[static_cast<std::size_t>(c->consensus_threshold)]))
               != N4M_OK
        || (st = n4m_params_set_enum(
                raw, "empty_consensus", kEmptyConsensus[static_cast<std::size_t>(c->empty_consensus)]))
               != N4M_OK
        || (st = n4m_params_set_enum(
                raw, "polynomial_correction", kPolynomialCorrection[static_cast<std::size_t>(c->polynomial_correction)]))
               != N4M_OK
        || (st = n4m_params_set_int(raw, "seed", c->seed)) != N4M_OK
        || (c->n_reference > 0
            && (st = n4m_params_set_double_array(raw, "reference", c->reference, c->n_reference))
                   != N4M_OK)) {
        return st;
    }
    return n4m_estimator_create(ctx, kMethod, raw, out);
}

double scalar(const n4m_method_result_t* result, const char* name) {
    double value = 0;
    n4m_method_result_get_scalar(result, name, &value);
    return value;
}

}  // namespace

extern "C" {

n4m_status_t n4m_transform_vsn_create_v2(n4m_context_t* ctx,
                                         n4m_pp_vsn_v2_handle_t** out,
                                         const n4m_vsn_config_v2_t* config) {
    if (!out)
        return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    if (ctx)
        ctx->clear_error();
    try {
        auto handle = std::make_unique<n4m_pp_vsn_v2_handle_t>();
        n4m_estimator_t* estimator = nullptr;
        const auto st = create_with_config(ctx, &estimator, config);
        if (st != N4M_OK) {
            if (ctx && !*ctx->last_error())
                ctx->set_error("invalid VSN configuration");
            return st;
        }
        handle->estimator.reset(estimator);
        *out = handle.release();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        if (ctx)
            ctx->set_error("out of memory");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        if (ctx)
            ctx->set_error("could not create VSN estimator");
        return N4M_ERR_INTERNAL;
    }
}

void n4m_transform_vsn_destroy_v2(n4m_pp_vsn_v2_handle_t* handle) {
    delete handle;
}

n4m_status_t n4m_transform_vsn_fit_v2(n4m_context_t* ctx,
                                      n4m_pp_vsn_v2_handle_t* handle,
                                      const n4m_fit_inputs_v1_t* inputs) {
    return n4m_estimator_fit(ctx, handle ? handle->estimator.get() : nullptr, inputs);
}

n4m_status_t n4m_transform_vsn_transform_v2(n4m_context_t* ctx,
                                            const n4m_pp_vsn_v2_handle_t* handle,
                                            n4m_matrix_view_t X,
                                            n4m_matrix_view_t out) {
    return n4m_estimator_transform(ctx, handle ? handle->estimator.get() : nullptr, &X, &out);
}

n4m_status_t n4m_transform_vsn_is_fitted_v2(const n4m_pp_vsn_v2_handle_t* handle, int32_t* out) {
    return n4m_estimator_is_fitted(handle ? handle->estimator.get() : nullptr, out);
}

n4m_status_t n4m_transform_vsn_get_weights_v2(const n4m_pp_vsn_v2_handle_t* handle,
                                              double* raw,
                                              double* effective,
                                              int64_t capacity) {
    if (!handle || (!raw && !effective))
        return N4M_ERR_NULL_POINTER;
    const n4m_method_result_t* result = nullptr;
    auto st = n4m_estimator_fit_result(handle->estimator.get(), &result);
    if (st != N4M_OK)
        return st;
    const double* raw_data = nullptr;
    const double* effective_data = nullptr;
    int64_t rows = 0, cols = 0;
    st = n4m_method_result_get_double_matrix(result, "raw_weights", &raw_data, &rows, &cols);
    if (st != N4M_OK)
        return st;
    st = n4m_method_result_get_double_matrix(
        result, "effective_weights", &effective_data, &rows, &cols);
    if (st != N4M_OK)
        return st;
    if (capacity < cols)
        return N4M_ERR_SHAPE_MISMATCH;
    if (raw)
        std::copy_n(raw_data, cols, raw);
    if (effective)
        std::copy_n(effective_data, cols, effective);
    return N4M_OK;
}

n4m_status_t n4m_transform_vsn_get_fitted_params_v2(const n4m_pp_vsn_v2_handle_t* handle,
                                                    n4m_vsn_fitted_params_v2_t* out) {
    if (!handle || !out)
        return N4M_ERR_NULL_POINTER;
    if (out->struct_size < sizeof(*out))
        return N4M_ERR_INVALID_ARGUMENT;
    const n4m_method_result_t* result = nullptr;
    auto st = n4m_estimator_fit_result(handle->estimator.get(), &result);
    if (st != N4M_OK)
        return st;
    int64_t cols = 0;
    st = n4m_estimator_transform_cols(handle->estimator.get(), &cols);
    if (st != N4M_OK)
        return st;
    *out = {out->struct_size,
            static_cast<int32_t>(scalar(result, "n_parameters")),
            static_cast<int32_t>(scalar(result, "n_pairs")),
            static_cast<int32_t>(scalar(result, "n_iterations")),
            scalar(result, "tolerance"),
            scalar(result, "weight_power"),
            static_cast<int32_t>(scalar(result, "correction")),
            static_cast<int32_t>(scalar(result, "consensus_threshold")),
            static_cast<int32_t>(scalar(result, "empty_consensus")),
            static_cast<int32_t>(scalar(result, "polynomial_correction")),
            cols};
    return N4M_OK;
}

}  // extern "C"
