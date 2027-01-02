// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// C ABI of the generic estimator surface (n4m/estimator.h).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

#include "core/common/context.hpp"
#include "core/estimator/intrinsic_importance.hpp"
#include "core/estimator/spec.hpp"
#include "core/method_result.hpp"
#include "n4m/estimator.h"

using n4m::estimator::check_input_view;
using n4m::estimator::FitInputs;
using n4m::estimator::MethodSpec;
using n4m::estimator::Params;
using n4m::estimator::set_error;
using n4m::estimator::set_error_named;

namespace {

constexpr const char* kInputNames[N4M_FIT_INPUT_COUNT] = {
    "y",    "labels",        "sample_weight", "groups",  "feature_groups",
    "blocks", "axis", "target_domain", "fold_ids", "external_parameter", "draws"};

template <typename Fn>
n4m_status_t guarded(n4m_context_t* ctx, Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (const n4m::estimator::IntegerNarrowingError& e) {
        set_error(ctx, e.what());
        return N4M_ERR_INVALID_ARGUMENT;
    } catch (const std::invalid_argument& e) {
        set_error(ctx, e.what());
        return N4M_ERR_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_error(ctx, e.what());
        return N4M_ERR_INTERNAL;
    } catch (...) {
        set_error(ctx, "internal error");
        return N4M_ERR_INTERNAL;
    }
}

// Descriptor output rules: caller sets struct_size; the library writes the
// common prefix and zeroes it on error.
template <typename T>
n4m_status_t write_descriptor(T* out, std::size_t min_size, const T& value) noexcept {
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    const std::size_t caller = out->struct_size;
    const std::size_t n = std::min(caller, sizeof(T));
    if (caller < min_size) {
        std::memset(out, 0, std::min(caller, sizeof(T)));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::memcpy(out, &value, n);
    out->struct_size = static_cast<std::uint32_t>(caller);
    return N4M_OK;
}

n4m_status_t copy_array(const std::int64_t* src, std::int64_t n, std::int64_t* out,
                        std::int64_t capacity, std::int64_t* out_count) noexcept {
    if (out_count == nullptr) return N4M_ERR_NULL_POINTER;
    *out_count = n;
    if (out == nullptr && capacity == 0) return N4M_OK;
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    if (capacity < n) return N4M_ERR_INVALID_ARGUMENT;
    if (n > 0) std::copy_n(src, n, out);
    return N4M_OK;
}

n4m_status_t copy_array(const double* src, std::int64_t n, double* out, std::int64_t capacity,
                        std::int64_t* out_count) noexcept {
    if (out_count == nullptr) return N4M_ERR_NULL_POINTER;
    *out_count = n;
    if (out == nullptr && capacity == 0) return N4M_OK;
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    if (capacity < n) return N4M_ERR_INVALID_ARGUMENT;
    std::copy(src, src + n, out);
    return N4M_OK;
}

// Normalizes the caller's inputs and checks them against the manifest.
n4m_status_t normalize_inputs(n4m_context_t* ctx, const Params& params,
                              const n4m_fit_inputs_v1_t* raw, FitInputs& in, bool query = false) {
    const MethodSpec& spec = params.spec();
    if (raw == nullptr) {
        set_error(ctx, "fit inputs are NULL");
        return N4M_ERR_NULL_POINTER;
    }
    constexpr std::size_t kMin = offsetof(n4m_fit_inputs_v1_t, X) + sizeof(void*);
    if (raw->struct_size < kMin) {
        set_error(ctx, "n4m_fit_inputs_v1_t.struct_size is too small");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_fit_inputs_v1_t v{};
    std::memcpy(&v, raw, std::min<std::size_t>(raw->struct_size, sizeof(v)));
    if (raw->struct_size < offsetof(n4m_fit_inputs_v1_t, n_named) + sizeof(v.n_named)) {
        v.named = nullptr;
        v.n_named = 0;
    }
    if (v.n_named < 0 || (v.n_named && !v.named)) {
        set_error(ctx, "invalid named input array");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < v.n_named; ++i) {
        const auto& item = v.named[i];
        if (item.struct_size < sizeof(item) || !item.name || !*item.name) {
            set_error(ctx, "invalid named input descriptor");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (!spec.named_inputs) {
            set_error_named(ctx, "unused named input", item.name);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto* x = item.matrix;
        if (!x || item.kind < N4M_NAMED_FACTOR || item.kind > N4M_NAMED_PRECISION ||
            x->rows <= 0 || x->cols <= 0 || n4m_matrix_view_validate(x) != N4M_OK ||
            x->dtype != (item.kind == N4M_NAMED_FACTOR ? N4M_DTYPE_I64 : N4M_DTYPE_F64) ||
            item.n_row_ids < 0 || item.n_column_ids < 0 ||
            (item.n_row_ids && !item.row_ids) || (item.n_column_ids && !item.column_ids) ||
            (item.n_column_ids && item.n_column_ids != x->cols) ||
            (item.kind == N4M_NAMED_PRECISION ? x->cols != 3 || !item.n_row_ids
             : item.kind != N4M_NAMED_FACTOR && item.n_row_ids && item.n_row_ids != x->rows)) {
            set_error_named(ctx, "invalid named matrix or ids", item.name);
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    if (!spec.x_required && v.X) {
        set_error(ctx, "X is unused for this method");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (spec.x_required && v.X == nullptr) {
        set_error(ctx, "fit input 'X' is required");
        return N4M_ERR_NULL_POINTER;
    }
    // Every matrix is validated before any adapter reads it (estimators and
    // the procedures sharing their adapters).
    n4m_status_t st = v.X ? check_input_view(ctx, v.X, "X") : N4M_OK;
    if (st == N4M_OK && v.Y != nullptr) st = check_input_view(ctx, v.Y, "y");
    if (st == N4M_OK && v.X_target != nullptr) {
        st = check_input_view(ctx, v.X_target, "target_domain");
    }
    if (st != N4M_OK) return st;
    in = FitInputs{};
    in.named = v.named;
    in.n_named = v.n_named;
    in.X = v.X;
    in.Y = v.Y;
    in.labels = v.labels;
    in.n_labels = v.labels != nullptr ? v.n_labels : 0;
    in.sample_weight = v.sample_weight;
    in.n_sample_weight = v.sample_weight != nullptr ? v.n_sample_weight : 0;
    in.groups = v.groups;
    in.n_groups = v.groups != nullptr ? v.n_groups : 0;
    in.feature_groups = v.feature_groups;
    in.n_feature_groups = v.feature_groups != nullptr ? v.n_feature_groups : 0;
    in.block_sizes = v.block_sizes;
    in.n_blocks = v.block_sizes != nullptr ? v.n_blocks : 0;
    in.axis = v.axis;
    in.n_axis = v.axis != nullptr ? v.n_axis : 0;
    in.X_target = v.X_target;
    in.fold_ids = v.fold_ids;
    in.n_fold_ids = v.fold_ids != nullptr ? v.n_fold_ids : 0;
    in.external_parameter = v.external_parameter;
    in.n_external_parameter = v.external_parameter != nullptr ? v.n_external_parameter : 0;
    in.draw_lengths = v.draw_lengths;
    in.n_draw_calls = v.draw_lengths != nullptr ? v.n_draw_calls : 0;
    in.draws = v.draw_lengths != nullptr ? v.draws : nullptr;
    in.n_draws = v.draw_lengths != nullptr ? v.n_draws : 0;

    const bool present[N4M_FIT_INPUT_COUNT] = {
        in.Y != nullptr,          in.labels != nullptr,         in.sample_weight != nullptr,
        in.groups != nullptr,     in.feature_groups != nullptr, in.block_sizes != nullptr,
        in.axis != nullptr,       in.X_target != nullptr,       in.fold_ids != nullptr,
        in.external_parameter != nullptr, in.draw_lengths != nullptr};
    for (int k = 0; k < N4M_FIT_INPUT_COUNT; ++k) {
        if (!query && !present[k] && params.input_required(k)) {
            set_error_named(ctx, "missing required fit input", kInputNames[k]);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if ((query || spec.inputs[k] == N4M_INPUT_NONE) && present[k]) {
            set_error_named(ctx, "fit input is not used by this method", kInputNames[k]);
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    if (query && !in.X) return N4M_OK;
    const std::int64_t rows = in.X ? in.X->rows : (in.Y ? in.Y->rows : in.n_sample_weight);
    const std::int64_t cols = in.X ? in.X->cols : 1;
    auto fail = [&](const char* name) {
        set_error_named(ctx, "fit input has an incompatible length", name);
        return N4M_ERR_SHAPE_MISMATCH;
    };
    if ((in.X || in.Y) && (rows <= 0 || cols <= 0)) return fail("X");
    // One target row per row of X: a target is never broadcast or reshaped.
    if (in.Y != nullptr && (in.Y->rows != rows || in.Y->cols <= 0)) return fail("y");
    if (in.labels != nullptr && in.n_labels != rows) return fail("labels");
    if (in.sample_weight != nullptr && in.n_sample_weight != rows) return fail("sample_weight");
    if (in.groups != nullptr && in.n_groups != rows) return fail("groups");
    if (in.feature_groups != nullptr && in.n_feature_groups != cols) return fail("feature_groups");
    if (in.axis != nullptr && in.n_axis != cols) return fail("axis");
    if (in.X_target != nullptr && in.X_target->cols != cols) return fail("target_domain");
    if (in.fold_ids != nullptr) {
        if (in.n_fold_ids != rows) return fail("fold_ids");
        for (std::int64_t i = 0; i < rows; ++i) {
            if (in.fold_ids[i] < 0) return fail("fold_ids");
        }
    }
    if (in.external_parameter != nullptr) {
        if (in.n_external_parameter != rows) return fail("external_parameter");
        for (std::int64_t i = 0; i < rows; ++i) {
            if (!std::isfinite(in.external_parameter[i])) {
                set_error_named(ctx, "fit input is not finite", "external_parameter");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
    }
    if (in.draw_lengths != nullptr) {
        // Record lengths and their total; each method checks the records it
        // consumes (n4m::core::DrawSource).
        std::int64_t total = 0;
        bool ok = in.n_draw_calls >= 0 && in.n_draws >= 0 && (in.n_draws == 0 || in.draws != nullptr);
        for (std::int64_t k = 0; ok && k < in.n_draw_calls; ++k) {
            ok = in.draw_lengths[k] >= 0 && in.draw_lengths[k] <= in.n_draws - total;
            if (ok) total += in.draw_lengths[k];
        }
        if (!ok || total != in.n_draws) return fail("draws");
    }
    if (in.block_sizes != nullptr) {
        std::int64_t total = 0;
        for (std::int64_t b = 0; b < in.n_blocks; ++b) {
            if (in.block_sizes[b] <= 0) return fail("blocks");
            total += in.block_sizes[b];
        }
        if (in.n_blocks <= 0 || total != cols) return fail("blocks");
    }
    return N4M_OK;
}

// Method code requires a context (adapters and kernels report through it);
// callers initialize their outputs before this check.
n4m_status_t check_fitted(n4m_context_t* ctx, const n4m_estimator_t* est) {
    if (ctx == nullptr) return N4M_ERR_NULL_POINTER;
    if (est == nullptr) {
        set_error(ctx, "estimator is NULL");
        return N4M_ERR_NULL_POINTER;
    }
    if (!est->fitted) {
        set_error(ctx, "estimator is not fitted");
        return N4M_ERR_NOT_FITTED;
    }
    return N4M_OK;
}

n4m_status_t check_rows(n4m_context_t* ctx, const n4m_estimator_t* est,
                        const n4m_matrix_view_t* X, std::int64_t out_rows) {
    const n4m_status_t st = check_input_view(ctx, X, "X");
    if (st != N4M_OK) return st;
    if (X->cols != est->adapter->n_features_in() || out_rows != X->rows) {
        set_error(ctx, "X or output shape does not match the fitted estimator");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    return N4M_OK;
}

using MatrixOp = n4m_status_t (n4m::estimator::Adapter::*)(n4m_context_t*,
                                                           const n4m_matrix_view_t&,
                                                           n4m_matrix_view_t&) const;
// Output width of an operation: transform_cols or n_outputs.
using Width = std::int64_t (n4m::estimator::Adapter::*)() const noexcept;

// An operation belongs to role interfaces; a method exposes it only when it
// declares one of those roles and its fitted state supports it.
n4m_status_t check_operation(n4m_context_t* ctx, const n4m_estimator_t* est, std::uint32_t roles,
                             std::uint64_t cap) {
    if ((est->params.spec().roles & roles) == 0 || (est->adapter->public_capabilities() & cap) == 0) {
        set_error(ctx, "operation is not part of this method's role interfaces");
        return N4M_ERR_UNSUPPORTED;
    }
    return N4M_OK;
}

n4m_status_t matrix_op(n4m_context_t* ctx, const n4m_estimator_t* est,
                       const n4m_matrix_view_t* X, n4m_matrix_view_t* out, std::uint32_t roles,
                       std::uint64_t cap, MatrixOp op, Width width) {
    return guarded(ctx, [&]() {
        n4m_status_t st = check_fitted(ctx, est);
        if (st != N4M_OK) return st;
        if (out == nullptr) {
            set_error(ctx, "output view is NULL");
            return N4M_ERR_NULL_POINTER;
        }
        st = check_operation(ctx, est, roles, cap);
        if (st != N4M_OK) return st;
        st = check_rows(ctx, est, X, out->rows);
        if (st != N4M_OK) return st;
        // The caller's view must hold exactly the output: X rows by the
        // operation's width, F64, with a valid layout.
        if (n4m_matrix_view_validate(out) != N4M_OK || out->dtype != N4M_DTYPE_F64 ||
            out->cols != ((*est->adapter).*width)()) {
            set_error(ctx, "output view does not match the operation's output shape");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        return ((*est->adapter).*op)(ctx, *X, *out);
    });
}

}  // namespace

/* ---- Introspection -------------------------------------------------- */

N4M_API n4m_status_t n4m_method_count(int32_t* out_count) {
    if (out_count == nullptr) return N4M_ERR_NULL_POINTER;
    *out_count = n4m::estimator::method_count();
    return N4M_OK;
}

N4M_API n4m_status_t n4m_method_find(const char* method_id, int32_t* out_index) {
    if (out_index == nullptr || method_id == nullptr) return N4M_ERR_NULL_POINTER;
    *out_index = n4m::estimator::method_index(method_id);
    return *out_index < 0 ? N4M_ERR_INVALID_ARGUMENT : N4M_OK;
}

N4M_API n4m_status_t n4m_method_info_v1(int32_t index, n4m_method_info_v1_t* out) {
    const MethodSpec* spec = n4m::estimator::method_at(index);
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    if (spec == nullptr) {
        std::memset(out, 0, std::min<std::size_t>(out->struct_size, sizeof(*out)));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return guarded(nullptr, [&]() {
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        info.kind = spec->kind;
        info.method_id = spec->method_id;
        info.fq_name = spec->fq_name;
        info.roles = spec->roles;
        info.n_params = spec->public_count();
        info.capabilities =
            spec->factory != nullptr ? spec->factory(*spec)->public_capabilities() : 0;
        info.state_format = spec->state_format;
        for (int k = 0; k < N4M_FIT_INPUT_COUNT; ++k) info.inputs[k] = spec->inputs[k];
        // ABI 2.28 and 2.29 appended inputs[N4M_FIT_INPUT_EXTERNAL_PARAMETER]
        // and inputs[N4M_FIT_INPUT_DRAWS]: a caller with the 9-entry 2.27
        // layout (72 bytes on wasm32) or the 10-entry 2.28 layout gets that
        // prefix.
        constexpr std::size_t kInputs227 = offsetof(n4m_method_info_v1_t, inputs) +
                                           N4M_FIT_INPUT_EXTERNAL_PARAMETER * sizeof(std::int32_t);
        return write_descriptor(out, kInputs227, info);
    });
}

N4M_API n4m_status_t n4m_method_param_info_v1(int32_t index, int32_t param,
                                              n4m_param_info_v1_t* out) {
    const MethodSpec* spec = n4m::estimator::method_at(index);
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    if (spec == nullptr || param < 0 || param >= spec->public_count()) {
        std::memset(out, 0, std::min<std::size_t>(out->struct_size, sizeof(*out)));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto& p = spec->params[param];
    n4m_param_info_v1_t info{};
    info.struct_size = sizeof(info);
    info.type = p.type;
    info.name = p.name;
    info.has_default = p.has_default ? 1 : 0;
    info.n_choices = p.n_choices;
    info.default_length = p.has_default && !p.optional ? p.default_length : 0;
    info.min_value = p.min_value;
    info.max_value = p.max_value;
    info.choices = p.choices;
    info.recorded = p.recorded ? 1 : 0;
    return write_descriptor(out, offsetof(n4m_param_info_v1_t, recorded), info);
}

N4M_API n4m_status_t n4m_method_input_condition_count(int32_t index, int32_t* out_count) {
    if (out_count == nullptr) return N4M_ERR_NULL_POINTER;
    const MethodSpec* spec = n4m::estimator::method_at(index);
    *out_count = spec != nullptr ? spec->n_conditions : 0;
    return spec != nullptr ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
}

N4M_API n4m_status_t n4m_method_input_condition_v1(int32_t index, int32_t condition,
                                                   n4m_input_condition_v1_t* out) {
    const MethodSpec* spec = n4m::estimator::method_at(index);
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    if (spec == nullptr || condition < 0 || condition >= spec->n_conditions) {
        std::memset(out, 0, std::min<std::size_t>(out->struct_size, sizeof(*out)));
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto& c = spec->conditions[condition];
    n4m_input_condition_v1_t info{};
    info.struct_size = sizeof(info);
    info.input = c.input;
    info.param = c.param;
    info.n_values = c.n_values;
    info.values = c.values;
    return write_descriptor(out, sizeof(info), info);
}

N4M_API n4m_status_t n4m_method_param_default_int(int32_t index, int32_t param, int64_t* out,
                                                  int64_t capacity, int64_t* out_count) {
    const MethodSpec* spec = n4m::estimator::method_at(index);
    if (spec == nullptr || param < 0 || param >= spec->public_count()) return N4M_ERR_INVALID_ARGUMENT;
    const auto& p = spec->params[param];
    if (!p.has_default || p.default_int == nullptr) return N4M_ERR_INVALID_ARGUMENT;
    return copy_array(p.default_int, p.optional ? 0 : p.default_length, out, capacity, out_count);
}

N4M_API n4m_status_t n4m_method_param_default_double(int32_t index, int32_t param, double* out,
                                                     int64_t capacity, int64_t* out_count) {
    const MethodSpec* spec = n4m::estimator::method_at(index);
    if (spec == nullptr || param < 0 || param >= spec->public_count()) return N4M_ERR_INVALID_ARGUMENT;
    const auto& p = spec->params[param];
    if (!p.has_default || p.default_double == nullptr) return N4M_ERR_INVALID_ARGUMENT;
    return copy_array(p.default_double, p.optional ? 0 : p.default_length, out, capacity,
                      out_count);
}

/* ---- Params --------------------------------------------------------- */

N4M_API n4m_status_t n4m_params_create(n4m_context_t* ctx, int32_t method_index,
                                       n4m_params_t** out) {
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    const MethodSpec* spec = n4m::estimator::method_at(method_index);
    if (spec == nullptr) {
        set_error(ctx, "unknown method index");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return guarded(ctx, [&]() {
        *out = new n4m_params_s(*spec);
        return N4M_OK;
    });
}

N4M_API void n4m_params_destroy(n4m_params_t* params) { delete params; }

N4M_API n4m_status_t n4m_params_set_int(n4m_params_t* p, const char* name, int64_t value) {
    if (p == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(nullptr, [&]() { return p->params.set_ints(name, N4M_METHOD_PARAM_INT, &value, 1); });
}

N4M_API n4m_status_t n4m_params_set_double(n4m_params_t* p, const char* name, double value) {
    if (p == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(nullptr,
                   [&]() { return p->params.set_doubles(name, N4M_METHOD_PARAM_DOUBLE, &value, 1); });
}

N4M_API n4m_status_t n4m_params_set_bool(n4m_params_t* p, const char* name, int32_t value) {
    if (p == nullptr) return N4M_ERR_NULL_POINTER;
    const std::int64_t v = value;
    return guarded(nullptr, [&]() { return p->params.set_ints(name, N4M_METHOD_PARAM_BOOL, &v, 1); });
}

N4M_API n4m_status_t n4m_params_set_string(n4m_params_t* p, const char* name, const char* value) {
    if (!p) return N4M_ERR_NULL_POINTER;
    return guarded(nullptr, [&]() { return p->params.set_string(name, value); });
}

N4M_API n4m_status_t n4m_params_get_string(const n4m_params_t* p, const char* name, const char** out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    if (!p || !name) return N4M_ERR_NULL_POINTER;
    *out = p->params.get_string(name);
    return *out ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
}

N4M_API n4m_status_t n4m_method_param_default_string(int32_t index, int32_t param, const char** out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    const auto* spec = n4m::estimator::method_at(index);
    if (!spec || param < 0 || param >= spec->public_count()) return N4M_ERR_INVALID_ARGUMENT;
    *out = spec->params[param].default_string;
    return *out ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
}

N4M_API n4m_status_t n4m_params_set_enum(n4m_params_t* p, const char* name, const char* choice) {
    if (p == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(nullptr, [&]() { return p->params.set_enum(name, choice); });
}

N4M_API n4m_status_t n4m_params_set_int_array(n4m_params_t* p, const char* name,
                                              const int64_t* values, int64_t n) {
    if (p == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(nullptr,
                   [&]() { return p->params.set_ints(name, N4M_METHOD_PARAM_INT_ARRAY, values, n); });
}

N4M_API n4m_status_t n4m_params_set_double_array(n4m_params_t* p, const char* name,
                                                 const double* values, int64_t n) {
    if (p == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(nullptr, [&]() {
        return p->params.set_doubles(name, N4M_METHOD_PARAM_DOUBLE_ARRAY, values, n);
    });
}

N4M_API n4m_status_t n4m_params_validate(n4m_context_t* ctx, const n4m_params_t* params) {
    if (params == nullptr) {
        set_error(ctx, "params is NULL");
        return N4M_ERR_NULL_POINTER;
    }
    return params->params.validate(ctx);
}

N4M_API n4m_status_t n4m_params_get_int(const n4m_params_t* p, const char* name, int64_t* out,
                                        int64_t capacity, int64_t* out_count) {
    if (p == nullptr || name == nullptr) return N4M_ERR_NULL_POINTER;
    const std::int32_t i = n4m::estimator::param_index(p->params.spec(), name);
    if (i < 0) return N4M_ERR_INVALID_ARGUMENT;
    return guarded(nullptr, [&]() {
        std::vector<std::int64_t> ints;
        std::vector<double> doubles;
        if (!p->params.resolved(i, &ints, &doubles) || !doubles.empty()) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        return copy_array(ints.data(), static_cast<std::int64_t>(ints.size()), out, capacity,
                          out_count);
    });
}

N4M_API n4m_status_t n4m_params_get_double(const n4m_params_t* p, const char* name, double* out,
                                           int64_t capacity, int64_t* out_count) {
    if (p == nullptr || name == nullptr) return N4M_ERR_NULL_POINTER;
    const std::int32_t i = n4m::estimator::param_index(p->params.spec(), name);
    if (i < 0) return N4M_ERR_INVALID_ARGUMENT;
    return guarded(nullptr, [&]() {
        std::vector<std::int64_t> ints;
        std::vector<double> doubles;
        if (!p->params.resolved(i, &ints, &doubles) || !ints.empty() ||
            (p->params.spec().params[i].type != N4M_METHOD_PARAM_DOUBLE &&
             p->params.spec().params[i].type != N4M_METHOD_PARAM_DOUBLE_ARRAY)) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        return copy_array(doubles.data(), static_cast<std::int64_t>(doubles.size()), out,
                          capacity, out_count);
    });
}

N4M_API n4m_status_t n4m_params_output_columns(n4m_context_t* ctx, const n4m_params_t* params,
                                               int64_t n_columns, int32_t* out_form,
                                               int64_t* out_columns) {
    if (out_form != nullptr) *out_form = N4M_COLUMNS_UNKNOWN;
    if (out_columns != nullptr) *out_columns = 0;
    if (ctx == nullptr || params == nullptr || out_form == nullptr || out_columns == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n_columns <= 0) {
        set_error(ctx, "n_columns must be positive");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return guarded(ctx, [&]() {
        const Params& p = params->params;
        const MethodSpec& spec = p.spec();
        n4m_status_t st = p.validate(ctx);
        if (st != N4M_OK) return st;
        constexpr std::uint32_t kRowRoles =
            N4M_ROLE_AUGMENTER | N4M_ROLE_SPLITTER | N4M_ROLE_SAMPLE_FILTER;
        n4m::estimator::Columns columns;
        if ((spec.roles & kRowRoles) != 0) {
            columns = n4m::estimator::exactly(n_columns);
        } else if (spec.factory != nullptr) {
            st = spec.factory(spec)->output_columns(ctx, p, n_columns, columns);
        }
        if (st == N4M_OK) {
            *out_form = columns.form;
            *out_columns = columns.count;
        }
        return st;
    });
}

/* ---- Estimator life cycle ------------------------------------------ */

N4M_API n4m_status_t n4m_estimator_create(n4m_context_t* ctx, const char* method_id,
                                          const n4m_params_t* params, n4m_estimator_t** out) {
    if (out == nullptr || method_id == nullptr) {
        set_error(ctx, "null pointer in n4m_estimator_create");
        return N4M_ERR_NULL_POINTER;
    }
    *out = nullptr;
    const std::int32_t index = n4m::estimator::method_index(method_id);
    if (index < 0) {
        set_error_named(ctx, "unknown method", method_id);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const MethodSpec& spec = *n4m::estimator::method_at(index);
    if (spec.kind != N4M_METHOD_ESTIMATOR) {
        set_error_named(ctx, "method is a procedure, not an estimator", method_id);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (params != nullptr && &params->params.spec() != &spec) {
        set_error(ctx, "params were created for another method");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return guarded(ctx, [&]() {
        Params resolved = params != nullptr ? params->params : Params(spec);
        const n4m_status_t param_status = resolved.validate(ctx);
        if (param_status != N4M_OK) return param_status;
        *out = new n4m_estimator_s(index, resolved, spec.factory(spec));
        return N4M_OK;
    });
}

N4M_API void n4m_estimator_destroy(n4m_estimator_t* est) { delete est; }

N4M_API n4m_status_t n4m_estimator_fit(n4m_context_t* ctx, n4m_estimator_t* est,
                                       const n4m_fit_inputs_v1_t* inputs) {
    if (ctx == nullptr) return N4M_ERR_NULL_POINTER;
    if (est == nullptr) {
        set_error(ctx, "estimator is NULL");
        return N4M_ERR_NULL_POINTER;
    }
    return guarded(ctx, [&]() {
        const MethodSpec& spec = est->params.spec();
        FitInputs in;
        n4m_status_t st = normalize_inputs(ctx, est->params, inputs, in);
        if (st != N4M_OK) return st;
        // A refit fits a fresh state; the previous one is replaced only on
        // success, so a failed refit leaves the estimator as it was.
        std::unique_ptr<n4m::estimator::Adapter> fresh = spec.factory(spec);
        st = fresh->fit(ctx, est->params, in);
        if (st != N4M_OK) return st;
        est->adapter = std::move(fresh);
        est->fitted = true;
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_estimator_is_fitted(const n4m_estimator_t* est, int32_t* out) {
    if (est == nullptr || out == nullptr) return N4M_ERR_NULL_POINTER;
    *out = est->fitted ? 1 : 0;
    return N4M_OK;
}

N4M_API n4m_status_t n4m_estimator_info(const n4m_estimator_t* est, int32_t* out_method_index,
                                        uint64_t* out_capabilities) {
    if (est == nullptr || out_method_index == nullptr || out_capabilities == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    *out_method_index = est->method_index;
    *out_capabilities = est->fitted ? est->adapter->public_capabilities() : 0;
    return N4M_OK;
}

N4M_API n4m_status_t n4m_estimator_get_params(n4m_context_t* ctx, const n4m_estimator_t* est,
                                              n4m_params_t** out_copy) {
    if (est == nullptr || out_copy == nullptr) return N4M_ERR_NULL_POINTER;
    *out_copy = nullptr;
    return guarded(ctx, [&]() {
        auto* copy = new n4m_params_s(est->params.spec());
        copy->params = est->params;
        *out_copy = copy;
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_estimator_n_features_in(const n4m_estimator_t* est, int64_t* out) {
    if (est == nullptr || out == nullptr) return N4M_ERR_NULL_POINTER;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    *out = est->adapter->n_features_in();
    return N4M_OK;
}

N4M_API n4m_status_t n4m_estimator_transform_cols(const n4m_estimator_t* est, int64_t* out) {
    if (est == nullptr || out == nullptr) return N4M_ERR_NULL_POINTER;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    if ((est->params.spec().roles & (N4M_ROLE_TRANSFORMER | N4M_ROLE_SELECTOR)) == 0 ||
        (est->adapter->capabilities() & N4M_CAP_TRANSFORM) == 0) {
        return N4M_ERR_UNSUPPORTED;
    }
    *out = est->adapter->transform_cols();
    return N4M_OK;
}

N4M_API n4m_status_t n4m_estimator_n_outputs(const n4m_estimator_t* est, int64_t* out) {
    if (est == nullptr || out == nullptr) return N4M_ERR_NULL_POINTER;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    *out = est->adapter->n_outputs();
    return N4M_OK;
}

N4M_API n4m_status_t n4m_estimator_transform(n4m_context_t* ctx, const n4m_estimator_t* est,
                                             const n4m_matrix_view_t* X,
                                             n4m_matrix_view_t* out) {
    return matrix_op(ctx, est, X, out, N4M_ROLE_TRANSFORMER | N4M_ROLE_SELECTOR, N4M_CAP_TRANSFORM,
                     &n4m::estimator::Adapter::transform,
                     &n4m::estimator::Adapter::transform_cols);
}

N4M_API n4m_status_t n4m_estimator_inverse_transform(n4m_context_t* ctx,
                                                     const n4m_estimator_t* est,
                                                     const n4m_matrix_view_t* X,
                                                     n4m_matrix_view_t* out) {
    return matrix_op(ctx, est, X, out, N4M_ROLE_TRANSFORMER, N4M_CAP_INVERSE_TRANSFORM,
                     &n4m::estimator::Adapter::inverse_transform,
                     &n4m::estimator::Adapter::n_features_in);
}

N4M_API n4m_status_t n4m_estimator_predict(n4m_context_t* ctx, const n4m_estimator_t* est,
                                           const n4m_matrix_view_t* X, n4m_matrix_view_t* out) {
    return matrix_op(ctx, est, X, out, N4M_ROLE_REGRESSOR, N4M_CAP_PREDICT,
                     &n4m::estimator::Adapter::predict, &n4m::estimator::Adapter::n_outputs);
}

N4M_API n4m_status_t n4m_estimator_decision_function(n4m_context_t* ctx,
                                                     const n4m_estimator_t* est,
                                                     const n4m_matrix_view_t* X,
                                                     n4m_matrix_view_t* out) {
    return matrix_op(ctx, est, X, out, N4M_ROLE_CLASSIFIER, N4M_CAP_DECISION_FUNCTION,
                     &n4m::estimator::Adapter::decision_function, &n4m::estimator::Adapter::n_outputs);
}

N4M_API n4m_status_t n4m_estimator_predict_proba(n4m_context_t* ctx, const n4m_estimator_t* est,
                                                 const n4m_matrix_view_t* X,
                                                 n4m_matrix_view_t* out) {
    return matrix_op(ctx, est, X, out, N4M_ROLE_CLASSIFIER, N4M_CAP_PREDICT_PROBA,
                     &n4m::estimator::Adapter::predict_proba, &n4m::estimator::Adapter::n_outputs);
}

N4M_API n4m_status_t n4m_estimator_predict_labels(n4m_context_t* ctx,
                                                  const n4m_estimator_t* est,
                                                  const n4m_matrix_view_t* X, int64_t* out,
                                                  int64_t n) {
    return guarded(ctx, [&]() {
        n4m_status_t st = check_fitted(ctx, est);
        if (st != N4M_OK) return st;
        if (out == nullptr) return N4M_ERR_NULL_POINTER;
        st = check_operation(ctx, est, N4M_ROLE_CLASSIFIER, N4M_CAP_PREDICT_LABELS);
        if (st == N4M_OK) st = check_rows(ctx, est, X, n);
        return st != N4M_OK ? st : est->adapter->predict_labels(ctx, *X, out);
    });
}

N4M_API n4m_status_t n4m_estimator_classes(const n4m_estimator_t* est, int64_t* out,
                                           int64_t capacity, int64_t* out_count) {
    if (est == nullptr) return N4M_ERR_NULL_POINTER;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    if ((est->params.spec().roles & N4M_ROLE_CLASSIFIER) == 0) return N4M_ERR_UNSUPPORTED;
    const auto* classes = est->adapter->classes();
    if (classes == nullptr) return N4M_ERR_UNSUPPORTED;
    return copy_array(classes->data(), static_cast<std::int64_t>(classes->size()), out, capacity,
                      out_count);
}

N4M_API n4m_status_t n4m_estimator_selected_indices(const n4m_estimator_t* est, int64_t* out,
                                                    int64_t capacity, int64_t* out_count) {
    if (est == nullptr) return N4M_ERR_NULL_POINTER;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    if ((est->params.spec().roles & N4M_ROLE_SELECTOR) == 0) return N4M_ERR_UNSUPPORTED;
    const auto* selected = est->adapter->selected_indices();
    if (selected == nullptr) return N4M_ERR_UNSUPPORTED;
    return copy_array(selected->data(), static_cast<std::int64_t>(selected->size()), out,
                      capacity, out_count);
}

N4M_API n4m_status_t n4m_estimator_apply_mask(n4m_context_t* ctx, const n4m_estimator_t* est,
                                              const n4m_matrix_view_t* X,
                                              const n4m_matrix_view_t* Y, uint8_t* mask,
                                              int64_t n) {
    return guarded(ctx, [&]() {
        n4m_status_t st = check_fitted(ctx, est);
        if (st != N4M_OK) return st;
        if (mask == nullptr) return N4M_ERR_NULL_POINTER;
        st = check_operation(ctx, est, N4M_ROLE_SAMPLE_FILTER, N4M_CAP_APPLY_MASK);
        if (st == N4M_OK) st = check_rows(ctx, est, X, n);
        if (st == N4M_OK && Y != nullptr) st = check_input_view(ctx, Y, "y");
        if (st == N4M_OK && Y != nullptr && (Y->rows != X->rows || Y->cols <= 0)) {
            set_error_named(ctx, "input has an incompatible length", "y");
            st = N4M_ERR_SHAPE_MISMATCH;
        }
        return st != N4M_OK ? st : est->adapter->apply_mask(ctx, *X, Y, mask);
    });
}

N4M_API n4m_status_t n4m_estimator_fit_result(const n4m_estimator_t* est,
                                              const n4m_method_result_t** out_borrowed) {
    if (est == nullptr || out_borrowed == nullptr) return N4M_ERR_NULL_POINTER;
    *out_borrowed = nullptr;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    *out_borrowed = est->adapter->fit_result();
    return *out_borrowed != nullptr ? N4M_OK : N4M_ERR_UNSUPPORTED;
}

N4M_API n4m_status_t n4m_estimator_query(n4m_context_t* ctx, const n4m_estimator_t* est,
                                          const char* operation, const n4m_fit_inputs_v1_t* inputs,
                                          n4m_method_result_t** out) {
    if (!out) return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    const auto status = check_fitted(ctx, est);
    if (status != N4M_OK) return status;
    if (!operation) return N4M_ERR_NULL_POINTER;
    return guarded(ctx, [&]() {
        FitInputs in;
        auto st = normalize_inputs(ctx, est->params, inputs, in, true);
        if (st != N4M_OK) return st;
        st = est->adapter->query(ctx, operation, in, out);
        if (st == N4M_ERR_UNSUPPORTED) set_error_named(ctx, "unsupported estimator query", operation);
        return st;
    });
}

/* ---- Procedures ---------------------------------------------------- */

N4M_API n4m_status_t n4m_procedure_run(n4m_context_t* ctx, int32_t method_index,
                                       const n4m_params_t* params,
                                       const n4m_fit_inputs_v1_t* inputs,
                                       n4m_method_result_t** out) {
    if (out == nullptr) {
        set_error(ctx, "null pointer in n4m_procedure_run");
        return N4M_ERR_NULL_POINTER;
    }
    *out = nullptr;
    if (ctx == nullptr) return N4M_ERR_NULL_POINTER;
    const MethodSpec* spec = n4m::estimator::method_at(method_index);
    if (spec == nullptr) {
        set_error(ctx, "unknown method index");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (spec->kind != N4M_METHOD_PROCEDURE) {
        set_error_named(ctx, "method is an estimator, not a procedure", spec->method_id);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (params != nullptr && &params->params.spec() != spec) {
        set_error(ctx, "params were created for another method");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return guarded(ctx, [&]() {
        const auto run = [&](const Params& resolved) {
            const n4m_status_t param_status = resolved.validate(ctx);
            if (param_status != N4M_OK) return param_status;
            FitInputs in;
            const n4m_status_t st = normalize_inputs(ctx, resolved, inputs, in);
            if (st != N4M_OK) return st;
            return spec->run(ctx, resolved, in, out);
        };
        return params ? run(params->params) : run(Params(*spec));
    });
}

namespace {
const std::vector<std::int64_t>* int64_array(const n4m_method_result_t* result,
                                             const char* name) {
    const auto it = result->int64_arrays.find(name);
    return it != result->int64_arrays.end() ? &it->second : nullptr;
}
}  // namespace

N4M_API n4m_status_t n4m_method_result_get_n_folds(const n4m_method_result_t* result,
                                                   int32_t* out_n_folds) {
    if (result == nullptr || out_n_folds == nullptr) return N4M_ERR_NULL_POINTER;
    const auto* offsets = int64_array(result, n4m::estimator::kFoldTrainOffsets);
    if (offsets == nullptr || offsets->size() < 2) return N4M_ERR_INVALID_ARGUMENT;
    *out_n_folds = static_cast<int32_t>(offsets->size() - 1);
    return N4M_OK;
}

N4M_API n4m_status_t n4m_method_result_get_fold(const n4m_method_result_t* result, int32_t fold,
                                                const int64_t** out_train, int64_t* out_n_train,
                                                const int64_t** out_test, int64_t* out_n_test) {
    if (result == nullptr || out_train == nullptr || out_n_train == nullptr ||
        out_test == nullptr || out_n_test == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    const auto* train = int64_array(result, n4m::estimator::kFoldTrain);
    const auto* test = int64_array(result, n4m::estimator::kFoldTest);
    const auto* train_off = int64_array(result, n4m::estimator::kFoldTrainOffsets);
    const auto* test_off = int64_array(result, n4m::estimator::kFoldTestOffsets);
    if (train == nullptr || test == nullptr || train_off == nullptr || test_off == nullptr ||
        train_off->size() != test_off->size() || fold < 0 ||
        static_cast<std::size_t>(fold) + 1 >= train_off->size()) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto k = static_cast<std::size_t>(fold);
    *out_train = train->data() + (*train_off)[k];
    *out_n_train = (*train_off)[k + 1] - (*train_off)[k];
    *out_test = test->data() + (*test_off)[k];
    *out_n_test = (*test_off)[k + 1] - (*test_off)[k];
    return N4M_OK;
}

/* ---- N4ME ------------------------------------------------------------ */

N4M_API n4m_status_t n4m_context_set_max_state_bytes(n4m_context_t* ctx, uint64_t max_bytes) {
    if (ctx == nullptr) return N4M_ERR_NULL_POINTER;
    if (max_bytes == 0) return N4M_ERR_INVALID_ARGUMENT;
    ctx->set_max_state_bytes(max_bytes);
    return N4M_OK;
}

namespace {
n4m_status_t encode_checked(n4m_context_t* ctx, const n4m_estimator_t* est, uint32_t flags,
                            std::vector<unsigned char>& bytes) {
    n4m_status_t st = check_fitted(ctx, est);
    if (st != N4M_OK) return st;
    if ((flags & ~N4M_EXPORT_ALLOW_TRAINING_ROWS) != 0) return N4M_ERR_INVALID_ARGUMENT;
    const std::uint64_t caps = est->adapter->capabilities();
    if ((caps & N4M_CAP_SERIALIZABLE) == 0) {
        set_error(ctx, "estimator state is not serializable");
        return N4M_ERR_UNSUPPORTED;
    }
    if ((caps & N4M_CAP_RETAINS_TRAINING_ROWS) != 0 &&
        (flags & N4M_EXPORT_ALLOW_TRAINING_ROWS) == 0) {
        set_error(ctx, "state retains training rows; pass N4M_EXPORT_ALLOW_TRAINING_ROWS");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return n4m::estimator::encode_state(ctx, *est, bytes);
}
}  // namespace

N4M_API n4m_status_t n4m_estimator_contains_training_rows(const n4m_estimator_t* est,
                                                         int32_t* out) {
    if (est == nullptr || out == nullptr) return N4M_ERR_NULL_POINTER;
    *out = 0;
    if (!est->fitted) return N4M_ERR_NOT_FITTED;
    *out = (est->adapter->capabilities() & N4M_CAP_RETAINS_TRAINING_ROWS) != 0 ? 1 : 0;
    return N4M_OK;
}

N4M_API n4m_status_t n4m_estimator_export_size(n4m_context_t* ctx, const n4m_estimator_t* est,
                                               uint32_t flags, size_t* out_size) {
    if (out_size == nullptr) return N4M_ERR_NULL_POINTER;
    *out_size = 0;
    return guarded(ctx, [&]() {
        std::vector<unsigned char> bytes;
        n4m_status_t st = encode_checked(ctx, est, flags, bytes);
        if (st == N4M_OK) *out_size = bytes.size();
        return st;
    });
}

N4M_API n4m_status_t n4m_estimator_export_to_buffer(n4m_context_t* ctx,
                                                    const n4m_estimator_t* est, uint32_t flags,
                                                    void* buffer, size_t buffer_size,
                                                    size_t* out_written) {
    if (out_written == nullptr) return N4M_ERR_NULL_POINTER;
    *out_written = 0;
    if (buffer == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(ctx, [&]() {
        std::vector<unsigned char> bytes;
        n4m_status_t st = encode_checked(ctx, est, flags, bytes);
        if (st != N4M_OK) return st;
        if (buffer_size < bytes.size()) {
            set_error(ctx, "export buffer is too small");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::memcpy(buffer, bytes.data(), bytes.size());
        *out_written = bytes.size();
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_estimator_import_from_buffer(n4m_context_t* ctx, const void* buffer,
                                                      size_t buffer_size, n4m_estimator_t** out) {
    if (out == nullptr) return N4M_ERR_NULL_POINTER;
    *out = nullptr;
    if (buffer == nullptr || ctx == nullptr) return N4M_ERR_NULL_POINTER;
    return guarded(ctx, [&]() {
        std::unique_ptr<n4m_estimator_s> est;
        n4m_status_t st = n4m::estimator::decode_state(
            ctx, static_cast<const unsigned char*>(buffer), buffer_size, ctx->max_state_bytes(),
            est);
        if (st == N4M_OK) *out = est.release();
        return st;
    });
}

/* ---- Model-intrinsic structure and importances (ABI 2.24) ----------- */

namespace {
// Copies `values` into a caller buffer of `capacity` doubles (NULL allowed
// when `optional`).
n4m_status_t copy_out(n4m_context_t* ctx, const std::vector<double>& values, double* out,
                      int64_t capacity, const char* name, bool optional) {
    if (out == nullptr) {
        if (optional) return N4M_OK;
        n4m::estimator::set_error_named(ctx, "output buffer is NULL", name);
        return N4M_ERR_NULL_POINTER;
    }
    if (capacity < 0 || static_cast<std::uint64_t>(capacity) < values.size()) {
        n4m::estimator::set_error_named(ctx, "output buffer is too small", name);
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::copy(values.begin(), values.end(), out);
    return N4M_OK;
}

n4m_status_t check_estimator(n4m_context_t* ctx, const n4m_estimator_t* est) {
    if (ctx == nullptr) return N4M_ERR_NULL_POINTER;
    if (est == nullptr) {
        set_error(ctx, "estimator is NULL");
        return N4M_ERR_NULL_POINTER;
    }
    ctx->clear_error();
    return N4M_OK;
}
}  // namespace

N4M_API n4m_status_t n4m_estimator_affine_coefficients_v1(n4m_context_t* ctx,
                                                          const n4m_estimator_t* est,
                                                          double* coefficients,
                                                          int64_t coefficients_size,
                                                          double* intercept,
                                                          int64_t intercept_size) {
    n4m_status_t st = check_estimator(ctx, est);
    if (st != N4M_OK) return st;
    return guarded(ctx, [&]() {
        std::vector<double> B, b;
        n4m_status_t s = n4m::estimator::affine_map(ctx, *est, B, b);
        if (s != N4M_OK) return s;
        if (coefficients == nullptr || intercept == nullptr) {
            set_error(ctx, "coefficients and intercept must be non-NULL");
            return N4M_ERR_NULL_POINTER;
        }
        if (coefficients_size < 0 || static_cast<std::uint64_t>(coefficients_size) < B.size() ||
            intercept_size < 0 || static_cast<std::uint64_t>(intercept_size) < b.size()) {
            set_error(ctx, "coefficients needs n_features_in * n_outputs and intercept "
                           "n_outputs doubles");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        std::copy(B.begin(), B.end(), coefficients);
        std::copy(b.begin(), b.end(), intercept);
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_estimator_latent_structure_v1(n4m_context_t* ctx,
                                                       const n4m_estimator_t* est,
                                                       int64_t* out_n_components,
                                                       double* x_weights,
                                                       double* x_rotations,
                                                       double* x_loadings,
                                                       int64_t features_size,
                                                       double* y_loadings,
                                                       int64_t targets_size,
                                                       double* x_mean,
                                                       double* x_scale,
                                                       int64_t mean_size) {
    if (out_n_components == nullptr) {
        set_error(ctx, "out_n_components is NULL");
        return N4M_ERR_NULL_POINTER;
    }
    *out_n_components = 0;
    n4m_status_t st = check_estimator(ctx, est);
    if (st != N4M_OK) return st;
    return guarded(ctx, [&]() {
        n4m::estimator::LatentStructure latent;
        n4m_status_t s = n4m::estimator::latent_structure(ctx, *est, latent);
        if (s != N4M_OK) return s;
        const std::uint64_t pa = latent.x_weights->size(), qa = latent.y_loadings->size(),
                            p = latent.x_mean->size();
        const auto small = [](const double* buf, int64_t size, std::uint64_t need) {
            return buf != nullptr && (size < 0 || static_cast<std::uint64_t>(size) < need);
        };
        if (small(x_weights, features_size, pa) || small(x_rotations, features_size, pa) ||
            small(x_loadings, features_size, pa) || small(y_loadings, targets_size, qa) ||
            small(x_mean, mean_size, p) || small(x_scale, mean_size, p)) {
            set_error(ctx, "latent structure buffers are too small (p x a, q x a, p)");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const auto put = [](const std::vector<double>* src, double* dst) {
            if (dst != nullptr) std::copy(src->begin(), src->end(), dst);
        };
        put(latent.x_weights, x_weights);
        put(latent.x_rotations, x_rotations);
        put(latent.x_loadings, x_loadings);
        put(latent.y_loadings, y_loadings);
        put(latent.x_mean, x_mean);
        put(latent.x_scale, x_scale);
        *out_n_components = latent.n_components;
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_estimator_importance_v1(n4m_context_t* ctx,
                                                 const n4m_estimator_t* est,
                                                 const n4m_matrix_view_t* X,
                                                 int32_t kind,
                                                 int64_t output_index,
                                                 double* out,
                                                 int64_t out_size) {
    n4m_status_t st = check_estimator(ctx, est);
    if (st != N4M_OK) return st;
    return guarded(ctx, [&]() {
        std::vector<double> values;
        n4m_status_t s = n4m::estimator::importance(ctx, *est, X, kind, output_index, values);
        if (s != N4M_OK) return s;
        return copy_out(ctx, values, out, out_size, "out", false);
    });
}
