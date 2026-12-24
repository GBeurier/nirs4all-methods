// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Operator list and validation folds of the AOM / POP roles, read from the
// role parameters and fit inputs.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/operator_bank.hpp"
#include "core/validation.hpp"

namespace n4m::estimator {

struct BankDeleter {
    void operator()(n4m_operator_bank_t* b) const noexcept { n4m_operator_bank_destroy(b); }
};
struct PlanDeleter {
    void operator()(n4m_validation_plan_t* p) const noexcept { n4m_validation_plan_destroy(p); }
};
using BankPtr = std::unique_ptr<n4m_operator_bank_t, BankDeleter>;
using PlanPtr = std::unique_ptr<n4m_validation_plan_t, PlanDeleter>;

inline std::vector<std::int32_t> i32s(const std::vector<std::int64_t>& values) {
    std::vector<std::int32_t> out;
    out.reserve(values.size());
    for (std::int64_t v : values) out.push_back(to_i32(v));
    return out;
}

template <typename T>
std::int64_t size_of(const std::vector<T>& v) {
    return static_cast<std::int64_t>(v.size());
}

// One strict-linear operator list: op_kinds[i] with the parameters
// values[param_offsets[i] .. param_offsets[i + 1]).
struct Operators {
    std::vector<std::int32_t> kinds;
    std::vector<std::int32_t> offsets;
    std::vector<double> values;
};

inline Operators operators_of(const Params& params, const char* values_name) {
    return {i32s(params.get_ints("op_kinds")), i32s(params.get_ints("param_offsets")),
            params.get_doubles(values_name)};
}

inline n4m_status_t operator_bank(n4m_context_t* ctx, const Params& params, BankPtr& out) {
    const Operators ops = operators_of(params, "op_params");
    const std::size_t n = ops.kinds.size();
    bool valid = n > 0 && ops.offsets.size() == n + 1 && ops.offsets.front() == 0 &&
                 ops.offsets.back() == size_of(ops.values);
    for (std::size_t i = 0; valid && i < n; ++i) valid = ops.offsets[i] <= ops.offsets[i + 1];
    if (!valid) {
        set_error(ctx, "op_kinds, param_offsets and op_params do not describe an operator list");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_operator_bank_t* raw = nullptr;
    n4m_status_t st = n4m_operator_bank_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    for (std::size_t i = 0; st == N4M_OK && i < n; ++i) {
        const std::int32_t count = ops.offsets[i + 1] - ops.offsets[i];
        st = n4m_operator_bank_add(raw, static_cast<n4m_operator_kind_t>(ops.kinds[i]),
                                   count > 0 ? ops.values.data() + ops.offsets[i] : nullptr,
                                   count);
    }
    return st;
}

// The screened operator list, echoed in a fit result so hosts can describe the
// candidates without re-deriving the method's defaults: operator_kinds
// (N4M_OP_*), operator_param_offsets and operator_params (one column).
inline void set_operators(n4m_method_result_s& out, const std::vector<std::int32_t>& kinds,
                          const std::vector<std::int32_t>& offsets,
                          const std::vector<double>& values) {
    out.set_string_vector("operator_names", core::operator_names(kinds, offsets, values));
    out.set_int_vector("operator_kinds", kinds);
    out.set_int_vector("operator_param_offsets", offsets);
    out.set_double_matrix("operator_params", values, size_of(values), 1);
}

inline void set_operators(n4m_method_result_s& out, const Params& params) {
    const Operators ops = operators_of(params, "op_params");
    set_operators(out, ops.kinds, ops.offsets, ops.values);
}

// The caller's fold ids; returns the number of folds.
inline std::int32_t caller_folds(const FitInputs& in, std::vector<std::int32_t>& ids) {
    for (std::int64_t i = 0; i < in.X->rows; ++i) {
        ids[static_cast<std::size_t>(i)] = to_i32(in.fold_ids[i]);
    }
    return 1 + *std::max_element(ids.begin(), ids.end());
}

// Every row i is held out in fold ids[i] and trains the other folds.
inline n4m_status_t validation_plan(n4m_context_t* ctx, const std::vector<std::int32_t>& ids,
                                    std::int32_t n_folds, PlanPtr& out) {
    n4m_validation_plan_t* raw = nullptr;
    n4m_status_t st = n4m_validation_plan_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    st = n4m_validation_plan_set_n_samples(raw, size_of(ids));
    for (std::int32_t f = 0; st == N4M_OK && f < n_folds; ++f) {
        std::vector<std::int64_t> train, test;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            (ids[i] == f ? test : train).push_back(static_cast<std::int64_t>(i));
        }
        if (train.empty() || test.empty()) {
            set_error(ctx, "every fold must have test rows and leave train rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = n4m_validation_plan_add_fold(raw, train.data(), size_of(train), test.data(),
                                          size_of(test));
    }
    return st;
}

}  // namespace n4m::estimator
