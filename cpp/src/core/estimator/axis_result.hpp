// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Fit-result entries of the spectral coordinate contract of transformers that
// publish physical coordinates or positions (documented with n4m_estimator_fit_result in
// n4m/estimator.h). Not part of the public ABI.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/estimator/spec.hpp"
#include "core/method_result.hpp"

namespace n4m::estimator {

// Optional enum parameter of the resampler and splice correction: the unit
// the caller declares for the `axis` fit input (nm, um, cm-1, the labels of
// the axis unit conversion), or `unspecified` (the default when unset).
// Provenance only: it does not change any value.
inline constexpr const char* kParamAxisUnit = "axis_unit";
inline constexpr const char* kUnspecifiedUnit = "unspecified";

// The coordinate of each output column (1 x n_out double matrix).
inline constexpr const char* kResultAxis = "axis";
inline constexpr const char* kResultAxisPositions = "axis_positions";

inline void set_axis_positions(core::MethodResult& result, std::vector<double> positions) {
    const auto width = static_cast<std::int64_t>(positions.size());
    result.set_double_matrix(kResultAxisPositions, std::move(positions), 1, width);
}
// The unit label of `axis` when the method converts units (one string).
inline constexpr const char* kResultAxisUnit = "axis_unit";
// The `axis` fit-input values the fitted state keeps (1 x k double matrix),
// the input column of each (k int64) and, when the method declares it, the
// unit label it requires of them (one string).
inline constexpr const char* kResultFitAxis = "fit_axis";
inline constexpr const char* kResultFitAxisColumns = "fit_axis_columns";
inline constexpr const char* kResultFitAxisUnit = "fit_axis_unit";

// `columns` may be null: value i is input column i.
inline void set_fit_axis(core::MethodResult& result, const double* axis,
                         const std::int64_t* columns, std::int64_t n) {
    result.set_double_matrix(kResultFitAxis, std::vector<double>(axis, axis + n), 1, n);
    std::vector<std::int64_t> index(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
        index[static_cast<std::size_t>(i)] = columns != nullptr ? columns[i] : i;
    result.set_int64_vector(kResultFitAxisColumns, std::move(index));
}

// The label of the declared `axis_unit`, or nullptr when the method has no
// such parameter or it is `unspecified`: the fit axis then has no unit
// provenance and no unit entry is published (none is inferred).
inline const char* declared_axis_unit(const Params& params) {
    const std::int32_t i = param_index(params.spec(), kParamAxisUnit);
    if (i < 0) return nullptr;
    const char* unit = params.spec().params[i].choices[params.get_int(kParamAxisUnit)];
    return std::string(unit) == kUnspecifiedUnit ? nullptr : unit;
}

inline void set_output_axis(core::MethodResult& result, const double* axis, std::int64_t n) {
    result.set_double_matrix(kResultAxis, std::vector<double>(axis, axis + n), 1, n);
}

}  // namespace n4m::estimator
