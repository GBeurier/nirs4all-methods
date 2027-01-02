// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Compiled method manifest and typed parameter storage.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "core/common/context.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/spec.hpp"
#include "core/model.hpp"

namespace n4m::estimator {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
// Namespace-scope const arrays have internal linkage; the factory
// declarations resolve to the adapter translation units.
#include "core/estimator/generated_manifest.inc"

namespace {
constexpr std::int32_t kMethodCount =
    static_cast<std::int32_t>(sizeof(kMethods) / sizeof(kMethods[0]));

bool is_int_type(n4m_method_param_type_t t) noexcept {
    return t == N4M_METHOD_PARAM_INT || t == N4M_METHOD_PARAM_BOOL || t == N4M_METHOD_PARAM_ENUM ||
           t == N4M_METHOD_PARAM_INT_ARRAY;
}
bool is_array_type(n4m_method_param_type_t t) noexcept {
    return t == N4M_METHOD_PARAM_INT_ARRAY || t == N4M_METHOD_PARAM_DOUBLE_ARRAY;
}
bool in_bounds(const ParamSpec& p, double v) noexcept {
    return std::isfinite(v) && (std::isnan(p.min_value) || v >= p.min_value) &&
           (std::isnan(p.max_value) || v <= p.max_value);
}
// A NaN default marks an optional value as unused; NaN is then accepted.
bool unset_marker(const ParamSpec& p, double v) noexcept {
    return std::isnan(v) && p.type == N4M_METHOD_PARAM_DOUBLE && p.has_default &&
           std::isnan(p.default_double[0]);
}
}  // namespace

std::int32_t method_count() noexcept { return kMethodCount; }

const MethodSpec* method_at(std::int32_t index) noexcept {
    return index >= 0 && index < kMethodCount ? &kMethods[index] : nullptr;
}

std::int32_t method_index(const char* method_id) noexcept {
    if (method_id == nullptr) return -1;
    // The generated manifest is ordered by method ID.
    const auto* end = kMethods + kMethodCount;
    const auto* found = std::lower_bound(kMethods, end, method_id,
        [](const MethodSpec& spec, const char* id) { return std::strcmp(spec.method_id, id) < 0; });
    return found != end && std::strcmp(found->method_id, method_id) == 0
               ? static_cast<std::int32_t>(found - kMethods)
               : -1;
}

std::int32_t param_index(const MethodSpec& spec, const char* name) noexcept {
    if (name == nullptr) return -1;
    for (std::int32_t i = 0; i < spec.n_params; ++i) {
        if (std::strcmp(spec.params[i].name, name) == 0) return i;
    }
    return -1;
}

Params::Params(const MethodSpec& spec) : spec_(&spec), values_(static_cast<std::size_t>(spec.n_params)) {}

const ParamSpec& Params::checked(const char* name, std::int32_t* index) const {
    const std::int32_t i = param_index(*spec_, name);
    if (i < 0) throw std::logic_error("unknown estimator parameter");
    *index = i;
    return spec_->params[i];
}

n4m_status_t Params::set_ints(const char* name, n4m_method_param_type_t type, const std::int64_t* v,
                              std::int64_t n) {
    const std::int32_t i = param_index(*spec_, name);
    // An empty array may come without storage (values NULL, n 0).
    if (i < 0 || i >= spec_->public_count()) return N4M_ERR_INVALID_ARGUMENT;
    if (v == nullptr && n != 0) return N4M_ERR_NULL_POINTER;
    const ParamSpec& p = spec_->params[i];
    // Before fractional PCA, callers supplied the component count with set_int.
    if (type == N4M_METHOD_PARAM_INT && p.type == N4M_METHOD_PARAM_DOUBLE && n == 1 &&
        std::strcmp(p.name, "pca_components") == 0) {
        const double count = static_cast<double>(*v);
        return set_doubles(name, p.type, &count, 1);
    }
    if (p.type != type || (is_array_type(type) ? n < 0 : n != 1)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (std::int64_t k = 0; k < n; ++k) {
        const double as_double = static_cast<double>(v[k]);
        if (type == N4M_METHOD_PARAM_BOOL && v[k] != 0 && v[k] != 1) return N4M_ERR_INVALID_ARGUMENT;
        if ((type == N4M_METHOD_PARAM_INT || type == N4M_METHOD_PARAM_INT_ARRAY) && !in_bounds(p, as_double)) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (type == N4M_METHOD_PARAM_ENUM && (v[k] < 0 || v[k] >= p.n_choices)) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    ParamValue& value = values_[static_cast<std::size_t>(i)];
    value.ints.assign(v, v + n);
    value.doubles.clear();
    value.set = true;
    return N4M_OK;
}

n4m_status_t Params::set_doubles(const char* name, n4m_method_param_type_t type, const double* v,
                                 std::int64_t n) {
    const std::int32_t i = param_index(*spec_, name);
    // An empty array may come without storage (values NULL, n 0).
    if (i < 0 || i >= spec_->public_count()) return N4M_ERR_INVALID_ARGUMENT;
    if (v == nullptr && n != 0) return N4M_ERR_NULL_POINTER;
    const ParamSpec& p = spec_->params[i];
    if (p.type != type || (is_array_type(type) ? n < 0 : n != 1)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    for (std::int64_t k = 0; k < n; ++k) {
        if (!in_bounds(p, v[k]) && !unset_marker(p, v[k])) return N4M_ERR_INVALID_ARGUMENT;
    }
    ParamValue& value = values_[static_cast<std::size_t>(i)];
    value.doubles.assign(v, v + n);
    value.ints.clear();
    value.set = true;
    return N4M_OK;
}

n4m_status_t Params::set_string(const char* name, const char* value) {
    if (!name || !value) return N4M_ERR_NULL_POINTER;
    const auto i = param_index(*spec_, name);
    if (i < 0 || i >= spec_->public_count() || spec_->params[i].type != N4M_METHOD_PARAM_STRING)
        return N4M_ERR_INVALID_ARGUMENT;
    raw(i).text = value;
    raw(i).set = true;
    return N4M_OK;
}

const char* Params::get_string(const char* name) const noexcept {
    const auto i = name ? param_index(*spec_, name) : -1;
    if (i < 0 || spec_->params[i].type != N4M_METHOD_PARAM_STRING) return nullptr;
    return raw(i).set ? raw(i).text.c_str() : spec_->params[i].default_string;
}

n4m_status_t Params::set_enum(const char* name, const char* choice) {
    const std::int32_t i = param_index(*spec_, name);
    if (i < 0 || choice == nullptr) return i < 0 ? N4M_ERR_INVALID_ARGUMENT : N4M_ERR_NULL_POINTER;
    const ParamSpec& p = spec_->params[i];
    if (p.type != N4M_METHOD_PARAM_ENUM) return N4M_ERR_INVALID_ARGUMENT;
    for (std::int64_t k = 0; k < p.n_choices; ++k) {
        if (std::strcmp(p.choices[k], choice) == 0) return set_ints(name, N4M_METHOD_PARAM_ENUM, &k, 1);
    }
    return N4M_ERR_INVALID_ARGUMENT;
}

bool Params::at_default(std::int32_t index) const noexcept {
    const ParamSpec& p = spec_->params[index];
    const ParamValue& v = values_[static_cast<std::size_t>(index)];
    if (!v.set) return true;
    if (!p.has_default) return false;
    if (p.type == N4M_METHOD_PARAM_STRING) return v.text == p.default_string;
    const auto n = static_cast<std::size_t>(p.default_length);
    if (is_int_type(p.type)) {
        return v.ints.size() == n && std::equal(v.ints.begin(), v.ints.end(), p.default_int);
    }
    if (v.doubles.size() != n) return false;
    for (std::size_t k = 0; k < n; ++k) {
        const double a = v.doubles[k], b = p.default_double[k];
        if (a != b && !(std::isnan(a) && std::isnan(b))) return false;
    }
    return true;
}

const PresetValue* Params::preset_value(std::int32_t index) const noexcept {
    if (spec_->preset_param < 0) return nullptr;
    const ParamValue& choice = values_[static_cast<std::size_t>(spec_->preset_param)];
    const std::int64_t k = choice.set ? choice.ints[0] : 0;
    if (k <= 0 || k > spec_->n_presets) return nullptr;
    const PresetSpec& preset = spec_->presets[k - 1];
    for (std::int32_t v = 0; v < preset.n_values; ++v) {
        if (preset.values[v].param == index) return &preset.values[v];
    }
    return nullptr;
}

bool Params::equals_preset(std::int32_t index, const PresetValue& v) const noexcept {
    const ParamValue& raw = values_[static_cast<std::size_t>(index)];
    if (spec_->params[index].type == N4M_METHOD_PARAM_DOUBLE) {
        return raw.doubles.size() == 1 && raw.doubles[0] == v.double_value;
    }
    return raw.ints.size() == 1 && raw.ints[0] == v.int_value;
}

std::int64_t Params::resolved_int(std::int32_t index) const noexcept {
    if (explicit_value(index)) return values_[static_cast<std::size_t>(index)].ints[0];
    if (const PresetValue* v = preset_value(index)) return v->int_value;
    const ParamValue& raw = values_[static_cast<std::size_t>(index)];
    return raw.set ? raw.ints[0] : spec_->params[index].default_int[0];
}

n4m_status_t Params::validate(n4m_context_t* ctx, const char* step) const noexcept {
    const char* prefix = step == nullptr ? "" : step;
    const char* sep = step == nullptr ? "" : ": ";
    for (std::int32_t i = 0; i < spec_->n_params; ++i) {
        const ParamSpec& param = spec_->params[i];
        if (!values_[static_cast<std::size_t>(i)].set) {
            if (param.has_default) continue;
            if (ctx) ctx->set_errorf("%s%smissing required parameter '%s'", prefix, sep, param.name);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        // A preset's fixed value is the convention it reproduces: an explicit
        // other value contradicts it (an explicit catalog default counts as unset).
        const PresetValue* preset = preset_value(i);
        if (preset != nullptr && preset->fixed && explicit_value(i) && !equals_preset(i, *preset)) {
            if (ctx) {
                char fixed[64];
                if (param.type == N4M_METHOD_PARAM_ENUM) {
                    std::snprintf(fixed, sizeof(fixed), "%s", param.choices[preset->int_value]);
                } else if (param.type == N4M_METHOD_PARAM_BOOL) {
                    std::snprintf(fixed, sizeof(fixed), "%s", preset->int_value != 0 ? "true" : "false");
                } else if (param.type == N4M_METHOD_PARAM_INT) {
                    std::snprintf(fixed, sizeof(fixed), "%lld", static_cast<long long>(preset->int_value));
                } else {
                    std::snprintf(fixed, sizeof(fixed), "%.17g", preset->double_value);
                }
                const ParamSpec& selector = spec_->params[spec_->preset_param];
                ctx->set_errorf("%s%sparameter '%s' is fixed to %s by preset='%s'", prefix, sep,
                                param.name, fixed, selector.choices[resolved_int(spec_->preset_param)]);
            }
            return N4M_ERR_INVALID_ARGUMENT;
        }
        // An inactive parameter at its default carries no information: the
        // resolved parameters of an estimator (n4m_estimator_get_params, N4ME
        // import) therefore round-trip through create. Only an explicit
        // non-default value under a profile that ignores it is refused. A
        // preset's value is inert when the other choices make it inactive, and
        // so is the same value sent back explicitly.
        if (param.active_parameter < 0 || at_default(i)) continue;
        if (preset != nullptr && equals_preset(i, *preset)) continue;
        const auto control = static_cast<std::size_t>(param.active_parameter);
        const ParamSpec& controller = spec_->params[control];
        const std::int64_t choice = resolved_int(param.active_parameter);
        if ((param.active_choices & (std::uint64_t{1} << choice)) == 0) {
            if (ctx) {
                ctx->set_errorf("%s%sparameter '%s' is inactive when %s='%s'", prefix, sep,
                                param.name, controller.name, controller.choices[choice]);
            }
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

bool Params::elided(std::int32_t index) const noexcept {
    const ParamSpec& p = spec_->params[index];
    if (!p.elided && (!p.optional || p.type != N4M_METHOD_PARAM_ENUM)) return false;
    // A preset value differs from the default: the resolved value is written.
    if (!explicit_value(index) && preset_value(index) != nullptr) return false;
    const ParamValue& v = values_[static_cast<std::size_t>(index)];
    if (p.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) return !v.set || v.doubles.empty();
    if (p.type == N4M_METHOD_PARAM_DOUBLE)
        return !v.set || (v.doubles.size() == 1 && v.doubles[0] == p.default_double[0]);
    return !v.set ||
           (v.ints.size() == static_cast<std::size_t>(p.default_length) &&
            (v.ints.empty() || v.ints[0] == p.default_int[0]));
}

bool Params::resolved(std::int32_t index, std::vector<std::int64_t>* ints,
                      std::vector<double>* doubles) const {
    const ParamSpec& p = spec_->params[index];
    const ParamValue& v = values_[static_cast<std::size_t>(index)];
    if (p.type == N4M_METHOD_PARAM_STRING) return false;
    if (!explicit_value(index)) {
        if (const PresetValue* preset = preset_value(index)) {
            if (p.type == N4M_METHOD_PARAM_DOUBLE) {
                doubles->assign(1, preset->double_value);
                ints->clear();
            } else {
                ints->assign(1, preset->int_value);
                doubles->clear();
            }
            return true;
        }
    }
    if (v.set) {
        *ints = v.ints;
        *doubles = v.doubles;
        return true;
    }
    if (!p.has_default) return false;
    if (is_int_type(p.type)) {
        ints->assign(p.default_int, p.default_int + p.default_length);
        doubles->clear();
    } else {
        doubles->assign(p.default_double, p.default_double + p.default_length);
        ints->clear();
    }
    return true;
}

std::vector<std::int64_t> Params::get_ints(const char* name) const {
    std::int32_t i = 0;
    const ParamSpec& p = checked(name, &i);
    std::vector<std::int64_t> ints;
    std::vector<double> doubles;
    if (!is_int_type(p.type) || !resolved(i, &ints, &doubles)) {
        throw std::logic_error("estimator parameter is not an integer or has no value");
    }
    return ints;
}

std::vector<double> Params::get_doubles(const char* name) const {
    std::int32_t i = 0;
    const ParamSpec& p = checked(name, &i);
    std::vector<std::int64_t> ints;
    std::vector<double> doubles;
    if (is_int_type(p.type) || !resolved(i, &ints, &doubles)) {
        throw std::logic_error("estimator parameter is not a double or has no value");
    }
    return doubles;
}

std::int64_t Params::get_int(const char* name) const { return get_ints(name).at(0); }
double Params::get_double(const char* name) const { return get_doubles(name).at(0); }

bool Params::input_required(std::int32_t input) const {
    if (spec_->inputs[input] == N4M_INPUT_REQUIRED) return true;
    for (std::int32_t c = 0; c < spec_->n_conditions; ++c) {
        const InputCondition& cond = spec_->conditions[c];
        if (cond.input != input) continue;
        const std::int64_t value = get_int(spec_->params[cond.param].name);
        for (std::int32_t v = 0; v < cond.n_values; ++v) {
            if (cond.values[v] == value) return true;
        }
    }
    return false;
}

n4m_status_t Adapter::output_columns(n4m_context_t* ctx, const Params& params, std::int64_t width,
                                     Columns& out) const {
    if (components_bounded_) {
        const n4m_status_t st =
            core::check_component_bound(*ctx, params.get_int("n_components"), width);
        if (st != N4M_OK) return st;
    }
    return columns(ctx, params, width, out);
}

void set_error(n4m_context_t* ctx, const char* message) noexcept {
    if (ctx != nullptr) ctx->set_error(message);
}

void set_error_named(n4m_context_t* ctx, const char* what, const char* name) noexcept {
    if (ctx != nullptr) ctx->set_errorf("%s '%s'", what, name != nullptr ? name : "");
}

n4m_status_t check_input_view(n4m_context_t* ctx, const n4m_matrix_view_t* view,
                              const char* name) noexcept {
    const char* problem = nullptr;
    n4m_status_t st = N4M_OK;
    if (view == nullptr) {
        problem = "is NULL";
        st = N4M_ERR_NULL_POINTER;
    } else if ((st = n4m_matrix_view_validate(view)) != N4M_OK) {
        problem = "is not a valid view";
    } else if (view->dtype != N4M_DTYPE_F64) {
        problem = "must hold float64 values";
        st = N4M_ERR_DTYPE_MISMATCH;
    }
    if (problem != nullptr && ctx != nullptr) ctx->set_errorf("matrix '%s' %s", name, problem);
    return st;
}

n4m_status_t check_finite(n4m_context_t* ctx, const n4m_matrix_view_t* view,
                          const char* name) noexcept {
    const auto* v = view != nullptr ? static_cast<const double*>(view->data) : nullptr;
    for (std::int64_t i = 0; v != nullptr && i < view->rows; ++i) {
        for (std::int64_t j = 0; j < view->cols; ++j) {
            if (std::isfinite(v[i * view->row_stride + j * view->col_stride])) continue;
            if (ctx != nullptr) {
                ctx->set_errorf("%s contains NaN or Inf at row %lld col %lld", name,
                                static_cast<long long>(i), static_cast<long long>(j));
            }
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

n4m_status_t check_finite(n4m_context_t* ctx, const Params& params, const FitInputs& in) {
    n4m_status_t st = check_finite(ctx, in.X, "X");
    if (st == N4M_OK) st = check_finite(ctx, in.X_target, "target_domain");
    // EPO reads external_parameter in place of y.
    const bool reads_y = params.requires_y() && in.external_parameter == nullptr;
    return st == N4M_OK && reads_y ? check_finite(ctx, in.Y, "y") : st;
}

n4m_status_t contradicts(n4m_context_t* ctx, const char* name) noexcept {
    set_error_named(ctx, "N4ME parameter contradicts the fitted state", name);
    return N4M_ERR_CORRUPT_BUFFER;
}

n4m_status_t check_int(n4m_context_t* ctx, const Params& params, const char* name,
                       std::int64_t state) {
    if (param_index(params.spec(), name) < 0 || params.get_int(name) == state) return N4M_OK;
    return contradicts(ctx, name);
}

n4m_status_t check_double(n4m_context_t* ctx, const Params& params, const char* name,
                          double state) {
    if (param_index(params.spec(), name) < 0 || params.get_double(name) == state) return N4M_OK;
    return contradicts(ctx, name);
}

}  // namespace n4m::estimator
