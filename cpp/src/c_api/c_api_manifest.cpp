// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// n4m_method_manifest_json: the native manifest rendered once, in the
// library, so every binding and tool (CLI, Studio/Web node generators, DAG-ML
// controller specs) reads the same document.

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

#include "n4m/n4m.h"

#include "core/estimator/spec.hpp"

namespace {

void add_string(std::string& o, const char* s) {
    o += '"';
    for (; *s != '\0'; ++s) {
        const unsigned char c = static_cast<unsigned char>(*s);
        if (c == '"' || c == '\\') {
            o += '\\';
            o += static_cast<char>(c);
        } else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            o += buf;
        } else {
            o += static_cast<char>(c);
        }
    }
    o += '"';
}

// NaN (unset bound, or an optional value's default) is null.
void add_number(std::string& o, double v) {
    if (v != v) {
        o += "null";
        return;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    o += buf;
}

const char* param_type_name(int32_t t) {
    switch (t) {
        case N4M_METHOD_PARAM_INT: return "int";
        case N4M_METHOD_PARAM_DOUBLE: return "double";
        case N4M_METHOD_PARAM_BOOL: return "bool";
        case N4M_METHOD_PARAM_ENUM: return "enum";
        case N4M_METHOD_PARAM_INT_ARRAY: return "int_array";
        case N4M_METHOD_PARAM_STRING: return "string";
        default: return "double_array";
    }
}

n4m_status_t add_default(std::string& o, int32_t method, int32_t param,
                         const n4m_param_info_v1_t& pi) {
    const bool array = pi.type == N4M_METHOD_PARAM_INT_ARRAY ||
                       pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY;
    // A required parameter, or an optional one left unset by default.
    if (!pi.has_default || (!array && pi.default_length == 0)) {
        o += "null";
        return N4M_OK;
    }
    if (pi.type == N4M_METHOD_PARAM_STRING) {
        add_string(o, n4m::estimator::method_at(method)->params[param].default_string);
        return N4M_OK;
    }
    const auto n = static_cast<std::size_t>(pi.default_length);
    int64_t count = 0;
    if (array) o += '[';
    if (pi.type == N4M_METHOD_PARAM_DOUBLE || pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) {
        std::string values;
        double* buf = new double[n > 0 ? n : 1];
        const n4m_status_t st =
            n4m_method_param_default_double(method, param, buf, pi.default_length, &count);
        for (std::size_t k = 0; st == N4M_OK && k < n; ++k) {
            if (k > 0) values += ',';
            add_number(values, buf[k]);
        }
        delete[] buf;
        if (st != N4M_OK) return st;
        o += values;
    } else {
        int64_t* buf = new int64_t[n > 0 ? n : 1];
        const n4m_status_t st =
            n4m_method_param_default_int(method, param, buf, pi.default_length, &count);
        for (std::size_t k = 0; st == N4M_OK && k < n; ++k) {
            if (k > 0) o += ',';
            if (pi.type == N4M_METHOD_PARAM_BOOL) {
                o += buf[k] != 0 ? "true" : "false";
            } else if (pi.type == N4M_METHOD_PARAM_ENUM) {
                add_string(o, pi.choices[buf[k]]);
            } else {
                char tmp[24];
                std::snprintf(tmp, sizeof(tmp), "%" PRId64, buf[k]);
                o += tmp;
            }
        }
        delete[] buf;
        if (st != N4M_OK) return st;
    }
    if (array) o += ']';
    return N4M_OK;
}

void add_alignment(std::string& o, const n4m::estimator::MethodSpec& spec) {
    static constexpr const char* kAlignmentLabels[] = {
        "paired_rows", "independent_rows", "reference_rows", "single_row", "presence_mask"};
    for (std::int32_t k = 0; k < spec.n_target_domain_alignment; ++k) {
        const auto& rule = spec.target_domain_alignment[k];
        if (k) o += ',';
        o += "{\"alignment\":";
        add_string(o, kAlignmentLabels[rule.label]);
        if (rule.param >= 0) {
            const auto& param = spec.params[rule.param];
            o += ",\"parameter\":";
            add_string(o, param.name);
            o += ",\"values\":[";
            bool first = true;
            for (int v = 0; v < 64; ++v) {
                if ((rule.values & (std::uint64_t{1} << v)) == 0) continue;
                if (!first) o += ',';
                first = false;
                if (param.type == N4M_METHOD_PARAM_ENUM) add_string(o, param.choices[v]);
                else if (param.type == N4M_METHOD_PARAM_BOOL) o += v ? "true" : "false";
                else o += std::to_string(v);
            }
            o += ']';
        }
        o += '}';
    }
}

// Catalog presets: {"id","reference","fixed":{name:value},"defaults":{...}},
// values as labels, true/false, decimal integers or %.17g doubles.
void add_presets(std::string& o, const n4m::estimator::MethodSpec& spec) {
    for (std::int32_t k = 0; k < spec.n_presets; ++k) {
        const auto& preset = spec.presets[k];
        o += k > 0 ? ",{\"id\":" : "{\"id\":";
        add_string(o, preset.id);
        o += ",\"reference\":";
        add_string(o, preset.reference);
        for (const bool fixed : {true, false}) {
            o += fixed ? ",\"fixed\":{" : "},\"defaults\":{";
            bool first = true;
            for (std::int32_t v = 0; v < preset.n_values; ++v) {
                const auto& value = preset.values[v];
                if (value.fixed != fixed) continue;
                const auto& param = spec.params[value.param];
                if (!first) o += ',';
                first = false;
                add_string(o, param.name);
                o += ':';
                if (param.type == N4M_METHOD_PARAM_ENUM) {
                    add_string(o, param.choices[value.int_value]);
                } else if (param.type == N4M_METHOD_PARAM_BOOL) {
                    o += value.int_value != 0 ? "true" : "false";
                } else if (param.type == N4M_METHOD_PARAM_INT) {
                    char tmp[24];
                    std::snprintf(tmp, sizeof(tmp), "%" PRId64, value.int_value);
                    o += tmp;
                } else {
                    add_number(o, value.double_value);
                }
            }
        }
        o += "}}";
    }
}

// Augmenters whose output for a row depends on the values of the other rows of
// the call. Mixup combines rows; the Y spline takes its amplitude from all rows.
// The Poisson law of the detector rejects draws, so a row moves the draws of the next ones.
bool batch_dependent(const char* method_id) {
    for (const char* id : {"augmentation.mixup.mixup", "augmentation.mixup.local_mixup",
                           "augmentation.splines.spline_y_perturbations",
                           "augmentation.noise.detector_noise"}) {
        if (std::strcmp(id, method_id) == 0) return true;
    }
    return false;
}

n4m_status_t render(std::string& o) {
    static const char* const kRoles[] = {"transformer", "regressor",  "classifier",
                                         "selector",    "sample_filter", "splitter",
                                         "augmenter",   "generic"};
    static const char* const kCaps[] = {"transform", "predict", "predict_proba",
                                        "decision_function", "predict_labels",
                                        "selected_indices", "apply_mask", "serializable",
                                        "affine", "retains_training_rows",
                                        "affine_transform", "column_aligned",
                                        "inverse_transform"};
    static const char* const kInputs[] = {"y",      "labels", "sample_weight",
                                          "groups", "feature_groups", "blocks",
                                          "axis",   "target_domain",  "fold_ids",
                                          "external_parameter", "draws"};
    static const char* const kReq[] = {"none", "optional", "required"};
    int32_t count = 0;
    n4m_status_t st = n4m_method_count(&count);
    if (st != N4M_OK) return st;
    char abi[64];
    std::snprintf(abi, sizeof(abi), "{\"abi\":\"%u.%u.%u\",\"methods\":[",
                  n4m_get_abi_version_major(), n4m_get_abi_version_minor(),
                  n4m_get_abi_version_patch());
    o += abi;
    for (int32_t i = 0; i < count; ++i) {
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        st = n4m_method_info_v1(i, &info);
        if (st != N4M_OK) return st;
        o += i > 0 ? ",\n{\"method_id\":" : "\n{\"method_id\":";
        add_string(o, info.method_id);
        o += ",\"fq_name\":";
        add_string(o, info.fq_name);
        o += info.kind == N4M_METHOD_ESTIMATOR ? ",\"kind\":\"estimator\",\"roles\":["
                                               : ",\"kind\":\"procedure\",\"roles\":[";
        bool first = true;
        for (uint32_t r = 0; r < 8; ++r) {
            if ((info.roles & (1u << r)) == 0) continue;
            o += first ? "\"" : ",\"";
            o += kRoles[r];
            o += '"';
            first = false;
        }
        // Role interface -> DAG-ML node kind (docs/abi/estimator_roles.md);
        // generic procedures have none.
        o += "],\"node_kinds\":[";
        first = true;
        const auto kind = [&](uint32_t mask, const char* name) {
            if ((info.roles & mask) == 0) return;
            o += first ? "\"" : ",\"";
            o += name;
            o += '"';
            first = false;
        };
        kind(N4M_ROLE_REGRESSOR | N4M_ROLE_CLASSIFIER, "model");
        kind(N4M_ROLE_TRANSFORMER | N4M_ROLE_SELECTOR, "transform");
        kind(N4M_ROLE_SAMPLE_FILTER, "exclude");
        kind(N4M_ROLE_SPLITTER, "split");
        kind(N4M_ROLE_AUGMENTER, "augmentation");
        o += "],\"capabilities\":[";
        first = true;
        for (uint32_t c = 0; c < sizeof(kCaps) / sizeof(*kCaps); ++c) {
            if ((info.capabilities & (UINT64_C(1) << c)) == 0) continue;
            o += first ? "\"" : ",\"";
            o += kCaps[c];
            o += '"';
            first = false;
        }
        if (batch_dependent(info.method_id)) o += first ? "\"batch_dependent\"" : ",\"batch_dependent\"";
        o += "],\"state_format\":";
        add_string(o, info.state_format);
        o += ",\"inputs\":{";
        for (int k = 0; k < N4M_FIT_INPUT_COUNT; ++k) {
            if (k > 0) o += ',';
            add_string(o, kInputs[k]);
            o += ':';
            add_string(o, kReq[info.inputs[k]]);
        }
        o += "},\"required_when\":[";
        int32_t n_conditions = 0;
        st = n4m_method_input_condition_count(i, &n_conditions);
        if (st != N4M_OK) return st;
        for (int32_t c = 0; c < n_conditions; ++c) {
            n4m_input_condition_v1_t cond{};
            cond.struct_size = sizeof(cond);
            st = n4m_method_input_condition_v1(i, c, &cond);
            if (st != N4M_OK) return st;
            n4m_param_info_v1_t pi{};
            pi.struct_size = sizeof(pi);
            st = n4m_method_param_info_v1(i, cond.param, &pi);
            if (st != N4M_OK) return st;
            o += c > 0 ? ",{\"input\":" : "{\"input\":";
            add_string(o, kInputs[cond.input]);
            o += ",\"parameter\":";
            add_string(o, pi.name);
            o += ",\"values\":[";
            for (int32_t v = 0; v < cond.n_values; ++v) {
                if (v > 0) o += ',';
                const int64_t value = cond.values[v];
                if (pi.type == N4M_METHOD_PARAM_ENUM) {
                    add_string(o, pi.choices[value]);
                } else if (pi.type == N4M_METHOD_PARAM_BOOL) {
                    o += value != 0 ? "true" : "false";
                } else {
                    char tmp[24];
                    std::snprintf(tmp, sizeof(tmp), "%" PRId64, value);
                    o += tmp;
                }
            }
            o += "]}";
        }
        o += "],\"params\":[";
        for (int32_t p = 0; p < info.n_params; ++p) {
            n4m_param_info_v1_t pi{};
            pi.struct_size = sizeof(pi);
            st = n4m_method_param_info_v1(i, p, &pi);
            if (st != N4M_OK) return st;
            o += p > 0 ? ",{\"name\":" : "{\"name\":";
            add_string(o, pi.name);
            o += ",\"type\":\"";
            o += param_type_name(pi.type);
            o += pi.has_default ? "\",\"required\":false,\"default\":"
                                : "\",\"required\":true,\"default\":";
            st = add_default(o, i, p, pi);
            if (st != N4M_OK) return st;
            o += ",\"min\":";
            add_number(o, pi.min_value);
            o += ",\"max\":";
            add_number(o, pi.max_value);
            o += ",\"choices\":[";
            for (int32_t c = 0; c < pi.n_choices; ++c) {
                if (c > 0) o += ',';
                add_string(o, pi.choices[c]);
            }
            o += pi.recorded != 0 ? "],\"recorded\":true" : "],\"recorded\":false";
            const auto* spec = n4m::estimator::method_at(i);
            const auto& param = spec->params[p];
            if (param.active_parameter >= 0) {
                const auto& control = spec->params[param.active_parameter];
                o += ",\"active_when\":{\"parameter\":";
                add_string(o, control.name);
                o += ",\"values\":[";
                bool first_choice = true;
                for (int32_t c = 0; c < control.n_choices; ++c) {
                    if ((param.active_choices & (std::uint64_t{1} << c)) == 0) continue;
                    if (!first_choice) o += ',';
                    add_string(o, control.choices[c]);
                    first_choice = false;
                }
                o += "]}";
            }
            o += '}';
        }
        const auto& method = *n4m::estimator::method_at(i);
        o += "],\"axis_unit_required\":";
        if (method.axis_unit_required) add_string(o, method.axis_unit_required);
        else o += "null";
        o += ",\"selection_outputs\":[";
        for (int32_t k = 0; k < method.n_selection_outputs; ++k) {
            if (k) o += ',';
            add_string(o, method.selection_outputs[k]);
        }
        o += "],\"target_domain_alignment\":[";
        add_alignment(o, method);
        o += "],\"presets\":[";
        add_presets(o, method);
        o += ']';
        if (!method.x_required) o += ",\"x_required\":false";
        if (method.named_inputs) {
            o += ",\"named_inputs\":";
            o += method.named_inputs;
        }
        if (method.queries) {
            o += ",\"queries\":";
            o += method.queries;
        }
        o += '}';
    }
    o += "\n]}\n";
    return N4M_OK;
}

}  // namespace

extern "C" N4M_API n4m_status_t n4m_method_manifest_json(char* out, size_t capacity,
                                                         size_t* out_size) {
    if (out_size == nullptr) return N4M_ERR_NULL_POINTER;
    try {
        std::string json;
        const n4m_status_t st = render(json);
        if (st != N4M_OK) return st;
        *out_size = json.size();
        if (out == nullptr) return N4M_OK;
        if (capacity < json.size()) return N4M_ERR_INVALID_ARGUMENT;
        std::memcpy(out, json.data(), json.size());
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}
