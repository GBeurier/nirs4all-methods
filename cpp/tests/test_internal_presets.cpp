// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal test of catalog preset resolution (core/estimator/registry.cpp,
// hidden in libn4m, hence linked into n4m_internal_tests) over a synthetic
// method spec, then over every preset of the compiled catalog registry
// (test_preset_resolution). The public-API N4ME round trip of a preset lives
// in test_estimator.cpp (test_preset_n4me_round_trip).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core/estimator/spec.hpp"

int run_internal_presets_tests();

namespace {

using n4m::estimator::MethodSpec;
using n4m::estimator::Params;
using n4m::estimator::ParamSpec;
using n4m::estimator::PresetSpec;
using n4m::estimator::PresetValue;

int g_failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL presets: %s\n", what);
    ++g_failures;
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
const std::int64_t kModeDefault[] = {0};
const std::int64_t kKDefault[] = {3};
const double kTolDefault[] = {0.5};
const std::int64_t kFlagDefault[] = {0};
const std::int64_t kPresetDefault[] = {0};
const char* const kModeChoices[] = {"a", "b", "c"};
const char* const kPresetChoices[] = {"none", "p1", "p2"};

// mode (elided enum), k (int, active for mode=a), tol (double), flag (bool),
// then the generated preset enum.
const ParamSpec kParams[] = {
    {"mode", N4M_METHOD_PARAM_ENUM, true, kModeDefault, nullptr, 1, kNaN, kNaN, kModeChoices, 3,
     false, false, true},
    {"k", N4M_METHOD_PARAM_INT, true, kKDefault, nullptr, 1, 1.0, 10.0, nullptr, 0, false, false,
     false, 0, UINT64_C(1)},
    {"tol", N4M_METHOD_PARAM_DOUBLE, true, nullptr, kTolDefault, 1, kNaN, kNaN, nullptr, 0, false,
     false},
    {"flag", N4M_METHOD_PARAM_BOOL, true, kFlagDefault, nullptr, 1, kNaN, kNaN, nullptr, 0, false,
     false},
    {"preset", N4M_METHOD_PARAM_ENUM, true, kPresetDefault, nullptr, 1, kNaN, kNaN,
     kPresetChoices, 3, false, false, true},
};
// p1 fixes mode=b (k becomes inactive) and defaults k=5, tol=0.25.
const PresetValue kP1[] = {{0, INT64_C(1), 0.0, true}, {1, INT64_C(5), 0.0, false},
                           {2, INT64_C(0), 0.25, false}};
// p2 fixes flag=true and tol=0.125.
const PresetValue kP2[] = {{3, INT64_C(1), 0.0, true}, {2, INT64_C(0), 0.125, true}};
const PresetSpec kPresets[] = {{"p1", "Package 1.0 p1", kP1, 3}, {"p2", "Package 2.0 p2", kP2, 2}};

MethodSpec make_spec() {
    MethodSpec spec{};
    spec.method_id = "test.presets";
    spec.fq_name = "test.presets";
    spec.kind = N4M_METHOD_ESTIMATOR;
    spec.params = kParams;
    spec.n_params = 5;
    spec.state_format = "";
    spec.presets = kPresets;
    spec.n_presets = 2;
    spec.preset_param = 4;
    return spec;
}

bool refused_with(n4m_context_t* ctx, const Params& params, const char* message) {
    if (params.validate(ctx) != N4M_ERR_INVALID_ARGUMENT) return false;
    const char* error = n4m_context_last_error(ctx);
    return error != nullptr && std::strstr(error, message) != nullptr;
}

// A scalar value of parameter `param` as its storage: ints for INT/BOOL/ENUM,
// doubles for DOUBLE.
struct Scalar {
    std::int64_t i = 0;
    double d = 0.0;
};

bool is_double(const ParamSpec& p) { return p.type == N4M_METHOD_PARAM_DOUBLE; }

Scalar default_of(const ParamSpec& p) {
    return is_double(p) ? Scalar{0, p.default_double[0]} : Scalar{p.default_int[0], 0.0};
}

Scalar value_of(const PresetValue& v) { return {v.int_value, v.double_value}; }

void set_scalar(Params& params, const ParamSpec& p, Scalar v) {
    const n4m_status_t st = is_double(p) ? params.set_doubles(p.name, p.type, &v.d, 1)
                                         : params.set_ints(p.name, p.type, &v.i, 1);
    expect(st == N4M_OK, "set a preset parameter");
}

bool resolves_to(const Params& params, std::int32_t index, Scalar v) {
    std::vector<std::int64_t> ints;
    std::vector<double> doubles;
    if (!params.resolved(index, &ints, &doubles)) return false;
    const ParamSpec& p = params.spec().params[index];
    if (!is_double(p)) return ints.size() == 1 && ints[0] == v.i;
    // Unset optional thresholds and fractions use NaN as the catalog default.
    return doubles.size() == 1 &&
           (doubles[0] == v.d || (std::isnan(doubles[0]) && std::isnan(v.d)));
}

bool admissible(const ParamSpec& p, double v) {
    return std::isfinite(v) && (std::isnan(p.min_value) || v >= p.min_value) &&
           (std::isnan(p.max_value) || v <= p.max_value);
}

// An admissible value other than `a` and `b`, if the parameter has one.
bool third_value(const ParamSpec& p, Scalar a, Scalar b, Scalar* out) {
    if (p.type == N4M_METHOD_PARAM_ENUM) {
        for (std::int64_t c = 0; c < p.n_choices; ++c) {
            if (c != a.i && c != b.i) return (*out = {c, 0.0}), true;
        }
        return false;
    }
    if (p.type == N4M_METHOD_PARAM_BOOL) return false;
    if (p.type == N4M_METHOD_PARAM_INT) {
        for (const std::int64_t c : {b.i + 1, b.i - 1, b.i + 2, b.i - 2}) {
            if (c != a.i && c != b.i && admissible(p, static_cast<double>(c))) {
                return (*out = {c, 0.0}), true;
            }
        }
        return false;
    }
    for (const double c : {b.d + 1.0, b.d - 1.0, 0.5 * (a.d + b.d), 2.0 * b.d}) {
        if (c != a.d && c != b.d && admissible(p, c)) return (*out = {0, c}), true;
    }
    return false;
}

// Required parameters (no catalog default) get an admissible placeholder, so
// validation reaches the preset rules.
void fill_required(Params& params) {
    const MethodSpec& spec = params.spec();
    for (std::int32_t i = 0; i < spec.n_params; ++i) {
        const ParamSpec& p = spec.params[i];
        if (p.has_default) continue;
        const double lo = std::isnan(p.min_value) ? 1.0 : std::fmax(p.min_value, 1.0);
        const double value = std::isnan(p.max_value) ? lo : std::fmin(lo, p.max_value);
        const auto as_int = static_cast<std::int64_t>(std::ceil(value));
        n4m_status_t st = N4M_OK;
        switch (p.type) {
            case N4M_METHOD_PARAM_DOUBLE:
            case N4M_METHOD_PARAM_DOUBLE_ARRAY: st = params.set_doubles(p.name, p.type, &value, 1); break;
            case N4M_METHOD_PARAM_ENUM:
            case N4M_METHOD_PARAM_BOOL: {
                const std::int64_t zero = 0;
                st = params.set_ints(p.name, p.type, &zero, 1);
                break;
            }
            default: st = params.set_ints(p.name, p.type, &as_int, 1);
        }
        expect(st == N4M_OK, "fill a required parameter");
    }
}

// Every preset of the compiled registry: (i) the preset alone validates and
// resolves its values (catalog defaults elsewhere); (ii) the same values sent
// explicitly resolve identically; (iii) another value of a fixed entry is
// refused; (iv) another value of a default entry overrides it.
void test_preset_resolution(n4m_context_t* ctx) {
    for (std::int32_t m = 0; m < n4m::estimator::method_count(); ++m) {
        const MethodSpec& spec = *n4m::estimator::method_at(m);
        for (std::int32_t k = 0; k < spec.n_presets; ++k) {
            const PresetSpec& preset = spec.presets[k];
            const std::string where = std::string(spec.method_id) + " preset=" + preset.id;
            const auto expected = [&](std::int32_t i) -> const PresetValue* {
                for (std::int32_t v = 0; v < preset.n_values; ++v) {
                    if (preset.values[v].param == i) return &preset.values[v];
                }
                return nullptr;
            };
            const auto base = [&]() {
                Params params(spec);
                expect(params.set_enum("preset", preset.id) == N4M_OK, where.c_str());
                fill_required(params);
                return params;
            };
            const auto check_resolved = [&](const Params& params, const char* what) {
                for (std::int32_t i = 0; i < spec.n_params; ++i) {
                    const ParamSpec& p = spec.params[i];
                    if (i == spec.preset_param || !p.has_default || p.default_length != 1 ||
                        p.type == N4M_METHOD_PARAM_INT_ARRAY ||
                        p.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) {
                        continue;
                    }
                    const PresetValue* v = expected(i);
                    if (!resolves_to(params, i, v ? value_of(*v) : default_of(p))) {
                        expect(false, (where + " " + what + " " + p.name).c_str());
                    }
                }
            };
            const auto validates = [&](const Params& params) {
                return params.validate(ctx) == N4M_OK;
            };
            Params alone = base();
            expect(validates(alone), (where + " (i) validates").c_str());
            check_resolved(alone, "(i)");
            Params explicit_values = base();
            for (std::int32_t v = 0; v < preset.n_values; ++v) {
                const ParamSpec& p = spec.params[preset.values[v].param];
                if (preset.values[v].param >= spec.public_count()) {
                    expect(explicit_values.set_enum(p.name, p.choices[preset.values[v].int_value])
                               == N4M_ERR_INVALID_ARGUMENT, where.c_str());
                    continue;
                }
                set_scalar(explicit_values, p, value_of(preset.values[v]));
            }
            expect(validates(explicit_values), (where + " (ii) validates").c_str());
            check_resolved(explicit_values, "(ii)");
            for (std::int32_t v = 0; v < preset.n_values; ++v) {
                const PresetValue& value = preset.values[v];
                if (value.param >= spec.public_count()) continue;
                const ParamSpec& p = spec.params[value.param];
                Scalar other;
                if (!third_value(p, default_of(p), value_of(value), &other)) continue;
                Params changed = base();
                set_scalar(changed, p, other);
                if (value.fixed) {
                    expect(refused_with(ctx, changed, "fixed to"), (where + " (iii) " + p.name).c_str());
                } else {
                    expect(resolves_to(changed, value.param, other),
                           (where + " (iv) " + p.name).c_str());
                }
            }
        }
    }
}

}  // namespace

int run_internal_presets_tests() {
    n4m_context_t* ctx = nullptr;
    if (n4m_context_create(&ctx) != N4M_OK) return 1;
    const MethodSpec spec = make_spec();

    {  // No preset: catalog defaults, everything elided.
        Params p(spec);
        expect(p.validate(ctx) == N4M_OK, "defaults validate");
        expect(p.get_int("mode") == 0 && p.get_int("k") == 3 && p.get_double("tol") == 0.5 &&
                   !p.get_bool("flag"),
               "defaults resolve");
        expect(p.elided(0) && p.elided(4), "defaults are elided");
    }
    {  // p1 alone: preset values; k is inert under the fixed mode=b.
        Params p(spec);
        p.set_enum("preset", "p1");
        expect(p.validate(ctx) == N4M_OK, "p1 validates");
        expect(p.get_int("mode") == 1 && p.get_int("k") == 5 && p.get_double("tol") == 0.25,
               "p1 resolves");
        expect(!p.elided(0) && !p.elided(4), "p1 writes mode and preset");
    }
    {  // An explicit catalog default counts as unset under a preset.
        Params p(spec);
        p.set_enum("preset", "p1");
        p.set_enum("mode", "a");
        const std::int64_t k = 3;
        p.set_ints("k", N4M_METHOD_PARAM_INT, &k, 1);
        expect(p.validate(ctx) == N4M_OK && p.get_int("mode") == 1 && p.get_int("k") == 5,
               "explicit defaults keep the preset values");
    }
    {  // Resolved values sent back explicitly validate (get_params, N4ME).
        Params p(spec);
        p.set_enum("preset", "p1");
        p.set_enum("mode", "b");
        const std::int64_t k = 5;
        const double tol = 0.25;
        p.set_ints("k", N4M_METHOD_PARAM_INT, &k, 1);
        p.set_doubles("tol", N4M_METHOD_PARAM_DOUBLE, &tol, 1);
        expect(p.validate(ctx) == N4M_OK, "resolved preset values round-trip");
    }
    {  // Another value of a fixed parameter contradicts the preset.
        Params p(spec);
        p.set_enum("preset", "p1");
        p.set_enum("mode", "c");
        expect(refused_with(ctx, p, "parameter 'mode' is fixed to b by preset='p1'"),
               "fixed enum refused");
        Params q(spec);
        q.set_enum("preset", "p2");
        const double tol = 0.3;
        q.set_doubles("tol", N4M_METHOD_PARAM_DOUBLE, &tol, 1);
        expect(refused_with(ctx, q, "parameter 'tol' is fixed to 0.125 by preset='p2'"),
               "fixed double refused");
    }
    {  // A preset default is overridable; an explicit default bool stays fixed.
        Params p(spec);
        p.set_enum("preset", "p1");
        const double tol = 0.75;
        p.set_doubles("tol", N4M_METHOD_PARAM_DOUBLE, &tol, 1);
        expect(p.validate(ctx) == N4M_OK && p.get_double("tol") == 0.75, "default overridden");
        Params q(spec);
        q.set_enum("preset", "p2");
        const std::int64_t off = 0;
        q.set_ints("flag", N4M_METHOD_PARAM_BOOL, &off, 1);
        expect(q.validate(ctx) == N4M_OK && q.get_bool("flag") && q.get_double("tol") == 0.125,
               "p2 resolves");
    }
    {  // An explicit value other than the preset's under an inactive choice.
        Params p(spec);
        p.set_enum("preset", "p1");
        const std::int64_t k = 7;
        p.set_ints("k", N4M_METHOD_PARAM_INT, &k, 1);
        expect(refused_with(ctx, p, "parameter 'k' is inactive when mode='b'"),
               "inactive explicit value refused");
    }
    test_preset_resolution(ctx);
    n4m_context_destroy(ctx);
    if (g_failures == 0) std::printf("internal presets: OK\n");
    return g_failures;
}
