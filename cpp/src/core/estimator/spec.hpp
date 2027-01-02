// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal types of the generic estimator surface (n4m/estimator.h):
// method specs compiled from the catalog, typed parameter values, the
// normalized fit inputs and the Adapter interface every method implements.

#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "n4m/n4m.h"
#include "n4m/estimator.h"

namespace n4m::estimator {

// Only checked adapter integer narrowing is an input error at the C boundary.
// Other standard-library out_of_range exceptions remain internal errors.
class IntegerNarrowingError final : public std::out_of_range {
public:
    using std::out_of_range::out_of_range;
};

struct ParamSpec {
    const char* name;
    n4m_method_param_type_t type;
    bool has_default;
    const std::int64_t* default_int;  // INT/BOOL/ENUM/INT_ARRAY
    const double* default_double;     // DOUBLE/DOUBLE_ARRAY
    std::int64_t default_length;
    double min_value;  // NaN = unbounded
    double max_value;
    const char* const* choices;
    std::int32_t n_choices;
    // Optional value: the manifest publishes no default (null) and the core
    // uses the default above when the caller leaves the parameter unset. N4ME
    // omits an optional enum at its default (Params::elided).
    bool optional;
    // The fitted state records this parameter (its value, or a dimension it
    // fixes): N4ME import refuses a payload whose value contradicts the state.
    bool recorded;
    // N4ME omits this scalar or array at its default (Params::elided).
    bool elided = false;
    std::int32_t active_parameter = -1;  // Controlling enum index, or -1.
    std::uint64_t active_choices = 0;    // One bit per active enum choice.
    const char* default_string = nullptr;
};

// An optional fit input that becomes required when a parameter's resolved
// value (read as an integer: enum choice index, bool 0/1, int) is one of
// `values` (n4m_method_input_condition_v1).
struct InputCondition {
    std::int32_t input;  // n4m_fit_input_t
    std::int32_t param;  // index into MethodSpec::params
    const std::int64_t* values;
    std::int32_t n_values;
};

class Adapter;
class Params;
struct MethodSpec;
struct FitInputs;
using AdapterFactory = std::unique_ptr<Adapter> (*)(const MethodSpec&);
// One-shot procedure: validated params and inputs in, owned result out.
using ProcedureRunner = n4m_status_t (*)(n4m_context_t*, const Params&, const FitInputs&,
                                         n4m_method_result_t**);

// One value a catalog preset assigns (catalog estimator.presets).
struct PresetValue {
    std::int32_t param;      // index into MethodSpec::params
    std::int64_t int_value;  // INT/BOOL/ENUM
    double double_value;     // DOUBLE
    bool fixed;              // true: the preset's convention; false: a package default
};

// A named set of parameter values that reproduces a published package. The
// generated enum parameter `preset_param` selects one (choice 0 = none).
struct PresetSpec {
    const char* id;
    const char* reference;  // catalog presets[].reference, rendered in the manifest JSON
    const PresetValue* values;
    std::int32_t n_values;
};

struct AlignmentRule {
    std::int32_t label;
    std::int32_t param;  // -1 when independent of the parameters
    std::uint64_t values;
};

struct MethodSpec {
    const char* method_id;
    const char* fq_name;
    n4m_method_kind_t kind;
    std::uint32_t roles;
    const ParamSpec* params;
    std::int32_t n_params;
    n4m_input_requirement_t inputs[N4M_FIT_INPUT_COUNT];
    const char* state_format;
    AdapterFactory factory;  // estimators
    ProcedureRunner run;     // procedures
    const InputCondition* conditions = nullptr;
    std::int32_t n_conditions = 0;
    const PresetSpec* presets = nullptr;
    std::int32_t n_presets = 0;
    std::int32_t preset_param = -1;  // index of the generated `preset` enum, or -1
    const AlignmentRule* target_domain_alignment = nullptr;
    std::int32_t n_target_domain_alignment = 0;
    const char* axis_unit_required = nullptr;
    const char* const* selection_outputs = nullptr;
    std::int32_t n_selection_outputs = 0;
    bool x_required = true;
    const char* named_inputs = nullptr;
    const char* queries = nullptr;

    std::int32_t public_count() const noexcept {
        return preset_param < 0 ? n_params : preset_param + 1;
    }
};

// Registry over the generated table.
std::int32_t method_count() noexcept;
const MethodSpec* method_at(std::int32_t index) noexcept;
std::int32_t method_index(const char* method_id) noexcept;  // -1 if unknown
std::int32_t param_index(const MethodSpec& spec, const char* name) noexcept;

// One resolved-or-unset value per spec parameter. Integer-like types store
// into `ints`, floating types into `doubles`.
struct ParamValue {
    bool set = false;
    std::string text;
    std::vector<std::int64_t> ints;
    std::vector<double> doubles;
};

class Params {
  public:
    explicit Params(const MethodSpec& spec);
    const MethodSpec& spec() const noexcept { return *spec_; }

    n4m_status_t set_ints(const char* name, n4m_method_param_type_t type, const std::int64_t* v,
                          std::int64_t n);
    n4m_status_t set_doubles(const char* name, n4m_method_param_type_t type, const double* v,
                             std::int64_t n);
    n4m_status_t set_string(const char* name, const char* value);
    const char* get_string(const char* name) const noexcept;
    n4m_status_t set_enum(const char* name, const char* choice);

    // Validate explicit values against the resolved parameters of a new request:
    // required parameters are present, a value a selected preset fixes is not
    // contradicted, and a parameter inactive under the resolved value of its
    // controlling enum is unset, at its default or at the preset's value.
    n4m_status_t validate(n4m_context_t* ctx, const char* step = nullptr) const noexcept;
    // True when parameter `index` is unset or explicitly equal to its default.
    bool at_default(std::int32_t index) const noexcept;

    // Resolved values: an explicit non-default value, else the selected
    // preset's value, else the explicit or catalog default. Callers use names from the spec;
    // an unknown name or a missing required value is a programming error
    // reported as an exception caught at the C boundary.
    std::int64_t get_int(const char* name) const;
    double get_double(const char* name) const;
    bool get_bool(const char* name) const { return get_int(name) != 0; }
    // The input is required unconditionally or by a condition its resolved
    // parameter values meet.
    bool input_required(std::int32_t input) const;
    bool requires_y() const { return input_required(N4M_FIT_INPUT_Y); }
    std::vector<std::int64_t> get_ints(const char* name) const;
    std::vector<double> get_doubles(const char* name) const;

    // N4ME omits this parameter and resolves it to its default on import.
    bool elided(std::int32_t index) const noexcept;

    // Resolved value by index (for serialization and copies).
    bool resolved(std::int32_t index, std::vector<std::int64_t>* ints,
                  std::vector<double>* doubles) const;
    const ParamValue& raw(std::int32_t index) const { return values_[static_cast<std::size_t>(index)]; }
    ParamValue& raw(std::int32_t index) { return values_[static_cast<std::size_t>(index)]; }

  private:
    const ParamSpec& checked(const char* name, std::int32_t* index) const;
    // The value the selected preset assigns to parameter `index`, or null.
    const PresetValue* preset_value(std::int32_t index) const noexcept;
    // Set to a value other than the catalog default (an explicit default
    // counts as unset under a preset).
    bool explicit_value(std::int32_t index) const noexcept {
        return values_[static_cast<std::size_t>(index)].set && !at_default(index);
    }
    // Raw explicit value equal to the preset value `v`.
    bool equals_preset(std::int32_t index, const PresetValue& v) const noexcept;
    // Resolved value of an integer-like scalar parameter with a default.
    std::int64_t resolved_int(std::int32_t index) const noexcept;
    const MethodSpec* spec_;
    std::vector<ParamValue> values_;
};

// Fit inputs with every optional field normalized (absent = null/0).
struct FitInputs {
    const n4m_matrix_view_t* X = nullptr;
    const n4m_matrix_view_t* Y = nullptr;
    const std::int64_t* labels = nullptr;
    std::int64_t n_labels = 0;
    const double* sample_weight = nullptr;
    std::int64_t n_sample_weight = 0;
    const std::int64_t* groups = nullptr;
    std::int64_t n_groups = 0;
    const std::int64_t* feature_groups = nullptr;
    std::int64_t n_feature_groups = 0;
    const std::int64_t* block_sizes = nullptr;
    std::int64_t n_blocks = 0;
    const double* axis = nullptr;
    std::int64_t n_axis = 0;
    const n4m_matrix_view_t* X_target = nullptr;
    const std::int64_t* fold_ids = nullptr;
    std::int64_t n_fold_ids = 0;
    const double* external_parameter = nullptr;
    std::int64_t n_external_parameter = 0;
    const double* draws = nullptr;  // externally supplied draw records
    std::int64_t n_draws = 0;
    const std::int64_t* draw_lengths = nullptr;
    std::int64_t n_draw_calls = 0;
    const n4m_named_input_v1_t* named = nullptr;
    std::int64_t n_named = 0;
};

// One state block of an N4ME payload.
struct StateBlock {
    std::uint32_t tag = 0;
    std::vector<unsigned char> bytes;
};

// Number of columns that a step gives (n4m_params_output_columns).
struct Columns {
    n4m_columns_form_t form = N4M_COLUMNS_UNKNOWN;
    std::int64_t count = 0;
};
constexpr Columns exactly(std::int64_t n) { return {N4M_COLUMNS_EXACT, n}; }
constexpr Columns at_most(std::int64_t n) { return {N4M_COLUMNS_AT_MOST, n}; }

class Adapter {
  public:
    virtual ~Adapter() = default;

    // Capabilities of the fitted state (N4M_CAP_*). Stable per adapter class
    // except for data-dependent flags such as RETAINS_TRAINING_ROWS.
    virtual std::uint64_t capabilities() const noexcept = 0;
    // Derived outputs can become available without changing the saved model.
    virtual std::uint64_t state_capabilities() const noexcept { return capabilities(); }
    virtual n4m_status_t fit(n4m_context_t* ctx, const Params& params,
                             const FitInputs& inputs) = 0;
    virtual std::int64_t n_features_in() const noexcept = 0;
    virtual std::int64_t n_outputs() const noexcept = 0;
    virtual std::int64_t transform_cols() const noexcept { return 0; }

    virtual n4m_status_t transform(n4m_context_t*, const n4m_matrix_view_t&,
                                   n4m_matrix_view_t&) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual n4m_status_t inverse_transform(n4m_context_t*, const n4m_matrix_view_t&,
                                           n4m_matrix_view_t&) const {
        return N4M_ERR_UNSUPPORTED;
    }
    // Transform of new rows with the row inputs the method declares for them
    // (external_parameter); in.X holds the rows, already checked.
    virtual n4m_status_t transform_with_inputs(n4m_context_t*, const FitInputs&,
                                               n4m_matrix_view_t&) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual n4m_status_t query(n4m_context_t*, const std::string&, const FitInputs&,
                               n4m_method_result_t**) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual n4m_status_t predict(n4m_context_t*, const n4m_matrix_view_t&,
                                 n4m_matrix_view_t&) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual n4m_status_t decision_function(n4m_context_t*, const n4m_matrix_view_t&,
                                           n4m_matrix_view_t&) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual n4m_status_t predict_proba(n4m_context_t*, const n4m_matrix_view_t&,
                                       n4m_matrix_view_t&) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual n4m_status_t predict_labels(n4m_context_t*, const n4m_matrix_view_t&,
                                        std::int64_t*) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual const std::vector<std::int64_t>* classes() const noexcept { return nullptr; }
    virtual const std::vector<std::int64_t>* selected_indices() const noexcept {
        return nullptr;
    }
    virtual n4m_status_t apply_mask(n4m_context_t*, const n4m_matrix_view_t&,
                                    const n4m_matrix_view_t*, std::uint8_t*) const {
        return N4M_ERR_UNSUPPORTED;
    }
    virtual const n4m_method_result_t* fit_result() const noexcept { return nullptr; }

    virtual n4m_status_t save_state(n4m_context_t* ctx, std::vector<StateBlock>& out) const = 0;
    virtual n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                                    const std::vector<StateBlock>& blocks) = 0;
    // Checks the parameters of an N4ME payload against the state load_state
    // restored: every parameter the state records (ParamSpec::recorded) must
    // equal the value the state implies. Parameters replayed from Params at
    // load cannot contradict the state; fit-only parameters (penalties,
    // tolerances, seeds, ...) leave no trace in it and are provenance.
    // Called by decode_state after load_state.
    virtual n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const = 0;

    // The N4MM model behind an affine predictor or latent-variable model
    // (n4m_estimator_affine_coefficients_v1, _latent_structure_v1,
    // _importance_v1), or nullptr. Valid while the estimator is fitted.
    virtual const n4m_model_t* linear_model() const noexcept { return nullptr; }

    // Transformer traits of the method class (N4M_CAP_AFFINE_TRANSFORM,
    // N4M_CAP_COLUMN_ALIGNED, N4M_CAP_INVERSE_TRANSFORM), set by the factory. The public introspection
    // reports them with capabilities(). N4ME headers record only capabilities().
    std::uint64_t transform_traits() const noexcept { return transform_traits_; }
    void set_transform_traits(std::uint64_t traits) noexcept { transform_traits_ = traits; }
    // capabilities() | transform_traits(): what n4m_method_info_v1 and
    // n4m_estimator_info report.
    std::uint64_t public_capabilities() const noexcept {
        return capabilities() | transform_traits_;
    }

    // What transform gives for `width` input columns, from the parameters alone.
    // An error is one that fit would also give.
    n4m_status_t output_columns(n4m_context_t* ctx, const Params& params, std::int64_t width,
                                Columns& out) const;
    // The fit refuses an `n_components` above the number of columns.
    void bound_components() noexcept { components_bounded_ = true; }

  protected:
    virtual n4m_status_t columns(n4m_context_t*, const Params&, std::int64_t width,
                                 Columns& out) const {
        if ((transform_traits_ & N4M_CAP_COLUMN_ALIGNED) != 0) out = exactly(width);
        return N4M_OK;
    }

  private:
    std::uint64_t transform_traits_ = 0;
    bool components_bounded_ = false;
};

// Transformer trait sets (N4M_CAP_AFFINE_TRANSFORM, N4M_CAP_COLUMN_ALIGNED).
constexpr std::uint64_t kAffine = N4M_CAP_AFFINE_TRANSFORM;
constexpr std::uint64_t kAligned = N4M_CAP_COLUMN_ALIGNED;
constexpr std::uint64_t kAffineAligned = N4M_CAP_AFFINE_TRANSFORM | N4M_CAP_COLUMN_ALIGNED;
constexpr std::uint64_t kColumnScaler = kAffineAligned | N4M_CAP_INVERSE_TRANSFORM;

inline std::unique_ptr<Adapter> with_traits(std::unique_ptr<Adapter> adapter,
                                            std::uint64_t traits) {
    adapter->set_transform_traits(traits);
    return adapter;
}
inline std::unique_ptr<Adapter> with_bounded_components(std::unique_ptr<Adapter> adapter) {
    adapter->bound_components();
    return adapter;
}

// Splitter procedure results: the indices of every fold concatenated, with
// n_folds + 1 offsets per side (read by n4m_method_result_get_fold).
constexpr const char* kFoldTrain = "train_indices";
constexpr const char* kFoldTest = "test_indices";
constexpr const char* kFoldTrainOffsets = "train_offsets";
constexpr const char* kFoldTestOffsets = "test_offsets";

// Shared helpers for adapters.
void set_error(n4m_context_t* ctx, const char* message) noexcept;
// Applies the PLS settings the method declares (n_components, center_x,
// scale_x, center_y, scale_y) to a config; the others keep their defaults.
n4m_status_t apply_config_params(const Params& params, n4m_config_t* cfg);
// Message "<what> '<name>'".
void set_error_named(n4m_context_t* ctx, const char* what, const char* name) noexcept;
// Every matrix a caller passes in (X, y, target domain, new rows): non-NULL,
// a valid layout (extents, strides) and float64 values. Another dtype is
// refused with N4M_ERR_DTYPE_MISMATCH, never read as doubles.
n4m_status_t check_input_view(n4m_context_t* ctx, const n4m_matrix_view_t* view,
                              const char* name) noexcept;
// Refuses NaN or Inf in a fit input (nullptr: absent) of a method that has no
// use for a missing value.
n4m_status_t check_finite(n4m_context_t* ctx, const n4m_matrix_view_t* view,
                          const char* name) noexcept;
// The same for X, the target domain and the y that a fit reads.
n4m_status_t check_finite(n4m_context_t* ctx, const Params& params, const FitInputs& in);
// `keeps_missing` of a kernel: its fit accepts a missing value when it reads no
// value, or only those present.
inline bool always(const Params&) { return true; }
inline bool never(const Params&) { return false; }
// N4M_ERR_CORRUPT_BUFFER naming a parameter that contradicts the restored
// state (check_params).
n4m_status_t contradicts(n4m_context_t* ctx, const char* name) noexcept;
// check_params helpers: OK when the method does not declare `name` or its
// resolved value equals `state`.
n4m_status_t check_int(n4m_context_t* ctx, const Params& params, const char* name,
                       std::int64_t state);
n4m_status_t check_double(n4m_context_t* ctx, const Params& params, const char* name,
                          double state);

// Predict-only affine regressor (one N4MM block) over a kernel whose result
// holds the input-space predictor "input_coefficients" (features x targets)
// plus the intercept under `intercept_key`. The config carries the PLS
// settings the method declares (defined in linear_adapters.cpp).
using InputAffineFit = n4m_status_t (*)(n4m_context_t*, n4m_config_t*, const Params&,
                                        const FitInputs&, n4m_method_result_t**);
std::unique_ptr<Adapter> input_affine(InputAffineFit fit, const char* intercept_key);

}  // namespace n4m::estimator

struct n4m_params_s {
    explicit n4m_params_s(const ::n4m::estimator::MethodSpec& spec) : params(spec) {}
    ::n4m::estimator::Params params;
};

struct n4m_estimator_s {
    n4m_estimator_s(std::int32_t index, const ::n4m::estimator::Params& p,
                    std::unique_ptr<::n4m::estimator::Adapter> a)
        : method_index(index), params(p), adapter(std::move(a)) {}
    std::int32_t method_index;
    ::n4m::estimator::Params params;
    std::unique_ptr<::n4m::estimator::Adapter> adapter;
    bool fitted = false;
};

namespace n4m::estimator {

// N4ME wire format v1 (docs/abi/estimator_roles.md, D6).
std::uint64_t fnv1a64(const unsigned char* data, std::size_t size) noexcept;
n4m_status_t encode_state(n4m_context_t* ctx, const n4m_estimator_s& est,
                          std::vector<unsigned char>& out);
n4m_status_t decode_state(n4m_context_t* ctx, const unsigned char* bytes, std::size_t size,
                          std::uint64_t max_bytes, std::unique_ptr<n4m_estimator_s>& out);

}  // namespace n4m::estimator
