/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* cpp/include/n4m/estimator.h — generic estimator roles (ABI 2.13).
 *
 * Every catalog method with a reusable fitted state is exposed through one
 * life cycle: create (method id + named parameters) -> fit -> transform /
 * predict on new rows -> export / import (N4ME bytes). Methods without
 * reusable state (splitters, augmenters, diagnostics) are procedures, run
 * once through n4m_procedure_run with the same parameters and inputs.
 * Bindings and controllers consume this surface instead of per-method
 * functions.
 * Public role contract: docs/abi/estimator_roles.md.
 *
 * Conventions:
 *   - Descriptor outputs (`*_info_v1_t`) carry `struct_size`, set by the
 *     caller. The library writes min(struct_size, sizeof(current)) bytes,
 *     zeroes that prefix on error, and rejects a struct_size smaller than the
 *     v1 layout with N4M_ERR_INVALID_ARGUMENT.
 *   - Input structs (`n4m_fit_inputs_v1_t`) carry `struct_size`; fields past
 *     the caller's struct_size are treated as absent.
 *   - Strings returned in descriptors are library-owned static storage.
 *   - Matrix views may be strided.
 *   - A function that runs method code (fit, transform / predict and the
 *     other applications, procedures, state export / import, fitted-state
 *     introspection) and every role-pipeline or multimodal function taking a
 *     context requires a non-NULL `ctx` and returns N4M_ERR_NULL_POINTER
 *     otherwise, after clearing its output handles and sizes. Parameter and
 *     estimator creation accept a NULL `ctx` (no error message is reported).
 */
#ifndef N4M_ESTIMATOR_H
#define N4M_ESTIMATOR_H
#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Roles, kinds, capabilities ------------------------------------- */

typedef enum n4m_method_kind_t {
    N4M_METHOD_ESTIMATOR = 1,
    N4M_METHOD_PROCEDURE = 2
} n4m_method_kind_t;

#define N4M_ROLE_TRANSFORMER   (1u << 0)
#define N4M_ROLE_REGRESSOR     (1u << 1)
#define N4M_ROLE_CLASSIFIER    (1u << 2)
#define N4M_ROLE_SELECTOR      (1u << 3)
#define N4M_ROLE_SAMPLE_FILTER (1u << 4)
/* Procedure roles: a procedure declares exactly one. */
#define N4M_ROLE_SPLITTER      (1u << 5)
#define N4M_ROLE_AUGMENTER     (1u << 6)
#define N4M_ROLE_GENERIC       (1u << 7)

#define N4M_CAP_TRANSFORM             (UINT64_C(1) << 0)
#define N4M_CAP_PREDICT               (UINT64_C(1) << 1)
#define N4M_CAP_PREDICT_PROBA         (UINT64_C(1) << 2)
#define N4M_CAP_DECISION_FUNCTION     (UINT64_C(1) << 3)
#define N4M_CAP_PREDICT_LABELS        (UINT64_C(1) << 4)
#define N4M_CAP_SELECTED_INDICES      (UINT64_C(1) << 5)
#define N4M_CAP_APPLY_MASK            (UINT64_C(1) << 6)
#define N4M_CAP_SERIALIZABLE          (UINT64_C(1) << 7)
#define N4M_CAP_AFFINE                (UINT64_C(1) << 8)
#define N4M_CAP_RETAINS_TRAINING_ROWS (UINT64_C(1) << 9)
/* ABI 2.24. Transformer traits of a method (properties of the method's
 * transformer role, identical for every fitted state). n4m_method_info_v1,
 * n4m_estimator_info and the manifest ("affine_transform", "column_aligned")
 * report them with the capabilities; N4ME payloads do not record them.
 *   N4M_CAP_AFFINE_TRANSFORM: transform(x) = A x + c exactly, with A
 *     (n_out x n_in) and c fixed by the fitted state: Savitzky-Golay and
 *     finite-difference derivatives, Gaussian smoothing, detrend, centring
 *     and scaling by fitted column statistics, crop, linear resampling,
 *     column selection, wavelet coefficients, PCA/PLS projections. Row
 *     statistic corrections (SNV, MSC, area or L2 normalization),
 *     logarithms, iterative baselines and thresholding are not affine.
 *   N4M_CAP_COLUMN_ALIGNED: output column j is the spectral position of
 *     input column j (same width): smoothing, derivatives, SNV, MSC,
 *     baselines, centring, splice correction (every mode) and the
 *     xcorr/icoshift/DTW/COW alignments (output column j is the reference
 *     position j); not projections, crops, resampling, unit conversion,
 *     selections or discretizers (bin codes are not spectral values).
 *     n4m_role_pipeline_step_info_v1 further requires equal fitted widths. */
#define N4M_CAP_AFFINE_TRANSFORM      (UINT64_C(1) << 10)
#define N4M_CAP_COLUMN_ALIGNED        (UINT64_C(1) << 11)
/* ABI 2.32. n4m_estimator_inverse_transform returns the input of transform for
 * every fitted state, up to rounding: the scalers with one shift and one factor
 * per column. A trait of the method like the two above ("inverse_transform" in
 * the manifest); N4ME payloads do not record it. */
#define N4M_CAP_INVERSE_TRANSFORM     (UINT64_C(1) << 12)

/* Input requirement levels, one per n4m_fit_inputs_v1_t input. */
typedef enum n4m_input_requirement_t {
    N4M_INPUT_NONE = 0,
    N4M_INPUT_OPTIONAL = 1,
    N4M_INPUT_REQUIRED = 2
} n4m_input_requirement_t;

typedef enum n4m_fit_input_t {
    N4M_FIT_INPUT_Y = 0,
    N4M_FIT_INPUT_LABELS = 1,
    N4M_FIT_INPUT_SAMPLE_WEIGHT = 2,
    N4M_FIT_INPUT_GROUPS = 3,
    N4M_FIT_INPUT_FEATURE_GROUPS = 4,
    N4M_FIT_INPUT_BLOCKS = 5,
    N4M_FIT_INPUT_AXIS = 6,
    N4M_FIT_INPUT_TARGET_DOMAIN = 7,
    N4M_FIT_INPUT_FOLD_IDS = 8,
    N4M_FIT_INPUT_EXTERNAL_PARAMETER = 9, /* ABI 2.28 */
    N4M_FIT_INPUT_DRAWS = 10,             /* ABI 2.29 */
    N4M_FIT_INPUT_COUNT = 11
} n4m_fit_input_t;

typedef enum n4m_method_param_type_t {
    N4M_METHOD_PARAM_INT = 1,
    N4M_METHOD_PARAM_DOUBLE = 2,
    N4M_METHOD_PARAM_BOOL = 3,
    N4M_METHOD_PARAM_ENUM = 4,
    N4M_METHOD_PARAM_INT_ARRAY = 5,
    N4M_METHOD_PARAM_DOUBLE_ARRAY = 6,
    N4M_METHOD_PARAM_STRING = 7
} n4m_method_param_type_t;

/* ---- Introspection (the native manifest) ----------------------------- */

typedef struct n4m_method_info_v1_t {
    uint32_t struct_size;
    int32_t kind;                 /* n4m_method_kind_t */
    const char* method_id;        /* "models.pls.cppls" */
    const char* fq_name;          /* "n4m.estimators.pls.cppls" */
    uint32_t roles;               /* N4M_ROLE_* mask */
    int32_t n_params;
    uint64_t capabilities;        /* N4M_CAP_* of a fitted estimator, 0 for procedures */
    const char* state_format;     /* N4ME state block format, "" if none */
    int32_t inputs[N4M_FIT_INPUT_COUNT]; /* n4m_input_requirement_t; ABI 2.28
                                            appends external_parameter and
                                            ABI 2.29 draws; callers with the
                                            9-entry 2.27 or 10-entry 2.28
                                            layout get the prefix */
} n4m_method_info_v1_t;

typedef struct n4m_param_info_v1_t {
    uint32_t struct_size;
    int32_t type;                 /* n4m_method_param_type_t */
    const char* name;
    int32_t has_default;          /* 0: the parameter is required */
    int32_t n_choices;            /* N4M_METHOD_PARAM_ENUM only */
    int64_t default_length;       /* 1 for scalars, n for arrays; 0 for an
                                     optional scalar (has_default = 1): no
                                     published default, the caller may leave
                                     it unset (seeds: unset means 0; the
                                     resampler / splice_correction axis_unit:
                                     unset means "unspecified") */
    double min_value;             /* NaN when unbounded */
    double max_value;             /* NaN when unbounded */
    const char* const* choices;   /* N4M_METHOD_PARAM_ENUM labels */
    /* ABI 2.14; callers with the shorter 2.13 layout get the prefix. */
    int32_t recorded;             /* 1: the fitted state records the value (or
                                     a dimension it fixes) and N4ME import
                                     refuses a contradicting value */
} n4m_param_info_v1_t;

/* ABI 2.29. A conditional input requirement: fit input `input`, declared
 * N4M_INPUT_OPTIONAL in n4m_method_info_v1_t.inputs, is required when the
 * resolved value of parameter `param` (explicit or default, read as
 * n4m_params_get_int reads it: ENUM choice index, BOOL 0/1, INT) is one of
 * `values`. Hosts evaluate these declarations with the parameter values to
 * refuse a missing input before fitting; n4m_estimator_fit and the role
 * pipelines apply the same rule. Example: preprocessing.orthogonalization.epo
 * requires y when differences = "regression". */
typedef struct n4m_input_condition_v1_t {
    uint32_t struct_size;
    int32_t input;                /* n4m_fit_input_t */
    int32_t param;                /* parameter index (n4m_method_param_info_v1) */
    int32_t n_values;
    const int64_t* values;        /* library-owned static storage */
} n4m_input_condition_v1_t;

N4M_API n4m_status_t n4m_method_count(int32_t* out_count);
/* The whole manifest as JSON (UTF-8, no NUL): per method its id, kind,
 * roles, DAG-ML node kinds, capabilities, fit inputs and typed parameters
 * with defaults (NaN written as null), and (ABI 2.29) "required_when": the
 * conditional input requirements as {"input", "parameter", "values"} with
 * enum choices as labels and bools as true/false. With out == NULL only *out_size is
 * set; otherwise capacity must be at least that size. */
N4M_API n4m_status_t n4m_method_manifest_json(char* out, size_t capacity, size_t* out_size);
/* N4M_ERR_INVALID_ARGUMENT when the id is unknown; *out_index is then -1. */
N4M_API n4m_status_t n4m_method_find(const char* method_id, int32_t* out_index);
N4M_API n4m_status_t n4m_method_info_v1(int32_t index, n4m_method_info_v1_t* out);
N4M_API n4m_status_t n4m_method_param_info_v1(int32_t index, int32_t param,
                                              n4m_param_info_v1_t* out);
/* ABI 2.29. Number of conditional input requirements of a method, and each
 * one by position (N4M_ERR_INVALID_ARGUMENT for an unknown method or
 * position). */
N4M_API n4m_status_t n4m_method_input_condition_count(int32_t index, int32_t* out_count);
N4M_API n4m_status_t n4m_method_input_condition_v1(int32_t index, int32_t condition,
                                                   n4m_input_condition_v1_t* out);
/* Default values of a parameter. INT/BOOL/ENUM/INT_ARRAY defaults are read
 * with the _int variant (ENUM as a choice index), DOUBLE/DOUBLE_ARRAY with
 * the _double variant. out=NULL,capacity=0 queries *out_count. */
N4M_API n4m_status_t n4m_method_param_default_int(int32_t index, int32_t param,
                                                  int64_t* out, int64_t capacity,
                                                  int64_t* out_count);
N4M_API n4m_status_t n4m_method_param_default_double(int32_t index, int32_t param,
                                                     double* out, int64_t capacity,
                                                     int64_t* out_count);

/* ---- Named, typed parameters ---------------------------------------- */

typedef struct n4m_params_s n4m_params_t;

N4M_API n4m_status_t n4m_params_create(n4m_context_t* ctx, int32_t method_index,
                                       n4m_params_t** out);
N4M_API void n4m_params_destroy(n4m_params_t* params);
/* Setters validate name, type and bounds; they return
 * N4M_ERR_INVALID_ARGUMENT without a message. n4m_params_validate reports
 * the first invalid or missing required parameter by name through ctx.
 * Doubles must be finite, except that a parameter whose default is NaN
 * (an optional value, unused when NaN) also accepts NaN. */
N4M_API n4m_status_t n4m_params_set_int(n4m_params_t*, const char* name, int64_t value);
N4M_API n4m_status_t n4m_params_set_double(n4m_params_t*, const char* name, double value);
N4M_API n4m_status_t n4m_params_set_bool(n4m_params_t*, const char* name, int32_t value);
/* STRING values are UTF-8. Borrowed getters remain valid until the
 * parameter is changed or destroyed. Defaults have static lifetime. */
N4M_API n4m_status_t n4m_params_set_string(n4m_params_t*, const char* name, const char* value);
N4M_API n4m_status_t n4m_params_get_string(const n4m_params_t*, const char* name, const char** out);
N4M_API n4m_status_t n4m_method_param_default_string(int32_t index, int32_t param, const char** out);
N4M_API n4m_status_t n4m_params_set_enum(n4m_params_t*, const char* name, const char* choice);
N4M_API n4m_status_t n4m_params_set_int_array(n4m_params_t*, const char* name,
                                              const int64_t* values, int64_t n);
N4M_API n4m_status_t n4m_params_set_double_array(n4m_params_t*, const char* name,
                                                 const double* values, int64_t n);
N4M_API n4m_status_t n4m_params_validate(n4m_context_t* ctx, const n4m_params_t* params);
/* Resolved value (explicit or default). ENUM and BOOL read through _int. */
N4M_API n4m_status_t n4m_params_get_int(const n4m_params_t*, const char* name,
                                        int64_t* out, int64_t capacity, int64_t* out_count);
N4M_API n4m_status_t n4m_params_get_double(const n4m_params_t*, const char* name,
                                           double* out, int64_t capacity, int64_t* out_count);

/* ABI 2.32. How much is known, before a fit, about the number of columns that
 * a step gives. */
typedef enum n4m_columns_form_t {
    N4M_COLUMNS_UNKNOWN = 0, /* *out_columns is 0 */
    N4M_COLUMNS_EXACT = 1,
    N4M_COLUMNS_AT_MOST = 2  /* the data decide, *out_columns is the largest number */
} n4m_columns_form_t;

/* ABI 2.32. Number of columns of X after a step with these parameters, for an X
 * of n_columns columns: the width of transform for a transformer or a selector,
 * n_columns for an augmenter, a splitter or a sample filter, which change or
 * choose rows. N4M_COLUMNS_UNKNOWN for a model without transform, and when only
 * the data or the spectral axis tell. The function reads no data and fits
 * nothing. An error is one that a fit on n_columns columns would also give, for
 * example more PLS components than columns; ctx has the text. Without an error,
 * a fit can still refuse the data. */
N4M_API n4m_status_t n4m_params_output_columns(n4m_context_t* ctx, const n4m_params_t* params,
                                               int64_t n_columns, int32_t* out_form,
                                               int64_t* out_columns);

/* ---- Fit inputs ------------------------------------------------------ */

/* ABI 2.33. All strings are NUL-terminated UTF-8. Borrow the view and
 * the id arrays only for the call. A factor is one I64 column of zero-based
 * indices into row_ids (the ordered dictionary of n_row_ids levels).
 * Other views are F64. Kernel and table ids index the corresponding axes.
 * A null kernel column dictionary reuses the row ids of a square kernel. */
typedef enum n4m_named_kind_t {
    N4M_NAMED_FACTOR = 1,
    N4M_NAMED_COVARIATE = 2,
    N4M_NAMED_TABLE = 3,
    N4M_NAMED_KERNEL = 4,
    /* ABI 2.34. Inverse of a kernel by its nonzero entries, in place of the kernel
     * of that name: one row (row, column, value) per pair of row_ids, zero-based,
     * each pair once, any triangle. */
    N4M_NAMED_PRECISION = 5
} n4m_named_kind_t;

typedef struct n4m_named_input_v1_t {
    uint32_t struct_size;
    int32_t kind;
    const char* name;
    const n4m_matrix_view_t* matrix;
    const char* const* row_ids;
    int64_t n_row_ids;
    const char* const* column_ids;
    int64_t n_column_ids;
} n4m_named_input_v1_t;

typedef struct n4m_fit_inputs_v1_t {
    uint32_t struct_size;
    const n4m_matrix_view_t* X;              /* required unless x_required is false */
    const n4m_matrix_view_t* Y;              /* continuous targets */
    const int64_t* labels;                   /* class IDs, one per row */
    int64_t n_labels;
    const double* sample_weight;
    int64_t n_sample_weight;
    const int64_t* groups;                   /* sample groups, one per row */
    int64_t n_groups;
    const int64_t* feature_groups;           /* group ID per column */
    int64_t n_feature_groups;
    const int64_t* block_sizes;              /* multiblock column partition */
    int64_t n_blocks;
    const double* axis;                      /* spectral axis, one per column;
                                                wavelengths in nm, finite and
                                                strictly increasing, for the
                                                augmenters with nm constants */
    int64_t n_axis;
    const n4m_matrix_view_t* X_target;       /* target-domain / slave spectra */
    const int64_t* fold_ids;                 /* internal-CV test fold per row */
    int64_t n_fold_ids;
    /* ABI 2.28; callers with the shorter 2.27 layout pass it as absent.
     * The measured external parameter of each row (EPO's d: temperature,
     * moisture, ...), finite, one per row. Unlike y it is an input, not a
     * response: a method that declares it also takes it for new rows
     * (n4m_role_pipeline_transform_with_inputs). */
    const double* external_parameter;
    int64_t n_external_parameter;
    /* ABI 2.29; callers with a shorter layout pass it as absent.
     * Externally supplied random draws of a stochastic method (the methods
     * declaring the `draws` input), replayed instead of the method's own
     * SplitMix64 stream: a recorded draw sequence reproduces a run of the
     * published implementation, or of an earlier fit. The sequence is a list
     * of records, one per random call of the method in call order: record k
     * holds draw_lengths[k] values, and `draws` concatenates the records
     * (n_draws = the sum of the lengths). Each record holds the semantic
     * result of its call, as the method page documents per call site:
     * uniforms in [0, 1], standard normals, a permutation of 0..n-1, or
     * 0-based indices sampled with or without replacement (sampling with
     * weights only returns indices of positive weight). A record of the
     * wrong length or outside its domain, a call without a record and a
     * record left unconsumed are refused with N4M_ERR_INVALID_ARGUMENT or
     * N4M_ERR_SHAPE_MISMATCH naming the call; the seed parameter is then
     * unused. In a role pipeline exactly one step may receive draws. */
    const double* draws;
    int64_t n_draws;
    const int64_t* draw_lengths;
    int64_t n_draw_calls;
    /* ABI 2.33. Older callers omit both fields. */
    const n4m_named_input_v1_t* named;
    int64_t n_named;
} n4m_fit_inputs_v1_t;

/* ---- Estimator life cycle ------------------------------------------- */

typedef struct n4m_estimator_s n4m_estimator_t;

/* ABI 2.33. Operations and inputs are declared in the manifest. Release
 * the owned result with n4m_method_result_destroy. On failure *out is NULL. */
N4M_API n4m_status_t n4m_estimator_query(n4m_context_t* ctx, const n4m_estimator_t* est,
                                          const char* operation, const n4m_fit_inputs_v1_t* inputs,
                                          n4m_method_result_t** out);

/* params may be NULL (all defaults). The estimator copies params. A
 * parameter whose manifest entry carries "active_when" accepts a value other
 * than its default only for the listed choices of its controlling enum
 * (N4M_ERR_INVALID_ARGUMENT names it as inactive otherwise); its default is
 * always accepted, so the parameters returned by n4m_estimator_get_params
 * recreate the estimator. */
N4M_API n4m_status_t n4m_estimator_create(n4m_context_t* ctx, const char* method_id,
                                          const n4m_params_t* params,
                                          n4m_estimator_t** out);
N4M_API void n4m_estimator_destroy(n4m_estimator_t* est);
/* Refitting replaces the previous state only when the fit succeeds: a failed
 * fit or refit leaves the estimator as it was (still fitted with its previous
 * state, or unfitted). Every per-row input (Y rows, labels, sample_weight,
 * groups, fold_ids) must have exactly X->rows entries and per-column inputs
 * (feature_groups, axis) X->cols; nothing is broadcast. Missing required and
 * mismatched inputs are named in the context message. */
N4M_API n4m_status_t n4m_estimator_fit(n4m_context_t* ctx, n4m_estimator_t* est,
                                       const n4m_fit_inputs_v1_t* inputs);
N4M_API n4m_status_t n4m_estimator_is_fitted(const n4m_estimator_t* est, int32_t* out);
/* Method index, and the capabilities of the fitted state (0 when unfitted). */
N4M_API n4m_status_t n4m_estimator_info(const n4m_estimator_t* est, int32_t* out_method_index,
                                        uint64_t* out_capabilities);
N4M_API n4m_status_t n4m_estimator_get_params(n4m_context_t* ctx, const n4m_estimator_t* est,
                                              n4m_params_t** out_copy);
N4M_API n4m_status_t n4m_estimator_n_features_in(const n4m_estimator_t* est, int64_t* out);
/* Output width of transform or predict for a fitted estimator. */
N4M_API n4m_status_t n4m_estimator_transform_cols(const n4m_estimator_t* est, int64_t* out);
N4M_API n4m_status_t n4m_estimator_n_outputs(const n4m_estimator_t* est, int64_t* out);

/* Operations return N4M_ERR_UNSUPPORTED when the capability is absent and
 * N4M_ERR_NOT_FITTED before a successful fit. `out` must be a valid F64 view
 * of exactly X->rows rows and the operation's width (transform_cols for
 * transform, n_outputs otherwise); any other view is refused with
 * N4M_ERR_SHAPE_MISMATCH before anything is written (checked since 2.14). */
N4M_API n4m_status_t n4m_estimator_transform(n4m_context_t* ctx, const n4m_estimator_t* est,
                                             const n4m_matrix_view_t* X, n4m_matrix_view_t* out);
/* ABI 2.32. Inverse of transform (N4M_CAP_INVERSE_TRANSFORM): X and `out` have
 * n_features_in columns. A column that was constant at fit gets its constant
 * back from its transformed value. */
N4M_API n4m_status_t n4m_estimator_inverse_transform(n4m_context_t* ctx,
                                                     const n4m_estimator_t* est,
                                                     const n4m_matrix_view_t* X,
                                                     n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_estimator_predict(n4m_context_t* ctx, const n4m_estimator_t* est,
                                           const n4m_matrix_view_t* X, n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_estimator_decision_function(n4m_context_t* ctx,
                                                     const n4m_estimator_t* est,
                                                     const n4m_matrix_view_t* X,
                                                     n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_estimator_predict_proba(n4m_context_t* ctx, const n4m_estimator_t* est,
                                                 const n4m_matrix_view_t* X,
                                                 n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_estimator_predict_labels(n4m_context_t* ctx,
                                                  const n4m_estimator_t* est,
                                                  const n4m_matrix_view_t* X,
                                                  int64_t* out, int64_t n);
N4M_API n4m_status_t n4m_estimator_classes(const n4m_estimator_t* est, int64_t* out,
                                           int64_t capacity, int64_t* out_count);
N4M_API n4m_status_t n4m_estimator_selected_indices(const n4m_estimator_t* est, int64_t* out,
                                                    int64_t capacity, int64_t* out_count);
N4M_API n4m_status_t n4m_estimator_apply_mask(n4m_context_t* ctx, const n4m_estimator_t* est,
                                              const n4m_matrix_view_t* X,
                                              const n4m_matrix_view_t* Y, uint8_t* mask,
                                              int64_t n);
/* Borrowed fit diagnostics; valid until the next fit, import or destroy of
 * this estimator. N4M_ERR_UNSUPPORTED when the method keeps none (for
 * example after import).
 * The PLS models publish "n_components_used", the number of components of the
 * fit: fewer than n_components when the spectra or the targets hold no further
 * one. Each method has its own rule to stop, so two methods can count otherwise
 * on the same data, and the number is not a rank. It is the number of the target
 * that uses the most when each target has its own components. so_pls gives one int32 for each block, and on_pls gives
 * "n_joint_used" and "n_unique_used" (one int32 for each block). A model that
 * chooses its number publishes "selected_n_components".
 * Spectral coordinates: the transformers that take the `axis` fit input
 * (resampler, axis_unit_conversion, splice_correction) publish, after fit
 * and after an N4ME import, "fit_axis" (1 x k double matrix: the axis values
 * the fitted state keeps) and "fit_axis_columns" (k int64: the input column
 * of each). A transformer whose output columns get new coordinates also
 * publishes "axis" (1 x n_out double matrix: the coordinate of each output
 * column), in the unit of its fit axis unless it publishes "axis_unit" (one
 * string). "fit_axis_unit" (one string) names the unit of the fit axis when
 * the method knows it: axis_unit_conversion always (its source_unit, with
 * "axis_unit" its target_unit); the resampler and splice_correction (ABI
 * 2.26) only when the caller declares their optional enum parameter
 * "axis_unit" (nm,
 * um or cm-1), the resampler then also publishing it as "axis_unit" (its
 * grid is in the fit unit). splice_correction is column aligned: output
 * column j keeps fit_axis[j] and fit_axis_unit. With "axis_unit" unset
 * ("unspecified"), no unit entry is published: the unit of the fit axis is
 * unknown (never inferred). The parameter is provenance only (values are
 * unchanged) and is stored in N4ME, so an import publishes the same labels.
 * An omitted unit imports as unspecified.
 * Crop, resample_transformer and derivate instead publish "axis_positions"
 * after fit and import (1 x n_out double matrix). Element j is the zero-based
 * fractional input column for output column j. The caller can interpolate its
 * own axis at these positions. No physical unit is assumed. */
N4M_API n4m_status_t n4m_estimator_fit_result(const n4m_estimator_t* est,
                                              const n4m_method_result_t** out_borrowed);

/* ---- Model-intrinsic structure and importances (ABI 2.24) ----------- */

/* Affine map of a fitted estimator whose state declares N4M_CAP_AFFINE:
 * predict(X) = X B + b exactly, B (n_features_in x n_outputs, row-major,
 * coefficients_size >= n_features_in * n_outputs) in the units of the
 * estimator's input, b (intercept_size >= n_outputs) in the units of its
 * output. Available after N4ME import. N4M_ERR_UNSUPPORTED with a message
 * when the estimator has no affine predictor; nothing is written on error. */
N4M_API n4m_status_t n4m_estimator_affine_coefficients_v1(n4m_context_t* ctx,
                                                          const n4m_estimator_t* est,
                                                          double* coefficients,
                                                          int64_t coefficients_size,
                                                          double* intercept,
                                                          int64_t intercept_size);

/* Latent structure of a fitted latent-variable model (PLS / PCR / OPLS
 * family): p = n_features_in, q = n_outputs, a = *out_n_components.
 *   x_weights   W (p x a), x_rotations R = W (P'W)^-1 (p x a, scores
 *   T = ((X - x_mean) / x_scale) R), x_loadings P (p x a), y_loadings Q
 *   (q x a, in the fitted Y units: scaled when the model scales Y),
 *   x_mean / x_scale (p): centring and scaling applied at fit (0 / 1 when
 *   the model does not centre / scale).
 * Row-major; every buffer is nullable: call with NULL buffers to read a.
 * A component that the solver publishes as null (unresolved, see
 * n4m_model_get_array) has zero columns. features_size >= p * a for every
 * non-NULL p x a buffer, targets_size >= q * a, mean_size >= p.
 * N4M_ERR_UNSUPPORTED when the fitted state keeps no latent structure
 * (affine predictors that keep coefficients only, nonlinear models). */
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
                                                       int64_t mean_size);

typedef enum n4m_importance_kind_t {
    /* Variable importance in projection over the latent structure, with
     * SSY_a = ||t_a||^2 ||q_a||^2 from the supplied rows (T as above; same
     * formula as the VIP ranker of feature_selection.h). All outputs
     * together; output_index is ignored. Needs a latent structure. */
    N4M_IMPORTANCE_VIP = 0,
    /* Selectivity ratio on the target-projected component of output
     * output_index (Rajalahti et al. 2009): in model space
     * Z = (X - column mean of the rows) / x_scale (x_scale = 1 without a
     * latent structure), w = B_model[:, o] / ||B_model[:, o]|| with
     * B_model = x_scale * B, t = Z w, p = Z't / t't, and
     * SR_j = ||t p_j||^2 / ||z_j - t p_j||^2, with the same zero-residual
     * convention as the ranker of feature_selection.h (+inf when
     * only the residual vanishes, 0 for an identically zero column). Any
     * affine estimator. */
    N4M_IMPORTANCE_SELECTIVITY_RATIO = 1,
    /* B[j][o] * s_j, s_j the sample standard deviation (ddof = 1) of
     * column j over the supplied rows. Any affine estimator; >= 2 rows. */
    N4M_IMPORTANCE_STANDARDIZED_COEFFICIENTS = 2
} n4m_importance_kind_t;

/* Importance profile (n_features_in doubles, out_size >= n_features_in) of a
 * fitted estimator on rows X supplied in the estimator's input space
 * (normally the preprocessed training partition; the host records which
 * rows). X: F64, finite, n_features_in columns, >= 1 row (2 for
 * standardized coefficients). output_index in [0, n_outputs). Typed
 * refusals: N4M_ERR_UNSUPPORTED when the estimator lacks the structure the
 * kind needs, N4M_ERR_NUMERICAL_FAILURE when VIP is undefined (no resolved
 * component explains Y) or the selected coefficient column is zero. */
N4M_API n4m_status_t n4m_estimator_importance_v1(n4m_context_t* ctx,
                                                 const n4m_estimator_t* est,
                                                 const n4m_matrix_view_t* X,
                                                 int32_t kind,
                                                 int64_t output_index,
                                                 double* out,
                                                 int64_t out_size);

/* ---- Procedures ------------------------------------------------------ */

/* Runs a procedure (kind N4M_METHOD_PROCEDURE) once. `params` may be NULL
 * (all defaults); inputs are checked against the manifest as in
 * n4m_estimator_fit. The caller owns *out (n4m_method_result_destroy). The
 * result depends on the procedure role:
 *   N4M_ROLE_SPLITTER   every fold, read with n4m_method_result_get_n_folds
 *                       and n4m_method_result_get_fold;
 *   N4M_ROLE_AUGMENTER  double matrix "X": the augmented rows, same shape and
 *                       row order as inputs->X (train-only, no fitted state);
 *                       augmenters that mix rows (y required) also return
 *                       double matrix "Y": the targets mixed with the same
 *                       draw, same shape as inputs->Y, row i paired with
 *                       row i of "X";
 *   N4M_ROLE_GENERIC    the named outputs of the method's C function.
 * N4M_ERR_INVALID_ARGUMENT for an estimator. */
N4M_API n4m_status_t n4m_procedure_run(n4m_context_t* ctx, int32_t method_index,
                                       const n4m_params_t* params,
                                       const n4m_fit_inputs_v1_t* inputs,
                                       n4m_method_result_t** out);
/* Folds of a splitter result: zero-based row indices of inputs->X in the
 * splitter's order. The arrays are borrowed from the result.
 * N4M_ERR_INVALID_ARGUMENT when the result holds no folds or the fold is
 * out of range. */
N4M_API n4m_status_t n4m_method_result_get_n_folds(const n4m_method_result_t* result,
                                                   int32_t* out_n_folds);
N4M_API n4m_status_t n4m_method_result_get_fold(const n4m_method_result_t* result, int32_t fold,
                                                const int64_t** out_train, int64_t* out_n_train,
                                                const int64_t** out_test, int64_t* out_n_test);

/* ---- N4ME fitted-state serialization -------------------------------- */

#define N4M_ESTIMATOR_SERIALIZATION_FORMAT_VERSION 1u
/* Flags for export. States that retain training rows (capability
 * N4M_CAP_RETAINS_TRAINING_ROWS) export only with this flag, which every
 * binding facade exposes as an explicit opt-in defaulting to off. */
#define N4M_EXPORT_ALLOW_TRAINING_ROWS (1u << 0)

/* ABI 2.14. *out = 1 when the fitted (or imported) state embeds training
 * rows, so that exporting it shares training data and needs
 * N4M_EXPORT_ALLOW_TRAINING_ROWS; 0 otherwise. N4M_ERR_NOT_FITTED before a
 * fit. The method-level capability "retains_training_rows" of the manifest
 * says which methods can produce such states. */
N4M_API n4m_status_t n4m_estimator_contains_training_rows(const n4m_estimator_t* est,
                                                         int32_t* out);

/* Import refuses payloads larger than this per-context limit (default
 * 256 MiB), and payloads whose parameters contradict their state: a
 * parameter the state records (its value, or a dimension it fixes, such as
 * n_components against the stored loadings) must equal what the state
 * implies. Payloads omit optional enums and parameters declared elided at
 * their defaults. Import restores those defaults and refuses a payload
 * that omits any other parameter. */
N4M_API n4m_status_t n4m_context_set_max_state_bytes(n4m_context_t* ctx, uint64_t max_bytes);

N4M_API n4m_status_t n4m_estimator_export_size(n4m_context_t* ctx, const n4m_estimator_t* est,
                                               uint32_t flags, size_t* out_size);
N4M_API n4m_status_t n4m_estimator_export_to_buffer(n4m_context_t* ctx,
                                                    const n4m_estimator_t* est,
                                                    uint32_t flags, void* buffer,
                                                    size_t buffer_size, size_t* out_written);
/* Import requires writer ABI 2.32, including states used in role pipelines.
 * Fit models saved by earlier releases again. */
N4M_API n4m_status_t n4m_estimator_import_from_buffer(n4m_context_t* ctx, const void* buffer,
                                                      size_t buffer_size,
                                                      n4m_estimator_t** out);

/* ---- Role pipelines (ABI 2.14) -------------------------------------- */

/* A trained linear recipe of estimators, owned natively so every binding
 * shares one implementation of the portable trained pipeline
 * (docs/abi/estimator_roles.md). Steps, in order: zero or more
 * sample filters (fitted and applied to the training rows only; they keep
 * no state), zero or more transformers / selectors, then an optional
 * regressor or classifier. A method with several roles plays the one its
 * position gives it (PLS is a transformer inside, a regressor last).
 *
 * Fit routing (n4m_fit_inputs_v1_t of the whole pipeline):
 *   - Y reaches every step whose manifest requires y for its parameter values,
 *     with all its columns.
 *     Without Y, the non-terminal steps that require y receive the class
 *     labels as one double column (classification recipes).
 *   - labels, sample_weight, groups, fold_ids and external_parameter reach
 *     the steps that declare them. Sample filters subset every row-aligned
 *     input.
 *   - feature_groups, blocks, axis and X_target describe the pipeline input
 *     columns: they reach the steps that declare them only while no
 *     transformer or selector has changed the columns.
 *   - An input no step uses is refused by name.
 * Every error names the step: "step <i> (<method id>): <message>".
 *
 * Retention recipes (ABI 2.27): a recipe made of sample filters only is
 * valid. Its fit runs the filters on the training rows (Y, or the labels as
 * one column, also reaches the filters that declare it optional) and keeps
 * no state: n4m_role_pipeline_n_states is 0, import_states is
 * N4M_ERR_UNSUPPORTED, and transform, transform_cols, n_outputs, predict,
 * predict_labels, decision_function, predict_proba, classes and
 * input_affine_coefficients_v1 return N4M_ERR_UNSUPPORTED. Its result is
 * n4m_role_pipeline_fit_keep_mask.
 *
 * Feature identity: names set with n4m_role_pipeline_set_feature_names are
 * part of the fitted pipeline; n4m_role_pipeline_check_features refuses a
 * width mismatch and, when names are stored and given, any missing, renamed
 * or reordered column. Arrays without names are positional.
 *
 * Operations follow n4m_estimator_*: the terminal step answers predict,
 * predict_labels, decision_function and predict_proba (N4M_ERR_UNSUPPORTED
 * when its role lacks the operation); transform runs the transformers and
 * selectors only. Output views must have X->rows rows and the operation's
 * width (n4m_role_pipeline_transform_cols / _n_outputs), else
 * N4M_ERR_SHAPE_MISMATCH. N4M_ERR_NOT_FITTED before a successful fit or
 * import. */
typedef struct n4m_role_pipeline_s n4m_role_pipeline_t;

typedef struct n4m_role_pipeline_step_info_v1_t {
    uint32_t struct_size;
    int32_t method_index;
    const char* method_id;          /* library-owned static string */
    uint32_t role;                  /* the one N4M_ROLE_* the step plays */
    int32_t state_index;            /* index among the stateful steps; -1 for
                                       a sample filter (train-only, no state) */
    int32_t contains_training_rows; /* 1 when the fitted state embeds training
                                       rows (export needs
                                       N4M_EXPORT_ALLOW_TRAINING_ROWS) */
    int64_t n_features_in;          /* fitted widths; 0 while unfitted */
    int64_t n_features_out;
    /* ABI 2.24; callers with the shorter 2.14 layout get the prefix.
     * affine: 1 when the step is exact-affine at predict time: a
     * transformer / selector declaring N4M_CAP_AFFINE_TRANSFORM, a terminal
     * step declaring N4M_CAP_AFFINE, or a sample filter (identity at
     * predict time). column_aligned: 1 for a transformer / selector
     * declaring N4M_CAP_COLUMN_ALIGNED (once fitted, with equal widths) and
     * for a sample filter; 0 for the terminal step. */
    int32_t affine;
    int32_t column_aligned;
} n4m_role_pipeline_step_info_v1_t;

/* method_ids: n_steps catalog ids. params: NULL (all defaults) or n_steps
 * entries, each NULL (defaults) or created for that step's method; the
 * pipeline copies them. Refuses an empty recipe, unknown methods,
 * procedures, foreign params, missing required parameters and any other
 * role order. */
N4M_API n4m_status_t n4m_role_pipeline_create(n4m_context_t* ctx, int32_t n_steps,
                                              const char* const* method_ids,
                                              const n4m_params_t* const* params,
                                              n4m_role_pipeline_t** out);
N4M_API void n4m_role_pipeline_destroy(n4m_role_pipeline_t* pipeline);
/* UTF-8, unique names of the input columns, set before fit or import
 * (N4M_ERR_INVALID_ARGUMENT once fitted); n = 0 clears them. Fit and import
 * refuse a count different from the input width. */
N4M_API n4m_status_t n4m_role_pipeline_set_feature_names(n4m_context_t* ctx,
                                                         n4m_role_pipeline_t* pipeline,
                                                         const char* const* names, int64_t n);
/* Fits every step in order. On failure the pipeline is unfitted. */
N4M_API n4m_status_t n4m_role_pipeline_fit(n4m_context_t* ctx, n4m_role_pipeline_t* pipeline,
                                           const n4m_fit_inputs_v1_t* inputs);
/* Rebuilds a fitted pipeline from one N4ME state per stateful step, in step
 * order. Refuses a state count that differs from the recipe, a state of
 * another method, a state whose parameters differ from the recipe's
 * (typed comparison after default resolution), a state without the
 * operation its role needs, and widths that do not chain. On failure the
 * pipeline is unfitted. */
N4M_API n4m_status_t n4m_role_pipeline_import_states(n4m_context_t* ctx,
                                                     n4m_role_pipeline_t* pipeline,
                                                     int32_t n_states,
                                                     const void* const* states,
                                                     const size_t* state_sizes);
N4M_API n4m_status_t n4m_role_pipeline_is_fitted(const n4m_role_pipeline_t* pipeline,
                                                 int32_t* out);
N4M_API n4m_status_t n4m_role_pipeline_n_steps(const n4m_role_pipeline_t* pipeline,
                                               int32_t* out);
/* Number of stateful steps (all but the sample filters). */
N4M_API n4m_status_t n4m_role_pipeline_n_states(const n4m_role_pipeline_t* pipeline,
                                                int32_t* out);
N4M_API n4m_status_t n4m_role_pipeline_step_info_v1(const n4m_role_pipeline_t* pipeline,
                                                    int32_t step,
                                                    n4m_role_pipeline_step_info_v1_t* out);
/* Input width of a fitted pipeline. */
N4M_API n4m_status_t n4m_role_pipeline_n_features_in(const n4m_role_pipeline_t* pipeline,
                                                     int64_t* out);
/* Stored feature names: count (0 when positional), then each name,
 * borrowed until the next set, fit, import or destroy. */
N4M_API n4m_status_t n4m_role_pipeline_n_feature_names(const n4m_role_pipeline_t* pipeline,
                                                       int64_t* out);
N4M_API n4m_status_t n4m_role_pipeline_feature_name(const n4m_role_pipeline_t* pipeline,
                                                    int64_t index, const char** out_borrowed);
/* Checks new input columns against the fitted pipeline: N4M_ERR_SHAPE_MISMATCH
 * when n_columns differs from the input width; N4M_ERR_INVALID_ARGUMENT when
 * names (n_columns entries, or NULL for positional data) and the stored
 * names differ at any position. */
N4M_API n4m_status_t n4m_role_pipeline_check_features(n4m_context_t* ctx,
                                                      const n4m_role_pipeline_t* pipeline,
                                                      int64_t n_columns,
                                                      const char* const* names);
/* Output width of transform (the input of the terminal model, or the output
 * of the last transformer or selector) and of the terminal model's
 * predict / decision_function / predict_proba. */
N4M_API n4m_status_t n4m_role_pipeline_transform_cols(const n4m_role_pipeline_t* pipeline,
                                                      int64_t* out);
N4M_API n4m_status_t n4m_role_pipeline_n_outputs(const n4m_role_pipeline_t* pipeline,
                                                 int64_t* out);
N4M_API n4m_status_t n4m_role_pipeline_transform(n4m_context_t* ctx,
                                                 const n4m_role_pipeline_t* pipeline,
                                                 const n4m_matrix_view_t* X,
                                                 n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_role_pipeline_predict(n4m_context_t* ctx,
                                               const n4m_role_pipeline_t* pipeline,
                                               const n4m_matrix_view_t* X,
                                               n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_role_pipeline_decision_function(n4m_context_t* ctx,
                                                         const n4m_role_pipeline_t* pipeline,
                                                         const n4m_matrix_view_t* X,
                                                         n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_role_pipeline_predict_proba(n4m_context_t* ctx,
                                                     const n4m_role_pipeline_t* pipeline,
                                                     const n4m_matrix_view_t* X,
                                                     n4m_matrix_view_t* out);
N4M_API n4m_status_t n4m_role_pipeline_predict_labels(n4m_context_t* ctx,
                                                      const n4m_role_pipeline_t* pipeline,
                                                      const n4m_matrix_view_t* X, int64_t* out,
                                                      int64_t n);
/* Class ids of a classifier pipeline, ascending. */
N4M_API n4m_status_t n4m_role_pipeline_classes(const n4m_role_pipeline_t* pipeline,
                                               int64_t* out, int64_t capacity,
                                               int64_t* out_count);
/* ABI 2.24. Raw-input affine map of a fitted pipeline whose every
 * transformer / selector declares N4M_CAP_AFFINE_TRANSFORM and whose
 * terminal step is affine (N4M_CAP_AFFINE): predict(X) = X B_raw + b_raw
 * exactly, B_raw (n_features_in x n_outputs, row-major) = A' B and
 * b_raw = c' B + b, where z = A x + c is the composed transform chain and
 * (B, b) the terminal affine map (n4m_estimator_affine_coefficients_v1).
 * Sample filters do not act at predict time and are skipped. The chain is
 * read exactly from the fitted transforms: c = T(0) and column j of A is
 * T(e_j) - T(0), e_j the j-th unit row, evaluated in batches. Refusals:
 * N4M_ERR_UNSUPPORTED naming the first non-affine step ("step <i>
 * (<method id>): ..."), N4M_ERR_NOT_FITTED before fit or import. */
N4M_API n4m_status_t n4m_role_pipeline_input_affine_coefficients_v1(
    n4m_context_t* ctx, const n4m_role_pipeline_t* pipeline, double* coefficients,
    int64_t coefficients_size, double* intercept, int64_t intercept_size);
/* ABI 2.28. Transform with optional row inputs for new
 * rows. inputs->X holds the new rows; the only other input accepted is
 * external_parameter (finite, one per row of X), which reaches every
 * transformer whose manifest declares it. Regression-mode EPO applies the
 * same fitted projection with or without external_parameter. Refusals:
 * N4M_ERR_INVALID_ARGUMENT naming any other given input ("is not a
 * transform input") or an external_parameter that no transformer declares;
 * N4M_ERR_SHAPE_MISMATCH for a length other than X->rows; otherwise as
 * n4m_role_pipeline_transform (same output shape). Without row inputs it
 * equals n4m_role_pipeline_transform. A pipeline fit routes
 * external_parameter to the fit of the steps that declare it, and passes
 * the fitted transform of the training rows to the next step, as
 * transform and predict do for new rows. */
N4M_API n4m_status_t n4m_role_pipeline_transform_with_inputs(n4m_context_t* ctx,
                                                             const n4m_role_pipeline_t* pipeline,
                                                             const n4m_fit_inputs_v1_t* inputs,
                                                             n4m_matrix_view_t* out);

/* ABI 2.27. Training keep mask of the last successful fit: mask[i] is 1
 * when every sample filter of the recipe kept row i of the X given to
 * n4m_role_pipeline_fit, else 0 (all 1 without filters). Each filter is
 * fitted on and applied to the rows the previous filters kept, in recipe
 * order, exactly as fit routes them. n must equal the number of fit rows
 * (N4M_ERR_SHAPE_MISMATCH otherwise). The mask is a fact of the fit, not of
 * the states: N4M_ERR_UNSUPPORTED after n4m_role_pipeline_import_states,
 * N4M_ERR_NOT_FITTED before a fit. Hosts map it to their fit sample
 * identities. */
N4M_API n4m_status_t n4m_role_pipeline_fit_keep_mask(n4m_context_t* ctx,
                                                     const n4m_role_pipeline_t* pipeline,
                                                     uint8_t* mask, int64_t n);
/* N4ME state of stateful step `state` (see state_index). States that embed
 * training rows export only with N4M_EXPORT_ALLOW_TRAINING_ROWS. */
N4M_API n4m_status_t n4m_role_pipeline_export_state_size(n4m_context_t* ctx,
                                                         const n4m_role_pipeline_t* pipeline,
                                                         int32_t state, uint32_t flags,
                                                         size_t* out_size);
N4M_API n4m_status_t n4m_role_pipeline_export_state_to_buffer(
    n4m_context_t* ctx, const n4m_role_pipeline_t* pipeline, int32_t state, uint32_t flags,
    void* buffer, size_t buffer_size, size_t* out_written);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_ESTIMATOR_H */
