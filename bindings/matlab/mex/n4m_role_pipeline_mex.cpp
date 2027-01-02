// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// MATLAB/Octave translation of the existing ABI 2.14 RolePipeline surface.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mex.h"
#include "n4m/estimator.h"

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(n4m_status_t status, n4m_context_t* context, const char* action) {
    if (status == N4M_OK) return;
    std::string message = std::string(action) + ": " + n4m_status_to_string(status);
    const char* detail = context ? n4m_context_last_error(context) : nullptr;
    if (detail && *detail) message += std::string(" (") + detail + ")";
    throw std::runtime_error(message);
}
struct MxDeleter {
    void operator()(mxArray* value) const { if (value) mxDestroyArray(value); }
};
using MxOwner = std::unique_ptr<mxArray, MxDeleter>;
struct ParamsDeleter {
    void operator()(n4m_params_t* value) const { n4m_params_destroy(value); }
};
using ParamsOwner = std::unique_ptr<n4m_params_t, ParamsDeleter>;
struct PipelineDeleter {
    void operator()(n4m_role_pipeline_t* value) const { n4m_role_pipeline_destroy(value); }
};
using PipelineOwner = std::unique_ptr<n4m_role_pipeline_t, PipelineDeleter>;

struct Entry {
    n4m_estimator_t* estimator = nullptr;
    n4m_context_t* context = nullptr;
    PipelineOwner pipeline;
    std::vector<std::string> methods;
    std::vector<ParamsOwner> params;
    std::vector<std::string> features;
    int64_t fit_rows = 0;  // rows of the last successful fit
    ~Entry() {
        n4m_estimator_destroy(estimator);
        pipeline.reset();
        params.clear();
        n4m_context_destroy(context);
    }
};
std::map<uint64_t, std::unique_ptr<Entry>> entries;
uint64_t next_id = 1;
bool registered = false;
void cleanup() { entries.clear(); }

bool vector_shape(const mxArray* value) {
    return mxGetNumberOfDimensions(value) <= 2 &&
           (mxIsEmpty(value) || mxGetM(value) == 1 || mxGetN(value) == 1);
}
void scalar_struct(const mxArray* value) {
    require(value && mxIsStruct(value) && mxGetNumberOfElements(value) == 1,
            "expected one scalar struct");
}
void closed_fields(const mxArray* value, const std::vector<std::string>& allowed) {
    scalar_struct(value);
    for (int i = 0; i < mxGetNumberOfFields(value); ++i) {
        const std::string key = mxGetFieldNameByNumber(value, i);
        bool found = false;
        for (const auto& name : allowed) if (name == key) found = true;
        require(found, "unknown recipe, option or auxiliary input field");
    }
}
std::string text(const mxArray* value) {
    require(value && mxIsChar(value) && mxGetNumberOfDimensions(value) <= 2 &&
                mxGetM(value) == 1, "expected a nonempty character row string");
    const mxChar* characters = mxGetChars(value);
    for (mwSize i = 0; i < mxGetNumberOfElements(value); ++i)
        require(characters[i] != 0, "strings must not contain NUL");
    char* raw = mxArrayToString(value);
    require(raw != nullptr, "could not decode a character string");
    std::string result(raw);
    mxFree(raw);
    require(!result.empty(), "strings must not be empty");
    return result;
}
std::vector<std::string> names(const mxArray* value) {
    require(value && mxIsCell(value) && vector_shape(value),
            "feature names must be a cell vector of character strings");
    std::vector<std::string> result;
    result.reserve(mxGetNumberOfElements(value));
    for (mwIndex i = 0; i < mxGetNumberOfElements(value); ++i)
        result.push_back(text(mxGetCell(value, i)));
    return result;
}
std::vector<const char*> pointers(const std::vector<std::string>& values) {
    std::vector<const char*> result;
    for (const auto& value : values) result.push_back(value.c_str());
    return result;
}
void numeric(const mxArray* value) {
    require(value && mxIsNumeric(value) && !mxIsComplex(value) && !mxIsSparse(value),
            "expected full real numeric data");
}
int64_t integer_at(const mxArray* value, mwIndex i) {
    numeric(value);
    switch (mxGetClassID(value)) {
    case mxINT8_CLASS: return static_cast<const int8_t*>(mxGetData(value))[i];
    case mxUINT8_CLASS: return static_cast<const uint8_t*>(mxGetData(value))[i];
    case mxINT16_CLASS: return static_cast<const int16_t*>(mxGetData(value))[i];
    case mxUINT16_CLASS: return static_cast<const uint16_t*>(mxGetData(value))[i];
    case mxINT32_CLASS: return static_cast<const int32_t*>(mxGetData(value))[i];
    case mxUINT32_CLASS: return static_cast<const uint32_t*>(mxGetData(value))[i];
    case mxINT64_CLASS: return static_cast<const int64_t*>(mxGetData(value))[i];
    case mxUINT64_CLASS: {
        const uint64_t n = static_cast<const uint64_t*>(mxGetData(value))[i];
        require(n <= static_cast<uint64_t>(INT64_MAX), "integer must fit int64");
        return static_cast<int64_t>(n);
    }
    case mxDOUBLE_CLASS: {
        const double n = mxGetPr(value)[i];
        require(std::isfinite(n) && n == std::floor(n) && std::fabs(n) <= 9007199254740991.0,
                "use int64 for integers outside the exact double range");
        return static_cast<int64_t>(n);
    }
    default: throw std::runtime_error("integers need an integer class or an exact double");
    }
}
int64_t integer(const mxArray* value) {
    require(value && mxGetNumberOfElements(value) == 1, "expected one integer");
    return integer_at(value, 0);
}
bool boolean(const mxArray* value) {
    require(value && mxGetNumberOfElements(value) == 1 && !mxIsSparse(value) &&
                !mxIsComplex(value), "expected one boolean");
    if (mxIsLogical(value)) return mxIsLogicalScalarTrue(value);
    const int64_t n = integer(value);
    require(n == 0 || n == 1, "boolean must be logical, zero or one");
    return n != 0;
}
std::vector<int64_t> integers(const mxArray* value) {
    numeric(value);
    require(vector_shape(value), "expected an integer vector");
    std::vector<int64_t> result;
    result.reserve(mxGetNumberOfElements(value));
    for (mwIndex i = 0; i < mxGetNumberOfElements(value); ++i)
        result.push_back(integer_at(value, i));
    return result;
}
const double* double_data(const mxArray* value) {
    require(value && mxIsDouble(value) && !mxIsComplex(value) && !mxIsSparse(value),
            "matrices and continuous inputs must be full real doubles");
    return mxGetPr(value);
}
n4m_matrix_view_t matrix(const mxArray* value) {
    const double* data = double_data(value);
    require(mxGetNumberOfDimensions(value) <= 2 && mxGetM(value) <= INT64_MAX &&
                mxGetN(value) <= INT64_MAX, "expected a two-dimensional matrix");
    n4m_matrix_view_t view{};
    check(n4m_matrix_view_init_colmajor(&view, const_cast<double*>(data),
          static_cast<int64_t>(mxGetM(value)), static_cast<int64_t>(mxGetN(value)), N4M_DTYPE_F64),
          nullptr, "matrix_view");
    return view;
}
std::vector<double> doubles(const mxArray* value) {
    const double* data = double_data(value);
    require(vector_shape(value), "expected a double vector");
    if (mxIsEmpty(value)) return {};
    return std::vector<double>(data, data + mxGetNumberOfElements(value));
}
mxArray* scalar_i64(int64_t n) {
    mxArray* out = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
    *static_cast<int64_t*>(mxGetData(out)) = n;
    return out;
}
mxArray* scalar_u64(uint64_t n) {
    mxArray* out = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
    *static_cast<uint64_t*>(mxGetData(out)) = n;
    return out;
}
uint64_t token(const mxArray* value) {
    require(value && mxIsUint64(value) && !mxIsSparse(value) && !mxIsComplex(value) &&
                mxGetNumberOfElements(value) == 1, "expected a registry uint64 handle");
    const uint64_t id = *static_cast<const uint64_t*>(mxGetData(value));
    require(id != 0, "closed or unknown RolePipeline handle");
    return id;
}
Entry& lookup(const mxArray* value) {
    const auto found = entries.find(token(value));
    require(found != entries.end(), "closed or unknown RolePipeline handle");
    return *found->second;
}

ParamsOwner parameters(Entry& entry, const std::string& method, const mxArray* supplied) {
    int32_t index = -1;
    check(n4m_method_find(method.c_str(), &index), entry.context, "method_find");
    n4m_params_t* raw = nullptr;
    check(n4m_params_create(entry.context, index, &raw), entry.context, "params_create");
    ParamsOwner owner(raw);
    if (supplied) {
        scalar_struct(supplied);
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        check(n4m_method_info_v1(index, &info), entry.context, "method_info");
        for (int i = 0; i < mxGetNumberOfFields(supplied); ++i) {
            const char* name = mxGetFieldNameByNumber(supplied, i);
            const mxArray* value = mxGetFieldByNumber(supplied, 0, i);
            n4m_param_info_v1_t spec{};
            bool found = false;
            for (int32_t j = 0; j < info.n_params; ++j) {
                spec.struct_size = sizeof(spec);
                check(n4m_method_param_info_v1(index, j, &spec), entry.context, "param_info");
                if (std::strcmp(spec.name, name) == 0) { found = true; break; }
            }
            if (!found) throw std::runtime_error("unknown native parameter: " + std::string(name));
            n4m_status_t status = N4M_ERR_INVALID_ARGUMENT;
            switch (spec.type) {
            case N4M_METHOD_PARAM_INT:
                status = n4m_params_set_int(raw, name, integer(value)); break;
            case N4M_METHOD_PARAM_DOUBLE:
                require(value && mxGetNumberOfElements(value) == 1,
                        "double parameter must be scalar");
                status = n4m_params_set_double(raw, name, *double_data(value)); break;
            case N4M_METHOD_PARAM_BOOL:
                status = n4m_params_set_bool(raw, name, boolean(value) ? 1 : 0); break;
            case N4M_METHOD_PARAM_STRING:
                status = n4m_params_set_string(raw, name, text(value).c_str()); break;
            case N4M_METHOD_PARAM_ENUM: {
                const std::string choice = text(value);
                status = n4m_params_set_enum(raw, name, choice.c_str()); break;
            }
            case N4M_METHOD_PARAM_INT_ARRAY: {
                const auto values = integers(value);
                status = n4m_params_set_int_array(raw, name, values.data(), values.size()); break;
            }
            case N4M_METHOD_PARAM_DOUBLE_ARRAY: {
                const auto values = doubles(value);
                status = n4m_params_set_double_array(raw, name, values.data(), values.size()); break;
            }
            default: throw std::runtime_error("unknown native parameter type");
            }
            check(status, entry.context, name);
        }
    }
    check(n4m_params_validate(entry.context, raw), entry.context, "params_validate");
    return owner;
}
PipelineOwner create_pipeline(Entry& entry) {
    const auto ids = pointers(entry.methods);
    std::vector<const n4m_params_t*> params;
    for (size_t i = 0; i < entry.params.size(); ++i) {
        params.push_back(entry.params[i].get());
    }
    n4m_role_pipeline_t* raw = nullptr;
    check(n4m_role_pipeline_create(entry.context, static_cast<int32_t>(ids.size()),
          ids.data(), params.data(), &raw), entry.context, "role_pipeline_create");
    PipelineOwner out(raw);
    const auto features = pointers(entry.features);
    check(n4m_role_pipeline_set_feature_names(entry.context, raw, features.data(), features.size()),
          entry.context, "set_feature_names");
    return out;
}
std::unique_ptr<Entry> create_entry(const mxArray* steps, const mxArray* features,
                                  const mxArray* options) {
    require(steps && (mxIsCell(steps) || mxIsStruct(steps)) && vector_shape(steps) &&
                mxGetNumberOfElements(steps) <= INT32_MAX,
            "steps must be a cell vector or struct vector of method_id and params");
    auto entry = std::unique_ptr<Entry>(new Entry);
    check(n4m_check_abi_compatibility(2, 14), nullptr, "RolePipeline ABI 2.14");
    check(n4m_context_create(&entry->context), nullptr, "context_create");
    if (options) {
        closed_fields(options, {"num_threads", "max_state_bytes"});
        if (const mxArray* n = mxGetField(options, 0, "num_threads")) {
            const int64_t count = integer(n);
            require(count >= 1 && count <= INT32_MAX, "num_threads must be positive int32");
            check(n4m_context_set_num_threads(entry->context, static_cast<int32_t>(count)),
                  entry->context, "set_num_threads");
        }
        if (const mxArray* n = mxGetField(options, 0, "max_state_bytes")) {
            const int64_t count = integer(n);
            require(count > 0, "max_state_bytes must be positive");
            check(n4m_context_set_max_state_bytes(entry->context, static_cast<uint64_t>(count)),
                  entry->context, "set_max_state_bytes");
        }
    }
    for (mwIndex i = 0; i < mxGetNumberOfElements(steps); ++i) {
        MxOwner copy;
        const mxArray* step = mxIsCell(steps) ? mxGetCell(steps, i) : nullptr;
        if (mxIsStruct(steps)) {
            const char* fields[] = {"method_id", "params"};
            copy.reset(mxCreateStructMatrix(1, 1, 2, fields));
            require(mxGetNumberOfFields(steps) >= 1 && mxGetNumberOfFields(steps) <= 2 &&
                        mxGetFieldNumber(steps, "method_id") >= 0 &&
                        (mxGetNumberOfFields(steps) == 1 || mxGetFieldNumber(steps, "params") >= 0),
                    "recipe steps allow only method_id and params");
            for (int j = 0; j < 2; ++j) {
                const mxArray* value = mxGetField(steps, i, fields[j]);
                if (value) mxSetField(copy.get(), 0, fields[j], mxDuplicateArray(value));
            }
            step = copy.get();
        }
        closed_fields(step, {"method_id", "params"});
        const std::string method = text(mxGetField(step, 0, "method_id"));
        entry->methods.push_back(method);
        entry->params.push_back(parameters(*entry, method, mxGetField(step, 0, "params")));
    }
    entry->features = names(features);
    entry->pipeline = create_pipeline(*entry);
    return entry;
}

struct FitStorage {
    n4m_fit_inputs_v1_t inputs{};
    n4m_matrix_view_t X{}, Y{}, target{};
    std::vector<int64_t> labels, groups, feature_groups, blocks, folds, draw_lengths;
    std::vector<double> draws;
    struct Column {
        std::string name;
        n4m_matrix_view_t matrix{};
        std::vector<std::string> rows, cols;
        std::vector<const char*> r, c;
        std::vector<int64_t> codes;
    };
    std::vector<Column> columns;
    std::vector<n4m_named_input_v1_t> items;
    FitStorage(const mxArray* x, const mxArray* y, const mxArray* aux) {
        closed_fields(aux, {"labels", "sample_weight", "groups", "feature_groups", "block_sizes",
                            "axis", "X_target", "fold_ids", "external_parameter", "draws", "named"});
        inputs.struct_size = sizeof(inputs);
        if (!mxIsEmpty(x)) { X = matrix(x); inputs.X = &X; }
        if (const auto* named = mxGetField(aux, 0, "named")) {
            require(mxIsCell(named) && mxGetN(named) == 5, "invalid named inputs");
            const auto n = mxGetM(named);
            items.resize(n);
            columns.resize(n);
            for (mwIndex i = 0; i < n; ++i) {
                auto& v = columns[i];
                auto& item = items[i];
                item.struct_size = sizeof(item);
                item.kind = static_cast<int32_t>(integer(mxGetCell(named, i)));
                v.rows = names(mxGetCell(named, i+3*n));
                v.cols = names(mxGetCell(named, i+4*n));
                v.r = pointers(v.rows);
                v.c = pointers(v.cols);
                v.name = text(mxGetCell(named, i + n));
                item.name = v.name.c_str();
                item.row_ids = v.r.data(); item.n_row_ids = v.r.size();
                item.column_ids = v.c.data(); item.n_column_ids = v.c.size();
                const auto* value = mxGetCell(named,i+2*n);
                if (item.kind == N4M_NAMED_FACTOR) {
                    v.codes = integers(value);
                    check(n4m_matrix_view_init_colmajor(&v.matrix, v.codes.data(),
                          static_cast<int64_t>(v.codes.size()), 1, N4M_DTYPE_I64),
                          nullptr, "factor view");
                } else v.matrix = matrix(value);
                item.matrix = &v.matrix;
            }
            inputs.named = items.data(); inputs.n_named = n;
        }
        if (!mxIsEmpty(y)) { Y = matrix(y); inputs.Y = &Y; }
        if (const mxArray* value = mxGetField(aux, 0, "labels")) {
            labels = integers(value); inputs.labels = labels.data(); inputs.n_labels = labels.size();
        }
        if (const mxArray* value = mxGetField(aux, 0, "groups")) {
            groups = integers(value); inputs.groups = groups.data(); inputs.n_groups = groups.size();
        }
        if (const mxArray* value = mxGetField(aux, 0, "feature_groups")) {
            feature_groups = integers(value); inputs.feature_groups = feature_groups.data();
            inputs.n_feature_groups = feature_groups.size();
        }
        if (const mxArray* value = mxGetField(aux, 0, "block_sizes")) {
            blocks = integers(value); inputs.block_sizes = blocks.data(); inputs.n_blocks = blocks.size();
        }
        if (const mxArray* value = mxGetField(aux, 0, "fold_ids")) {
            folds = integers(value); inputs.fold_ids = folds.data(); inputs.n_fold_ids = folds.size();
        }
        if (const mxArray* value = mxGetField(aux, 0, "sample_weight")) {
            inputs.sample_weight = double_data(value);
            require(vector_shape(value), "sample_weight must be a vector");
            inputs.n_sample_weight = mxGetNumberOfElements(value);
        }
        if (const mxArray* value = mxGetField(aux, 0, "external_parameter")) {
            inputs.external_parameter = double_data(value);
            require(vector_shape(value), "external_parameter must be a vector");
            inputs.n_external_parameter = mxGetNumberOfElements(value);
        }
        // ABI 2.29: recorded draws, a cell array with one numeric vector per random call.
        if (const mxArray* value = mxGetField(aux, 0, "draws")) {
            require(mxIsCell(value), "draws must be a cell array of numeric vectors");
            const mwSize n = mxGetNumberOfElements(value);
            for (mwSize k = 0; k < n; ++k) {
                const mxArray* record = mxGetCell(value, k);
                require(record != nullptr && (mxIsEmpty(record) || vector_shape(record)),
                        "each draws record must be a numeric vector");
                const mwSize length = mxGetNumberOfElements(record);
                if (length > 0) {
                    const double* values = double_data(record);
                    draws.insert(draws.end(), values, values + length);
                }
                draw_lengths.push_back(static_cast<int64_t>(length));
            }
            inputs.draws = draws.data();
            inputs.n_draws = static_cast<int64_t>(draws.size());
            inputs.draw_lengths = draw_lengths.data();
            inputs.n_draw_calls = static_cast<int64_t>(draw_lengths.size());
        }
        if (const mxArray* value = mxGetField(aux, 0, "axis")) {
            inputs.axis = double_data(value);
            require(vector_shape(value), "axis must be a vector");
            inputs.n_axis = mxGetNumberOfElements(value);
        }
        if (const mxArray* value = mxGetField(aux, 0, "X_target")) {
            target = matrix(value); inputs.X_target = &target;
        }
    }
};
void check_features(Entry& entry, const n4m_matrix_view_t& X, const mxArray* supplied) {
    const auto strings = names(supplied);
    require(strings.empty() || strings.size() == static_cast<uint64_t>(X.cols),
            "feature name count must match the input width");
    const auto values = pointers(strings);
    check(n4m_role_pipeline_check_features(entry.context, entry.pipeline.get(), X.cols,
          values.empty() ? nullptr : values.data()), entry.context, "check_features");
}
const char* role_name(uint32_t role) {
    switch (role) {
    case N4M_ROLE_TRANSFORMER: return "transformer";
    case N4M_ROLE_REGRESSOR: return "regressor";
    case N4M_ROLE_CLASSIFIER: return "classifier";
    case N4M_ROLE_SELECTOR: return "selector";
    case N4M_ROLE_SAMPLE_FILTER: return "sample_filter";
    default: throw std::runtime_error("unknown native pipeline role");
    }
}
struct ResultDeleter {
    void operator()(n4m_method_result_t* value) const {
        n4m_method_result_destroy(value);
    }
};
struct EstimatorDeleter {
    void operator()(n4m_estimator_t* value) const {
        n4m_estimator_destroy(value);
    }
};

mxArray* result_strings(const n4m_method_result_t* result, const char* name, n4m_context_t* ctx) {
    int64_t count = 0;
    check(n4m_method_result_get_string_vector_size(result, name, &count), ctx, name);
    MxOwner output(mxCreateCellMatrix(static_cast<mwSize>(count), 1));
    for (int64_t i = 0; i < count; ++i) {
        const char* data = nullptr;
        int64_t bytes = 0;
        check(n4m_method_result_get_string_vector_entry(result, name, i, &data, &bytes), ctx, name);
        mxArray* text = nullptr;
        if (bytes == 0) {
            text = mxCreateString("");
        } else {
            MxOwner input(mxCreateNumericMatrix(1, static_cast<mwSize>(bytes), mxUINT8_CLASS, mxREAL));
            MxOwner encoding(mxCreateString("UTF-8"));
            std::memcpy(mxGetData(input.get()), data, static_cast<std::size_t>(bytes));
            mxArray* args[] = {input.get(), encoding.get()};
            MxOwner error(mexCallMATLABWithTrap(1, &text, 2, args, "native2unicode"));
            if (error) {
                MxOwner failed_text(text);
                throw std::runtime_error(std::string("Invalid UTF-8 in native result '") + name + "'");
            }
        }
        mxSetCell(output.get(), static_cast<mwIndex>(i), text);
    }
    return output.release();
}

mxArray*
result_entry(const n4m_method_result_t* result, const char* name, int32_t kind, n4m_context_t* ctx) {
    if (kind == N4M_RESULT_SCALAR) {
        double value = 0;
        check(n4m_method_result_get_scalar(result, name, &value), ctx, "result_scalar");
        return mxCreateDoubleScalar(value);
    }
    if (kind == N4M_RESULT_DOUBLE_MATRIX) {
        const double* value = nullptr;
        int64_t rows = 0, cols = 0;
        check(n4m_method_result_get_double_matrix(result, name, &value, &rows, &cols),
              ctx,
              "result_matrix");
        mxArray* output =
            mxCreateDoubleMatrix(static_cast<mwSize>(rows), static_cast<mwSize>(cols), mxREAL);
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < cols; ++j)
                mxGetPr(output)[static_cast<size_t>(j * rows + i)] = value[i * cols + j];
        return output;
    }
    if (kind == N4M_RESULT_INT_VECTOR) {
        const int32_t* value = nullptr;
        int32_t n = 0;
        check(n4m_method_result_get_int_vector(result, name, &value, &n), ctx, "result_int_vector");
        mxArray* output = mxCreateNumericMatrix(static_cast<mwSize>(n), 1, mxINT32_CLASS, mxREAL);
        if (n)
            std::memcpy(mxGetData(output), value, static_cast<size_t>(n) * sizeof(int32_t));
        return output;
    }
    if (kind == N4M_RESULT_INT64_VECTOR) {
        const int64_t* value = nullptr;
        int64_t n = 0;
        check(n4m_method_result_get_int64_vector(result, name, &value, &n),
              ctx,
              "result_int64_vector");
        mxArray* output = mxCreateNumericMatrix(static_cast<mwSize>(n), 1, mxINT64_CLASS, mxREAL);
        if (n)
            std::memcpy(mxGetData(output), value, static_cast<size_t>(n) * sizeof(int64_t));
        return output;
    }
    if (kind == N4M_RESULT_STRING_VECTOR) return result_strings(result, name, ctx);
    throw std::runtime_error("unknown native result entry type");
}
// One scalar struct field per named native result entry.
mxArray* result_struct(const n4m_method_result_t* result, n4m_context_t* ctx) {
    MxOwner output(mxCreateStructMatrix(1, 1, 0, nullptr));
    int32_t count = 0;
    check(n4m_method_result_entry_count(result, &count), ctx, "result_count");
    for (int32_t i = 0; i < count; ++i) {
        const char* name = nullptr;
        int32_t kind = 0;
        check(n4m_method_result_entry(result, i, &name, &kind), ctx, "result_entry");
        require(mxAddField(output.get(), name) >= 0,
                "native result name is not a valid struct field");
        mxSetField(output.get(), 0, name, result_entry(result, name, kind, ctx));
    }
    return output.release();
}
n4m_role_pipeline_step_info_v1_t step_info(Entry& entry, int32_t index) {
    n4m_role_pipeline_step_info_v1_t info{};
    info.struct_size = sizeof(info);
    check(n4m_role_pipeline_step_info_v1(entry.pipeline.get(), index, &info),
          entry.context, "step_info");
    return info;
}
// The native manifest requirement of the `axis` fit input of a method.
const char* axis_input(Entry& entry, const char* method_id) {
    int32_t index = -1;
    check(n4m_method_find(method_id, &index), entry.context, "method_find");
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    check(n4m_method_info_v1(index, &info), entry.context, "method_info");
    switch (info.inputs[N4M_FIT_INPUT_AXIS]) {
    case N4M_INPUT_NONE: return "none";
    case N4M_INPUT_OPTIONAL: return "optional";
    case N4M_INPUT_REQUIRED: return "required";
    default: throw std::runtime_error("unknown native axis input requirement");
    }
}
mxArray* steps_info(Entry& entry) {
    int32_t count = 0;
    check(n4m_role_pipeline_n_steps(entry.pipeline.get(), &count), entry.context, "n_steps");
    const char* fields[] = {"method_id", "role", "state_index", "contains_training_rows",
                            "n_features_in", "n_features_out", "column_aligned", "axis_input"};
    MxOwner out(mxCreateStructMatrix(1, count, 8, fields));
    for (int32_t i = 0; i < count; ++i) {
        const auto info = step_info(entry, i);
        mxSetField(out.get(), i, "axis_input", mxCreateString(axis_input(entry, info.method_id)));
        mxSetField(out.get(), i, "method_id", mxCreateString(info.method_id));
        mxSetField(out.get(), i, "role", mxCreateString(role_name(info.role)));
        mxSetField(out.get(), i, "state_index", scalar_i64(info.state_index));
        mxSetField(out.get(), i, "contains_training_rows",
                   mxCreateLogicalScalar(info.contains_training_rows != 0));
        mxSetField(out.get(), i, "n_features_in", scalar_i64(info.n_features_in));
        mxSetField(out.get(), i, "n_features_out", scalar_i64(info.n_features_out));
        mxSetField(out.get(), i, "column_aligned", mxCreateLogicalScalar(info.column_aligned != 0));
    }
    return out.release();
}
// One fitted state of the recipe as a standalone estimator: its N4ME state is
// exported into native memory, without training rows, and imported; the bytes
// never reach the host.
std::unique_ptr<n4m_estimator_t, EstimatorDeleter> state_estimator(Entry& entry,
                                                                   int32_t state_index) {
    const uint32_t flags = 0;
    size_t size = 0, written = 0;
    check(n4m_role_pipeline_export_state_size(entry.context, entry.pipeline.get(), state_index,
          flags, &size), entry.context, "export_state_size");
    std::vector<unsigned char> bytes(size);
    check(n4m_role_pipeline_export_state_to_buffer(entry.context, entry.pipeline.get(),
          state_index, flags, bytes.data(), size, &written), entry.context,
          "export_state_to_buffer");
    require(written == size, "native export wrote an inconsistent state size");
    n4m_estimator_t* imported = nullptr;
    check(n4m_estimator_import_from_buffer(entry.context, bytes.data(), size, &imported),
          entry.context, "estimator_import");
    return std::unique_ptr<n4m_estimator_t, EstimatorDeleter>(imported);
}
// The inverse of transform: the inverse of every step, the last step first.
mxArray* inverse_transform(Entry& entry, const mxArray* data) {
    int32_t count = 0;
    check(n4m_role_pipeline_n_steps(entry.pipeline.get(), &count), entry.context, "n_steps");
    MxOwner values(mxDuplicateArray(data));
    for (int32_t i = count - 1; i >= 0; --i) {
        const auto info = step_info(entry, i);
        require(info.role == N4M_ROLE_TRANSFORMER,
                "inverse_transform requires a recipe of transformers only");
        const auto estimator = state_estimator(entry, info.state_index);
        const auto Z = matrix(values.get());
        MxOwner out(mxCreateDoubleMatrix(static_cast<mwSize>(Z.rows),
                                         static_cast<mwSize>(info.n_features_in), mxREAL));
        auto view = matrix(out.get());
        check(n4m_estimator_inverse_transform(entry.context, estimator.get(), &Z, &view),
              entry.context, "inverse_transform");
        values = std::move(out);
    }
    return values.release();
}
// The fit result of one fitted or imported transformer or selector, read from
// its own state. The terminal learner and states that retain training rows are
// refused. A method without a fit result yields a struct without fields.
mxArray* step_fit_result(Entry& entry, const mxArray* step) {
    int32_t count = 0;
    check(n4m_role_pipeline_n_steps(entry.pipeline.get(), &count), entry.context, "n_steps");
    const int64_t index = integer(step);
    require(index >= 0 && index < count, "step must be a zero-based native step index");
    const auto info = step_info(entry, static_cast<int32_t>(index));
    require(info.state_index >= 0, "a sample filter keeps no fitted state");
    require(info.role != N4M_ROLE_REGRESSOR && info.role != N4M_ROLE_CLASSIFIER,
            "the terminal learner state is not exported for a step fit result");
    require(info.contains_training_rows == 0,
            "the step state retains training rows; its fit result is not exported");
    const auto estimator = state_estimator(entry, info.state_index);
    const n4m_method_result_t* result = nullptr;
    const auto status = n4m_estimator_fit_result(estimator.get(), &result);
    MxOwner output;
    if (status == N4M_ERR_UNSUPPORTED) {
        output.reset(mxCreateStructMatrix(1, 1, 0, nullptr));
    } else {
        check(status, entry.context, "estimator_fit_result");
        output.reset(result_struct(result, entry.context));
    }
    if (info.role != N4M_ROLE_SELECTOR || mxGetFieldNumber(output.get(), "selected_indices") >= 0) {
        return output.release();
    }
    // Selected columns are part of the estimator state restored by N4ME.
    int64_t selected_count = 0;
    check(n4m_estimator_selected_indices(estimator.get(), nullptr, 0, &selected_count),
          entry.context, "estimator_selected_indices");
    MxOwner indices(mxCreateNumericMatrix(static_cast<mwSize>(selected_count), 1,
                                          mxINT64_CLASS, mxREAL));
    check(n4m_estimator_selected_indices(estimator.get(),
          static_cast<int64_t*>(mxGetData(indices.get())), selected_count, &selected_count),
          entry.context, "estimator_selected_indices");
    const int field = mxAddField(output.get(), "selected_indices");
    require(field >= 0, "cannot add selected_indices to the fit result");
    mxSetFieldByNumber(output.get(), 0, field, indices.release());
    return output.release();
}
mxArray* feature_names(Entry& entry) {
    int64_t count = 0;
    check(n4m_role_pipeline_n_feature_names(entry.pipeline.get(), &count),
          entry.context, "n_feature_names");
    MxOwner out(mxCreateCellMatrix(1, static_cast<mwSize>(count)));
    for (int64_t i = 0; i < count; ++i) {
        const char* value = nullptr;
        check(n4m_role_pipeline_feature_name(entry.pipeline.get(), i, &value),
              entry.context, "feature_name");
        mxSetCell(out.get(), i, mxCreateString(value));
    }
    return out.release();
}
mxArray* export_states(Entry& entry, bool allow_rows) {
    int32_t count = 0;
    check(n4m_role_pipeline_n_states(entry.pipeline.get(), &count), entry.context, "n_states");
    const uint32_t flags = allow_rows ? N4M_EXPORT_ALLOW_TRAINING_ROWS : 0;
    MxOwner out(mxCreateCellMatrix(1, count));
    for (int32_t i = 0; i < count; ++i) {
        size_t size = 0, written = 0;
        check(n4m_role_pipeline_export_state_size(entry.context, entry.pipeline.get(), i, flags, &size),
              entry.context, "export_state_size");
        require(size > 0 && size <= std::numeric_limits<mwSize>::max(), "invalid native state size");
        MxOwner bytes(mxCreateNumericMatrix(1, static_cast<mwSize>(size), mxUINT8_CLASS, mxREAL));
        check(n4m_role_pipeline_export_state_to_buffer(entry.context, entry.pipeline.get(), i, flags,
              mxGetData(bytes.get()), size, &written), entry.context, "export_state_to_buffer");
        require(written == size, "native export wrote an inconsistent state size");
        mxSetCell(out.get(), i, bytes.release());
    }
    return out.release();
}
void import_states(Entry& entry, const mxArray* states) {
    require(states && mxIsCell(states) && vector_shape(states) &&
                mxGetNumberOfElements(states) <= INT32_MAX, "states must be a cell vector of uint8");
    std::vector<const void*> payloads;
    std::vector<size_t> sizes;
    for (mwIndex i = 0; i < mxGetNumberOfElements(states); ++i) {
        const mxArray* bytes = mxGetCell(states, i);
        require(bytes && mxIsUint8(bytes) && !mxIsComplex(bytes) && !mxIsSparse(bytes) &&
                    vector_shape(bytes) && !mxIsEmpty(bytes), "each N4ME state must be a nonempty uint8 vector");
        payloads.push_back(mxGetData(bytes)); sizes.push_back(mxGetNumberOfElements(bytes));
    }
    auto candidate = create_pipeline(entry);
    check(n4m_role_pipeline_import_states(entry.context, candidate.get(),
          static_cast<int32_t>(payloads.size()), payloads.data(), sizes.data()),
          entry.context, "import_states");
    entry.pipeline = std::move(candidate);
}
mxArray* classes(Entry& entry) {
    int64_t count = 0;
    check(n4m_role_pipeline_classes(entry.pipeline.get(), nullptr, 0, &count),
          entry.context, "classes");
    require(count >= 0 && static_cast<uint64_t>(count) <= std::numeric_limits<mwSize>::max(),
            "invalid native class count");
    MxOwner out(mxCreateNumericMatrix(1, static_cast<mwSize>(count), mxINT64_CLASS, mxREAL));
    check(n4m_role_pipeline_classes(entry.pipeline.get(), static_cast<int64_t*>(mxGetData(out.get())),
          count, &count), entry.context, "classes");
    return out.release();
}
mxArray* operate(Entry& entry, std::string command, const mxArray* data, const mxArray* features) {
    auto X = matrix(data);
    check_features(entry, X, features);
    if (command == "predict") {
        int32_t count = 0;
        check(n4m_role_pipeline_n_steps(entry.pipeline.get(), &count), entry.context, "n_steps");
        if (step_info(entry, count - 1).role == N4M_ROLE_CLASSIFIER) command = "predict_labels";
    }
    if (command == "predict_labels") {
        MxOwner out(mxCreateNumericMatrix(static_cast<mwSize>(X.rows), 1, mxINT64_CLASS, mxREAL));
        check(n4m_role_pipeline_predict_labels(entry.context, entry.pipeline.get(), &X,
              static_cast<int64_t*>(mxGetData(out.get())), X.rows), entry.context, "predict_labels");
        return out.release();
    }
    int64_t width = 0;
    const n4m_status_t width_status = command == "transform" ?
        n4m_role_pipeline_transform_cols(entry.pipeline.get(), &width) :
        n4m_role_pipeline_n_outputs(entry.pipeline.get(), &width);
    // The width getters carry no context: a recipe of sample filters only
    // has no predict-time operation, and the operation itself states it.
    if (width_status == N4M_ERR_UNSUPPORTED && command == "transform")
        check(n4m_role_pipeline_transform(entry.context, entry.pipeline.get(), &X, nullptr),
              entry.context, command.c_str());
    else if (width_status == N4M_ERR_UNSUPPORTED)
        check(n4m_role_pipeline_predict(entry.context, entry.pipeline.get(), &X, nullptr),
              entry.context, command.c_str());
    check(width_status, entry.context, "output_width");
    require(width >= 0 && static_cast<uint64_t>(width) <= std::numeric_limits<mwSize>::max(),
            "invalid native output width");
    MxOwner out(mxCreateDoubleMatrix(static_cast<mwSize>(X.rows), static_cast<mwSize>(width), mxREAL));
    auto view = matrix(out.get());
    n4m_status_t status = N4M_ERR_UNSUPPORTED;
    if (command == "predict")
        status = n4m_role_pipeline_predict(entry.context, entry.pipeline.get(), &X, &view);
    else if (command == "transform")
        status = n4m_role_pipeline_transform(entry.context, entry.pipeline.get(), &X, &view);
    else if (command == "decision_function")
        status = n4m_role_pipeline_decision_function(entry.context, entry.pipeline.get(), &X, &view);
    else if (command == "predict_proba")
        status = n4m_role_pipeline_predict_proba(entry.context, entry.pipeline.get(), &X, &view);
    check(status, entry.context, command.c_str());
    return out.release();
}
// ABI 2.28: transform of new rows with their row inputs (external_parameter).
mxArray* transform_with_inputs(Entry& entry, const mxArray* data, const mxArray* aux,
                               const mxArray* features) {
    const MxOwner empty(mxCreateDoubleMatrix(0, 0, mxREAL));
    FitStorage storage(data, empty.get(), aux);
    check_features(entry, storage.X, features);
    int64_t width = 0;
    const n4m_status_t width_status = n4m_role_pipeline_transform_cols(entry.pipeline.get(), &width);
    if (width_status == N4M_ERR_UNSUPPORTED)
        check(n4m_role_pipeline_transform_with_inputs(entry.context, entry.pipeline.get(),
              &storage.inputs, nullptr), entry.context, "transform_with_inputs");
    check(width_status, entry.context, "output_width");
    require(width >= 0 && static_cast<uint64_t>(width) <= std::numeric_limits<mwSize>::max(),
            "invalid native output width");
    MxOwner out(mxCreateDoubleMatrix(static_cast<mwSize>(storage.X.rows), static_cast<mwSize>(width),
                                     mxREAL));
    auto view = matrix(out.get());
    check(n4m_role_pipeline_transform_with_inputs(entry.context, entry.pipeline.get(),
          &storage.inputs, &view), entry.context, "transform_with_inputs");
    return out.release();
}
void dispatch(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs >= 1, "RolePipeline command is required");
    const std::string command = text(prhs[0]);
    if (command == "estimator") {
        require(nrhs == 3 && nlhs == 1, "estimator(method, params)");
        check(n4m_check_abi_compatibility(N4M_ABI_VERSION_MAJOR, N4M_ABI_VERSION_MINOR),
              nullptr, "estimator ABI");
        auto e = std::unique_ptr<Entry>(new Entry);
        check(n4m_context_create(&e->context), nullptr, "context_create");
        if (mxIsUint8(prhs[1])) {
            check(n4m_estimator_import_from_buffer(e->context, mxGetData(prhs[1]),
                  mxGetNumberOfElements(prhs[1]), &e->estimator), e->context, "import");
        } else {
            auto id = text(prhs[1]);
            auto p = parameters(*e,id,prhs[2]);
            check(n4m_estimator_create(e->context,id.c_str(),p.get(),&e->estimator),e->context,"create");
        }
        plhs[0] = scalar_u64(next_id);
        if (!registered) { mexAtExit(cleanup); registered = true; }
        entries.emplace(next_id++, std::move(e));
        mexLock();
        return;
    }
    if (command == "create") {
        require(nrhs == 4 && nlhs == 1, "create(steps, feature_names, options) requires one output");
        require(next_id != 0, "RolePipeline handle registry exhausted");
        auto entry = create_entry(prhs[1], prhs[2], prhs[3]);
        MxOwner id(scalar_u64(next_id));
        if (!registered) { mexAtExit(cleanup); registered = true; }
        entries.emplace(next_id++, std::move(entry));
        mexLock();
        plhs[0] = id.release();
        return;
    }
    if (command == "output_columns") {
        require(nrhs == 4 && nlhs == 1, "output_columns(method_id, n_columns, params) requires one output");
        Entry entry;
        check(n4m_context_create(&entry.context), nullptr, "context_create");
        const ParamsOwner params = parameters(entry, text(prhs[1]), prhs[3]);
        int32_t form = 0;
        int64_t columns = 0;
        check(n4m_params_output_columns(entry.context, params.get(), integer(prhs[2]), &form, &columns),
              entry.context, "output_columns");
        const char* const names[] = {"unknown", "exact", "at_most"};
        const char* fields[] = {"form", "columns"};
        plhs[0] = mxCreateStructMatrix(1, 1, 2, fields);
        mxSetField(plhs[0], 0, "form", mxCreateString(names[form]));
        mxSetField(plhs[0], 0, "columns", form == N4M_COLUMNS_UNKNOWN
            ? mxCreateDoubleMatrix(0, 0, mxREAL) : scalar_i64(columns));
        return;
    }
    require(nrhs >= 2, "RolePipeline registry handle is required");
    if (command == "close") {
        require(nrhs == 2 && nlhs == 0, "close(handle) takes no outputs");
        const uint64_t id = token(prhs[1]);
        auto found = entries.find(id);
        if (found == entries.end()) {
            require(id < next_id, "unknown RolePipeline handle");
            return;
        }
        entries.erase(found);
        mexUnlock();
        return;
    }
    Entry& entry = lookup(prhs[1]);
    if (auto* est = entry.estimator) {
        auto* ctx = entry.context;
        if (command == "fit" && nrhs == 5 && nlhs == 0) {
            FitStorage s(prhs[2],prhs[3],prhs[4]);
            check(n4m_estimator_fit(ctx,est,&s.inputs),ctx,"fit");
        } else if (command == "predict" && nrhs == 3 && nlhs == 1) {
            auto X = matrix(prhs[2]);
            int64_t width = 0;
            check(n4m_estimator_n_outputs(est, &width), ctx, "n_outputs");
            require(width > 0 && static_cast<uint64_t>(width) <= std::numeric_limits<mwSize>::max(),
                    "invalid native output width");
            MxOwner out(mxCreateDoubleMatrix(static_cast<mwSize>(X.rows),
                                            static_cast<mwSize>(width), mxREAL));
            auto view = matrix(out.get());
            check(n4m_estimator_predict(ctx, est, &X, &view), ctx, "predict");
            plhs[0] = out.release();
        } else if (command == "mask" && nrhs == 4 && nlhs == 1) {
            const auto x = matrix(prhs[2]);
            const auto y = mxIsEmpty(prhs[3]) ? n4m_matrix_view_t{} : matrix(prhs[3]);
            std::vector<uint8_t> mask(static_cast<size_t>(x.rows));
            check(n4m_estimator_apply_mask(ctx, est, &x, mxIsEmpty(prhs[3]) ? nullptr : &y,
                                           mask.data(), x.rows), ctx, "apply_mask");
            MxOwner out(mxCreateLogicalMatrix(static_cast<mwSize>(x.rows), 1));
            std::copy(mask.begin(), mask.end(), mxGetLogicals(out.get()));
            plhs[0] = out.release();
        } else if (command == "contains_training_rows" && nrhs == 2 && nlhs == 1) {
            int32_t retained = 0;
            check(n4m_estimator_contains_training_rows(est, &retained), ctx, "contains_training_rows");
            plhs[0] = mxCreateLogicalScalar(retained != 0);
        } else if (command == "query" && nrhs == 5 && nlhs == 1) {
            MxOwner empty(mxCreateDoubleMatrix(0,0,mxREAL));
            FitStorage s(prhs[3],empty.get(),prhs[4]);
            n4m_method_result_t* r = nullptr;
            check(n4m_estimator_query(ctx,est,text(prhs[2]).c_str(),&s.inputs,&r),ctx,"query");
            std::unique_ptr<n4m_method_result_t,ResultDeleter> result(r);
            plhs[0] = result_struct(r,ctx);
        } else if (command == "result" && nrhs == 2 && nlhs == 1) {
            const n4m_method_result_t* r = nullptr;
            check(n4m_estimator_fit_result(est,&r),ctx,"fit_result");
            plhs[0] = result_struct(r,ctx);
        } else if (command == "export" && nrhs == 3 && nlhs == 1) {
            size_t n, written;
            const auto flags = boolean(prhs[2]) ? N4M_EXPORT_ALLOW_TRAINING_ROWS : 0;
            check(n4m_estimator_export_size(ctx,est,flags,&n),ctx,"export");
            MxOwner bytes(mxCreateNumericMatrix(n,1,mxUINT8_CLASS,mxREAL));
            check(n4m_estimator_export_to_buffer(ctx,est,flags,mxGetData(bytes.get()),n,&written),ctx,"export");
            plhs[0] = bytes.release();
        } else throw std::runtime_error("invalid estimator command or argument count");
        return;
    }
    if (command == "fit") {
        require(nrhs == 5 && nlhs == 0, "fit(handle, X, Y, aux) takes no outputs");
        FitStorage storage(prhs[2], prhs[3], prhs[4]);
        auto candidate = create_pipeline(entry);
        check(n4m_role_pipeline_fit(entry.context, candidate.get(), &storage.inputs),
              entry.context, "role_pipeline_fit");
        entry.pipeline = std::move(candidate);
        entry.fit_rows = storage.X.rows;
    } else if (command == "import_states") {
        require(nrhs == 3 && nlhs == 0, "import_states(handle, states) takes no outputs");
        import_states(entry, prhs[2]);
    } else if (command == "set_feature_names") {
        require(nrhs == 3 && nlhs == 0, "set_feature_names(handle, names) takes no outputs");
        auto strings = names(prhs[2]); const auto values = pointers(strings);
        check(n4m_role_pipeline_set_feature_names(entry.context, entry.pipeline.get(),
              values.data(), values.size()), entry.context, "set_feature_names");
        entry.features = std::move(strings);
    } else if (command == "steps_info") {
        require(nrhs == 2 && nlhs == 1, "steps_info(handle) requires one output");
        plhs[0] = steps_info(entry);
    } else if (command == "step_fit_result") {
        require(nrhs == 3 && nlhs == 1, "step_fit_result(handle, step) requires one output");
        plhs[0] = step_fit_result(entry, prhs[2]);
    } else if (command == "feature_names") {
        require(nrhs == 2 && nlhs == 1, "feature_names(handle) requires one output");
        plhs[0] = feature_names(entry);
    } else if (command == "is_fitted") {
        require(nrhs == 2 && nlhs == 1, "is_fitted(handle) requires one output");
        int32_t value = 0;
        check(n4m_role_pipeline_is_fitted(entry.pipeline.get(), &value), entry.context, "is_fitted");
        plhs[0] = mxCreateLogicalScalar(value != 0);
    } else if (command == "export_states") {
        require(nrhs == 3 && nlhs == 1, "export_states(handle, allow_training_rows) requires one output");
        plhs[0] = export_states(entry, boolean(prhs[2]));
    } else if (command == "explain_linear") {
        require(nrhs == 5 && nlhs == 3, "explain_linear(handle, X, background, groups)");
        const auto X = matrix(prhs[2]), bg = matrix(prhs[3]);
        const auto groups = mxIsEmpty(prhs[4]) ? std::vector<int64_t>{} : integers(prhs[4]);
        int64_t count = X.cols, q = 0;
        if (!groups.empty()) {
            require(groups.size() == static_cast<size_t>(X.cols), "one group per feature");
            const auto largest = *std::max_element(groups.begin(), groups.end());
            require(largest >= 0 && largest < X.cols, "invalid group count");
            count = largest + 1;
        }
        check(n4m_role_pipeline_n_outputs(entry.pipeline.get(), &q), entry.context, "n_outputs");
        require(q > 0 && X.rows > 0 && count > 0 && X.rows <= INT64_MAX / q / count,
                "invalid attribution dimensions");
        const int64_t n = q * X.rows;
        const mwSize dims[] = {static_cast<mwSize>(q), static_cast<mwSize>(count),
                               static_cast<mwSize>(X.rows)};
        MxOwner attr(mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL));
        MxOwner expected(mxCreateDoubleMatrix(dims[0], dims[2], mxREAL));
        MxOwner pred(mxCreateDoubleMatrix(dims[0], dims[2], mxREAL));
        check(n4m_role_pipeline_explain_linear_v1(entry.context, entry.pipeline.get(), &X, &bg,
                  groups.empty() ? nullptr : groups.data(), count, mxGetPr(attr.get()), n * count,
                  mxGetPr(expected.get()), n, mxGetPr(pred.get()), n), entry.context, "explain_linear");
        plhs[0] = attr.release();
        plhs[1] = expected.release();
        plhs[2] = pred.release();
    } else if (command == "input_affine_coefficients") {
        require(nrhs == 2 && nlhs == 2, "input_affine_coefficients(handle) requires two outputs");
        int64_t rows = 0, cols = 0;
        check(n4m_role_pipeline_n_features_in(entry.pipeline.get(), &rows), entry.context, "n_features_in");
        check(n4m_role_pipeline_n_outputs(entry.pipeline.get(), &cols), entry.context, "n_outputs");
        require(rows > 0 && cols > 0 && rows <= INT64_MAX / cols &&
                    static_cast<uint64_t>(rows * cols) <= std::numeric_limits<mwSize>::max(),
                "affine dimensions exceed host matrix limits");
        std::vector<double> row_major(static_cast<size_t>(rows * cols));
        MxOwner B(mxCreateDoubleMatrix(static_cast<mwSize>(rows), static_cast<mwSize>(cols), mxREAL));
        MxOwner b(mxCreateDoubleMatrix(1, static_cast<mwSize>(cols), mxREAL));
        check(n4m_role_pipeline_input_affine_coefficients_v1(entry.context, entry.pipeline.get(),
                  row_major.data(), rows * cols, mxGetPr(b.get()), cols),
              entry.context, "input_affine_coefficients");
        double* B_data = mxGetPr(B.get());
        for (int64_t j = 0; j < cols; ++j)
            for (int64_t i = 0; i < rows; ++i) B_data[i + j * rows] = row_major[i * cols + j];
        plhs[0] = B.release();
        plhs[1] = b.release();
    } else if (command == "fit_keep_mask") {
        // ABI 2.27: one logical per row of the last fit, true when every
        // sample filter kept the row (refused after import_states).
        require(nrhs == 2 && nlhs == 1, "fit_keep_mask(handle) requires one output");
        const int64_t rows = entry.fit_rows;
        require(static_cast<uint64_t>(rows) <= std::numeric_limits<mwSize>::max(),
                "fit_keep_mask rows exceed host matrix limits");
        std::vector<uint8_t> mask(rows > 0 ? static_cast<size_t>(rows) : 1);
        check(n4m_role_pipeline_fit_keep_mask(entry.context, entry.pipeline.get(), mask.data(), rows),
              entry.context, "fit_keep_mask");
        MxOwner out(mxCreateLogicalMatrix(static_cast<mwSize>(rows), 1));
        mxLogical* data = mxGetLogicals(out.get());
        for (size_t i = 0; i < static_cast<size_t>(rows); ++i) data[i] = mask[i] != 0;
        plhs[0] = out.release();
    } else if (command == "classes") {
        require(nrhs == 2 && nlhs == 1, "classes(handle) requires one output");
        plhs[0] = classes(entry);
    } else if (command == "predict" || command == "transform" ||
               command == "decision_function" || command == "predict_proba" ||
               command == "predict_labels") {
        require(nrhs == 4 && nlhs == 1, "operation(handle, X, feature_names) requires one output");
        plhs[0] = operate(entry, command, prhs[2], prhs[3]);
    } else if (command == "inverse_transform") {
        require(nrhs == 3 && nlhs == 1, "inverse_transform(handle, X) requires one output");
        plhs[0] = inverse_transform(entry, prhs[2]);
    } else if (command == "transform_with_inputs") {
        require(nrhs == 5 && nlhs == 1,
                "transform_with_inputs(handle, X, aux, feature_names) requires one output");
        plhs[0] = transform_with_inputs(entry, prhs[2], prhs[3], prhs[4]);
    } else if (command == "n_features_in" || command == "n_outputs" || command == "transform_cols") {
        require(nrhs == 2 && nlhs == 1, "width(handle) requires one output");
        int64_t value = 0;
        n4m_status_t status = command == "n_features_in" ?
            n4m_role_pipeline_n_features_in(entry.pipeline.get(), &value) : command == "n_outputs" ?
            n4m_role_pipeline_n_outputs(entry.pipeline.get(), &value) :
            n4m_role_pipeline_transform_cols(entry.pipeline.get(), &value);
        check(status, entry.context, command.c_str());
        plhs[0] = scalar_i64(value);
    } else throw std::runtime_error("unknown RolePipeline command: " + command);
}
}  // namespace

#ifndef N4M_ROLE_PIPELINE_HELPERS_ONLY
void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    try { dispatch(nlhs, plhs, nrhs, prhs); }
    catch (const std::exception& error) { mexErrMsgIdAndTxt("n4m:role_pipeline", "%s", error.what()); }
}

#endif  // N4M_ROLE_PIPELINE_HELPERS_ONLY
