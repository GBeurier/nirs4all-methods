// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Generic procedure transport; parameter types come exclusively from the native
// manifest. Reuse the established MEX input/parameter/RAII translations.
#define N4M_ROLE_PIPELINE_HELPERS_ONLY
#include "n4m_role_pipeline_mex.cpp"

namespace {
mxArray* fold_indices(const int64_t* indices, int64_t size) {
    auto* out = mxCreateNumericMatrix(static_cast<mwSize>(size), 1, mxINT64_CLASS, mxREAL);
    if (size) std::memcpy(mxGetData(out), indices, static_cast<size_t>(size) * sizeof(int64_t));
    return out;
}

mxArray* fold_result(const n4m_method_result_t* result, n4m_context_t* ctx) {
    int32_t count = 0;
    check(n4m_method_result_get_n_folds(result, &count), ctx, "result_fold_count");
    const char* fields[] = {"train", "test"};
    MxOwner output(mxCreateStructMatrix(count, 1, 2, fields));
    for (int32_t i = 0; i < count; ++i) {
        const int64_t* train = nullptr;
        const int64_t* test = nullptr;
        int64_t train_size = 0, test_size = 0;
        check(n4m_method_result_get_fold(result, i, &train, &train_size, &test, &test_size),
              ctx, "result_fold");
        mxSetFieldByNumber(output.get(), i, 0, fold_indices(train, train_size));
        mxSetFieldByNumber(output.get(), i, 1, fold_indices(test, test_size));
    }
    return output.release();
}

const char* entry_kind(int32_t kind) {
    switch (kind) {
    case N4M_RESULT_SCALAR: return "scalar";
    case N4M_RESULT_DOUBLE_MATRIX: return "double_matrix";
    case N4M_RESULT_INT_VECTOR: return "int_vector";
    case N4M_RESULT_INT64_VECTOR: return "int64_vector";
    case N4M_RESULT_STRING_VECTOR: return "string_vector";
    default: throw std::runtime_error("unknown native result entry type");
    }
}

mxArray* typed_result(const n4m_method_result_t* result, n4m_context_t* ctx, bool splitter) {
    int32_t count = 1;
    if (!splitter) check(n4m_method_result_entry_count(result, &count), ctx, "result_count");
    const char* fields[] = {"name", "kind", "value"};
    MxOwner output(mxCreateStructMatrix(count, 1, 3, fields));
    if (splitter) {
        mxSetFieldByNumber(output.get(), 0, 0, mxCreateString("folds"));
        mxSetFieldByNumber(output.get(), 0, 1, mxCreateString("folds"));
        mxSetFieldByNumber(output.get(), 0, 2, fold_result(result, ctx));
        return output.release();
    }
    for (int32_t i = 0; i < count; ++i) {
        const char* name = nullptr;
        int32_t kind = 0;
        check(n4m_method_result_entry(result, i, &name, &kind), ctx, "result_entry");
        mxSetFieldByNumber(output.get(), i, 0, mxCreateString(name));
        mxSetFieldByNumber(output.get(), i, 1, mxCreateString(entry_kind(kind)));
        mxSetFieldByNumber(output.get(), i, 2, result_entry(result, name, kind, ctx));
    }
    return output.release();
}
}  // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    try {
        require(nrhs >= 2 && nrhs <= 7, "unexpected procedure or diagnostics arguments");
        const bool transform = nrhs == 7 && mxIsChar(prhs[4]) && text(prhs[4]) == "fit_transform";
        const bool fit = transform || (nrhs == 5 && mxIsLogicalScalarTrue(prhs[4])) ||
                         (nrhs >= 6 && mxIsChar(prhs[4]) && text(prhs[4]) == "fit_diagnostics");
        const bool predict = fit && !transform && nrhs == 7;
        const bool typed = !fit && nrhs == 7;
        if (typed) {
            require(mxIsChar(prhs[6]) && text(prhs[6]) == "typed", "output format must be 'typed'");
        }
        require(nlhs == (predict ? 2 : 1), "expected a result and, with a query matrix, predictions");
        check(n4m_check_abi_compatibility(N4M_ABI_VERSION_MAJOR, N4M_ABI_VERSION_MINOR),
              nullptr, "procedure ABI");
        const auto method = text(prhs[0]);
        Entry entry;
        check(n4m_context_create(&entry.context), nullptr, "context_create");
        auto params =
            parameters(entry, method, nrhs >= 3 && !mxIsEmpty(prhs[2]) ? prhs[2] : nullptr);
        int32_t index = -1;
        check(n4m_method_find(method.c_str(), &index), entry.context, "method_find");
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        check(n4m_method_info_v1(index, &info), entry.context, "method_info");
        require(fit ? info.kind == N4M_METHOD_ESTIMATOR : info.kind == N4M_METHOD_PROCEDURE,
                fit ? "method must be a native estimator" : "method must be a native procedure");
        const auto* supplied_reference = nrhs >= 4 ? prhs[3] : nullptr;
        const auto* y = fit ? supplied_reference : nrhs >= 5 ? prhs[4] : nullptr;
        MxOwner empty_y(mxCreateDoubleMatrix(0, 0, mxREAL));
        MxOwner empty_aux(mxCreateStructMatrix(1, 1, 0, nullptr));
        FitStorage storage(prhs[1], y ? y : empty_y.get(), nrhs >= 6 ? prhs[5] : empty_aux.get());
        n4m_matrix_view_t reference{};
        if (!fit && supplied_reference && !mxIsEmpty(supplied_reference)) {
            require(!storage.inputs.X_target, "reference and aux.X_target both supply target rows");
            reference = matrix(supplied_reference);
            storage.inputs.X_target = &reference;
        }
        std::unique_ptr<n4m_estimator_t, EstimatorDeleter> estimator;
        std::unique_ptr<n4m_method_result_t, ResultDeleter> result;
        const n4m_method_result_t* raw = nullptr;
        MxOwner predictions;
        if (fit) {
            n4m_estimator_t* created = nullptr;
            check(n4m_estimator_create(entry.context, method.c_str(), params.get(), &created),
                  entry.context, "estimator_create");
            estimator.reset(created);
            check(n4m_estimator_fit(entry.context, estimator.get(), &storage.inputs),
                  entry.context, "estimator_fit");
            if (transform) {
                require(info.roles & N4M_ROLE_TRANSFORMER, "query transform requires a transformer");
                const auto query = matrix(prhs[6]);
                int64_t columns = 0;
                check(n4m_estimator_transform_cols(estimator.get(), &columns), entry.context,
                      "estimator_transform_cols");
                MxOwner output(mxCreateDoubleMatrix(query.rows, columns, mxREAL));
                auto transformed = matrix(output.get());
                check(n4m_estimator_transform(entry.context, estimator.get(), &query, &transformed),
                      entry.context, "estimator_transform");
                plhs[0] = output.release();
                return;
            }
            if (predict) {
                require(info.roles & N4M_ROLE_REGRESSOR, "query prediction requires a regressor");
                const auto query = matrix(prhs[6]);
                int64_t outputs = 0;
                check(n4m_estimator_n_outputs(estimator.get(), &outputs), entry.context,
                      "estimator_n_outputs");
                predictions.reset(mxCreateDoubleMatrix(query.rows, outputs, mxREAL));
                auto predicted = matrix(predictions.get());
                check(n4m_estimator_predict(entry.context, estimator.get(), &query, &predicted),
                      entry.context, "estimator_predict");
            }
            const auto status = n4m_estimator_fit_result(estimator.get(), &raw);
            if (status == N4M_ERR_UNSUPPORTED) {
                plhs[0] = mxCreateStructMatrix(1, 1, 0, nullptr);
                if (predict) plhs[1] = predictions.release();
                return;
            }
            check(status, entry.context, "estimator_fit_result");
        } else {
            n4m_method_result_t* owned = nullptr;
            check(n4m_procedure_run(entry.context, index, params.get(), &storage.inputs, &owned),
                  entry.context, "procedure_run");
            result.reset(owned);
            raw = owned;
        }
        const bool splitter = !fit && info.roles == N4M_ROLE_SPLITTER;
        if (typed) {
            plhs[0] = typed_result(raw, entry.context, splitter);
            return;
        }
        if (splitter) {
            const char* fields[] = {"folds"};
            MxOwner output(mxCreateStructMatrix(1, 1, 1, fields));
            mxSetFieldByNumber(output.get(), 0, 0, fold_result(raw, entry.context));
            plhs[0] = output.release();
            return;
        }
        plhs[0] = result_struct(raw, entry.context);
        if (predict) plhs[1] = predictions.release();
    } catch (const std::exception& error) {
        mexErrMsgIdAndTxt("n4m:procedure", "%s", error.what());
    }
}
