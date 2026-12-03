// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "mex.h"
#include "n4m/explain.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Array = std::unique_ptr<mxArray, decltype(&mxDestroyArray)>;
using Context = std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)>;
using Session = std::unique_ptr<n4m_explain_session_t, decltype(&n4m_explain_session_destroy)>;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

void check(n4m_status_t status, n4m_context_t* ctx = nullptr) {
    if (status != N4M_OK) {
        const char* detail = ctx ? n4m_context_last_error(ctx) : nullptr;
        std::string message = n4m_status_to_string(status);
        if (detail && *detail) message += std::string(": ") + detail;
        throw std::runtime_error(message);
    }
}

n4m_matrix_view_t matrix(const mxArray* value) {
    require(mxIsDouble(value) && !mxIsSparse(value) && !mxIsComplex(value) &&
                mxGetNumberOfDimensions(value) == 2,
            "Expected a full real double matrix");
    const auto rows = static_cast<int64_t>(mxGetM(value));
    return {mxGetPr(value), rows, static_cast<int64_t>(mxGetN(value)), 1, rows,
            N4M_DTYPE_F64, 0};
}

int64_t count(double value, double minimum, double maximum = 0x1p53) {
    require(std::isfinite(value) && std::trunc(value) == value &&
                value >= minimum && value <= maximum,
            "Expected an exact integer SHAP option in the supported range");
    return static_cast<int64_t>(value);
}

int64_t cells(int64_t outer, int64_t inner) {
    require(inner == 0 || outer <= std::numeric_limits<int64_t>::max() / inner,
            "SHAP allocation dimensions overflow");
    return outer * inner;
}

void explain(mxArray* result[], const mxArray* inputs[]) {
    const auto x = matrix(inputs[0]);
    const auto background = matrix(inputs[1]);
    const mxArray* groups = inputs[2];
    const mxArray* arguments = inputs[3];
    require(mxIsInt64(groups) && !mxIsSparse(groups), "Expected int64 group codes");
    const auto arg = matrix(arguments);
    require(arg.rows == 1 && arg.cols == 7, "Expected seven scalar SHAP options");
    require(mxIsClass(inputs[4], "function_handle"), "Expected a batch predictor function handle");

    auto n_groups = x.cols;
    const auto* codes = static_cast<const int64_t*>(mxGetData(groups));
    if (!mxIsEmpty(groups)) {
        require(mxGetNumberOfElements(groups) == static_cast<size_t>(x.cols),
                "Expected one group code per feature");
        n_groups = 0;
        for (int64_t j = 0; j < x.cols; ++j) {
            require(codes[j] >= 0 && codes[j] < x.cols, "Invalid SHAP group code");
            n_groups = std::max(n_groups, codes[j] + 1);
        }
    } else {
        codes = nullptr;
    }
    const auto* config = static_cast<const double*>(arg.data);
    n4m_explain_options_v1_t options{};
    check(n4m_explain_options_init_v1(&options));
    options.method = static_cast<int32_t>(count(config[0], 0, 2));
    options.baseline = static_cast<int32_t>(count(config[1], 0, 2));
    options.n_outputs = count(config[2], 1);
    options.n_permutations = count(config[3], 1);
    options.n_coalitions = count(config[4], 0);
    options.max_batch_rows = count(config[5], 1);
    options.seed = static_cast<uint64_t>(count(config[6], 0));

    n4m_context_t* raw_ctx = nullptr;
    check(n4m_context_create(&raw_ctx));
    const Context ctx(raw_ctx, &n4m_context_destroy);
    n4m_explain_session_t* raw_session = nullptr;
    check(n4m_explain_session_create_v1(ctx.get(), &x, &background, codes, n_groups,
                                       &options, &raw_session), ctx.get());
    const Session session(raw_session, &n4m_explain_session_destroy);
    int64_t evaluations;
    check(n4m_explain_session_info_v1(session.get(), nullptr, nullptr, nullptr, nullptr,
                                      &evaluations));
    const int64_t capacity = std::min(evaluations, options.max_batch_rows);
    const int64_t outputs = options.n_outputs;
    std::vector<double> batch(cells(capacity, x.cols));
    std::vector<double> predictions(cells(capacity, outputs));
    while (true) {
        int64_t rows;
        check(n4m_explain_session_next_batch_v1(ctx.get(), session.get(), batch.data(), capacity,
                                               &rows), ctx.get());
        if (rows == 0) break;
        Array input(mxCreateDoubleMatrix(rows, x.cols, mxREAL), &mxDestroyArray);
        double* input_data = mxGetPr(input.get());
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < x.cols; ++j)
                input_data[j * rows + i] = batch[i * x.cols + j];

        mxArray* args[] = {const_cast<mxArray*>(inputs[4]), input.get()};
        mxArray* returned[2] = {};
        Array trapped(mexCallMATLABWithTrap(2, returned, 2, args, "feval"), &mxDestroyArray);
        Array prediction(returned[0], &mxDestroyArray);
        Array failure(returned[1], &mxDestroyArray);
        require(!trapped && prediction && failure, "SHAP batch callback failed");
        if (!mxIsEmpty(failure.get())) {
            result[0] = mxCreateDoubleMatrix(0, 0, mxREAL);
            result[1] = failure.release();
            return;
        }
        const auto predicted = matrix(prediction.get());
        require(predicted.rows == rows && predicted.cols == outputs,
                "SHAP predictor returned an incompatible prediction shape");
        const auto* prediction_data = static_cast<const double*>(predicted.data);
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t o = 0; o < outputs; ++o)
                predictions[i * outputs + o] = prediction_data[o * rows + i];
        check(n4m_explain_session_submit_v1(ctx.get(), session.get(), predictions.data(), rows),
              ctx.get());
    }

    const int64_t n_predictions = cells(x.rows, outputs);
    const int64_t n_attributions = cells(n_predictions, n_groups);
    const mwSize dimensions[]{static_cast<mwSize>(outputs), static_cast<mwSize>(n_groups),
                              static_cast<mwSize>(x.rows)};
    Array attributions(mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxREAL), &mxDestroyArray);
    Array expected(mxCreateDoubleMatrix(outputs, x.rows, mxREAL), &mxDestroyArray);
    Array predicted(mxCreateDoubleMatrix(outputs, x.rows, mxREAL), &mxDestroyArray);
    const bool has_error = options.method == N4M_EXPLAIN_PERMUTATION_SHAP;
    Array errors(has_error ? mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxREAL)
                           : mxCreateDoubleMatrix(0, 0, mxREAL), &mxDestroyArray);
    check(n4m_explain_session_result_v1(
              ctx.get(), session.get(), mxGetPr(attributions.get()), n_attributions,
              mxGetPr(expected.get()), n_predictions, mxGetPr(predicted.get()), n_predictions,
              has_error ? mxGetPr(errors.get()) : nullptr, has_error ? n_attributions : 0),
          ctx.get());

    const char* names[] = {"attributions", "expected", "predictions", "std_error"};
    Array output(mxCreateStructMatrix(1, 1, 4, names), &mxDestroyArray);
    mxSetFieldByNumber(output.get(), 0, 0, attributions.release());
    mxSetFieldByNumber(output.get(), 0, 1, expected.release());
    mxSetFieldByNumber(output.get(), 0, 2, predicted.release());
    mxSetFieldByNumber(output.get(), 0, 3, errors.release());
    result[0] = output.release();
    result[1] = mxCreateDoubleMatrix(0, 0, mxREAL);
}

}  // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    try {
        require(nlhs == 2 && nrhs == 5, "Call n4m.model_agnostic_shap");
        explain(plhs, prhs);
    } catch (const std::exception& error) {
        mexErrMsgIdAndTxt("n4m:shap", "%s", error.what());
    }
}
