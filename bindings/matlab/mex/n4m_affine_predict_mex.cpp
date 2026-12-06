// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#define N4M_ROLE_PIPELINE_HELPERS_ONLY
#include "n4m_role_pipeline_mex.cpp"

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    try {
        require(nrhs == 4 && nlhs == 1, "expected X, coefficients, intercept and training row count");
        const auto X = matrix(prhs[0]);
        const auto coefficients = matrix(prhs[1]);
        const auto intercept = doubles(prhs[2]);
        require(coefficients.rows > 0 && coefficients.rows <= INT32_MAX &&
                coefficients.cols > 0 && coefficients.cols <= INT32_MAX,
                "the coefficient matrix must have positive 32-bit dimensions");
        require(intercept.size() == static_cast<size_t>(coefficients.cols),
                "expected one intercept per target");
        const auto* column_major = static_cast<const double*>(coefficients.data);
        std::vector<double> row_major(mxGetNumberOfElements(prhs[1]));
        for (int64_t row = 0; row < coefficients.rows; ++row)
            for (int64_t col = 0; col < coefficients.cols; ++col)
                row_major[row * coefficients.cols + col] = column_major[row + col * coefficients.rows];

        Entry entry;
        check(n4m_context_create(&entry.context), nullptr, "context_create");
        const n4m_linear_predictor_spec_t spec{integer(prhs[3]), static_cast<int32_t>(coefficients.rows),
              static_cast<int32_t>(coefficients.cols), row_major.data(), intercept.data()};
        n4m_model_t* raw_model = nullptr;
        check(n4m_model_import_linear_predictor(entry.context, &spec, &raw_model), entry.context,
              "model_import_linear_predictor");
        std::unique_ptr<n4m_model_t, decltype(&n4m_model_destroy)> model(raw_model, n4m_model_destroy);
        MxOwner output(mxCreateDoubleMatrix(mxGetM(prhs[0]), mxGetN(prhs[1]), mxREAL));
        auto view = matrix(output.get());
        check(n4m_model_predict(entry.context, model.get(), &X, &view), entry.context, "model_predict");
        plhs[0] = output.release();
    } catch (const std::exception& error) {
        mexErrMsgIdAndTxt("n4m:affine_predict", "%s", error.what());
    }
}
