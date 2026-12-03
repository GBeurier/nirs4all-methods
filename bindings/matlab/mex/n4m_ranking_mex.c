/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "mex.h"
#include "n4m/ranking.h"

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs != 4 || nlhs != 2 || !mxIsDouble(prhs[0]) || mxIsComplex(prhs[0]) ||
        mxIsSparse(prhs[0]) || mxGetNumberOfDimensions(prhs[0]) != 2 || mxIsEmpty(prhs[0]) ||
        !mxIsUint8(prhs[1]) || mxGetNumberOfElements(prhs[0]) != mxGetNumberOfElements(prhs[1]) ||
        !mxIsDouble(prhs[2]) || mxIsComplex(prhs[2]) || mxGetNumberOfElements(prhs[2]) != 1 ||
        !mxIsLogicalScalar(prhs[3])) {
        mexErrMsgIdAndTxt("n4m:ranking", "Expected a real score matrix, matching byte mask and scalar ranking options");
    }
    const double method = mxGetScalar(prhs[2]);
    if (method != 0 && method != 1 && method != 2 && method != 3 && method != 4) {
        mexErrMsgIdAndTxt("n4m:ranking", "Invalid ranking method");
    }
    const mwSize rows = mxGetM(prhs[0]), cols = mxGetN(prhs[0]);
    const n4m_matrix_view_t view = {mxGetPr(prhs[0]), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    n4m_ranking_options_v1_t options;
    n4m_status_t status = n4m_ranking_options_init_v1(&options);
    if (status != N4M_OK)
        mexErrMsgIdAndTxt("n4m:ranking", "%s", n4m_status_to_string(status));
    options.method = (int32_t)method;
    options.higher_is_better = mxIsLogicalScalarTrue(prhs[3]);
    plhs[0] = mxCreateDoubleMatrix(10, cols, mxREAL);
    plhs[1] = mxCreateDoubleMatrix(1, 9, mxREAL);
    status = n4m_ranking_compute_v1(
        &view, (const uint8_t*)mxGetData(prhs[1]), &options, mxGetPr(plhs[0]),
        (int64_t)cols * 10, mxGetPr(plhs[1]), 9);
    if (status != N4M_OK)
        mexErrMsgIdAndTxt("n4m:ranking", "%s", n4m_status_to_string(status));
}
