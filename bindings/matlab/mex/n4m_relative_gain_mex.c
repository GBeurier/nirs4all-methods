/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "mex.h"
#include "n4m/ranking.h"

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs != 4 || nlhs != 1)
        mexErrMsgIdAndTxt("n4m:relative_gain", "Expected four input vectors and one output");
    const mwSize n = mxGetNumberOfElements(prhs[0]);
    for (int i = 0; i < nrhs; ++i) {
        const mwSize count = mxGetNumberOfElements(prhs[i]);
        if (!mxIsDouble(prhs[i]) || mxIsComplex(prhs[i]) || mxIsSparse(prhs[i])
            || n == 0 || (count != n && !(i == 3 && count == 0))) {
            mexErrMsgIdAndTxt("n4m:relative_gain",
                             "Losses, mask and optional variances must have matching nonempty lengths");
        }
    }

    const double* mask = mxGetPr(prhs[2]);
    for (mwSize i = 0; i < n; ++i) {
        if (mask[i] != 0 && mask[i] != 1)
            mexErrMsgIdAndTxt("n4m:relative_gain", "Presence mask values must be zero or one");
    }
    uint8_t* present = (uint8_t*)mxMalloc(n);
    for (mwSize i = 0; i < n; ++i)
        present[i] = (uint8_t)mask[i];
    const double* variances = mxIsEmpty(prhs[3]) ? NULL : mxGetPr(prhs[3]);
    plhs[0] = mxCreateDoubleMatrix(1, 8, mxREAL);
    const n4m_status_t status = n4m_ranking_relative_gain_v1(
        mxGetPr(prhs[0]), mxGetPr(prhs[1]), present, variances, (int64_t)n, mxGetPr(plhs[0]), 8);
    mxFree(present);
    if (status != N4M_OK)
        mexErrMsgIdAndTxt("n4m:relative_gain", "%s", n4m_status_to_string(status));
}
