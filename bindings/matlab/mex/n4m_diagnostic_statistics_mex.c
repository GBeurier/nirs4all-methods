/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include <stdio.h>
#include <string.h>

#include "mex.h"
#include "n4m/n4m.h"

static void finish(n4m_context_t* ctx, n4m_status_t status) {
    char message[1024];
    if (status != N4M_OK) {
        const char* detail = ctx ? n4m_context_last_error(ctx) : NULL;
        snprintf(message, sizeof(message), "%s: %s", n4m_status_to_string(status),
                 detail ? detail : "");
    }
    if (ctx) n4m_context_destroy(ctx);
    if (status != N4M_OK) mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "%s", message);
}

static int is_vector(const mxArray* input) {
    return !mxIsSparse(input) && !mxIsComplex(input) && mxGetNumberOfDimensions(input) == 2 &&
           (mxGetM(input) == 1 || mxGetN(input) == 1 ||
            (mxGetM(input) == 0 && mxGetN(input) == 0));
}

static int64_t* copy_labels(const mxArray* labels, size_t count) {
    int64_t* output = (int64_t*)mxCalloc(count ? count : 1, sizeof(*output));
    if (count) memcpy(output, mxGetData(labels), count * sizeof(*output));
    return output;
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    char operation[8];
    if (nlhs != 1 || nrhs < 2 || nrhs > 3 || !mxIsChar(prhs[0]) ||
        mxGetString(prhs[0], operation, sizeof(operation)) != 0)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected an operation and its vectors");

    const mxArray* input = prhs[1];
    const mwSize size = mxGetNumberOfElements(input);
    if (!is_vector(input))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full real vector");

    n4m_context_t* ctx = NULL;
    n4m_status_t status;
    if (strcmp(operation, "ari") == 0) {
        if (nrhs != 3 || !mxIsInt64(input) || !mxIsInt64(prhs[2]) || !is_vector(prhs[2]) ||
            mxGetNumberOfElements(prhs[2]) != size)
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected equal-length int64 vectors");
        plhs[0] = mxCreateDoubleMatrix(1, 1, mxREAL);
        int64_t* a = copy_labels(input, (size_t)size);
        int64_t* b = copy_labels(prhs[2], (size_t)size);
        status = n4m_context_create(&ctx);
        if (status == N4M_OK)
            status = n4m_preflight_adjusted_rand_index(ctx, a, b, (int64_t)size, mxGetPr(plhs[0]));
        mxFree(b);
        mxFree(a);
    } else {
        const int holm = strcmp(operation, "holm") == 0;
        if ((!holm && strcmp(operation, "bh") != 0) || nrhs != 2 || !mxIsDouble(input) ||
            size == 0)
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected nonempty p-values");
        plhs[0] = mxCreateDoubleMatrix(mxGetM(input), mxGetN(input), mxREAL);
        status = n4m_context_create(&ctx);
        if (status == N4M_OK) {
            status = holm ? n4m_preflight_holm_adjust(ctx, mxGetPr(input), (int64_t)size,
                                                    mxGetPr(plhs[0]))
                          : n4m_stats_bh_adjust(ctx, mxGetPr(input), (int64_t)size,
                                               mxGetPr(plhs[0]));
        }
    }
    finish(ctx, status);
}
