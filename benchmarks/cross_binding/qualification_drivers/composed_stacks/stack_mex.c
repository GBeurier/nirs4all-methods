// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "mex.h"
#include <string.h>
#include "bridge.h"

static mxArray* matrix(StackMatrix view) {
    mxArray* value = mxCreateDoubleMatrix(view.rows, view.columns, mxREAL);
    double* out = mxGetPr(value);
    for (size_t column = 0; column < view.columns; ++column)
        for (size_t row = 0; row < view.rows; ++row)
            out[column * view.rows + row] = view.data[row * view.columns + column];
    return value;
}

static int invoke(void* user, int operation, const unsigned char* recipe, size_t length,
                  StackMatrix x, StackMatrix y, StackMatrix q, double* output, size_t count) {
    char* text = mxMalloc(length + 1);
    memcpy(text, recipe, length);
    text[length] = 0;
    mxArray* args[] = {(mxArray*)user, mxCreateDoubleScalar(operation), mxCreateString(text), matrix(x), matrix(y), matrix(q)};
    mxFree(text);
    mxArray* result = NULL;
    mxArray* error = mexCallMATLABWithTrap(1, &result, 6, args, "feval");
    for (size_t index = 1; index < 6; ++index) mxDestroyArray(args[index]);
    int ok = !error && result && mxIsDouble(result) && !mxIsComplex(result) && mxGetNumberOfElements(result) == count;
    if (ok) memcpy(output, mxGetPr(result), count * sizeof(double));
    if (result) mxDestroyArray(result);
    if (error) mxDestroyArray(error);
    return ok ? 0 : 1;
}

void mexFunction(int nlhs, mxArray* out[], int nrhs, const mxArray* args[]) {
    if (nlhs != 1 || nrhs != 3 || !mxIsChar(args[0]) || !mxIsClass(args[1], "function_handle"))
        mexErrMsgIdAndTxt("nirs4all:NestedStack", "Expected recipe text and a host controller.");
    char* text = mxArrayToString(args[0]);
    StackReply reply = n4a_stack_run((const unsigned char*)text, strlen(text), invoke, (void*)args[1], mxIsLogicalScalarTrue(args[2]));
    mxFree(text);
    char* result = mxMalloc(reply.length + 1);
    memcpy(result, reply.bytes, reply.length);
    result[reply.length] = 0;
    n4a_stack_reply_free(reply);
    out[0] = mxCreateString(result);
    mxFree(result);
}
