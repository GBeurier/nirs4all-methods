/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */

#include "mex.h"
#include "n4m/estimator.h"
#include "n4m/n4m.h"

void mexFunction(int nlhs, mxArray *plhs[],
                 int nrhs, const mxArray *prhs[]) {
    (void)prhs;
    if (nrhs > 0) { /* any argument: the native manifest as JSON */
        size_t size = 0;
        if (n4m_method_manifest_json(NULL, 0, &size) != N4M_OK)
            mexErrMsgIdAndTxt("n4m:manifest", "native manifest unavailable");
        char *json = (char *)mxCalloc(size + 1, 1);
        if (n4m_method_manifest_json(json, size, &size) != N4M_OK)
            mexErrMsgIdAndTxt("n4m:manifest", "native manifest unavailable");
        plhs[0] = mxCreateString(json);
        mxFree(json);
        return;
    }
    const char *v = n4m_get_version_string();
    plhs[0] = mxCreateString(v == NULL ? "" : v);
    (void)nlhs;
}
