/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "mex.h"
#include "n4m/n4m.h"
#include "n4m/outlier_detection.h"

static n4m_matrix_view_t matrix_view(const mxArray* x, int row_major) {
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) || mxGetNumberOfDimensions(x) != 2)
        mexErrMsgIdAndTxt("n4m:composite_filter", "Expected a full real matrix");
    const int64_t rows = (int64_t)(row_major ? mxGetN(x) : mxGetM(x));
    const int64_t cols = (int64_t)(row_major ? mxGetM(x) : mxGetN(x));
    n4m_matrix_view_t view = {mxGetPr(x), rows, cols, row_major ? cols : 1,
                              row_major ? 1 : (rows ? rows : 1), N4M_DTYPE_F64, 0};
    return view;
}

void mexFunction(int nlhs, mxArray* out[], int nrhs, const mxArray* inputs[]) {
    if (nlhs != 1 || nrhs != 4 || !mxIsLogicalScalar(inputs[3]))
        mexErrMsgIdAndTxt("n4m:composite_filter", "Expected training, application, options and mode");
    const n4m_matrix_view_t fit = matrix_view(inputs[0], 1), probe = matrix_view(inputs[1], 1);
    const n4m_matrix_view_t params = matrix_view(inputs[2], 0);
    if (params.rows != 9) mexErrMsgIdAndTxt("n4m:composite_filter", "Expected packed filter options");
    const int mode = mxIsLogicalScalarTrue(inputs[3]) ? N4M_COMPOSITE_ALL : N4M_COMPOSITE_ANY;
    const size_t size = (size_t)params.cols;
    const double* columns = (const double*)params.data;
    const size_t storage = size ? size : 1;
    n4m_filter_leverage_handle_t** leverage = (n4m_filter_leverage_handle_t**)mxCalloc(storage, sizeof(*leverage));
    n4m_filter_quality_handle_t** quality = (n4m_filter_quality_handle_t**)mxCalloc(storage, sizeof(*quality));
    uint8_t* keep = (uint8_t*)mxCalloc(probe.rows ? (size_t)probe.rows : 1, sizeof(*keep));
    n4m_filter_stats_t stats;
    n4m_filter_composite_handle_t* composite = NULL;
    n4m_status_t status = n4m_outlier_detection_composite_create(&composite, mode);
    for (size_t i = 0; status == N4M_OK && i < size; ++i) {
        const double* p = columns + 9 * i;
        if (p[0] == 0) {
            if (!(p[5] >= INT32_MIN && p[5] <= INT32_MAX)) {
                status = N4M_ERR_INVALID_ARGUMENT;
                break;
            }
            status = n4m_outlier_detection_high_leverage_create(&leverage[i], p[1] == 1,
                p[2], p[3] != 0, p[4], (int32_t)p[5], p[6] != 0);
            if (status == N4M_OK) status = n4m_outlier_detection_high_leverage_fit(leverage[i], fit);
            if (status == N4M_OK) status = n4m_outlier_detection_composite_add_leverage(composite, leverage[i]);
        } else {
            status = n4m_outlier_detection_spectral_quality_create(&quality[i], p[1], p[2], p[3],
                p[4] != 0, p[5], p[6] != 0, p[7], p[8] != 0);
            if (status == N4M_OK) status = n4m_outlier_detection_composite_add_quality(composite, quality[i]);
        }
    }
    if (status == N4M_OK) status = n4m_outlier_detection_composite_apply(composite, probe, keep, &stats);
    if (composite) n4m_outlier_detection_composite_destroy(composite);
    for (size_t i = 0; i < size; ++i) {
        if (leverage[i]) n4m_outlier_detection_high_leverage_destroy(leverage[i]);
        if (quality[i]) n4m_outlier_detection_spectral_quality_destroy(quality[i]);
    }
    mxFree(quality);
    mxFree(leverage);
    if (status != N4M_OK) {
        mxFree(keep);
        mexErrMsgIdAndTxt("n4m:composite_filter", "%s", n4m_status_to_string(status));
    }
    mxArray* mask = mxCreateLogicalMatrix((mwSize)probe.rows, 1);
    mxLogical* mask_values = mxGetLogicals(mask);
    for (int64_t i = 0; i < probe.rows; ++i) mask_values[i] = keep[i] != 0;
    mxFree(keep);
    const char* names[] = {"keep", "n_samples", "n_kept", "n_excluded", "exclusion_rate"};
    out[0] = mxCreateStructMatrix(1, 1, 5, names);
    mxSetFieldByNumber(out[0], 0, 0, mask);
    mxSetFieldByNumber(out[0], 0, 1, mxCreateDoubleScalar((double)stats.n_samples));
    mxSetFieldByNumber(out[0], 0, 2, mxCreateDoubleScalar((double)stats.n_kept));
    mxSetFieldByNumber(out[0], 0, 3, mxCreateDoubleScalar((double)stats.n_excluded));
    mxSetFieldByNumber(out[0], 0, 4, mxCreateDoubleScalar(stats.exclusion_rate));
}
