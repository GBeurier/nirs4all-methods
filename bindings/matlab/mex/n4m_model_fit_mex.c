/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
 *
 * MATLAB / Octave MEX dispatcher for Model-based fits (PCR, OPLS).
 *
 *   [coefs, x_mean, y_mean, predictions] = n4m_model_fit_mex(algo, X, Y, n_components)
 *
 * `algo` is one of:
 *   "pcr"   -> N4M_ALGO_PCR + N4M_SOLVER_SVD + N4M_DEFLATION_REGRESSION
 *   "opls"  -> N4M_ALGO_OPLS + N4M_SOLVER_NIPALS + N4M_DEFLATION_ORTHOGONAL
 *
 * Inputs:
 *   algo         — string ("pcr" or "opls")
 *   X            — double matrix (n × p), column-major (MATLAB default).
 *   Y            — double matrix (n × q), column-major.
 *   n_components — positive integer (scalar).
 *
 * Outputs:
 *   coefficients — (p × q) column-major.
 *   x_mean       — (1 × p) row vector.
 *   y_mean       — (1 × q) row vector.
 *   predictions  — (n × q) in-sample predictions.
 *
 * Uses the full n4m_model_fit() API with configurable algorithm/solver/deflation.
 */

#include "mex.h"
#include "n4m/descriptor_defaults.h"
#include "n4m/n4m.h"

#include <stdlib.h>
#include <string.h>

/* Transpose a column-major mxArray into a freshly malloc'd row-major
 * buffer the C ABI expects. Returns NULL on alloc failure. */
static double* colmajor_to_rowmajor(const mxArray *mx, int *rows_out,
                                     int *cols_out) {
    int rows = (int)mxGetM(mx);
    int cols = (int)mxGetN(mx);
    *rows_out = rows;
    *cols_out = cols;
    if (rows * cols == 0) {
        return NULL;
    }
    const double *src = mxGetPr(mx);
    double *dst = (double *)malloc((size_t)rows * (size_t)cols *
                                     sizeof(double));
    if (dst == NULL) {
        return NULL;
    }
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[i * cols + j] = src[i + j * rows];   /* col-major → row */
        }
    }
    return dst;
}

/* Copy a row-major buffer (rows × cols) into a freshly created MATLAB
 * column-major double matrix and return the mxArray. */
static mxArray* rowmajor_to_colmajor(const double *src, int rows, int cols) {
    mxArray *out = mxCreateDoubleMatrix(rows, cols, mxREAL);
    double *dst = mxGetPr(out);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[i + j * rows] = src[i * cols + j];
        }
    }
    return out;
}

static mxArray* view_to_colmajor_mx(const n4m_matrix_view_t *view) {
    int rows = (int)view->rows;
    int cols = (int)view->cols;
    mxArray *out = mxCreateDoubleMatrix(rows, cols, mxREAL);
    double *dst = mxGetPr(out);
    const double *src = (const double *)view->data;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[i + j * rows] =
                src[i * view->row_stride + j * view->col_stride];
        }
    }
    return out;
}

static mxArray* model_array_to_mx(n4m_context_t *ctx,
                                   const n4m_model_t *model,
                                   n4m_model_array_t which,
                                   const char *name) {
    n4m_array_t *arr = NULL;
    n4m_status_t status = n4m_model_get_array(ctx, model, which, &arr);
    if (status != N4M_OK || arr == NULL) {
        mexErrMsgIdAndTxt("pls4all:model_array",
                          "n4m_model_get_array(%s) failed with status %d",
                          name, (int)status);
    }
    n4m_dtype_t dtype;
    status = n4m_array_dtype(arr, &dtype);
    if (status != N4M_OK || dtype != N4M_DTYPE_F64) {
        n4m_array_free(arr);
        mexErrMsgIdAndTxt("pls4all:model_array",
                          "n4m_model_get_array(%s) returned non-f64 data",
                          name);
    }
    n4m_matrix_view_t view;
    status = n4m_array_view(arr, &view);
    if (status != N4M_OK) {
        n4m_array_free(arr);
        mexErrMsgIdAndTxt("pls4all:model_array",
                          "n4m_array_view(%s) failed with status %d",
                          name, (int)status);
    }
    mxArray *out = view_to_colmajor_mx(&view);
    n4m_array_free(arr);
    return out;
}

static mxArray* predict_to_mx(n4m_context_t *ctx,
                               const n4m_model_t *model,
                               const n4m_matrix_view_t *X_view) {
    n4m_array_t *arr = NULL;
    n4m_status_t status = n4m_model_predict_alloc(ctx, model, X_view, &arr);
    if (status != N4M_OK || arr == NULL) {
        mexErrMsgIdAndTxt("pls4all:predict",
                          "n4m_model_predict_alloc failed with status %d",
                          (int)status);
    }
    n4m_matrix_view_t view;
    status = n4m_array_view(arr, &view);
    if (status != N4M_OK) {
        n4m_array_free(arr);
        mexErrMsgIdAndTxt("pls4all:predict",
                          "n4m_array_view(predictions) failed with status %d",
                          (int)status);
    }
    mxArray *out = view_to_colmajor_mx(&view);
    n4m_array_free(arr);
    return out;
}

static int resolve_algo(const char *name,
                        n4m_algorithm_t *out_algo,
                        n4m_solver_t *out_solver,
                        n4m_deflation_t *out_deflation) {
    if (strcmp(name, "pcr") == 0 || strcmp(name, "pcr_svd") == 0) {
        *out_algo = N4M_ALGO_PCR;
        *out_solver = N4M_SOLVER_SVD;
        *out_deflation = N4M_DEFLATION_REGRESSION;
        return 1;
    }
    if (strcmp(name, "opls") == 0 || strcmp(name, "opls_nipals") == 0) {
        *out_algo = N4M_ALGO_OPLS;
        *out_solver = N4M_SOLVER_NIPALS;
        *out_deflation = N4M_DEFLATION_ORTHOGONAL;
        return 1;
    }
    return 0;
}

void mexFunction(int nlhs, mxArray *plhs[],
                 int nrhs, const mxArray *prhs[]) {
    if (nrhs != 4) {
        mexErrMsgIdAndTxt("pls4all:nargin",
                          "Usage: n4m_model_fit_mex(algo, X, Y, n_components)");
    }
    if (!mxIsChar(prhs[0])) {
        mexErrMsgIdAndTxt("pls4all:type",
                          "algo must be a string");
    }
    if (!mxIsDouble(prhs[1]) || !mxIsDouble(prhs[2])) {
        mexErrMsgIdAndTxt("pls4all:type",
                          "X and Y must be real double matrices");
    }
    if (!mxIsDouble(prhs[3]) && !mxIsClass(prhs[3], "int32") &&
        !mxIsClass(prhs[3], "int64")) {
        mexErrMsgIdAndTxt("pls4all:type",
                          "n_components must be numeric");
    }

    char algo_name[80];
    if (mxGetString(prhs[0], algo_name, sizeof(algo_name)) != 0) {
        mexErrMsgIdAndTxt("pls4all:str", "algo name too long");
    }

    n4m_algorithm_t algo;
    n4m_solver_t solver;
    n4m_deflation_t deflation;
    if (!resolve_algo(algo_name, &algo, &solver, &deflation)) {
        mexErrMsgIdAndTxt("pls4all:bad_arg",
                          "unknown algo: %s (supported: pcr, opls)", algo_name);
    }

    int n_components = (int)mxGetScalar(prhs[3]);
    if (n_components < 1) {
        mexErrMsgIdAndTxt("pls4all:bad_arg",
                          "n_components must be >= 1");
    }

    int n_x, p, n_y, q;
    double *X = colmajor_to_rowmajor(prhs[1], &n_x, &p);
    double *Y = colmajor_to_rowmajor(prhs[2], &n_y, &q);
    if (X == NULL || Y == NULL) {
        if (X) free(X); if (Y) free(Y);
        mexErrMsgIdAndTxt("pls4all:oom",
                          "out of memory copying X / Y");
    }
    if (n_x != n_y) {
        free(X); free(Y);
        mexErrMsgIdAndTxt("pls4all:shape",
                          "size(X, 1) must equal size(Y, 1)");
    }
    int n = n_x;

    /* Create context */
    n4m_context_t *ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status != N4M_OK) {
        free(X); free(Y);
        mexErrMsgIdAndTxt("pls4all:ctx",
                          "n4m_context_create failed with status %d",
                          (int)status);
    }

    /* Create and configure config */
    n4m_config_t *cfg = NULL;
    status = n4m_config_create(&cfg);
    if (status != N4M_OK) {
        n4m_context_destroy(ctx);
        free(X); free(Y);
        mexErrMsgIdAndTxt("pls4all:cfg",
                          "n4m_config_create failed with status %d",
                          (int)status);
    }
    n4m_config_set_algorithm(cfg, algo);
    n4m_config_set_solver(cfg, solver);
    n4m_config_set_deflation(cfg, deflation);
    n4m_config_set_n_components(cfg, n_components);
    /* Centering and scaling are the defaults of the native method. */
    static const struct {
        const char *name;
        n4m_status_t (*set)(n4m_config_t *, int32_t);
    } flags[] = {{"center_x", n4m_config_set_center_x}, {"scale_x", n4m_config_set_scale_x},
                 {"center_y", n4m_config_set_center_y}, {"scale_y", n4m_config_set_scale_y}};
    const int32_t method = n4m_descriptor_find(algo == N4M_ALGO_PCR ? "pcr" : "opls");
    for (int i = 0; i < 4; ++i) {
        double value = 1.0;
        (void)n4m_descriptor_default(method, flags[i].name, &value);
        flags[i].set(cfg, (int32_t)value);
    }
    n4m_config_set_tol(cfg, 1e-6);
    n4m_config_set_max_iter(cfg, 500);
    n4m_config_set_store_scores(cfg, 0);

    /* Create matrix views */
    n4m_matrix_view_t X_view, Y_view;
    n4m_matrix_view_init_rowmajor(&X_view, X, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&Y_view, Y, n, q, N4M_DTYPE_F64);

    /* Fit model */
    n4m_model_t *model = NULL;
    status = n4m_model_fit(ctx, cfg, &X_view, &Y_view, &model);
    if (status != N4M_OK) {
        const char *msg = n4m_context_last_error(ctx);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        free(X); free(Y);
        if (msg && msg[0]) {
            mexErrMsgIdAndTxt("pls4all:fit",
                              "n4m_model_fit failed: %s (%s)",
                              n4m_status_to_string(status), msg);
        } else {
            mexErrMsgIdAndTxt("pls4all:fit",
                              "n4m_model_fit failed with status %d",
                              (int)status);
        }
    }

    plhs[0] = model_array_to_mx(ctx, model, N4M_MODEL_COEFFICIENTS,
                                "coefficients");
    if (nlhs >= 2)
        plhs[1] = model_array_to_mx(ctx, model, N4M_MODEL_X_MEAN, "x_mean");
    if (nlhs >= 3)
        plhs[2] = model_array_to_mx(ctx, model, N4M_MODEL_Y_MEAN, "y_mean");
    if (nlhs >= 4)
        plhs[3] = predict_to_mx(ctx, model, &X_view);

    /* Cleanup */
    n4m_model_destroy(model);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
    free(X); free(Y);
}
