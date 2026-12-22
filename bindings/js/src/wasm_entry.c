/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
 *
 * Emscripten entry point + production helpers.
 *
 * Pulls in the full public ABI header so all n4m_* symbols stay
 * reachable. Adds a small set of higher-level `n4m_wasm_*` raw-double-
 * pointer convenience helpers used by the PLS fast-path in model.ts.
 *
 * Historical note: JS-built `n4m_matrix_view_t*` parameters reaching the
 * deep entrypoints USED to return garbage. That was NOT an Emscripten
 * codegen bug — it was the TS ccall layer passing JS `number` for the
 * int64_t rows/cols args of n4m_matrix_view_init_rowmajor while the module
 * is built with `-s WASM_BIGINT=1` (i64 slots must be marshalled as 'i64'
 * with BigInt values). Once ffi.ts/makeMatrixView passes BigInt dims, the
 * full view-pointer path (n4m_model_fit, the method_result producers, etc.)
 * is byte-correct from JS. These raw helpers remain only as a thin PLS
 * convenience surface; they are not required for the generic method path.
 */

#include "n4m/descriptor_defaults.h"
#include "n4m/n4m.h"
/* Internal MSC engine — lets the generic preprocessing dispatcher round-trip the
 * fitted reference spectrum (get/set_reference) for predict-later, which the
 * public MSC ABI does not expose. Internal header, not part of the public ABI. */
#include "../../../cpp/src/core/preprocessing/scatter/msc.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* Touch every accessor on the matrix-view struct so Emscripten preserves
 * the in-line `n4m_matrix_view_init_*` helpers from the header. */
__attribute__((used)) static int n4m_wasm_keep_alive(void) {
    n4m_matrix_view_t v = {0};
    n4m_matrix_view_init_rowmajor(&v, NULL, 0, 0, N4M_DTYPE_F64);
    n4m_matrix_view_init_colmajor(&v, NULL, 0, 0, N4M_DTYPE_F64);
    return (int)(v.dtype + v.rows + v.cols);
}

/* Fit a PLS regression on X (n × p, row-major) predicting Y (n × q,
 * row-major). The function expects raw double pointers (JS-allocated
 * buffers in WASM linear memory) and writes:
 *
 *   coefficients_out (p * q doubles, row-major)
 *   x_mean_out       (p doubles)
 *   y_mean_out       (q doubles)
 *   predictions_out  (n * q doubles, row-major) — optional (NULL skips)
 *
 * Returns 0 on success, a N4M_ERR_* on failure. center_x / center_y
 * are always 1; solver is SIMPLS.
 *
 * Rationale: see the file-level comment — the matrix-view-arg path
 * has an Emscripten codegen issue specific to this build; this helper
 * funnels JS callers through the working raw-data-pointer path.
 */
__attribute__((used))
int n4m_wasm_pls_fit_legacy(const double *x, const double *y,
                      int n, int p, int q, int n_components,
                      double *coefficients_out,
                      double *x_mean_out,
                      double *y_mean_out,
                      double *predictions_out) {
    if (x == NULL || y == NULL || coefficients_out == NULL ||
        x_mean_out == NULL || y_mean_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 2 || p < 1 || q < 1 || n_components < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    n4m_matrix_view_t xv, yv;
    n4m_matrix_view_init_rowmajor(&xv, (void *)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&yv, (void *)y, n, q, N4M_DTYPE_F64);

    n4m_context_t *ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;
    n4m_config_t *cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION);
    n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS);
    n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION);
    n4m_config_set_n_components(cfg, n_components);
    n4m_config_set_center_x(cfg, 1);
    n4m_config_set_center_y(cfg, 1);
    n4m_config_set_scale_x(cfg, 0);
    n4m_config_set_scale_y(cfg, 0);

    n4m_model_t *m = NULL;
    s = n4m_model_fit(ctx, cfg, &xv, &yv, &m);
    n4m_config_destroy(cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    /* Copy out coefficients / x_mean / y_mean. */
    n4m_array_t *arr = NULL;
    if (n4m_model_get_array(ctx, m, N4M_MODEL_COEFFICIENTS, &arr) == N4M_OK) {
        n4m_matrix_view_t v;
        n4m_array_view(arr, &v);
        memcpy(coefficients_out, v.data,
               (size_t)p * (size_t)q * sizeof(double));
        n4m_array_free(arr);
    }
    if (n4m_model_get_array(ctx, m, N4M_MODEL_X_MEAN, &arr) == N4M_OK) {
        n4m_matrix_view_t v;
        n4m_array_view(arr, &v);
        memcpy(x_mean_out, v.data, (size_t)p * sizeof(double));
        n4m_array_free(arr);
    }
    if (n4m_model_get_array(ctx, m, N4M_MODEL_Y_MEAN, &arr) == N4M_OK) {
        n4m_matrix_view_t v;
        n4m_array_view(arr, &v);
        memcpy(y_mean_out, v.data, (size_t)q * sizeof(double));
        n4m_array_free(arr);
    }

    if (predictions_out != NULL) {
        n4m_matrix_view_t pv;
        n4m_matrix_view_init_rowmajor(&pv, predictions_out, n, q,
                                        N4M_DTYPE_F64);
        n4m_model_predict(ctx, m, &xv, &pv);
    }

    n4m_model_destroy(m);
    n4m_context_destroy(ctx);
    return N4M_OK;
}

/* Predict from coefficients + means. Useful when the model was fit
 * elsewhere and only its coefficient triple was transported. */
__attribute__((used))
int n4m_wasm_pls_predict_from_coeffs(const double *x_new,
                                       int n_new, int p, int q,
                                       const double *coefficients,
                                       const double *x_mean,
                                       const double *y_mean,
                                       double *predictions_out) {
    if (x_new == NULL || coefficients == NULL || x_mean == NULL ||
        y_mean == NULL || predictions_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    for (int i = 0; i < n_new; ++i) {
        for (int t = 0; t < q; ++t) {
            double s = y_mean[t];
            for (int f = 0; f < p; ++f) {
                s += (x_new[i * p + f] - x_mean[f]) *
                     coefficients[f * q + t];
            }
            predictions_out[i * q + t] = s;
        }
    }
    return N4M_OK;
}

/* ============================================================================
 * Generic MODEL dispatcher (raw-double-pointer surface for JS)
 * ----------------------------------------------------------------------------
 * Fit any coefficient-based libn4m model by its catalog `type` token + a numeric
 * params vector, returning the regression coefficient triple (coefficients,
 * x_mean, y_mean) plus an optional intercept and in-sample predictions. The
 * numerics stay 100% in libn4m; this is only marshalling.
 *
 *   Tier A  — the Config/algorithm family (PLS, PCR, PLSCanonical, PLSSVD,
 *             PLSDA) routed through n4m_model_fit + n4m_model_get_array.
 *   Tier B  — the standalone coeff fits (Ridge, RidgePLS, ContinuumRegression,
 *             RobustPLS, CPPLS, SparseSIMPLS, GroupSparsePLS, FusedSparsePLS,
 *             BaggingPLS, BoostingPLS, RandomSubspacePLS) routed through their
 *             own n4m_*_fit + n4m_method_result_get_double_matrix.
 *
 * Non-coeff / unknown tokens return N4M_ERR_NOT_IMPLEMENTED.
 * ==========================================================================*/
enum n4m_wasm_model_kind {
    MK_NONE = 0,
    /* Tier A — algorithm-enum family */
    MK_PLS = 1, MK_PCR, MK_PLS_CANONICAL, MK_PLS_SVD, MK_PLS_DA,
    /* Tier B — standalone coeff fits */
    MK_RIDGE, MK_RIDGE_PLS, MK_CONTINUUM, MK_ROBUST_PLS, MK_CPPLS,
    MK_SPARSE_SIMPLS, MK_GROUP_SPARSE_PLS, MK_FUSED_SPARSE_PLS,
    MK_BAGGING_PLS, MK_BOOSTING_PLS, MK_RANDOM_SUBSPACE_PLS,
    /* Tier B extension — additional coeff-triple fits */
    MK_MIR_PLS, MK_MB_PLS, MK_MISSING_NIPALS,
    /* Tier B extension 2 — ECR (alpha PCR↔PLS) + O2PLS (orthogonal PLS) */
    MK_ECR, MK_O2PLS, MK_N_PLS
};

/* The native method behind a model token; NULL when the catalog has none. */
static const char* model_method(int kind) {
    switch (kind) {
        case MK_PLS: return "pls";
        case MK_PCR: return "pcr";
        case MK_PLS_DA: return "pls_da";
        case MK_RIDGE: return "ridge";
        case MK_RIDGE_PLS: return "ridge_pls";
        case MK_CONTINUUM: return "continuum_regression";
        case MK_ROBUST_PLS: return "robust_pls";
        case MK_CPPLS: return "cppls";
        case MK_SPARSE_SIMPLS: return "sparse_simpls";
        case MK_GROUP_SPARSE_PLS: return "group_sparse_pls";
        case MK_FUSED_SPARSE_PLS: return "fused_sparse_pls";
        case MK_BAGGING_PLS: return "bagging_pls";
        case MK_BOOSTING_PLS: return "boosting_pls";
        case MK_RANDOM_SUBSPACE_PLS: return "random_subspace_pls";
        case MK_MIR_PLS: return "mir_pls";
        case MK_MB_PLS: return "mb_pls";
        case MK_MISSING_NIPALS: return "missing_aware_nipals";
        case MK_ECR: return "ecr";
        case MK_O2PLS: return "o2pls";
        case MK_N_PLS: return "n_pls";
        default: return NULL;
    }
}

/* Centering and scaling as the native method declares them; a flag that it does
 * not declare takes `center` or `scale`. */
static n4m_status_t set_method_flags(n4m_config_t* cfg, int32_t method, int center, int scale) {
    static const char* const names[] = {"center_x", "scale_x", "center_y", "scale_y"};
    n4m_status_t (*const set[])(n4m_config_t*, int32_t) = {
        n4m_config_set_center_x, n4m_config_set_scale_x,
        n4m_config_set_center_y, n4m_config_set_scale_y};
    n4m_status_t s = N4M_OK;
    for (int i = 0; i < 4 && s == N4M_OK; ++i) {
        double value = i % 2 == 0 ? center : scale;
        (void)n4m_descriptor_default(method, names[i], &value);
        s = set[i](cfg, (int32_t)value);
    }
    return s;
}

/* The value that the method uses when the caller leaves `param` out. */
static int omitted_value(int32_t method, const char* param, double* out) {
    n4m_context_t* ctx = NULL;
    n4m_params_t* params = NULL;
    int64_t count = 0, integer = 0;
    if (method < 0 || n4m_context_create(&ctx) != N4M_OK) return 0;
    int found = n4m_params_create(ctx, method, &params) == N4M_OK;
    if (found && n4m_params_get_double(params, param, out, 1, &count) != N4M_OK) {
        found = n4m_params_get_int(params, param, &integer, 1, &count) == N4M_OK;
        *out = (double)integer;
    }
    n4m_params_destroy(params);
    n4m_context_destroy(ctx);
    return found && count == 1;
}

/* The same for the TypeScript wrappers, which know the method by its id. */
__attribute__((used))
int n4m_wasm_omitted_value(const char* method_id, const char* param, double* out) {
    int32_t method = -1;
    return n4m_method_find(method_id, &method) == N4M_OK && omitted_value(method, param, out);
}

/* Positional parameter `at`, or the value that the native method uses when `name`
 * is left out. */
static double param_or_default(const double* params, int n_params, int at,
                               int32_t method, const char* name, n4m_status_t* s) {
    double value = 0.0;
    if (at < n_params) return params[at];
    if (!omitted_value(method, name, &value)) *s = N4M_ERR_INVALID_ARGUMENT;
    return value;
}

static int model_kind_for(const char* model) {
    /* Tier A */
    if (strcmp(model, "PLS") == 0 || strcmp(model, "PLSRegression") == 0) return MK_PLS;
    if (strcmp(model, "PCR") == 0) return MK_PCR;
    if (strcmp(model, "PLSCanonical") == 0) return MK_PLS_CANONICAL;
    if (strcmp(model, "PLSSVD") == 0) return MK_PLS_SVD;
    if (strcmp(model, "PLSDA") == 0) return MK_PLS_DA;
    /* Tier B */
    if (strcmp(model, "Ridge") == 0) return MK_RIDGE;
    if (strcmp(model, "RidgePLS") == 0) return MK_RIDGE_PLS;
    if (strcmp(model, "ContinuumRegression") == 0) return MK_CONTINUUM;
    if (strcmp(model, "RobustPLS") == 0) return MK_ROBUST_PLS;
    if (strcmp(model, "CPPLS") == 0) return MK_CPPLS;
    if (strcmp(model, "SparseSIMPLS") == 0) return MK_SPARSE_SIMPLS;
    if (strcmp(model, "GroupSparsePLS") == 0) return MK_GROUP_SPARSE_PLS;
    if (strcmp(model, "FusedSparsePLS") == 0) return MK_FUSED_SPARSE_PLS;
    if (strcmp(model, "BaggingPLS") == 0) return MK_BAGGING_PLS;
    if (strcmp(model, "BoostingPLS") == 0) return MK_BOOSTING_PLS;
    if (strcmp(model, "RandomSubspacePLS") == 0) return MK_RANDOM_SUBSPACE_PLS;
    if (strcmp(model, "MIRPLS") == 0) return MK_MIR_PLS;
    if (strcmp(model, "MBPLS") == 0) return MK_MB_PLS;
    if (strcmp(model, "MissingAwareNIPALS") == 0) return MK_MISSING_NIPALS;
    if (strcmp(model, "ECR") == 0) return MK_ECR;
    if (strcmp(model, "O2PLS") == 0) return MK_O2PLS;
    if (strcmp(model, "NPLS") == 0) return MK_N_PLS;
    return MK_NONE;
}

/* Tier A — build a Config for the algorithm-enum family, fit via the model API,
 * and copy out the centred coefficient triple.
 *
 * The PLS/PCR family does NOT have a genuine affine intercept: its prediction
 * is the centred form y_mean + (x - x_mean).B. (libn4m's N4M_MODEL_INTERCEPT
 * for these models just aliases y_mean, which is NOT a constant term usable as
 * intercept + x.B — exposing it as an intercept would double-count the
 * centring.) So `has_intercept_out` is set to 0 and intercept_out is zero-filled
 * for shape only; callers must predict via the centred form. */
static int n4m_wasm_model_fit_tier_a(
        int kind, const double* x, const double* y,
        int n, int p, int q, int n_components,
        double* coefficients_out, double* x_mean_out, double* y_mean_out,
        double* intercept_out, int* has_intercept_out,
        double* predictions_out) {
    n4m_matrix_view_t xv, yv;
    n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q, N4M_DTYPE_F64);

    n4m_context_t* ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;
    n4m_config_t* cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    switch (kind) {
        case MK_PLS:
            n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION);
            n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS);
            n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION);
            break;
        case MK_PCR:
            n4m_config_set_algorithm(cfg, N4M_ALGO_PCR);
            n4m_config_set_solver(cfg, N4M_SOLVER_SVD);
            n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION);
            break;
        case MK_PLS_CANONICAL:
            n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_CANONICAL);
            n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS);
            n4m_config_set_deflation(cfg, N4M_DEFLATION_CANONICAL);
            break;
        case MK_PLS_SVD:
            n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_SVD);
            n4m_config_set_solver(cfg, N4M_SOLVER_SVD);
            n4m_config_set_deflation(cfg, N4M_DEFLATION_CANONICAL);
            break;
        case MK_PLS_DA:
            n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_DA);
            n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS);
            n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION);
            break;
        default:
            n4m_config_destroy(cfg);
            n4m_context_destroy(ctx);
            return N4M_ERR_NOT_IMPLEMENTED;
    }
    n4m_config_set_n_components(cfg, n_components);
    /* The PLS role has no scaling parameter and always standardizes. PLSCanonical
     * and PLSSVD have no native role: centred, unscaled. */
    const char* method = model_method(kind);
    set_method_flags(cfg, method ? n4m_descriptor_find(method) : -1, 1, kind == MK_PLS);

    n4m_model_t* m = NULL;
    s = n4m_model_fit(ctx, cfg, &xv, &yv, &m);
    n4m_config_destroy(cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    n4m_array_t* arr = NULL;
    if (n4m_model_get_array(ctx, m, N4M_MODEL_COEFFICIENTS, &arr) == N4M_OK) {
        n4m_matrix_view_t v;
        n4m_array_view(arr, &v);
        memcpy(coefficients_out, v.data, (size_t)p * (size_t)q * sizeof(double));
        n4m_array_free(arr);
    }
    if (n4m_model_get_array(ctx, m, N4M_MODEL_X_MEAN, &arr) == N4M_OK) {
        n4m_matrix_view_t v;
        n4m_array_view(arr, &v);
        memcpy(x_mean_out, v.data, (size_t)p * sizeof(double));
        n4m_array_free(arr);
    }
    if (n4m_model_get_array(ctx, m, N4M_MODEL_Y_MEAN, &arr) == N4M_OK) {
        n4m_matrix_view_t v;
        n4m_array_view(arr, &v);
        memcpy(y_mean_out, v.data, (size_t)q * sizeof(double));
        n4m_array_free(arr);
    }
    /* PLS/PCR family: centred form only — no genuine affine intercept. */
    if (intercept_out != NULL) {
        for (int t = 0; t < q; ++t) intercept_out[t] = 0.0;
    }
    if (has_intercept_out != NULL) *has_intercept_out = 0;
    if (predictions_out != NULL) {
        n4m_matrix_view_t pv;
        n4m_matrix_view_init_rowmajor(&pv, predictions_out, n, q, N4M_DTYPE_F64);
        n4m_model_predict(ctx, m, &xv, &pv);
    }
    n4m_model_destroy(m);
    n4m_context_destroy(ctx);
    return N4M_OK;
}

/* Copy a named double matrix from a method-result into a caller buffer of
 * exactly `expect` doubles. Returns 1 when the matrix was present and copied,
 * 0 otherwise (leaving the buffer untouched). */
static int copy_result_matrix(const n4m_method_result_t* r, const char* name,
                              double* out, size_t expect) {
    if (out == NULL) return 0;
    const double* data = NULL;
    int64_t rows = 0, cols = 0;
    if (n4m_method_result_get_double_matrix(r, name, &data, &rows, &cols) == N4M_OK
        && data != NULL && (size_t)(rows * cols) == expect) {
        memcpy(out, data, expect * sizeof(double));
        return 1;
    }
    return 0;
}

/* Require the exact matrix shape before publishing a fitted predictor.
 * A product-only check would accept a transposed coefficient matrix when
 * p != q, silently changing the interpretation of the same bytes. */
static int required_result_matrix(const n4m_method_result_t* r,
                                  const char* name, int64_t expect_rows,
                                  int64_t expect_cols, const double** out) {
    int64_t rows = 0, cols = 0;
    const double* data = NULL;
    if (n4m_method_result_get_double_matrix(r, name, &data, &rows, &cols) != N4M_OK ||
        data == NULL || rows != expect_rows || cols != expect_cols) {
        return 0;
    }
    *out = data;
    return 1;
}

/* Tier B — call the standalone fit for `kind`, then read the coeff triple
 * (+ intercept for Ridge) out of the returned method-result.
 *
 * Every PLS-based Tier-B fit (RidgePLS, ContinuumRegression, RobustPLS, CPPLS,
 * SparseSIMPLS, GroupSparsePLS, FusedSparsePLS, BaggingPLS, BoostingPLS,
 * RandomSubspacePLS) reads the latent-component count from `cfg.n_components`
 * (a fresh config defaults to 2), so the selected `n_components` is applied to
 * the config before the fit. Pure Ridge (MK_RIDGE) is a closed-form L2 solve
 * with no latent components — it legitimately ignores `n_components`. */
static int n4m_wasm_model_fit_tier_b(
        int kind, const double* params, int n_params,
        const double* x, const double* y,
        int n, int p, int q, int n_components,
        double* coefficients_out, double* x_mean_out, double* y_mean_out,
        double* intercept_out, int* has_intercept_out,
        double* predictions_out) {
    n4m_matrix_view_t xv, yv;
    n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q, N4M_DTYPE_F64);

    n4m_context_t* ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;
    n4m_config_t* cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    /* Apply the requested latent-component count to every PLS-based Tier-B
     * fit. MK_RIDGE is a pure (component-free) closed-form solve and keeps the
     * config default. */
    if (kind != MK_RIDGE) {
        s = n4m_config_set_n_components(cfg, n_components);
        if (s != N4M_OK) {
            n4m_config_destroy(cfg);
            n4m_context_destroy(ctx);
            return s;
        }
    }
    const int32_t method = n4m_descriptor_find(model_method(kind));
    s = set_method_flags(cfg, method, 1, 0);
    if (s == N4M_OK) {
        s = n4m_config_set_solver(cfg, kind == MK_RIDGE_PLS || kind == MK_CPPLS || kind == MK_MB_PLS
                                           ? N4M_SOLVER_NIPALS : N4M_SOLVER_SIMPLS);
    }
    if (s != N4M_OK) {
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        return s;
    }

#define PARAM(at, name) param_or_default(params, n_params, at, method, name, &s)
    n4m_method_result_t* res = NULL;
    switch (kind) {
        case MK_RIDGE: {
            double lambda = PARAM(0, "alpha");
            /* n4m_estimators_ridge_fit reads cfg.ridge_lambda when lambdas==NULL; pass the
             * single override array so the param vector is authoritative. */
            if (s == N4M_OK) s = n4m_estimators_ridge_fit(ctx, cfg, &xv, &yv, &lambda, 1, &res);
            break;
        }
        case MK_RIDGE_PLS: {
            double ridge_lambda = PARAM(0, "ridge_lambda");
            if (s == N4M_OK) s = n4m_estimators_ridge_pls_fit(ctx, cfg, &xv, &yv, ridge_lambda, &res);
            break;
        }
        case MK_CONTINUUM: {
            double alpha = PARAM(0, "alpha");
            if (s == N4M_OK) s = n4m_estimators_continuum_regression_fit_v2(ctx, cfg, &xv, &yv, alpha, &res);
            break;
        }
        case MK_ROBUST_PLS: {
            double huber_k = PARAM(0, "huber_k");
            int max_irls = (int)PARAM(1, "max_irls_iter");
            if (s == N4M_OK) s = n4m_estimators_robust_pls_fit(ctx, cfg, &xv, &yv, huber_k, max_irls, &res);
            break;
        }
        case MK_CPPLS: {
            double gamma = PARAM(0, "gamma");
            if (s == N4M_OK) s = n4m_estimators_cppls_fit(ctx, cfg, &xv, &yv, gamma, &res);
            break;
        }
        case MK_SPARSE_SIMPLS: {
            double sparsity = PARAM(0, "sparsity_lambda");
            if (s == N4M_OK) s = n4m_estimators_sparse_simpls_fit(ctx, cfg, &xv, &yv, sparsity, &res);
            break;
        }
        case MK_GROUP_SPARSE_PLS: {
            /* The numeric JS surface carries [keep_groups, group_id_for_each_feature]. */
            if (n_params != p + 1 || !isfinite(params[0]) || params[0] != floor(params[0]) ||
                params[0] < 0.0 || params[0] > INT32_MAX) {
                s = N4M_ERR_INVALID_ARGUMENT;
                break;
            }
            int32_t* groups = (int32_t*)malloc((size_t)p * sizeof(int32_t));
            if (groups == NULL) { s = N4M_ERR_OUT_OF_MEMORY; break; }
            for (int j = 0; j < p; ++j) {
                const double value = params[j + 1];
                if (!isfinite(value) || value != floor(value) ||
                    value < 0.0 || value > 2147483647.0) {
                    s = N4M_ERR_INVALID_ARGUMENT;
                    break;
                }
                groups[j] = (int32_t)value;
            }
            if (s != N4M_OK) { free(groups); break; }
            const int32_t keep = (int32_t)params[0];
            const double mode = PARAM(n_params, "mode"), scale = PARAM(n_params, "scale");
            const double max_iter = PARAM(n_params, "max_iter"), tol = PARAM(n_params, "tol");
            s = n4m_estimators_group_sparse_pls_fit_v2(ctx, cfg, &xv, &yv, groups, p,
                                                       &keep, 1, (int32_t)mode, (int32_t)scale,
                                                       (int32_t)max_iter, tol, &res);
            free(groups);
            break;
        }
        case MK_FUSED_SPARSE_PLS: {
            double l1 = PARAM(0, "l1_lambda");
            double fusion = PARAM(1, "fusion_lambda");
            if (s == N4M_OK) s = n4m_estimators_fused_sparse_pls_fit(ctx, cfg, &xv, &yv, l1, fusion, &res);
            break;
        }
        case MK_BAGGING_PLS: {
            int n_estimators = (int)PARAM(0, "n_estimators");
            uint64_t seed = (uint64_t)PARAM(1, "seed");
            if (s == N4M_OK) s = n4m_ensemble_bagging_pls_fit(ctx, cfg, &xv, &yv, n_estimators, seed, &res);
            break;
        }
        case MK_BOOSTING_PLS: {
            int n_estimators = (int)PARAM(0, "n_estimators");
            double lr = PARAM(1, "learning_rate");
            if (s == N4M_OK) s = n4m_ensemble_boosting_pls_fit(ctx, cfg, &xv, &yv, n_estimators, lr, &res);
            break;
        }
        case MK_RANDOM_SUBSPACE_PLS: {
            int n_estimators = (int)PARAM(0, "n_estimators");
            int feats = (int)PARAM(1, "features_per_subspace");
            uint64_t seed = (uint64_t)PARAM(2, "seed");
            if (s == N4M_OK) s = n4m_ensemble_random_subspace_pls_fit(ctx, cfg, &xv, &yv, n_estimators,
                                            feats, seed, &res);
            break;
        }
        case MK_MIR_PLS: {
            /* Multiple-Inverse-Regression PLS: SIMPLS on (Y, X) then
             * pseudo-inverse → X→Y coefficients. No extra params; centred
             * coefficient triple (coefficients/x_mean/y_mean). */
            s = n4m_estimators_mir_pls_fit(ctx, cfg, &xv, &yv, &res);
            break;
        }
        case MK_MB_PLS: {
            /* The shared R/Python recipe declares at least two real blocks.
             * Preserve their boundaries; treating all p features as one block
             * changes the numerical method. The result has input-space
             * coefficients and a genuine intercept for raw-X prediction. */
            if (n_params < 2 || n_params > p) { s = N4M_ERR_INVALID_ARGUMENT; break; }
            int64_t* block_sizes = (int64_t*)malloc((size_t)n_params * sizeof(int64_t));
            if (block_sizes == NULL) { s = N4M_ERR_OUT_OF_MEMORY; break; }
            int64_t total = 0;
            for (int i = 0; i < n_params; ++i) {
                const double value = params[i];
                if (!isfinite(value) || value != floor(value) || value < 1.0 ||
                    value > 2147483647.0) {
                    s = N4M_ERR_INVALID_ARGUMENT;
                    break;
                }
                block_sizes[i] = (int64_t)value;
                total += block_sizes[i];
            }
            if (s == N4M_OK && total != p) s = N4M_ERR_SHAPE_MISMATCH;
            if (s == N4M_OK) {
                s = n4m_estimators_mb_pls_fit(ctx, cfg, &xv, &yv,
                                               block_sizes, n_params, &res);
            }
            free(block_sizes);
            break;
        }
        case MK_MISSING_NIPALS: {
            /* Missing-aware NIPALS PLS: same centred coefficient triple as a
             * regular SIMPLS PLS but tolerant of NaN entries in X. */
            s = n4m_estimators_missing_aware_nipals_fit(ctx, cfg, &xv, &yv, &res);
            break;
        }
        case MK_ECR: {
            /* Elastic Component Regression: alpha interpolates PCR (0) ↔ PLS (1).
             * Emits the centred coefficient triple (coefficients/x_mean/y_mean). */
            double alpha = PARAM(0, "alpha");
            if (s == N4M_OK) s = n4m_estimators_ecr_fit(ctx, cfg, &xv, &yv, alpha, &res);
            break;
        }
        case MK_O2PLS: {
            /* Canonical R/Python O2PLS uses SIMPLS, selecting the OmicsPLS
             * branch. params = [n_predictive, n_x_orth, n_y_orth]; unlike
             * the legacy path, invalid component counts must not be clamped. */
            if (n_params > 3) { s = N4M_ERR_INVALID_ARGUMENT; break; }
            int32_t counts[3] = {n_components, (int32_t)PARAM(n_params, "n_x_orthogonal"),
                                 (int32_t)PARAM(n_params, "n_y_orthogonal")};
            for (int i = 0; i < n_params; ++i) {
                const double value = params[i];
                if (!isfinite(value) || value != floor(value) || value < 0.0 ||
                    value > 2147483647.0 || (i == 0 && value < 1.0)) {
                    s = N4M_ERR_INVALID_ARGUMENT;
                    break;
                }
                counts[i] = (int32_t)value;
            }
            if (s != N4M_OK) break;
            const int32_t n_pred = counts[0], n_xo = counts[1], n_yo = counts[2];
            s = n4m_estimators_o2pls_fit(ctx, cfg, &xv, &yv, n_pred, n_xo, n_yo, &res);
            break;
        }
        case MK_N_PLS: {
            /* Flattened tensor X is n × (mode_j * mode_k). The C result
             * exports the original-input coefficient triple used by
             * predict_n_pls; dimensions are required, not inferred. */
            if (n_params != 2) { s = N4M_ERR_INVALID_ARGUMENT; break; }
            int32_t dims[2] = {0, 0};
            for (int i = 0; i < 2; ++i) {
                const double value = params[i];
                if (!isfinite(value) || value != floor(value) || value < 1.0 ||
                    value > 2147483647.0) {
                    s = N4M_ERR_INVALID_ARGUMENT;
                    break;
                }
                dims[i] = (int32_t)value;
            }
            if (s != N4M_OK) break;
            if ((int64_t)dims[0] * dims[1] != p) {
                s = N4M_ERR_SHAPE_MISMATCH;
                break;
            }
            s = n4m_estimators_n_pls_fit(ctx, cfg, &xv, dims[0], dims[1], &yv, &res);
            break;
        }
        default:
            s = N4M_ERR_NOT_IMPLEMENTED;
            break;
    }
#undef PARAM
    n4m_config_destroy(cfg);
    if (s != N4M_OK || res == NULL) {
        if (res != NULL) n4m_method_result_destroy(res);
        n4m_context_destroy(ctx);
        return s != N4M_OK ? s : N4M_ERR_INVALID_ARGUMENT;
    }

    /* Validate the complete predictor before writing any caller buffer. A
     * successful fit with an incomplete MethodResult must not be mistaken
     * for a usable model, nor leave a partly written coefficient triple. */
    const double* coefficients = NULL;
    const double* x_mean = NULL;
    const double* y_mean = NULL;
    const double* affine_intercept = NULL;
    if (!required_result_matrix(res, "coefficients", p, q, &coefficients) ||
        !required_result_matrix(res, "x_mean", 1, p, &x_mean) ||
        (kind == MK_MB_PLS
            ? !required_result_matrix(res, "intercept", 1, q, &affine_intercept)
            : !required_result_matrix(res, "y_mean", 1, q, &y_mean))) {
        n4m_method_result_destroy(res);
        n4m_context_destroy(ctx);
        return N4M_ERR_INTERNAL;
    }
    memcpy(coefficients_out, coefficients, (size_t)p * (size_t)q * sizeof(double));
    memcpy(x_mean_out, x_mean, (size_t)p * sizeof(double));
    if (kind == MK_MB_PLS) {
        for (int t = 0; t < q; ++t) y_mean_out[t] = 0.0;
    } else {
        memcpy(y_mean_out, y_mean, (size_t)q * sizeof(double));
    }
    /* Only the standalone fits that emit a genuine affine "intercept" matrix
     * (Ridge and MBPLS) set the
     * has_intercept flag. Other PLS-based Tier-B fits expose only the centred
     * triple, so intercept_out is zero-filled for shape and the flag stays 0. */
    int has_intercept = 0;
    if (intercept_out != NULL) {
        for (int t = 0; t < q; ++t) intercept_out[t] = 0.0;
        has_intercept = copy_result_matrix(res, "intercept", intercept_out,
                                           (size_t)q);
    } else {
        const double* idata = NULL;
        int64_t irows = 0, icols = 0;
        has_intercept = (n4m_method_result_get_double_matrix(
                             res, "intercept", &idata, &irows, &icols) == N4M_OK
                         && idata != NULL && (size_t)(irows * icols) == (size_t)q);
    }
    if (has_intercept_out != NULL) *has_intercept_out = has_intercept;
    if (predictions_out != NULL) {
        copy_result_matrix(res, "predictions", predictions_out,
                           (size_t)n * (size_t)q);
    }
    n4m_method_result_destroy(res);
    n4m_context_destroy(ctx);
    return N4M_OK;
}

/* Fit any coeff-based model by token. Writes coefficients_out (p*q row-major),
 * x_mean_out (p), y_mean_out (q), and — when non-NULL — intercept_out (q),
 * has_intercept_out (1 when the model produced a genuine affine intercept,
 * 0 for the centred PLS/PCR family), and predictions_out (n*q).
 *
 * Intercept contract: only models with a real constant term (Ridge and MBPLS)
 * set has_intercept_out=1 and a meaningful intercept_out. The PLS/PCR family
 * (Tier A) and most PLS-based Tier-B fits predict via the centred form
 * y_mean + (x - x_mean).B and have NO affine intercept — their intercept_out is
 * zero-filled and has_intercept_out=0, so a caller must not add it to x.B.
 *
 * Returns N4M_ERR_NOT_IMPLEMENTED for unknown tokens. */
__attribute__((used))
int n4m_wasm_model_fit(const char* model,
                       const double* params, int n_params,
                       const double* x, const double* y,
                       int n, int p, int q, int n_components,
                       double* coefficients_out,
                       double* x_mean_out,
                       double* y_mean_out,
                       double* intercept_out,
                       int* has_intercept_out,
                       double* predictions_out) {
    if (model == NULL || x == NULL || y == NULL || coefficients_out == NULL ||
        x_mean_out == NULL || y_mean_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n_params < 0 || (n_params > 0 && params == NULL)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n < 2 || p < 1 || q < 1 || n_components < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (has_intercept_out != NULL) *has_intercept_out = 0;
    int kind = model_kind_for(model);
    if (kind == MK_NONE) return N4M_ERR_NOT_IMPLEMENTED;
    if (kind <= MK_PLS_DA) {
        return n4m_wasm_model_fit_tier_a(kind, x, y, n, p, q, n_components,
                                         coefficients_out, x_mean_out,
                                         y_mean_out, intercept_out,
                                         has_intercept_out, predictions_out);
    }
    return n4m_wasm_model_fit_tier_b(kind, params, n_params, x, y, n, p, q,
                                     n_components, coefficients_out, x_mean_out,
                                     y_mean_out, intercept_out,
                                     has_intercept_out, predictions_out);
}

/* Predict from a fitted coefficient triple.
 *
 * Two prediction conventions are supported via the `intercept` arg:
 *   intercept == NULL : centred form, pred = y_mean + (x - x_mean).B
 *                       This is the ONLY correct form for the PLS/PCR family and
 *                       the PLS-based Tier-B fits: they have no affine intercept
 *                       and their own in-sample `predictions` use exactly this.
 *   intercept != NULL : explicit-intercept form, pred = intercept + x.B
 *                       (x_mean / y_mean ignored). Use this ONLY for models that
 *                       reported has_intercept=1 (currently Ridge), where
 *                       intercept already folds the centring (and any feature
 *                       scaling) into a genuine constant term.
 *
 * For Ridge the two forms agree numerically because its intercept is
 * y_mean - x_mean.B (on the de-scaled coefficient scale); for the centred-only
 * models passing a non-NULL intercept would double-count the constant. The
 * JS path uses the affine form only when the fit returned a real intercept. */
__attribute__((used))
int n4m_wasm_model_predict_from_coeffs(const double* coefficients,
                                       const double* x_mean,
                                       const double* y_mean,
                                       const double* intercept,
                                       const double* x_new,
                                       int n_new, int p, int q,
                                       double* predictions_out) {
    if (coefficients == NULL || x_new == NULL || predictions_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (intercept == NULL && (x_mean == NULL || y_mean == NULL)) {
        return N4M_ERR_NULL_POINTER;
    }
    for (int i = 0; i < n_new; ++i) {
        for (int t = 0; t < q; ++t) {
            double s;
            if (intercept != NULL) {
                s = intercept[t];
                for (int f = 0; f < p; ++f) {
                    s += x_new[i * p + f] * coefficients[f * q + t];
                }
            } else {
                s = y_mean[t];
                for (int f = 0; f < p; ++f) {
                    s += (x_new[i * p + f] - x_mean[f]) * coefficients[f * q + t];
                }
            }
            predictions_out[i * q + t] = s;
        }
    }
    return N4M_OK;
}

/* ============================================================================
 * AOM-PLS / POP-PLS — operator-adaptive PLS (raw-double-pointer surface for JS)
 * ----------------------------------------------------------------------------
 * Both screen a bank of strict-linear preprocessing operators by internal
 * k-fold CV and fit SIMPLS, then export INPUT-SPACE coefficients so the model
 * predicts on RAW X via the affine form  y = intercept + X.B  (no replay of the
 * selected operator). AOM-PLS (global) picks ONE operator for the whole model;
 * POP-PLS (per-component) picks one operator PER latent component. The numerics
 * stay 100% in libn4m (n4m_model_selection_aom_pls_select / n4m_model_selection_pop_pls_select);
 * this is only bank/plan construction + marshalling.
 *
 * Default bank (when operator_kinds == NULL): a small set of STRICT-linear
 * operators that all accept default (empty) params —
 *   IDENTITY, DETREND_POLY, SAVGOL_SMOOTH, SAVGOL_DERIVATIVE, FINITE_DIFFERENCE.
 * Non-strict operators (e.g. SNV/MSC) are rejected by the selector, so they are
 * intentionally NOT in the default set. A caller-supplied operator_kinds array
 * (n4m_operator_kind_t values) overrides the default bank; every kind is added
 * with default params.
 *
 * The validation plan is k contiguous balanced folds over the n rows (the same
 * deterministic partition the C++ AOM tests use); `seed` is accepted for API
 * symmetry with the other stochastic fits but the contiguous fold partition is
 * deterministic so it does not consume the seed.
 * ==========================================================================*/

/* Shared setup for the AOM/POP selectors: validate + clamp max_components/k,
 * build the SIMPLS-regression config, build the operator bank (custom or
 * default strict set), and build a k contiguous-fold validation plan. On
 * success all four handles are owned by the caller, which MUST destroy them
 * (ctx, cfg, bank, plan) regardless of the later selector outcome. On failure
 * every handle is destroyed here and all out-params are set to NULL. */
static int n4m_wasm_aom_setup(int n, int p, int q,
                              const char* role,
                              int* max_components, int n_folds,
                              const int* operator_kinds, int n_ops,
                              n4m_matrix_view_t* xv, n4m_matrix_view_t* yv,
                              const double* x, const double* y,
                              n4m_context_t** out_ctx, n4m_config_t** out_cfg,
                              n4m_operator_bank_t** out_bank,
                              n4m_validation_plan_t** out_plan) {
    *out_ctx = NULL; *out_cfg = NULL; *out_bank = NULL; *out_plan = NULL;
    if (n < 4 || p < 1 || q < 1 || *max_components < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (n_ops < 0 || (n_ops > 0 && operator_kinds == NULL)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* The selector requires max_components < n_rows and <= n_features. */
    if (*max_components > p) *max_components = p;
    if (*max_components >= n) *max_components = n - 1;
    if (*max_components < 1) return N4M_ERR_INVALID_ARGUMENT;
    /* k-fold: at least 2 folds, at most n. */
    int k = n_folds;
    if (k < 2) k = 2;
    if (k > n) k = n;

    n4m_matrix_view_init_rowmajor(xv, (void*)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(yv, (void*)y, n, q, N4M_DTYPE_F64);

    n4m_context_t* ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;

    n4m_config_t* cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }
    /* Phase 6 AOM kernel: strict-linear operators + SIMPLS regression. */
    n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION);
    n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS);
    n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION);
    const int32_t method = n4m_descriptor_find(role);
    set_method_flags(cfg, method, 1, 0);

    /* ---- Operator bank: the one the native method declares, or the kinds given ---- */
    n4m_operator_bank_t* bank = NULL;
    s = n_ops > 0 ? n4m_operator_bank_create(&bank) : n4m_descriptor_operator_bank(method, 0, &bank);
    if (s != N4M_OK) {
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        return s;
    }
    for (int i = 0; i < n_ops && s == N4M_OK; ++i) {
        s = n4m_operator_bank_add(bank, (n4m_operator_kind_t)operator_kinds[i], NULL, 0);
    }
    if (s != N4M_OK) {
        n4m_operator_bank_destroy(bank);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        return s;
    }

    /* ---- Validation plan: k contiguous balanced folds over n rows ---- */
    n4m_validation_plan_t* plan = NULL;
    s = n4m_contiguous_plan(n, k, &plan);
    if (s != N4M_OK) {
        n4m_operator_bank_destroy(bank);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        return s;
    }

    *out_ctx = ctx;
    *out_cfg = cfg;
    *out_bank = bank;
    *out_plan = plan;
    return N4M_OK;
}

/* AOM-PLS (global): one operator for the whole model.
 *
 * Writes (all row-major, F64):
 *   coefficients_out (p * q)  input-space coefficients B
 *   intercept_out    (q)      input-space intercept
 *   selected_op_out  (int32)  bank index of the winning operator
 *   best_score_out   (double) best internal-CV score of the winner
 * Returns 0 on success, a N4M_ERR_* otherwise. On any failure every handle is
 * destroyed (no leak) and the out buffers are left untouched. */
__attribute__((used))
int n4m_wasm_aom_fit(const double* x, const double* y,
                     int n, int p, int q,
                     int max_components, int n_folds, int seed,
                     const int* operator_kinds, int n_ops,
                     double* coefficients_out,
                     double* intercept_out,
                     int* selected_op_out,
                     double* best_score_out) {
    (void)seed; /* contiguous-fold partition is deterministic */
    if (x == NULL || y == NULL || coefficients_out == NULL ||
        intercept_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    n4m_matrix_view_t xv, yv;
    n4m_context_t* ctx = NULL;
    n4m_config_t* cfg = NULL;
    n4m_operator_bank_t* bank = NULL;
    n4m_validation_plan_t* plan = NULL;
    int mc = max_components;
    n4m_status_t s = n4m_wasm_aom_setup(n, p, q, "aom_pls", &mc, n_folds, operator_kinds,
                                        n_ops, &xv, &yv, x, y, &ctx, &cfg,
                                        &bank, &plan);
    if (s != N4M_OK) return s;

    /* ---- Run the global AOM selector ---- */
    n4m_aom_global_result_t* res = NULL;
    s = n4m_model_selection_aom_pls_select(ctx, cfg, bank, &xv, &yv, plan, mc, &res);
    if (s != N4M_OK || res == NULL) {
        if (res != NULL) n4m_model_selection_aom_pls_result_destroy(res);
        n4m_validation_plan_destroy(plan);
        n4m_operator_bank_destroy(bank);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        return s != N4M_OK ? s : N4M_ERR_INVALID_ARGUMENT;
    }

    /* ---- Copy out input-space coefficients + intercept + selection ---- */
    s = N4M_OK;
    const double* coeff = NULL;
    int64_t crows = 0, ccols = 0;
    if (n4m_model_selection_aom_pls_result_get_input_coefficients(
            res, &coeff, &crows, &ccols) == N4M_OK &&
        coeff != NULL && crows == p && ccols == q) {
        memcpy(coefficients_out, coeff, (size_t)p * (size_t)q * sizeof(double));
    } else {
        s = N4M_ERR_INVALID_ARGUMENT;
    }
    const double* inter = NULL;
    int64_t irows = 0, icols = 0;
    if (s == N4M_OK &&
        n4m_model_selection_aom_pls_result_get_intercept(res, &inter, &irows, &icols) ==
            N4M_OK &&
        inter != NULL && irows == 1 && icols == q) {
        memcpy(intercept_out, inter, (size_t)q * sizeof(double));
    } else if (s == N4M_OK) {
        s = N4M_ERR_INVALID_ARGUMENT;
    }
    if (s == N4M_OK && selected_op_out != NULL) {
        int32_t sel = -1;
        n4m_model_selection_aom_pls_result_get_selected_operator_index(res, &sel);
        *selected_op_out = (int)sel;
    }
    if (s == N4M_OK && best_score_out != NULL) {
        double sc = 0.0;
        n4m_model_selection_aom_pls_result_get_best_score(res, &sc);
        *best_score_out = sc;
    }

    n4m_model_selection_aom_pls_result_destroy(res);
    n4m_validation_plan_destroy(plan);
    n4m_operator_bank_destroy(bank);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
    return s;
}

/* POP-PLS (per-component): one operator picked PER latent component.
 *
 * Same bank/plan construction as AOM; runs n4m_model_selection_pop_pls_select, then
 * exports INPUT-SPACE coefficients + intercept (predict on RAW X via the same
 * affine path) plus the per-component selected-operator list (bank index of the
 * operator picked at each of the selected n_components components).
 *
 * Writes (all row-major, F64):
 *   coefficients_out (p * q)  input-space coefficients B
 *   intercept_out    (q)      input-space intercept
 *   selected_ops_out (int32 * max_components) per-component bank indices; only
 *                    the first *n_selected_out entries are meaningful (the
 *                    selected prefix length). Pass NULL to skip.
 *   n_selected_out   (int32)  number of selected components (= meaningful
 *                    entries in selected_ops_out). Pass NULL to skip.
 *   best_score_out   (double) best internal-CV prefix score. Pass NULL to skip.
 * Returns 0 on success, a N4M_ERR_* otherwise. On any failure every handle is
 * destroyed (no leak) and the out buffers are left untouched. */
__attribute__((used))
int n4m_wasm_pop_fit(const double* x, const double* y,
                     int n, int p, int q,
                     int max_components, int n_folds, int seed,
                     const int* operator_kinds, int n_ops,
                     double* coefficients_out,
                     double* intercept_out,
                     int* selected_ops_out,
                     int* n_selected_out,
                     double* best_score_out) {
    (void)seed; /* contiguous-fold partition is deterministic */
    if (x == NULL || y == NULL || coefficients_out == NULL ||
        intercept_out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    n4m_matrix_view_t xv, yv;
    n4m_context_t* ctx = NULL;
    n4m_config_t* cfg = NULL;
    n4m_operator_bank_t* bank = NULL;
    n4m_validation_plan_t* plan = NULL;
    int mc = max_components;
    n4m_status_t s = n4m_wasm_aom_setup(n, p, q, "pop_pls", &mc, n_folds, operator_kinds,
                                        n_ops, &xv, &yv, x, y, &ctx, &cfg,
                                        &bank, &plan);
    if (s != N4M_OK) return s;

    /* ---- Run the per-component (POP) AOM selector ---- */
    n4m_aom_per_component_result_t* res = NULL;
    s = n4m_model_selection_pop_pls_select(ctx, cfg, bank, &xv, &yv, plan, mc, &res);
    if (s != N4M_OK || res == NULL) {
        if (res != NULL) n4m_model_selection_pop_pls_result_destroy(res);
        n4m_validation_plan_destroy(plan);
        n4m_operator_bank_destroy(bank);
        n4m_config_destroy(cfg);
        n4m_context_destroy(ctx);
        return s != N4M_OK ? s : N4M_ERR_INVALID_ARGUMENT;
    }

    /* ---- Copy out input-space coefficients + intercept ---- */
    s = N4M_OK;
    const double* coeff = NULL;
    int64_t crows = 0, ccols = 0;
    if (n4m_model_selection_pop_pls_result_get_input_coefficients(
            res, &coeff, &crows, &ccols) == N4M_OK &&
        coeff != NULL && crows == p && ccols == q) {
        memcpy(coefficients_out, coeff, (size_t)p * (size_t)q * sizeof(double));
    } else {
        s = N4M_ERR_INVALID_ARGUMENT;
    }
    const double* inter = NULL;
    int64_t irows = 0, icols = 0;
    if (s == N4M_OK &&
        n4m_model_selection_pop_pls_result_get_intercept(res, &inter, &irows,
                                                   &icols) == N4M_OK &&
        inter != NULL && irows == 1 && icols == q) {
        memcpy(intercept_out, inter, (size_t)q * sizeof(double));
    } else if (s == N4M_OK) {
        s = N4M_ERR_INVALID_ARGUMENT;
    }

    /* ---- Per-component selected operators (one bank index per selected
     * component) + selected component count + best prefix score ---- */
    int32_t n_selected = 0;
    if (s == N4M_OK) {
        n4m_model_selection_pop_pls_result_get_selected_n_components(res, &n_selected);
        if (n_selected < 0) n_selected = 0;
        if (n_selected > mc) n_selected = mc;
    }
    if (s == N4M_OK && selected_ops_out != NULL) {
        for (int k = 0; k < mc; ++k) selected_ops_out[k] = -1;
        const int32_t* sel = NULL;
        int32_t sel_len = 0;
        if (n4m_model_selection_pop_pls_result_get_selected_operator_indices(
                res, &sel, &sel_len) == N4M_OK && sel != NULL) {
            int copy = (int)(sel_len < n_selected ? sel_len : n_selected);
            for (int k = 0; k < copy; ++k) selected_ops_out[k] = (int)sel[k];
        }
    }
    if (s == N4M_OK && n_selected_out != NULL) {
        *n_selected_out = (int)n_selected;
    }
    if (s == N4M_OK && best_score_out != NULL) {
        double sc = 0.0;
        n4m_model_selection_pop_pls_result_get_best_score(res, &sc);
        *best_score_out = sc;
    }

    n4m_model_selection_pop_pls_result_destroy(res);
    n4m_validation_plan_destroy(plan);
    n4m_operator_bank_destroy(bank);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
    return s;
}

/* ============================================================================
 * AOM-family ensembles (raw-double-pointer surface for JS)
 * ----------------------------------------------------------------------------
 * Two more members of the AOM family beyond AOM-PLS / POP-PLS. Both build their
 * own strict-linear operator/chain bank internally (selected by `profile`:
 * 0 = compact, 1 = wide), run an internal CV over `cv` contiguous balanced folds
 * (we hand them an explicit per-sample fold_ids vector = (i*cv)/n, matching the
 * AOM/POP partition), and return INPUT-SPACE coefficients + a genuine affine
 * intercept — so JS predicts on RAW X via the explicit-intercept path (like
 * AOM-PLS / Ridge). Numerics stay 100% in libn4m.
 * ==========================================================================*/

/* Longest default grid that a role of this family declares, with a margin. */
enum { N4M_WASM_MAX_GRID = 64 };

/* Build the contiguous balanced per-sample fold-id vector (i*k)/n. Caller frees.
 * Returns NULL on OOM. */
static int32_t* n4m_wasm_make_fold_ids(int n, int k) {
    int32_t* ids = (int32_t*)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    if (ids == NULL) return NULL;
    for (int i = 0; i < n; ++i) ids[i] = (int32_t)(((int64_t)i * (int64_t)k) / (int64_t)n);
    return ids;
}

/* AOM Ridge simplex blender (n4m_ensemble_aom_ridge_blender_fit). OOF-blends a
 * set of (strict-linear chain, ridge-λ) candidates and returns the weighted
 * final input-space coefficients (p*q) + intercept (q). `ridge_lambdas` may be
 * NULL to use a default log grid. */
__attribute__((used))
int n4m_wasm_aom_ridge_fit(const double* x, const double* y,
                           int n, int p, int q,
                           int profile, int cv,
                           const double* ridge_lambdas, int n_lambdas,
                           double regularizer,
                           double* coefficients_out, double* intercept_out) {
    if (x == NULL || y == NULL || coefficients_out == NULL || intercept_out == NULL)
        return N4M_ERR_NULL_POINTER;
    if (n < 2 || p < 1 || q < 1) return N4M_ERR_INVALID_ARGUMENT;
    int k = cv; if (k < 2) k = 2; if (k > n) k = n;

    n4m_matrix_view_t xv, yv;
    n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q, N4M_DTYPE_F64);

    n4m_context_t* ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;
    n4m_config_t* cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    const int32_t method = n4m_descriptor_find("aom_ridge_blender");
    set_method_flags(cfg, method, 1, 1);
    int32_t* fold_ids = n4m_wasm_make_fold_ids(n, k);
    if (fold_ids == NULL) {
        n4m_config_destroy(cfg); n4m_context_destroy(ctx);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double grid[N4M_WASM_MAX_GRID];
    const double* lambdas = ridge_lambdas;
    int64_t nl = n_lambdas;
    if (ridge_lambdas == NULL || n_lambdas < 1) {
        s = n4m_method_param_default_double(method, n4m_descriptor_param(method, "ridge_lambdas"),
                                            grid, N4M_WASM_MAX_GRID, &nl);
        if (s != N4M_OK) {
            free(fold_ids); n4m_config_destroy(cfg); n4m_context_destroy(ctx);
            return s;
        }
        lambdas = grid;
    }

    n4m_method_result_t* res = NULL;
    s = n4m_ensemble_aom_ridge_blender_fit(ctx, cfg, &xv, &yv,
                                           (int32_t)profile, (int32_t)k,
                                           fold_ids, (int64_t)n,
                                           lambdas, nl, regularizer, &res);
    free(fold_ids);
    n4m_config_destroy(cfg);
    if (s != N4M_OK || res == NULL) {
        if (res != NULL) n4m_method_result_destroy(res);
        n4m_context_destroy(ctx);
        return s != N4M_OK ? s : N4M_ERR_INVALID_ARGUMENT;
    }
    int ok_c = copy_result_matrix(res, "input_coefficients",
                                  coefficients_out, (size_t)p * (size_t)q);
    int ok_i = copy_result_matrix(res, "intercept", intercept_out, (size_t)q);
    n4m_method_result_destroy(res);
    n4m_context_destroy(ctx);
    return (ok_c && ok_i) ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
}

/* Configurable native AOM chain sweep for one regression head.
 * `heads_mask` is 1 for Ridge or 2 for PLS. The caller supplies the exact
 * strict-linear chain descriptor used by the native sweep. The selected model
 * is returned in raw-input space, together with its chain, model parameter and
 * calibration-CV RMSE. */
__attribute__((used))
int n4m_wasm_aom_chain_fit(const double* x, const double* y,
                           int n, int p, int q, int cv,
                           const int32_t* chain_offsets, int n_chain_offsets,
                           const int32_t* op_kinds, int n_op_kinds,
                           const int32_t* param_offsets, int n_param_offsets,
                           const double* params, int n_params,
                           const double* ridge_lambdas, int n_ridge_lambdas,
                           const int32_t* pls_components, int n_pls_components,
                           int heads_mask, int moment_policy,
                           double* coefficients_out, double* intercept_out,
                           int32_t* selected_chain_out,
                           double* selected_param_out, double* best_score_out) {
    if (x == NULL || y == NULL || chain_offsets == NULL || op_kinds == NULL ||
        param_offsets == NULL || coefficients_out == NULL || intercept_out == NULL)
        return N4M_ERR_NULL_POINTER;
    if (n < 2 || p < 1 || q < 1 || n_chain_offsets < 2 || n_op_kinds < 1 ||
        n_param_offsets != n_op_kinds + 1 || (heads_mask != 1 && heads_mask != 2))
        return N4M_ERR_INVALID_ARGUMENT;
    if (n_params > 0 && params == NULL) return N4M_ERR_NULL_POINTER;
    if (heads_mask == 1 && (ridge_lambdas == NULL || n_ridge_lambdas < 1))
        return N4M_ERR_INVALID_ARGUMENT;
    if (heads_mask == 2 && (pls_components == NULL || n_pls_components < 1))
        return N4M_ERR_INVALID_ARGUMENT;

    int k = cv; if (k < 2) k = 2; if (k > n) k = n;
    n4m_matrix_view_t xv, yv;
    n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q, N4M_DTYPE_F64);

    n4m_context_t* ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;
    n4m_config_t* cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }
    set_method_flags(cfg, n4m_descriptor_find("aom_chain_sweep"), 1, 0);
    if (moment_policy < 0 || moment_policy > 2) {
        n4m_config_destroy(cfg); n4m_context_destroy(ctx);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_config_set_aom_moment_policy(cfg, (n4m_aom_moment_policy_t)moment_policy);

    int32_t* fold_ids = n4m_wasm_make_fold_ids(n, k);
    if (fold_ids == NULL) {
        n4m_config_destroy(cfg); n4m_context_destroy(ctx);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    n4m_method_result_t* res = NULL;
    s = n4m_model_selection_aom_chain_sweep_run(
        ctx, cfg, &xv, &yv, (int32_t)k, fold_ids, (int64_t)n,
        chain_offsets, (int64_t)n_chain_offsets,
        op_kinds, (int64_t)n_op_kinds,
        param_offsets, (int64_t)n_param_offsets,
        params, (int64_t)n_params,
        ridge_lambdas, (int64_t)n_ridge_lambdas,
        pls_components, (int64_t)n_pls_components,
        (int32_t)heads_mask, &res);
    free(fold_ids);
    n4m_config_destroy(cfg);
    if (s != N4M_OK || res == NULL) {
        if (res != NULL) n4m_method_result_destroy(res);
        n4m_context_destroy(ctx);
        return s != N4M_OK ? s : N4M_ERR_INVALID_ARGUMENT;
    }

    int ok_c = copy_result_matrix(res, "input_coefficients",
                                  coefficients_out, (size_t)p * (size_t)q);
    int ok_i = copy_result_matrix(res, "intercept", intercept_out, (size_t)q);
    double scalar = 0.0;
    if (selected_chain_out != NULL &&
        n4m_method_result_get_scalar(res, "selected_chain_id", &scalar) == N4M_OK)
        *selected_chain_out = (int32_t)scalar;
    if (selected_param_out != NULL &&
        n4m_method_result_get_scalar(res, "selected_param", &scalar) == N4M_OK)
        *selected_param_out = scalar;
    if (best_score_out != NULL &&
        n4m_method_result_get_scalar(res, "selected_cv_rmse", &scalar) == N4M_OK)
        *best_score_out = scalar;

    n4m_method_result_destroy(res);
    n4m_context_destroy(ctx);
    return (ok_c && ok_i) ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
}

/* AOM operator PLS score stack with Ridge head
 * (n4m_ensemble_aom_operator_pls_stack_fit). CV-selects (n_components, alpha)
 * over the component grid [1..max_components] and `alphas` (the grids that the
 * method declares when max_components < 1 or alphas is NULL), refits the Ridge
 * head, and folds the stack into input-space coefficients (p*1) + intercept (1).
 * SINGLE-TARGET only (q must be 1). `alphas` may be NULL for a default grid. */
__attribute__((used))
int n4m_wasm_aom_stack_fit(const double* x, const double* y,
                           int n, int p, int q,
                           int profile, int cv, int max_components,
                           const double* alphas, int n_alphas,
                           double std_penalty, double gap_penalty,
                           double* coefficients_out, double* intercept_out) {
    if (x == NULL || y == NULL || coefficients_out == NULL || intercept_out == NULL)
        return N4M_ERR_NULL_POINTER;
    if (n < 2 || p < 1 || q != 1) return N4M_ERR_INVALID_ARGUMENT; /* single-target */
    int k = cv; if (k < 2) k = 2; if (k > n) k = n;
    const int limit = p < n - 1 ? p : n - 1;

    n4m_matrix_view_t xv, yv;
    n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
    n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q, N4M_DTYPE_F64);

    n4m_context_t* ctx = NULL;
    n4m_status_t s = n4m_context_create(&ctx);
    if (s != N4M_OK) return s;
    n4m_config_t* cfg = NULL;
    s = n4m_config_create(&cfg);
    if (s != N4M_OK) { n4m_context_destroy(ctx); return s; }

    int32_t* fold_ids = n4m_wasm_make_fold_ids(n, k);
    /* 1..max_components when it is given, else the grid that the method declares;
     * both cut to what (n, p) allows. */
    const int32_t method = n4m_descriptor_find("aom_operator_pls_stack");
    set_method_flags(cfg, method, 1, 1);
    int32_t* comps = (int32_t*)malloc((size_t)(limit > N4M_WASM_MAX_GRID ? limit : N4M_WASM_MAX_GRID)
                                      * sizeof(int32_t));
    if (fold_ids == NULL || comps == NULL) {
        free(fold_ids); free(comps);
        n4m_config_destroy(cfg); n4m_context_destroy(ctx);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    int64_t mc = 0, declared = 0, na = n_alphas;
    if (max_components > 0) {
        for (; mc < max_components && mc < limit; ++mc) comps[mc] = (int32_t)(mc + 1);
    } else {
        int64_t components[N4M_WASM_MAX_GRID];
        s = n4m_method_param_default_int(method, n4m_descriptor_param(method, "components"),
                                         components, N4M_WASM_MAX_GRID, &declared);
        for (int64_t i = 0; s == N4M_OK && i < declared; ++i) {
            if (components[i] <= limit) comps[mc++] = (int32_t)components[i];
        }
    }
    double grid[N4M_WASM_MAX_GRID];
    const double* al = alphas;
    if (s == N4M_OK && (alphas == NULL || n_alphas < 1)) {
        s = n4m_method_param_default_double(method, n4m_descriptor_param(method, "alphas"),
                                            grid, N4M_WASM_MAX_GRID, &na);
        al = grid;
    }
    if (s != N4M_OK) {
        free(fold_ids); free(comps);
        n4m_config_destroy(cfg); n4m_context_destroy(ctx);
        return s;
    }

    n4m_method_result_t* res = NULL;
    s = n4m_ensemble_aom_operator_pls_stack_fit(ctx, cfg, &xv, &yv,
                                                (int32_t)profile, (int32_t)k,
                                                fold_ids, (int64_t)n,
                                                comps, mc, al, na,
                                                std_penalty, gap_penalty, &res);
    free(fold_ids);
    free(comps);
    n4m_config_destroy(cfg);
    if (s != N4M_OK || res == NULL) {
        if (res != NULL) n4m_method_result_destroy(res);
        n4m_context_destroy(ctx);
        return s != N4M_OK ? s : N4M_ERR_INVALID_ARGUMENT;
    }
    int ok_c = copy_result_matrix(res, "input_coefficients",
                                  coefficients_out, (size_t)p);
    int ok_i = copy_result_matrix(res, "input_intercept", intercept_out, 1);
    n4m_method_result_destroy(res);
    n4m_context_destroy(ctx);
    return (ok_c && ok_i) ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
}

/* ============================================================================
 * Generic preprocessing dispatcher (raw-double-pointer surface for JS)
 * ----------------------------------------------------------------------------
 * One handle wraps any libn4m preprocessing operator. The numerics stay 100%
 * in libn4m; this is only marshalling so the JS shell can fit/transform any
 * operator by id without a hand-written wrapper per operator. All operators in
 * this set are shape-preserving (out is n*p), which keeps the JS side trivial.
 * Stateful operators (MSC) expose their fitted state as plain doubles via
 * get/set_state so a host-owned predict-later artifact can persist it.
 * ==========================================================================*/
/* Operator tokens, the native role behind each one and the names of its positional
 * parameters. Every parameter that the caller leaves out keeps the default of the
 * role, so this surface and the generated role classes give the same transform. */
typedef struct {
    const char* token;
    const char* method_id;
    const char* params[5];
} n4m_wasm_pp_role_t;

static const n4m_wasm_pp_role_t PP_ROLES[] = {
    {"StandardNormalVariate", "preprocessing.scatter.snv", {0}},
    {"SavitzkyGolay", "preprocessing.derivatives.savitzky_golay",
     {"window_length", "polyorder", "deriv", "mode", "cval"}},
    {"Detrend", "preprocessing.baselines.detrend", {"polyorder"}},
    {"GaussianFilter", "preprocessing.smoothing.gaussian", {"sigma"}},
    {"AsLS", "preprocessing.baselines.asls", {"lam", "p", "max_iter", "tol"}},
    {"AirPLS", "preprocessing.baselines.airpls", {"lam", "max_iter", "tol"}},
    {"ArPLS", "preprocessing.baselines.arpls", {"lam", "max_iter", "tol"}},
    {"ModPoly", "preprocessing.baselines.modpoly", {"polyorder", "max_iter", "tol"}},
    {"IModPoly", "preprocessing.baselines.imodpoly", {"polyorder", "max_iter", "tol"}},
    {"SNIP", "preprocessing.baselines.snip", {"max_half_window"}},
    {"RollingBall", "preprocessing.baselines.rolling_ball", {"half_window", "smooth_half_window"}},
    {"IAsLS", "preprocessing.baselines.iasls", {"lam", "p", "polyorder", "max_iter", "tol"}},
    {"BEADS", "preprocessing.baselines.beads", {"lam_0", "lam_1", "lam_2", "max_iter", "tol"}},
    {"ToAbsorbance", "preprocessing.signal_conversion.to_absorbance",
     {"is_percent", "epsilon", "clip_negative"}},
    {"FromAbsorbance", "preprocessing.signal_conversion.from_absorbance", {"is_percent"}},
    {"PercentToFraction", "preprocessing.signal_conversion.percent_to_fraction", {0}},
    {"FractionToPercent", "preprocessing.signal_conversion.fraction_to_percent", {0}},
    {"KubelkaMunk", "preprocessing.signal_conversion.kubelka_munk", {"is_percent", "epsilon"}},
    {"RobustNormalVariate", "preprocessing.scatter.robust_snv", {"with_center", "with_scale", "k"}},
    {"LocalSNV", "preprocessing.scatter.local_snv", {"window", "pad_mode", "constant_value"}},
    {"AreaNormalization", "preprocessing.scatter.area_normalization", {"method"}},
    {"NorrisWilliams", "preprocessing.derivatives.norris_williams",
     {"segment", "gap", "derivative_order", "delta"}},
    {"LogTransform", "preprocessing.scaling.log_transform", {"base", "offset", "min_value"}},
    {"WaveletDenoise", "preprocessing.wavelets.wavelet_denoise",
     {"family", "mode", "level", "threshold_mode", "noise_estimator"}},
    /* Normalize is COLUMN-wise L2 (batch-dependent), not the per-spectrum
     * normalization that a catalog node would want: use the RowL2Normalize role. */
};

struct n4m_wasm_pp_s {
    n4m_context_t* ctx;
    n4m_estimator_t* est;     /* every stateless operator */
    n4m_pp_msc_state_t* msc;  /* MSC only: its state travels as plain doubles */
};

/* Set parameter `name` from a double: an ENUM takes the index of its choice. */
static n4m_status_t set_param(n4m_params_t* params, int32_t method, const char* name, double value) {
    n4m_param_info_v1_t info;
    memset(&info, 0, sizeof info);
    info.struct_size = (uint32_t)sizeof info;
    n4m_status_t s = n4m_method_param_info_v1(method, n4m_descriptor_param(method, name), &info);
    if (s != N4M_OK) return s;
    if (info.type == N4M_METHOD_PARAM_DOUBLE) return n4m_params_set_double(params, name, value);
    if (!(value >= INT32_MIN && value <= INT32_MAX) || value != floor(value))
        return N4M_ERR_INVALID_ARGUMENT;
    if (info.type == N4M_METHOD_PARAM_INT) return n4m_params_set_int(params, name, (int64_t)value);
    if (info.type == N4M_METHOD_PARAM_BOOL) return n4m_params_set_bool(params, name, value != 0.0);
    if (value < 0 || value >= info.n_choices) return N4M_ERR_INVALID_ARGUMENT;
    return n4m_params_set_enum(params, name, info.choices[(int)value]);
}

void n4m_wasm_pp_destroy(void* handle);

/* Create an operator from its catalog `type` token + numeric params.
 * Returns an opaque handle (JS keeps it as an int) or NULL on failure. */
__attribute__((used))
void* n4m_wasm_pp_create(const char* op, const double* params, int n_params) {
    if (op == NULL || n_params < 0 || (n_params > 0 && params == NULL)) return NULL;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)calloc(1, sizeof *w);
    if (w == NULL) return NULL;
    if (strcmp(op, "MSC") == 0) {
        w->msc = n4m_pp_msc_state_new();
        if (w->msc == NULL) { free(w); return NULL; }
        return w;
    }
    n4m_wasm_pp_role_t role = {0};
    if (strcmp(op, "Derivative") == 0) {
        /* [order]: 1 selects the first derivative, 2 and more the second. */
        role.method_id = n_params >= 1 && params[0] >= 2.0
            ? "preprocessing.derivatives.second_derivative"
            : "preprocessing.derivatives.first_derivative";
        n_params = 0;
    }
    for (size_t i = 0; i < sizeof PP_ROLES / sizeof PP_ROLES[0]; ++i) {
        if (strcmp(op, PP_ROLES[i].token) == 0) role = PP_ROLES[i];
    }
    int32_t method = -1;
    n4m_params_t* values = NULL;
    n4m_status_t s = role.method_id ? n4m_method_find(role.method_id, &method)
                                    : N4M_ERR_INVALID_ARGUMENT;
    if (s == N4M_OK) s = n4m_context_create(&w->ctx);
    if (s == N4M_OK) s = n4m_params_create(w->ctx, method, &values);
    for (int i = 0; s == N4M_OK && i < n_params; ++i) {
        s = i < 5 && role.params[i] ? set_param(values, method, role.params[i], params[i])
                                    : N4M_ERR_INVALID_ARGUMENT;
    }
    /* This surface keeps no fitted state for LogTransform, so its data-dependent
     * offset stays off here; the LogTransform role offers it. */
    if (s == N4M_OK && strcmp(op, "LogTransform") == 0)
        s = n4m_params_set_bool(values, "auto_offset", 0);
    if (s == N4M_OK) s = n4m_estimator_create(w->ctx, role.method_id, values, &w->est);
    n4m_params_destroy(values);
    if (s != N4M_OK) { n4m_wasm_pp_destroy(w); return NULL; }
    return w;
}

/* Fit a stateful operator on training data (no-op for stateless operators). */
__attribute__((used))
int n4m_wasm_pp_fit(void* handle, const double* X, int n, int p) {
    if (handle == NULL || X == NULL) return N4M_ERR_NULL_POINTER;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)handle;
    return w->msc != NULL ? n4m_pp_msc_state_fit(w->msc, X, n, p) : N4M_OK;
}

/* Transform X (n*p, row-major) into out (n*p). Shape-preserving. */
__attribute__((used))
int n4m_wasm_pp_transform(void* handle, const double* X, int n, int p,
                          double* out) {
    if (handle == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 0 || p < 0) return N4M_ERR_INVALID_ARGUMENT;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)handle;
    if (w->msc != NULL) return n4m_pp_msc_state_apply(w->msc, X, n, p, out);
    if (n == 0 || p == 0) return N4M_OK;
    n4m_matrix_view_t xv, ov;
    n4m_status_t s = n4m_matrix_view_init_rowmajor(&xv, (void*)X, n, p, N4M_DTYPE_F64);
    if (s == N4M_OK) s = n4m_matrix_view_init_rowmajor(&ov, out, n, p, N4M_DTYPE_F64);
    /* Stateless operators: the fit only binds the number of columns. */
    n4m_fit_inputs_v1_t inputs;
    memset(&inputs, 0, sizeof inputs);
    inputs.struct_size = (uint32_t)sizeof inputs;
    inputs.X = &xv;
    if (s == N4M_OK) s = n4m_estimator_fit(w->ctx, w->est, &inputs);
    return s == N4M_OK ? n4m_estimator_transform(w->ctx, w->est, &xv, &ov) : s;
}

/* Length (in doubles) of the serializable fitted state (0 for stateless ops). */
__attribute__((used))
int n4m_wasm_pp_state_len(void* handle) {
    if (handle == NULL) return 0;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)handle;
    if (w->msc != NULL) {
        return (int)n4m_pp_msc_state_n_features(w->msc);
    }
    return 0;
}

/* Copy the fitted state into out (length == n4m_wasm_pp_state_len). */
__attribute__((used))
int n4m_wasm_pp_get_state(void* handle, double* out) {
    if (handle == NULL || out == NULL) return N4M_ERR_NULL_POINTER;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)handle;
    if (w->msc != NULL) {
        const n4m_pp_msc_state_t* st = w->msc;
        return n4m_pp_msc_state_get_reference(st, out,
                                              n4m_pp_msc_state_n_features(st));
    }
    return N4M_OK; /* stateless: nothing to copy */
}

/* Restore a fitted state from serialized doubles (predict-later). */
__attribute__((used))
int n4m_wasm_pp_set_state(void* handle, const double* state, int len) {
    if (handle == NULL) return N4M_ERR_NULL_POINTER;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)handle;
    if (w->msc != NULL) {
        return n4m_pp_msc_state_set_reference(w->msc,
                                              state, len);
    }
    return N4M_OK; /* stateless: nothing to restore */
}

/* Destroy an operator handle created by n4m_wasm_pp_create. */
__attribute__((used))
void n4m_wasm_pp_destroy(void* handle) {
    if (handle == NULL) return;
    struct n4m_wasm_pp_s* w = (struct n4m_wasm_pp_s*)handle;
    if (w->msc != NULL) n4m_pp_msc_state_free(w->msc);
    if (w->est != NULL) n4m_estimator_destroy(w->est);
    if (w->ctx != NULL) n4m_context_destroy(w->ctx);
    free(w);
}

/* ============================================================================
 * Splitters (raw-double-pointer surface for JS)
 * ----------------------------------------------------------------------------
 * Compute a single train/test split over the n rows and fill out_test_mask[n]
 * with 1 (test) / 0 (train). The numerics stay 100% in libn4m (the n4m_split_*
 * splitters); this is only marshalling + mask conversion.
 *
 *   kind 0 = KennardStone   (X only)        — n4m_split_kennard_stone_*
 *   kind 1 = SPXY           (X and Y)       — n4m_split_spxy_*
 *   kind 2 = KMeans         (X; seed,p0=max_iter) — n4m_split_kmeans_*
 *   kind 3 = KBinsStratified(Y; seed,p0=n_bins,p1=strategy) — n4m_split_kbins_*
 *
 * test_size is a fraction in (0, 1). `seed` is used by the stochastic splitters
 * (KMeans, KBins); KS/SPXY are deterministic and ignore it. p0/p1 are generic
 * extra integer params (see per-kind notes). y may be NULL for kinds that do not
 * use it (KS, KMeans); SPXY and KBins require it. Returns 0 on success, a
 * N4M_ERR_* otherwise; on failure out_test_mask is left untouched.
 * ==========================================================================*/
static n4m_status_t n4m_wasm_run_split_result(int kind, double test_size, unsigned int seed,
                                              int p0, int p1,
                                              const double* x, const double* y,
                                              int n, int p, int q,
                                              n4m_split_result_t* out_res) {
    if (out_res == NULL) return N4M_ERR_NULL_POINTER;
    /* KBins (3) and SystematicCircular (5) split on Y only — they need no X. */
    if (x == NULL && kind != 3 && kind != 5) return N4M_ERR_NULL_POINTER;
    if ((kind == 1 || kind == 3 || kind == 5) && y == NULL) return N4M_ERR_NULL_POINTER;
    if (n < 2 || (x != NULL && p < 1)) return N4M_ERR_INVALID_ARGUMENT;
    if (!(test_size > 0.0 && test_size < 1.0)) return N4M_ERR_INVALID_ARGUMENT;

    n4m_matrix_view_t xv, yv;
    if (x != NULL) n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
    if (y != NULL) n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q < 1 ? 1 : q, N4M_DTYPE_F64);

    *out_res = (n4m_split_result_t){0};
    n4m_status_t s = N4M_ERR_NOT_IMPLEMENTED;
    switch (kind) {
        case 0: { /* KennardStone */
            n4m_split_kennard_stone_handle_t* h = NULL;
            s = n4m_model_selection_kennard_stone_create(&h, test_size);
            if (s == N4M_OK) s = n4m_model_selection_kennard_stone_split(h, xv, out_res);
            n4m_model_selection_kennard_stone_destroy(h);
            break;
        }
        case 1: { /* SPXY (joint X-Y) */
            n4m_split_spxy_handle_t* h = NULL;
            s = n4m_model_selection_spxy_create(&h, test_size);
            if (s == N4M_OK) s = n4m_model_selection_spxy_split(h, xv, yv, out_res);
            n4m_model_selection_spxy_destroy(h);
            break;
        }
        case 2: { /* KMeans (k-means++) — p0 = max_iter */
            int max_iter = p0 > 0 ? p0 : 100;
            n4m_split_kmeans_handle_t* h = NULL;
            s = n4m_model_selection_kmeans_create(&h, test_size, (uint64_t)seed, max_iter);
            if (s == N4M_OK) s = n4m_model_selection_kmeans_split(h, xv, out_res);
            n4m_model_selection_kmeans_destroy(h);
            break;
        }
        case 3: { /* KBinsStratified (Y) — p0 = n_bins, p1 = strategy */
            int n_bins = p0 > 1 ? p0 : 5;
            int strategy = p1; /* 0 uniform, 1 quantile */
            n4m_split_kbins_stratified_handle_t* h = NULL;
            s = n4m_model_selection_kbins_stratified_create(&h, test_size, (uint64_t)seed,
                                                  n_bins, strategy);
            if (s == N4M_OK) s = n4m_model_selection_kbins_stratified_split(h, yv, out_res);
            n4m_model_selection_kbins_stratified_destroy(h);
            break;
        }
        case 4: { /* SPlit / data twinning (X-based, deterministic) */
            n4m_split_split_splitter_handle_t* h = NULL;
            s = n4m_model_selection_data_twinning_create(&h, test_size, (uint64_t)seed);
            if (s == N4M_OK) s = n4m_model_selection_data_twinning_split(h, xv, out_res);
            n4m_model_selection_data_twinning_destroy(h);
            break;
        }
        case 5: { /* SystematicCircular (Y-based) */
            n4m_split_systematic_circular_handle_t* h = NULL;
            s = n4m_model_selection_systematic_circular_create(&h, test_size, (uint64_t)seed);
            if (s == N4M_OK) s = n4m_model_selection_systematic_circular_split(h, yv, out_res);
            n4m_model_selection_systematic_circular_destroy(h);
            break;
        }
        default:
            return N4M_ERR_INVALID_ARGUMENT;
    }
    return s;
}

__attribute__((used))
int n4m_wasm_split(int kind, double test_size, unsigned int seed,
                   int p0, int p1,
                   const double* x, const double* y,
                   int n, int p, int q,
                   int* out_test_mask) {
    if (out_test_mask == NULL) return N4M_ERR_NULL_POINTER;

    n4m_split_result_t res = {0};
    n4m_status_t s = n4m_wasm_run_split_result(kind, test_size, seed, p0, p1,
                                               x, y, n, p, q, &res);
    if (s != N4M_OK) { n4m_split_result_destroy(&res); return s; }

    /* Fill the mask: default train (0), mark test rows (1). */
    for (int i = 0; i < n; ++i) out_test_mask[i] = 0;
    if (res.test_idx != NULL) {
        for (int64_t t = 0; t < res.n_test; ++t) {
            int64_t row = res.test_idx[t];
            if (row >= 0 && row < (int64_t)n) out_test_mask[(int)row] = 1;
        }
    }
    n4m_split_result_destroy(&res);
    return N4M_OK;
}

__attribute__((used))
int n4m_wasm_split_indices(int kind, double test_size, unsigned int seed,
                           int p0, int p1,
                           const double* x, const double* y,
                           int n, int p, int q,
                           int* out_train_idx, int* out_n_train,
                           int* out_test_idx, int* out_n_test) {
    if (out_train_idx == NULL || out_n_train == NULL ||
        out_test_idx == NULL || out_n_test == NULL) {
        return N4M_ERR_NULL_POINTER;
    }

    n4m_split_result_t res = {0};
    n4m_status_t s = n4m_wasm_run_split_result(kind, test_size, seed, p0, p1,
                                               x, y, n, p, q, &res);
    if (s != N4M_OK) { n4m_split_result_destroy(&res); return s; }

    *out_n_train = (int)res.n_train;
    *out_n_test = (int)res.n_test;
    for (int64_t i = 0; i < res.n_train; ++i) out_train_idx[i] = (int)res.train_idx[i];
    for (int64_t i = 0; i < res.n_test; ++i) out_test_idx[i] = (int)res.test_idx[i];

    n4m_split_result_destroy(&res);
    return N4M_OK;
}

/* ABI-2.11 splitter façade. The JS layer supplies a 48-byte native spec and
 * n-sized output buffers; this helper only marshals matrix views and copies
 * the native ordered int64 indices into WASM32-safe int32 buffers. */
_Static_assert(sizeof(n4m_splitter_spec_t) == 48,
               "JS splitter spec layout must stay 48 bytes on WASM32");
__attribute__((used))
int n4m_wasm_splitter_indices(const n4m_splitter_spec_t* spec,
                             const double* x, const double* y,
                             int n, int p, int q,
                             const int64_t* groups, int fold_index,
                             int* train_idx, int* n_train,
                             int* test_idx, int* n_test) {
    if (spec == NULL || n < 1 || p < 0 || q < 0 ||
        train_idx == NULL || n_train == NULL ||
        test_idx == NULL || n_test == NULL) return N4M_ERR_INVALID_ARGUMENT;
    n4m_matrix_view_t xv = {0}, yv = {0};
    const n4m_matrix_view_t *xp = NULL, *yp = NULL;
    n4m_status_t status = N4M_OK;
    if (x != NULL) {
        status = n4m_matrix_view_init_rowmajor(&xv, (void*)x, n, p, N4M_DTYPE_F64);
        if (status != N4M_OK) return status;
        xp = &xv;
    }
    if (y != NULL) {
        status = n4m_matrix_view_init_rowmajor(&yv, (void*)y, n, q, N4M_DTYPE_F64);
        if (status != N4M_OK) return status;
        yp = &yv;
    }
    n4m_split_result_t result = {0};
    status = n4m_splitter_run(spec, xp, yp, groups, groups == NULL ? 0 : n,
                              fold_index, &result);
    if (status != N4M_OK) {
        n4m_split_result_destroy(&result);
        return status;
    }
    if (result.n_train < 0 || result.n_test < 0 ||
        result.n_train > n || result.n_test > n ||
        result.n_train + result.n_test != n) {
        n4m_split_result_destroy(&result);
        return N4M_ERR_INTERNAL;
    }
    for (int64_t i = 0; i < result.n_train; ++i) {
        if (result.train_idx[i] < 0 || result.train_idx[i] >= n) {
            n4m_split_result_destroy(&result);
            return N4M_ERR_INTERNAL;
        }
    }
    for (int64_t i = 0; i < result.n_test; ++i) {
        if (result.test_idx[i] < 0 || result.test_idx[i] >= n) {
            n4m_split_result_destroy(&result);
            return N4M_ERR_INTERNAL;
        }
    }
    *n_train = (int)result.n_train;
    *n_test = (int)result.n_test;
    for (int i = 0; i < *n_train; ++i) train_idx[i] = (int)result.train_idx[i];
    for (int i = 0; i < *n_test; ++i) test_idx[i] = (int)result.test_idx[i];
    n4m_split_result_destroy(&result);
    return N4M_OK;
}

/* ABI-2.11 train-only augmentation facade: data and RNG stay in C++. */
__attribute__((used))
int n4m_wasm_augmentation_apply(int kind, const double* params, int n_params,
                                unsigned int seed_lo, unsigned int seed_hi,
                                const double* x, int n, int p, double* out) {
    if (x == NULL || out == NULL || n < 1 || p < 1)
        return N4M_ERR_INVALID_ARGUMENT;
    n4m_matrix_view_t xv = {0}, ov = {0};
    n4m_status_t status = n4m_matrix_view_init_rowmajor(
        &xv, (void*)x, n, p, N4M_DTYPE_F64);
    if (status != N4M_OK) return status;
    status = n4m_matrix_view_init_rowmajor(&ov, out, n, p, N4M_DTYPE_F64);
    if (status != N4M_OK) return status;
    const uint64_t seed = ((uint64_t)seed_hi << 32) | (uint64_t)seed_lo;
    return n4m_augmentation_run(kind, params, n_params, seed, xv, ov);
}
