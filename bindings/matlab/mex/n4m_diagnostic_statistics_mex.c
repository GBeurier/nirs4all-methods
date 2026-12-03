/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include <stdio.h>
#include <math.h>
#include <string.h>

#include "mex.h"
#include "n4m/component_analysis.h"
#include "n4m/mixed_effects.h"
#include "n4m/fanova.h"
#include "n4m/explain.h"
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

static mwSize cluster_count(const mxArray* value) {
    if (!mxIsDouble(value) || mxIsComplex(value) || mxIsSparse(value) ||
        mxGetNumberOfElements(value) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a scalar cluster count");
    const double n = mxGetScalar(value);
    if (!(n >= 0 && n <= INT32_MAX) || n != (double)(mwSize)n)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a nonnegative integer cluster count");
    return (mwSize)n;
}

static mxArray* cluster_overlap(const mxArray* const inputs[]) {
    const mwSize size = mxGetNumberOfElements(inputs[0]);
    if (!mxIsInt64(inputs[0]) || !mxIsInt64(inputs[1]) || !is_vector(inputs[0]) ||
        !is_vector(inputs[1]) || mxGetNumberOfElements(inputs[1]) != size)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected equal-length int64 vectors");
    const mwSize n_a = cluster_count(inputs[2]), n_b = cluster_count(inputs[3]);
    const uint64_t cells = (uint64_t)n_a * (uint64_t)n_b;
    if (cells > 100000000)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Cluster overlap exceeds the native limit of 100 million cells");
    int64_t* a = copy_labels(inputs[0], (size_t)size);
    int64_t* b = copy_labels(inputs[1], (size_t)size);
    double* scores = (double*)mxCalloc(cells ? (size_t)cells : 1, sizeof(*scores));
    int64_t* counts = (int64_t*)mxCalloc(cells ? (size_t)cells : 1, sizeof(*counts));
    int64_t* sizes_a = (int64_t*)mxCalloc(n_a ? (size_t)n_a : 1, sizeof(*sizes_a));
    int64_t* sizes_b = (int64_t*)mxCalloc(n_b ? (size_t)n_b : 1, sizeof(*sizes_b));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_cluster_jaccard_matrix(ctx, a, b, (int64_t)size, n_a, n_b, scores, counts, sizes_a, sizes_b);
    finish(ctx, status);
    mxFree(a);
    mxFree(b);

    mxArray* jac = mxCreateDoubleMatrix(n_a, n_b, mxREAL);
    mxArray* inter = mxCreateNumericMatrix(n_a, n_b, mxINT64_CLASS, mxREAL);
    mxArray* margins_a = mxCreateNumericMatrix(n_a, 1, mxINT64_CLASS, mxREAL);
    mxArray* margins_b = mxCreateNumericMatrix(n_b, 1, mxINT64_CLASS, mxREAL);
    double* jac_data = mxGetPr(jac);
    int64_t* inter_data = (int64_t*)mxGetData(inter);
    for (mwSize j = 0; j < n_b; ++j) {
        for (mwSize i = 0; i < n_a; ++i) {
            jac_data[i + (size_t)n_a * j] = scores[(size_t)i * n_b + j];
            inter_data[i + (size_t)n_a * j] = counts[(size_t)i * n_b + j];
        }
    }
    if (n_a) memcpy(mxGetData(margins_a), sizes_a, (size_t)n_a * sizeof(*sizes_a));
    if (n_b) memcpy(mxGetData(margins_b), sizes_b, (size_t)n_b * sizeof(*sizes_b));
    mxFree(scores);
    mxFree(counts);
    mxFree(sizes_a);
    mxFree(sizes_b);

    const char* names[] = {"jaccard", "intersections", "sizes_a", "sizes_b"};
    mxArray* result = mxCreateStructMatrix(1, 1, 4, names);
    mxSetFieldByNumber(result, 0, 0, jac);
    mxSetFieldByNumber(result, 0, 1, inter);
    mxSetFieldByNumber(result, 0, 2, margins_a);
    mxSetFieldByNumber(result, 0, 3, margins_b);
    return result;
}

static mxArray* linear_assignment(const mxArray* cost, const mxArray* maximize) {
    if (!mxIsDouble(cost) || mxIsComplex(cost) || mxIsSparse(cost) ||
        mxGetNumberOfDimensions(cost) != 2 || !mxIsLogicalScalar(maximize))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full real cost matrix and a logical flag");
    const mwSize rows = mxGetM(cost), cols = mxGetN(cost), count = rows < cols ? rows : cols;
    n4m_matrix_view_t view = {mxGetPr(cost), (int64_t)rows, (int64_t)cols, 1,
                              rows ? (int64_t)rows : 1, N4M_DTYPE_F64, 0};
    int64_t* row_indices = (int64_t*)mxCalloc(count ? (size_t)count : 1, sizeof(*row_indices));
    int64_t* col_indices = (int64_t*)mxCalloc(count ? (size_t)count : 1, sizeof(*col_indices));
    int64_t assigned = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_linear_sum_assignment(ctx, &view, mxIsLogicalScalarTrue(maximize),
                                           row_indices, col_indices, &assigned);
    finish(ctx, status);

    mxArray* rows_out = mxCreateNumericMatrix((mwSize)assigned, 1, mxINT64_CLASS, mxREAL);
    mxArray* cols_out = mxCreateNumericMatrix((mwSize)assigned, 1, mxINT64_CLASS, mxREAL);
    int64_t* rows_data = (int64_t*)mxGetData(rows_out);
    int64_t* cols_data = (int64_t*)mxGetData(cols_out);
    for (int64_t i = 0; i < assigned; ++i) {
        rows_data[i] = row_indices[i] + 1;
        cols_data[i] = col_indices[i] + 1;
    }
    mxFree(row_indices);
    mxFree(col_indices);
    const char* names[] = {"rows", "columns"};
    mxArray* result = mxCreateStructMatrix(1, 1, 2, names);
    mxSetFieldByNumber(result, 0, 0, rows_out);
    mxSetFieldByNumber(result, 0, 1, cols_out);
    return result;
}

static mxArray* group_means(const mxArray* x, const mxArray* group_codes, const mxArray* count) {
    const mwSize rows = mxGetM(x), cols = mxGetN(x), n = cluster_count(count);
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) || mxGetNumberOfDimensions(x) != 2 ||
        !mxIsInt64(group_codes) || !is_vector(group_codes) || mxGetNumberOfElements(group_codes) != rows ||
        n < 1 || n > rows)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full real matrix and one code per row");
    n4m_matrix_view_t view = {mxGetPr(x), (int64_t)rows, (int64_t)cols, 1,
                              (int64_t)rows, N4M_DTYPE_F64, 0};
    int64_t* groups = copy_labels(group_codes, (size_t)rows);
    double* means = (double*)mxCalloc(cols ? (size_t)n * cols : 1, sizeof(*means));
    mxArray* count_vector = mxCreateNumericMatrix(n, 1, mxINT64_CLASS, mxREAL);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_group_means(ctx, &view, groups, n, means, (int64_t*)mxGetData(count_vector));
    finish(ctx, status);
    mxFree(groups);
    mxArray* mean_matrix = mxCreateDoubleMatrix(n, cols, mxREAL);
    double* mean_data = mxGetPr(mean_matrix);
    for (mwSize j = 0; j < cols; ++j)
        for (mwSize i = 0; i < n; ++i)
            mean_data[i + (size_t)n * j] = means[(size_t)i * cols + j];
    mxFree(means);
    const char* names[] = {"means", "counts"};
    mxArray* result = mxCreateStructMatrix(1, 1, 2, names);
    mxSetFieldByNumber(result, 0, 0, mean_matrix);
    mxSetFieldByNumber(result, 0, 1, count_vector);
    return result;
}

static mxArray* regression_scores(const mxArray* actual, const mxArray* forecast) {
    const mwSize n = mxGetNumberOfElements(actual);
    if (!mxIsDouble(actual) || !mxIsDouble(forecast) || !is_vector(actual) ||
        !is_vector(forecast) || n == 0 || mxGetNumberOfElements(forecast) != n)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected paired nonempty numeric vectors");
    mxArray* result = mxCreateDoubleMatrix(1, 4, mxREAL);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_regression_scores(ctx, mxGetPr(actual), mxGetPr(forecast), n, mxGetPr(result));
    finish(ctx, status);
    return result;
}

static mxArray* correlation_test(const mxArray* const inputs[]) {
    const mxArray *x = inputs[0], *y = inputs[1], *method = inputs[2],
                  *draws = inputs[3], *seed = inputs[4];
    const mwSize n = mxGetNumberOfElements(x);
    if (!mxIsDouble(x) || !mxIsDouble(y) || !is_vector(x) || !is_vector(y) ||
        n < 2 || mxGetNumberOfElements(y) != n ||
        !mxIsInt32(method) || !is_vector(method) || mxGetNumberOfElements(method) != 1 ||
        !mxIsInt32(draws) || !is_vector(draws) || mxGetNumberOfElements(draws) != 1 ||
        !mxIsUint64(seed) || !is_vector(seed) || mxGetNumberOfElements(seed) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected paired vectors, method, draws and uint64 seed");
    uint64_t rng_seed;
    memcpy(&rng_seed, mxGetData(seed), sizeof(rng_seed));
    mxArray* result = mxCreateDoubleMatrix(1, 7, mxREAL);
    double* values = mxGetPr(result);
    int64_t counts[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_correlation_test(ctx, mxGetPr(x), mxGetPr(y), n,
                                           (int32_t)mxGetScalar(method), (int32_t)mxGetScalar(draws),
                                           rng_seed, values, counts);
    finish(ctx, status);
    values[5] = (double)counts[0];
    values[6] = (double)counts[1];
    return result;
}

static mxArray* factor_association_exact(const mxArray* const inputs[]) {
    const mxArray *codes = inputs[0], *target = inputs[1], *categorical = inputs[2],
                  *maximum = inputs[3];
    const mwSize n = mxGetNumberOfElements(codes);
    if (!mxIsInt64(codes) || !is_vector(codes) || !mxIsDouble(target) || !is_vector(target) ||
        mxGetNumberOfElements(target) != n || !mxIsLogicalScalar(categorical) ||
        !mxIsInt32(maximum) || !is_vector(maximum) || mxGetNumberOfElements(maximum) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected paired codes and targets, a logical flag and an integer limit");
    int64_t* groups = copy_labels(codes, (size_t)n);
    mxArray* result = mxCreateDoubleMatrix(1, 4, mxREAL);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_factor_association_exact(ctx, groups, mxGetPr(target), (int64_t)n,
                                                     mxIsLogicalScalarTrue(categorical),
                                                     (int32_t)mxGetScalar(maximum), mxGetPr(result));
    mxFree(groups);
    finish(ctx, status);
    return result;
}

static mxArray* normalize_loss(const mxArray* values, const mxArray* baselines) {
    const mwSize n = mxGetNumberOfElements(values);
    if (!mxIsDouble(values) || !is_vector(values) || !mxIsDouble(baselines) ||
        !is_vector(baselines) || n == 0 || mxGetNumberOfElements(baselines) != n)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected paired nonempty loss vectors");
    mxArray* result = mxCreateDoubleMatrix(mxGetM(values), mxGetN(values), mxREAL);
    const n4m_status_t status = n4m_component_normalize_loss_v1(
        mxGetPr(values), mxGetPr(baselines), (int64_t)n, mxGetPr(result));
    if (status != N4M_OK) {
        mxDestroyArray(result);
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "%s", n4m_status_to_string(status));
    }
    return result;
}

static mxArray* energy_distance(const mxArray* const inputs[]) {
    const mxArray *x = inputs[0], *groups = inputs[1], *group_count = inputs[2],
                  *draws = inputs[3], *seed = inputs[4];
    const mwSize rows = mxGetM(x), cols = mxGetN(x), n = cluster_count(group_count);
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) || mxGetNumberOfDimensions(x) != 2 ||
        !mxIsInt64(groups) || !is_vector(groups) || mxGetNumberOfElements(groups) != rows ||
        n < 2 || n > rows || (uint64_t)n * n > 10000000 ||
        !mxIsInt32(draws) || !is_vector(draws) || mxGetNumberOfElements(draws) != 1 ||
        !mxIsUint64(seed) || !is_vector(seed) || mxGetNumberOfElements(seed) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full real matrix, one code per row, group count, draws and uint64 seed");
    const n4m_matrix_view_t view = {mxGetPr(x), (int64_t)rows, (int64_t)cols, 1,
                                    (int64_t)rows, N4M_DTYPE_F64, 0};
    uint64_t rng_seed;
    memcpy(&rng_seed, mxGetData(seed), sizeof(rng_seed));
    int64_t* codes = copy_labels(groups, (size_t)rows);
    /* The three symmetric row-major outputs have the same ordering in MATLAB. */
    mxArray* energy = mxCreateDoubleMatrix(n, n, mxREAL);
    mxArray* bounds = mxCreateDoubleMatrix(n, n, mxREAL);
    mxArray* distances = mxCreateDoubleMatrix(n, n, mxREAL);
    double summary[5];
    int64_t counts[3];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_energy_distance(ctx, &view, codes, (int32_t)n, (int32_t)mxGetScalar(draws),
                                            rng_seed, mxGetPr(energy), mxGetPr(bounds), mxGetPr(distances),
                                            summary, counts);
    mxFree(codes);
    if (status != N4M_OK) {
        mxDestroyArray(energy);
        mxDestroyArray(bounds);
        mxDestroyArray(distances);
    }
    finish(ctx, status);

    const char* names[] = {"energy", "energy_bounds", "mean_distances", "statistic",
                           "statistic_bound", "log10_permutation_bound", "p_value",
                           "conservative_p_value", "exceedances", "permutations_executed",
                           "undecidable"};
    mxArray* result = mxCreateStructMatrix(1, 1, 11, names);
    mxSetFieldByNumber(result, 0, 0, energy);
    mxSetFieldByNumber(result, 0, 1, bounds);
    mxSetFieldByNumber(result, 0, 2, distances);
    for (int i = 0; i < 5; ++i) mxSetFieldByNumber(result, 0, 3 + i, mxCreateDoubleScalar(summary[i]));
    for (int i = 0; i < 3; ++i) mxSetFieldByNumber(result, 0, 8 + i, mxCreateDoubleScalar((double)counts[i]));
    return result;
}

static mxArray* linear_shap(const mxArray* const inputs[]) {
    const mxArray *x = inputs[0], *coef = inputs[1], *reference = inputs[2],
                  *intercept = inputs[3], *groups = inputs[4];
    const mwSize rows = mxGetM(x), features = mxGetN(x), outputs = mxGetN(coef);
    const mwSize count = cluster_count(inputs[5]);
    const int with_intercept = !mxIsEmpty(intercept), with_groups = !mxIsEmpty(groups);
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) || mxGetNumberOfDimensions(x) != 2 ||
        !mxIsDouble(coef) || mxIsComplex(coef) || mxIsSparse(coef) || mxGetNumberOfDimensions(coef) != 2 ||
        rows == 0 || features == 0 || outputs == 0 || mxGetM(coef) != features ||
        !mxIsDouble(reference) || !is_vector(reference) || mxGetNumberOfElements(reference) != features ||
        (with_intercept && (!mxIsDouble(intercept) || !is_vector(intercept) ||
                           mxGetNumberOfElements(intercept) != outputs)) ||
        count < 1 || count > features ||
        (with_groups ? (!mxIsInt64(groups) || !is_vector(groups) ||
                        mxGetNumberOfElements(groups) != features) : count != features))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible linear SHAP inputs");
    const uint64_t max_cells = SIZE_MAX / sizeof(double);
    if ((uint64_t)rows > max_cells / (uint64_t)outputs / (uint64_t)count)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Linear SHAP attribution dimensions overflow");
    const int64_t n_predictions = (int64_t)rows * outputs;
    const int64_t n_attributions = n_predictions * count;
    int64_t* codes = with_groups ? copy_labels(groups, (size_t)features) : NULL;
    const n4m_matrix_view_t x_view = {mxGetPr(x), rows, features, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t coef_view = {mxGetPr(coef), features, outputs, 1, features, N4M_DTYPE_F64, 0};

    const mwSize dims[] = {outputs, count, rows};
    mxArray* attributions = mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL);
    mxArray* expected = mxCreateDoubleMatrix(outputs, rows, mxREAL);
    mxArray* predictions = mxCreateDoubleMatrix(outputs, rows, mxREAL);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_explain_linear_v1(ctx, &x_view, &coef_view,
                                      with_intercept ? mxGetPr(intercept) : NULL, mxGetPr(reference),
                                      codes, count, mxGetPr(attributions), n_attributions,
                                      mxGetPr(expected), n_predictions, mxGetPr(predictions), n_predictions);
    mxFree(codes);
    if (status != N4M_OK) {
        mxDestroyArray(attributions);
        mxDestroyArray(expected);
        mxDestroyArray(predictions);
    }
    finish(ctx, status);
    const char* names[] = {"attributions", "expected", "predictions"};
    mxArray* result = mxCreateStructMatrix(1, 1, 3, names);
    mxSetFieldByNumber(result, 0, 0, attributions);
    mxSetFieldByNumber(result, 0, 1, expected);
    mxSetFieldByNumber(result, 0, 2, predictions);
    return result;
}

static mxArray* pca_monitor(const mxArray* const inputs[]) {
    const mxArray *reference = inputs[0], *monitored = inputs[1], *alpha = inputs[4];
    const mwSize nr = mxGetM(reference), nm = mxGetM(monitored), p = mxGetN(reference);
    const mwSize k = cluster_count(inputs[2]), n_folds = cluster_count(inputs[3]);
    if (!mxIsDouble(reference) || mxIsComplex(reference) || mxIsSparse(reference) ||
        mxGetNumberOfDimensions(reference) != 2 ||
        !mxIsDouble(monitored) || mxIsComplex(monitored) || mxIsSparse(monitored) ||
        mxGetNumberOfDimensions(monitored) != 2 || mxGetN(monitored) != p ||
        nr < 3 || nm < 1 || k < 1 || k > p ||
        !mxIsDouble(alpha) || !is_vector(alpha) || mxGetNumberOfElements(alpha) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible PCA monitoring inputs");
    const n4m_matrix_view_t ref = {mxGetPr(reference), nr, p, 1, nr, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t mon = {mxGetPr(monitored), nm, p, 1, nm, N4M_DTYPE_F64, 0};
    const mwSize sizes[] = {k, nr, nr, nm, nm};
    mxArray* outputs[5];
    for (int i = 0; i < 5; ++i) outputs[i] = mxCreateDoubleMatrix(sizes[i], 1, mxREAL);
    mxArray* summary = mxCreateDoubleMatrix(1, 13, mxREAL);
    int32_t effective = 0;
    int64_t counts[6];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_pca_monitor(ctx, &ref, &mon, (int32_t)k, (int32_t)n_folds, mxGetScalar(alpha),
            mxGetPr(outputs[0]), mxGetPr(outputs[1]), mxGetPr(outputs[2]), mxGetPr(outputs[3]),
            mxGetPr(outputs[4]), &effective, counts, mxGetPr(summary));
    if (status != N4M_OK) {
        for (int i = 0; i < 5; ++i) mxDestroyArray(outputs[i]);
        mxDestroyArray(summary);
    }
    finish(ctx, status);
    const char* names[] = {"eigenvalues", "reference_t2", "reference_q", "monitored_t2",
                           "monitored_q", "effective_components", "above_counts",
                           "undetermined_counts", "summary"};
    mxArray* result = mxCreateStructMatrix(1, 1, 9, names);
    for (int i = 0; i < 5; ++i) mxSetFieldByNumber(result, 0, i, outputs[i]);
    mxSetFieldByNumber(result, 0, 5, mxCreateDoubleScalar(effective));
    for (int i = 0; i < 2; ++i) {
        mxArray* count = mxCreateNumericMatrix(3, 1, mxINT64_CLASS, mxREAL);
        memcpy(mxGetData(count), counts + 3 * i, 3 * sizeof(int64_t));
        mxSetFieldByNumber(result, 0, 6 + i, count);
    }
    mxSetFieldByNumber(result, 0, 8, summary);
    return result;
}

static mxArray* permdisp(const mxArray* const inputs[]) {
    const mxArray *x = inputs[0], *groups = inputs[1], *draws = inputs[2], *seed = inputs[3];
    const mwSize rows = mxGetM(x), cols = mxGetN(x);
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) || mxGetNumberOfDimensions(x) != 2 ||
        !mxIsInt64(groups) || !is_vector(groups) || mxGetNumberOfElements(groups) != rows || rows < 2 ||
        !mxIsInt32(draws) || !is_vector(draws) || mxGetNumberOfElements(draws) != 1 ||
        !mxIsUint64(seed) || !is_vector(seed) || mxGetNumberOfElements(seed) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full real matrix, one group per row, draws and uint64 seed");
    const n4m_matrix_view_t view = {mxGetPr(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    uint64_t rng_seed;
    memcpy(&rng_seed, mxGetData(seed), sizeof(rng_seed));
    int64_t* codes = copy_labels(groups, (size_t)rows);
    double* means = (double*)mxCalloc((size_t)rows, sizeof(*means));
    mxArray* distances = mxCreateDoubleMatrix(rows, 1, mxREAL);
    double summary[8];
    int64_t counts[2];
    int32_t exponent = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_permdisp(ctx, &view, codes, (int32_t)mxGetScalar(draws), rng_seed,
                                    mxGetPr(distances), means, summary, counts, &exponent);
    mxFree(codes);
    if (status != N4M_OK) {
        mxFree(means);
        mxDestroyArray(distances);
    }
    finish(ctx, status);
    const mwSize n_groups = (mwSize)summary[3];
    mxArray* group_means = mxCreateDoubleMatrix(n_groups, 1, mxREAL);
    memcpy(mxGetPr(group_means), means, n_groups * sizeof(*means));
    mxFree(means);
    const char* names[] = {"distances", "group_mean_distances", "f", "df_between", "df_within",
                           "log10_permutation_bound", "p_value", "resolution_ratio",
                           "numerically_unresolved", "exceedances", "permutations_executed",
                           "distance_exponent"};
    mxArray* result = mxCreateStructMatrix(1, 1, 12, names);
    mxSetFieldByNumber(result, 0, 0, distances);
    mxSetFieldByNumber(result, 0, 1, group_means);
    mxSetFieldByNumber(result, 0, 2, mxCreateDoubleScalar(summary[0]));
    mxSetFieldByNumber(result, 0, 3, mxCreateDoubleScalar(summary[1]));
    mxSetFieldByNumber(result, 0, 4, mxCreateDoubleScalar(summary[2]));
    mxSetFieldByNumber(result, 0, 5, mxCreateDoubleScalar(summary[4]));
    mxSetFieldByNumber(result, 0, 6, mxCreateDoubleScalar(summary[5]));
    mxSetFieldByNumber(result, 0, 7, mxCreateDoubleScalar(summary[6]));
    mxSetFieldByNumber(result, 0, 8, mxIsNaN(summary[7]) ? mxCreateDoubleScalar(mxGetNaN())
                                                         : mxCreateLogicalScalar(summary[7] == 1.0));
    mxSetFieldByNumber(result, 0, 9, mxCreateDoubleScalar((double)counts[0]));
    mxSetFieldByNumber(result, 0, 10, mxCreateDoubleScalar((double)counts[1]));
    mxSetFieldByNumber(result, 0, 11, mxCreateDoubleScalar(exponent));
    return result;
}

static mxArray* permanova(const mxArray* const inputs[]) {
    const mxArray *x = inputs[0], *groups = inputs[1], *extra = inputs[2],
                  *factor_count = inputs[3], *draws = inputs[4], *seed = inputs[5];
    const mwSize rows = mxGetM(x), cols = mxGetN(x);
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) || mxGetNumberOfDimensions(x) != 2 ||
        !mxIsInt64(groups) || !is_vector(groups) || mxGetNumberOfElements(groups) != rows || rows < 2 ||
        !mxIsInt64(extra) || !is_vector(extra) ||
        !mxIsInt32(factor_count) || !is_vector(factor_count) || mxGetNumberOfElements(factor_count) != 1 ||
        !mxIsInt32(draws) || !is_vector(draws) || mxGetNumberOfElements(draws) != 1 ||
        !mxIsUint64(seed) || !is_vector(seed) || mxGetNumberOfElements(seed) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected numeric coordinates, term and adjustment codes, draws and uint64 seed");
    const int32_t factors = (int32_t)mxGetScalar(factor_count);
    const size_t extra_count = mxGetNumberOfElements(extra);
    if (factors < -1 || (factors == -1 && extra_count != 0 && extra_count != (size_t)rows) ||
        (factors == 0 && extra_count != 0) ||
        (factors > 0 && (extra_count / (size_t)rows != (size_t)factors ||
                         extra_count % (size_t)rows != 0)))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible PERMANOVA adjustment dimensions");
    const n4m_matrix_view_t view = {mxGetPr(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    uint64_t rng_seed;
    memcpy(&rng_seed, mxGetData(seed), sizeof(rng_seed));
    int64_t* term = copy_labels(groups, (size_t)rows);
    int64_t* adjustment = extra_count == 0 ? NULL : copy_labels(extra, extra_count);
    const int32_t permutations = (int32_t)mxGetScalar(draws);
    const mwSize count = factors < 0 ? 15 : 14;
    mxArray* result = mxCreateDoubleMatrix(1, count + 3, mxREAL);
    double* summary = mxGetPr(result);
    int64_t counts[2];
    int32_t exponent = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) {
        status = factors < 0
            ? n4m_stats_permanova(ctx, &view, term, adjustment, permutations, rng_seed,
                                  summary, counts, &exponent)
            : n4m_stats_permanova_freedman_lane(ctx, &view, term, adjustment, factors,
                                                permutations, rng_seed, summary, counts, &exponent);
    }
    mxFree(adjustment);
    mxFree(term);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    summary[count] = (double)counts[0];
    summary[count + 1] = (double)counts[1];
    summary[count + 2] = exponent;
    return result;
}

static mxArray* hdbscan(const mxArray* const inputs[]) {
    const mxArray* data = inputs[0];
    if (!mxIsDouble(data) || mxIsComplex(data) || mxIsSparse(data) ||
        mxGetNumberOfDimensions(data) != 2 || !mxIsLogicalScalar(inputs[3]) ||
        !mxIsLogicalScalar(inputs[4]))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a real observation matrix and logical HDBSCAN flags");
    const mwSize rows = mxGetM(data), cols = mxGetN(data);
    if (rows < 2 || cols < 1 || (long double)rows * rows * cols > 2500000000.0L)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "HDBSCAN shape exceeds the native input contract");
    for (int i = 1; i <= 2; ++i) {
        if (!mxIsDouble(inputs[i]) || mxIsComplex(inputs[i]) || mxIsSparse(inputs[i]) ||
            mxGetNumberOfElements(inputs[i]) != 1)
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected scalar HDBSCAN cluster and sample counts");
    }
    const double mcs = mxGetScalar(inputs[1]), ms = mxGetScalar(inputs[2]);
    if (!(mcs >= 2 && mcs <= 0x1p53) || mcs != (double)(int64_t)mcs ||
        !(ms >= 1 && ms <= (double)rows) || ms != (double)(int64_t)ms)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid HDBSCAN cluster and sample counts");
    const n4m_matrix_view_t view = {mxGetPr(data), rows, cols, 1, rows, N4M_DTYPE_F64, 0};

    const char* names[] = {"labels", "membership", "outlier_scores", "persistence",
                           "tree_parent", "tree_size", "tree_label", "tree_lambda_birth",
                           "tree_lambda_death", "tree_stability", "counts"};
    mxArray* result = mxCreateStructMatrix(1, 1, 11, names);
    mxArray* fields[11];
    for (int i = 0; i < 10; ++i) {
        fields[i] = mxCreateNumericMatrix(rows, 1, (i == 0 || (i >= 4 && i <= 6))
                                          ? mxINT64_CLASS : mxDOUBLE_CLASS, mxREAL);
        mxSetFieldByNumber(result, 0, i, fields[i]);
    }
    fields[10] = mxCreateDoubleMatrix(1, 2, mxREAL);
    mxSetFieldByNumber(result, 0, 10, fields[10]);
    int64_t n_clusters = 0, n_nodes = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_cluster_hdbscan(
            ctx, &view, (int64_t)mcs, (int64_t)ms, mxIsLogicalScalarTrue(inputs[3]),
            mxIsLogicalScalarTrue(inputs[4]), (int64_t*)mxGetData(fields[0]),
            mxGetPr(fields[1]), mxGetPr(fields[2]), &n_clusters, mxGetPr(fields[3]),
            &n_nodes, (int64_t*)mxGetData(fields[4]), (int64_t*)mxGetData(fields[5]),
            (int64_t*)mxGetData(fields[6]), mxGetPr(fields[7]), mxGetPr(fields[8]),
            mxGetPr(fields[9]));
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    mxGetPr(fields[10])[0] = (double)n_clusters;
    mxGetPr(fields[10])[1] = (double)n_nodes;
    return result;
}

static mxArray* variance_components(const mxArray* const inputs[]) {
    const mxArray *x = inputs[0], *groups = inputs[1], *clusters = inputs[2], *mask = inputs[3];
    const mwSize rows = mxGetM(x), cols = mxGetN(x);
    if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) ||
        mxGetNumberOfDimensions(x) != 2 || rows == 0 || cols == 0 ||
        !mxIsInt64(groups) || !is_vector(groups) || mxGetNumberOfElements(groups) != rows ||
        (!mxIsEmpty(clusters) && (!mxIsInt64(clusters) || !is_vector(clusters) ||
                                 mxGetNumberOfElements(clusters) != rows)) ||
        (!mxIsEmpty(mask) && (!mxIsUint8(mask) || mxIsSparse(mask) || !is_vector(mask) ||
                             mxGetNumberOfElements(mask) != mxGetNumberOfElements(x))) ||
        !mxIsDouble(inputs[4]) || mxIsComplex(inputs[4]) || mxGetNumberOfElements(inputs[4]) != 1 ||
        !mxIsInt32(inputs[5]) || mxGetNumberOfElements(inputs[5]) != 1 ||
        !mxIsUint64(inputs[6]) || mxGetNumberOfElements(inputs[6]) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible variance components inputs");
    const char* fields[] = {"estimates", "bounds", "band_status", "valid_replicates"};
    mxArray* result = mxCreateStructMatrix(1, 1, 4, fields);
    mxArray* estimates = mxCreateDoubleMatrix(8, cols, mxREAL);
    mxArray* bounds = mxCreateDoubleMatrix(8, cols, mxREAL);
    mxArray* bands = mxCreateNumericMatrix(cols, 1, mxINT32_CLASS, mxREAL);
    mxArray* counts = mxCreateNumericMatrix(cols, 1, mxINT64_CLASS, mxREAL);
    mxSetFieldByNumber(result, 0, 0, estimates);
    mxSetFieldByNumber(result, 0, 1, bounds);
    mxSetFieldByNumber(result, 0, 2, bands);
    mxSetFieldByNumber(result, 0, 3, counts);
    const n4m_matrix_view_t view = {mxGetPr(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    const int64_t* ids = (const int64_t*)mxGetData(groups);
    const int64_t* units = mxIsEmpty(clusters) ? NULL : (const int64_t*)mxGetData(clusters);
    const uint8_t* flags = mxIsEmpty(mask) ? NULL : (const uint8_t*)mxGetData(mask);
    const int32_t draws = *(const int32_t*)mxGetData(inputs[5]);
    const uint64_t seed = *(const uint64_t*)mxGetData(inputs[6]);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_variance_components_reml(ctx, &view, ids, flags, mxGetPr(estimates),
                                                   (int32_t*)mxGetData(bands));
    if (status == N4M_OK)
        status = n4m_stats_variance_components_intervals(ctx, &view, ids, units, flags,
            mxGetScalar(inputs[4]), draws, seed, mxGetPr(bounds), (int64_t*)mxGetData(counts));
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static mxArray* preflight_pca(const mxArray* x, const mxArray* components) {
    if (!mxIsDouble(x) || mxIsSparse(x) || mxIsComplex(x) || mxGetNumberOfDimensions(x) != 2)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full real matrix");
    const mwSize rows = mxGetM(x), cols = mxGetN(x), k = cluster_count(components);
    if (rows < 2 || !k || k > rows || k > cols)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid PCA component count");
    const char* names[] = {
        "scores", "loadings", "eigenvalues", "full_moments", "resolution", "unresolved"};
    mxArray* result = mxCreateStructMatrix(1, 1, 6, names);
    mxArray* scores = mxCreateDoubleMatrix(rows, k, mxREAL);
    mxArray* loadings = mxCreateDoubleMatrix(k, cols, mxREAL);
    mxArray* eigenvalues = mxCreateDoubleMatrix(k, 1, mxREAL);
    mxArray* moments = mxCreateDoubleMatrix(2, 1, mxREAL);
    mxArray* resolution = mxCreateDoubleMatrix(1, 1, mxREAL);
    mxArray* flags = mxCreateLogicalMatrix(k, 1);
    mxArray* outputs[] = {scores, loadings, eigenvalues, moments, resolution, flags};
    for (int i = 0; i < 6; ++i) mxSetFieldByNumber(result, 0, i, outputs[i]);
    uint8_t* unresolved = (uint8_t*)mxCalloc(k, sizeof(*unresolved));
    const n4m_matrix_view_t input = {mxGetPr(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t score_view = {
        mxGetPr(scores), rows, k, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t loading_view = {
        mxGetPr(loadings), k, cols, 1, k, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_pca_compute_resolved(
            ctx, &input, (int32_t)k, &score_view, &loading_view, mxGetPr(eigenvalues),
            mxGetPr(moments), mxGetPr(resolution), unresolved);
    if (status == N4M_OK) {
        mxLogical* output = (mxLogical*)mxGetData(flags);
        for (mwSize i = 0; i < k; ++i) output[i] = unresolved[i] != 0;
    }
    mxFree(unresolved);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static mxArray* preflight_summary(const mxArray* values, const mxArray* mask) {
    const mwSize n = mxGetNumberOfElements(values), mask_size = mxGetNumberOfElements(mask);
    if (!mxIsDouble(values) || !is_vector(values) || !mxIsLogical(mask) || !is_vector(mask) ||
        (mask_size && mask_size != n))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected numeric values and an optional matching mask");
    uint8_t* valid = mask_size ? (uint8_t*)mxCalloc(n, sizeof(*valid)) : NULL;
    if (valid) {
        const mxLogical* input = (const mxLogical*)mxGetData(mask);
        for (mwSize i = 0; i < n; ++i) valid[i] = input[i] != 0;
    }
    mxArray* result = mxCreateDoubleMatrix(8, 1, mxREAL);
    const double empty = 0.0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_summary_compute(
            ctx, n ? mxGetPr(values) : &empty, valid, (int64_t)n, mxGetPr(result));
    mxFree(valid);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static n4m_matrix_view_t preflight_matrix_view(const mxArray* x) {
    const mwSize rows = mxGetM(x), cols = mxGetN(x);
    if (!mxIsDouble(x) || mxIsSparse(x) || mxIsComplex(x) ||
        mxGetNumberOfDimensions(x) != 2 || !rows || !cols)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a full nonempty real matrix");
    return (n4m_matrix_view_t){mxGetPr(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
}

static const uint8_t* preflight_raw_mask(const mxArray* mask, const mxArray* x) {
    if (!mxIsUint8(mask) || !is_vector(mask) ||
        (!mxIsEmpty(mask) && mxGetNumberOfElements(mask) != mxGetNumberOfElements(x)))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a row-major mask matching the input");
    return mxIsEmpty(mask) ? NULL : (const uint8_t*)mxGetData(mask);
}

static const int64_t* preflight_groups(const mxArray* input, size_t count) {
    if (!mxIsInt64(input) || !is_vector(input) || mxGetNumberOfElements(input) != count)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected one int64 group code per observation");
    return (const int64_t*)mxGetData(input);
}

static mxArray* preflight_repeatability(const mxArray* const inputs[]) {
    const n4m_matrix_view_t x = preflight_matrix_view(inputs[0]);
    const int64_t* ids = preflight_groups(inputs[1], x.rows);
    const uint8_t* valid = preflight_raw_mask(inputs[2], inputs[0]);
    const char* names[] = {"pooled_sd", "icc", "n_complete_groups", "band_status"};
    mxArray* result = mxCreateStructMatrix(1, 1, 4, names);
    mxArray* sd = mxCreateDoubleMatrix(x.cols, 1, mxREAL);
    mxArray* icc = mxCreateDoubleMatrix(x.cols, 1, mxREAL);
    mxArray* counts = mxCreateNumericMatrix(x.cols, 1, mxINT64_CLASS, mxREAL);
    mxArray* bands = mxCreateNumericMatrix(x.cols, 1, mxINT32_CLASS, mxREAL);
    mxArray* outputs[] = {sd, icc, counts, bands};
    for (int i = 0; i < 4; ++i) mxSetFieldByNumber(result, 0, i, outputs[i]);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_repeatability_compute(
            ctx, &x, ids, valid, mxGetPr(sd), mxGetPr(icc),
            (int64_t*)mxGetData(counts), (int32_t*)mxGetData(bands));
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static mxArray* preflight_noise_proxy(const mxArray* const inputs[]) {
    const n4m_matrix_view_t x = preflight_matrix_view(inputs[0]);
    const uint8_t* valid = preflight_raw_mask(inputs[1], inputs[0]);
    const int32_t window = (int32_t)cluster_count(inputs[2]), order = (int32_t)cluster_count(inputs[3]);
    const char* names[] = {"band_noise", "band_counts", "pooled", "gain"};
    mxArray* result = mxCreateStructMatrix(1, 1, 4, names);
    mxArray* noise = mxCreateDoubleMatrix(x.cols, 1, mxREAL);
    mxArray* counts = mxCreateNumericMatrix(x.cols, 1, mxINT64_CLASS, mxREAL);
    mxSetFieldByNumber(result, 0, 0, noise);
    mxSetFieldByNumber(result, 0, 1, counts);
    double summary[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_noise_proxy_compute(
            ctx, &x, valid, window, order, mxGetPr(noise), (int64_t*)mxGetData(counts), summary);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    mxSetFieldByNumber(result, 0, 2, mxCreateDoubleScalar(summary[0]));
    mxSetFieldByNumber(result, 0, 3, mxCreateDoubleScalar(summary[1]));
    return result;
}

static mxArray* preflight_snv(const mxArray* const inputs[]) {
    const n4m_matrix_view_t x = preflight_matrix_view(inputs[0]);
    const mwSize n = cluster_count(inputs[2]);
    const int64_t* ids = mxIsEmpty(inputs[1]) ? NULL : preflight_groups(inputs[1], x.rows);
    if (!n || n > (uint64_t)x.rows || (!ids && n != (uint64_t)x.rows))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid SNV group dimensions");
    const char* names[] = {"matrix", "error_bounds"};
    mxArray* result = mxCreateStructMatrix(1, 1, 2, names);
    mxArray* matrix = mxCreateDoubleMatrix(n, x.cols, mxREAL);
    mxArray* bounds = mxCreateDoubleMatrix(n, 1, mxREAL);
    mxSetFieldByNumber(result, 0, 0, matrix);
    mxSetFieldByNumber(result, 0, 1, bounds);
    const n4m_matrix_view_t output = {mxGetPr(matrix), n, x.cols, 1, n, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_snv_compute(ctx, &x, ids, n, &output, mxGetPr(bounds));
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static mxArray* preflight_neighbors(const mxArray* const inputs[]) {
    const n4m_matrix_view_t q = preflight_matrix_view(inputs[0]);
    const n4m_matrix_view_t r = preflight_matrix_view(inputs[1]);
    const int32_t k = (int32_t)cluster_count(inputs[4]);
    const int64_t* q_ids = mxIsEmpty(inputs[2]) ? NULL : preflight_groups(inputs[2], q.rows);
    const int64_t* r_ids = mxIsEmpty(inputs[3]) ? NULL : preflight_groups(inputs[3], r.rows);
    if (!k || (uint64_t)q.rows > (uint64_t)(PTRDIFF_MAX / sizeof(double)) / (uint64_t)k)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid neighbor output dimensions");
    const char* names[] = {"indices", "distances"};
    mxArray* result = mxCreateStructMatrix(1, 1, 2, names);
    mxArray* indices = mxCreateNumericMatrix(k, q.rows, mxINT64_CLASS, mxREAL);
    mxArray* distances = mxCreateDoubleMatrix(k, q.rows, mxREAL);
    mxSetFieldByNumber(result, 0, 0, indices);
    mxSetFieldByNumber(result, 0, 1, distances);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_nearest_neighbors(
            ctx, &q, &r, q_ids, r_ids, k, (int64_t*)mxGetData(indices), mxGetPr(distances));
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static mxArray* preflight_contrast(const mxArray* const inputs[]) {
    const mxArray *targets = inputs[0], *neighbors = inputs[1], *groups = inputs[2];
    const mwSize n = mxGetNumberOfElements(targets), k = mxGetM(neighbors);
    if (!mxIsDouble(targets) || !is_vector(targets) || !mxIsInt64(neighbors) ||
        mxIsSparse(neighbors) || mxGetNumberOfDimensions(neighbors) != 2 ||
        !n || !k || k > INT32_MAX || mxGetN(neighbors) != n || !mxIsLogicalScalar(inputs[3]))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible local contrast inputs");
    const int64_t* ids = mxIsEmpty(groups) ? NULL : preflight_groups(groups, n);
    mxArray* result = mxCreateDoubleMatrix(1, 4, mxREAL);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_local_contrast(
            ctx, mxGetPr(targets), (const int64_t*)mxGetData(neighbors), ids,
            (int64_t)n, (int32_t)k, mxIsLogicalScalarTrue(inputs[3]), mxGetPr(result));
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    return result;
}

static mxArray* preflight_pairs(const mxArray* const inputs[]) {
    const n4m_matrix_view_t q = preflight_matrix_view(inputs[0]);
    const int self = mxIsEmpty(inputs[1]);
    const n4m_matrix_view_t r = self ? q : preflight_matrix_view(inputs[1]);
    const int64_t* q_ids = mxIsEmpty(inputs[2]) ? NULL : preflight_groups(inputs[2], q.rows);
    const int64_t* r_ids = self || mxIsEmpty(inputs[3]) ? NULL : preflight_groups(inputs[3], r.rows);
    const mxArray* tol = inputs[4];
    if (!mxIsDouble(tol) || mxIsComplex(tol) || mxIsSparse(tol) || mxGetNumberOfElements(tol) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected one real tolerance");
    const mwSize capacity = cluster_count(inputs[5]);
    const char* names[] = {
        "pairs", "distances", "query_flags", "reference_flags", "total_pairs", "candidate_pairs"};
    mxArray* result = mxCreateStructMatrix(1, 1, 6, names);
    mxArray* pairs = mxCreateNumericMatrix(2, capacity, mxINT64_CLASS, mxREAL);
    mxArray* distances = mxCreateDoubleMatrix(capacity, 1, mxREAL);
    mxArray* q_flags = mxCreateNumericMatrix(q.rows, 1, mxUINT8_CLASS, mxREAL);
    mxArray* r_flags = mxCreateNumericMatrix(self ? 0 : r.rows, 1, mxUINT8_CLASS, mxREAL);
    mxArray* accepted = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
    mxArray* candidates = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
    mxArray* outputs[] = {pairs, distances, q_flags, r_flags, accepted, candidates};
    for (int i = 0; i < 6; ++i) mxSetFieldByNumber(result, 0, i, outputs[i]);
    int64_t counts[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_pairs_within_tolerance(
            ctx, &q, self ? NULL : &r, q_ids, r_ids, mxGetScalar(tol), capacity,
            (int64_t*)mxGetData(pairs), mxGetPr(distances), (uint8_t*)mxGetData(q_flags),
            self ? NULL : (uint8_t*)mxGetData(r_flags), counts);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    *(int64_t*)mxGetData(accepted) = counts[0];
    *(int64_t*)mxGetData(candidates) = counts[1];
    return result;
}

static mxArray* preflight_factor(const mxArray* const inputs[]) {
    const mxArray* targets = inputs[1];
    const mwSize n = mxGetNumberOfElements(targets);
    const int64_t* codes = preflight_groups(inputs[0], n);
    if (!mxIsDouble(targets) || !is_vector(targets) || n < 2 ||
        !mxIsLogicalScalar(inputs[2]) || !mxIsUint64(inputs[4]) ||
        mxIsSparse(inputs[4]) || mxGetNumberOfElements(inputs[4]) != 1)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible factor association inputs");
    const int32_t draws = (int32_t)cluster_count(inputs[3]);
    const uint64_t seed = *(const uint64_t*)mxGetData(inputs[4]);
    mxArray* result = mxCreateDoubleMatrix(1, 10, mxREAL);
    double* out = mxGetPr(result);
    int64_t counts[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_factor_association(
            ctx, codes, mxGetPr(targets), (int64_t)n, mxIsLogicalScalarTrue(inputs[2]),
            draws, seed, out, counts);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(ctx, status);
    out[8] = (double)counts[0];
    out[9] = (double)counts[1];
    return result;
}

static mxArray* mixed_effects(const mxArray* const inputs[]) {
    if (!n4m_mixed_effects_backend_available_v1()) return mxCreateDoubleMatrix(0, 0, mxREAL);
    const n4m_matrix_view_t x = preflight_matrix_view(inputs[0]);
    const mxArray *y = inputs[1], *groups = inputs[2], *settings = inputs[3];
    const mwSize n = x.rows, p = x.cols, k = mxGetN(groups);
    if (!mxIsDouble(y) || !is_vector(y) || mxGetNumberOfElements(y) != n ||
        !mxIsInt64(groups) || mxIsSparse(groups) || mxGetNumberOfDimensions(groups) != 2 ||
        mxGetM(groups) != n || !mxIsDouble(settings) || !is_vector(settings) ||
        mxGetNumberOfElements(settings) != 5 || n > 8192 || p > 64 || n * p > 262144 ||
        !k || k > 8)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible mixed-effects inputs");

    n4m_mixed_effects_options_v1_t options;
    finish(NULL, n4m_mixed_effects_options_init_v1(&options));
    const double* selected = mxGetPr(settings);
    if (!isnan(selected[0])) {
        if (selected[0] != 0 && selected[0] != 1)
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid REML flag");
        options.reml = (int32_t)selected[0];
    }
    if (!isnan(selected[1])) {
        if (!(selected[1] >= 1 && selected[1] <= 100000) || floor(selected[1]) != selected[1])
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid maximum evaluation count");
        options.max_evaluations = (int64_t)selected[1];
    }
    if (!isnan(selected[2])) options.tolerance = selected[2];
    if (!isnan(selected[3])) options.rank_tolerance = selected[3];
    if (!isnan(selected[4])) options.boundary_tolerance = selected[4];
    const n4m_matrix_view_t y_view = {mxGetPr(y), n, 1, 1, n, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t g_view = {mxGetData(groups), n, k, 1, n, N4M_DTYPE_I64, 0};
    const char* names[] = {"beta", "covariance", "standard_errors", "variances", "diagnostics"};
    mxArray* result = mxCreateStructMatrix(1, 1, 5, names);
    mxArray* beta = mxCreateDoubleMatrix(p, 1, mxREAL);
    mxArray* covariance = mxCreateDoubleMatrix(p, p, mxREAL);
    mxArray* se = mxCreateDoubleMatrix(p, 1, mxREAL);
    mxArray* variances = mxCreateDoubleMatrix(k + 1, 1, mxREAL);
    mxArray* diagnostics = mxCreateDoubleMatrix(1, 16, mxREAL);
    mxArray* outputs[] = {beta, covariance, se, variances, diagnostics};
    for (int i = 0; i < 5; ++i) mxSetFieldByNumber(result, 0, i, outputs[i]);
    n4m_mixed_effects_summary_v1_t info = {0};
    info.struct_size = sizeof(info);
    const n4m_status_t status = n4m_mixed_effects_fit_v1(
        &x, &y_view, &g_view, &options, mxGetPr(beta), p, mxGetPr(covariance), p * p,
        mxGetPr(se), p, mxGetPr(variances), k + 1, &info);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(NULL, status);
    const double summary[] = {
        info.fit_state, info.reason, info.converged, info.singular, info.boundary,
        info.optimizer_status, (double)info.observations, (double)info.fixed_effects,
        (double)info.group_terms, (double)info.design_rank, (double)info.total_group_levels,
        (double)info.evaluations, info.objective, info.log_likelihood, info.residual_df,
        info.condition_number};
    memcpy(mxGetPr(diagnostics), summary, sizeof(summary));
    return result;
}

static mxArray* fanova(const mxArray* const inputs[]) {
    if (!n4m_fanova_backend_available_v1()) return mxCreateDoubleMatrix(0, 0, mxREAL);
    const n4m_matrix_view_t x = preflight_matrix_view(inputs[0]);
    const n4m_matrix_view_t bounds = preflight_matrix_view(inputs[3]);
    const mxArray *y = inputs[1], *types = inputs[2], *y_val = inputs[5];
    const mxArray *settings = inputs[6], *seed = inputs[7];
    const mwSize n = x.rows, p = x.cols;
    const int validate = !mxIsEmpty(inputs[4]);
    if (n < 2 || n > 8192 || p > 32 || !mxIsDouble(y) || !is_vector(y) ||
        mxGetNumberOfElements(y) != n || !mxIsUint32(types) || !is_vector(types) ||
        mxGetNumberOfElements(types) != p || validate == mxIsEmpty(y_val) ||
        !mxIsDouble(settings) || !is_vector(settings) || mxGetNumberOfElements(settings) != 6 ||
        (!mxIsEmpty(seed) && (!mxIsUint64(seed) || mxIsSparse(seed) || mxGetNumberOfElements(seed) != 1)))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible fANOVA inputs");
    const n4m_matrix_view_t y_view = {mxGetPr(y), n, 1, 1, n, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t vx = {0}, vy = {0};
    if (validate) {
        vx = preflight_matrix_view(inputs[4]);
        if (!mxIsDouble(y_val) || !is_vector(y_val) || mxGetNumberOfElements(y_val) != (uint64_t)vx.rows)
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected one target per validation observation");
        vy = (n4m_matrix_view_t){mxGetPr(y_val), vx.rows, 1, 1, vx.rows, N4M_DTYPE_F64, 0};
    }
    n4m_fanova_options_v1_t options;
    finish(NULL, n4m_fanova_options_init_v1(&options));
    const double* selected = mxGetPr(settings);
    for (int i = 0; i < 6; ++i)
        if (!isnan(selected[i]) && (!(selected[i] >= 0 && selected[i] <= INT32_MAX) ||
                                   floor(selected[i]) != selected[i]))
            mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Invalid fANOVA option count");
    if (!isnan(selected[0])) options.num_trees = (int32_t)selected[0];
    if (!isnan(selected[1])) options.max_depth = (int32_t)selected[1];
    if (!isnan(selected[2])) options.min_samples_leaf = (int32_t)selected[2];
    if (!isnan(selected[3])) options.max_features = (int32_t)selected[3];
    if (!isnan(selected[4])) options.max_order = (int32_t)selected[4];
    if (!isnan(selected[5])) options.max_marginal_evaluations = (int64_t)selected[5];
    if (!mxIsEmpty(seed)) options.seed = *(const uint64_t*)mxGetData(seed);

    const char* names[] = {"main_effects", "pair_effects", "diagnostics"};
    mxArray* result = mxCreateStructMatrix(1, 1, 3, names);
    mxArray* main = mxCreateDoubleMatrix(2, p, mxREAL);
    const mwSize dims[] = {2, p, p};
    mxArray* pairs = mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL);
    mxArray* diagnostics = mxCreateDoubleMatrix(1, 11, mxREAL);
    mxSetFieldByNumber(result, 0, 0, main);
    mxSetFieldByNumber(result, 0, 1, pairs);
    mxSetFieldByNumber(result, 0, 2, diagnostics);
    n4m_fanova_summary_v1_t info = {0};
    info.struct_size = sizeof(info);
    const n4m_status_t status = n4m_fanova_fit_v1(
        &x, &y_view, &bounds, (const uint32_t*)mxGetData(types), validate ? &vx : NULL,
        validate ? &vy : NULL, &options, mxGetPr(main), p * 2, mxGetPr(pairs), p * p * 2, &info);
    if (status != N4M_OK) mxDestroyArray(result);
    finish(NULL, status);
    const double summary[] = {
        info.fit_state, (double)info.observations, (double)info.features, (double)info.trees,
        (double)info.informative_trees, (double)info.marginal_evaluations, info.mean_tree_variance,
        info.remainder_fraction, info.train_rmse, info.validation_rmse, info.validation_r2};
    memcpy(mxGetPr(diagnostics), summary, sizeof(summary));
    return result;
}

static mxArray* tree_shap(const mxArray* const inputs[]) {
    const n4m_matrix_view_t x = preflight_matrix_view(inputs[0]);
    const mxArray *tree = inputs[1], *group_codes = inputs[2];
    if (!mxIsCell(tree) || mxGetNumberOfElements(tree) != 11)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected a flat tree ensemble");
    const mxArray *offsets = mxGetCell(tree, 0), *feature = mxGetCell(tree, 1);
    const mxArray *threshold = mxGetCell(tree, 2), *left = mxGetCell(tree, 3), *right = mxGetCell(tree, 4);
    const mxArray *cover = mxGetCell(tree, 5), *values = mxGetCell(tree, 6);
    const mxArray *defaults = mxGetCell(tree, 7), *base = mxGetCell(tree, 8), *scale = mxGetCell(tree, 10);
    const mwSize nodes = mxGetNumberOfElements(feature), n_offsets = mxGetNumberOfElements(offsets);
    const n4m_matrix_view_t transposed_values = preflight_matrix_view(values);
    const mwSize outputs = transposed_values.rows, count = cluster_count(inputs[3]);
    const mwSize decision = cluster_count(mxGetCell(tree, 9));
    if (n_offsets < 2 || !nodes || (uint64_t)transposed_values.cols != nodes ||
        !mxIsDouble(threshold) || !is_vector(threshold) || mxGetNumberOfElements(threshold) != nodes ||
        !mxIsDouble(cover) || !is_vector(cover) || mxGetNumberOfElements(cover) != nodes ||
        (!mxIsEmpty(defaults) && (!mxIsUint8(defaults) || !is_vector(defaults) ||
                                  mxGetNumberOfElements(defaults) != nodes)) ||
        (!mxIsEmpty(base) && (!mxIsDouble(base) || !is_vector(base) || mxGetNumberOfElements(base) != outputs)) ||
        !mxIsDouble(scale) || !is_vector(scale) || mxGetNumberOfElements(scale) != 1 ||
        decision > 1 || !count || count > (uint64_t)x.cols ||
        (mxIsEmpty(group_codes) && count != (uint64_t)x.cols))
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Incompatible TreeSHAP inputs");
    const int64_t* trees = preflight_groups(offsets, n_offsets);
    const int64_t* features = preflight_groups(feature, nodes);
    const int64_t* children_l = preflight_groups(left, nodes);
    const int64_t* children_r = preflight_groups(right, nodes);
    if (trees[n_offsets - 1] < 0 || (uint64_t)trees[n_offsets - 1] != nodes)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Final tree offset must equal the node count");
    const int64_t* groups = mxIsEmpty(group_codes) ? NULL : preflight_groups(group_codes, x.cols);
    if ((uint64_t)x.rows > (uint64_t)(PTRDIFF_MAX / sizeof(double)) / outputs / count)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "TreeSHAP attribution dimensions overflow");
    const int64_t n_predictions = x.rows * (int64_t)outputs;
    const int64_t n_attributions = n_predictions * (int64_t)count;
    const mwSize dims[] = {outputs, count, x.rows};
    mxArray* attributions = mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL);
    mxArray* expected = mxCreateDoubleMatrix(outputs, x.rows, mxREAL);
    mxArray* predictions = mxCreateDoubleMatrix(outputs, x.rows, mxREAL);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_explain_tree_path_dependent_v1(
            ctx, &x, (int64_t)n_offsets - 1, trees, features, mxGetPr(threshold),
            children_l, children_r, mxIsEmpty(defaults) ? NULL : (const uint8_t*)mxGetData(defaults),
            mxGetPr(cover), mxGetPr(values), outputs, (int32_t)decision,
            mxIsEmpty(base) ? NULL : mxGetPr(base), mxGetScalar(scale), groups, count,
            mxGetPr(attributions), n_attributions, mxGetPr(expected), n_predictions,
            mxGetPr(predictions), n_predictions);
    if (status != N4M_OK) {
        mxDestroyArray(attributions);
        mxDestroyArray(expected);
        mxDestroyArray(predictions);
    }
    finish(ctx, status);
    const char* names[] = {"attributions", "expected", "predictions"};
    mxArray* result = mxCreateStructMatrix(1, 1, 3, names);
    mxSetFieldByNumber(result, 0, 0, attributions);
    mxSetFieldByNumber(result, 0, 1, expected);
    mxSetFieldByNumber(result, 0, 2, predictions);
    return result;
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    char operation[8];
    if (nlhs != 1 || nrhs < 2 || nrhs > 9 || !mxIsChar(prhs[0]) ||
        mxGetString(prhs[0], operation, sizeof(operation)) != 0)
        mexErrMsgIdAndTxt("n4m:diagnostic_statistics", "Expected an operation and its vectors");

    if (strcmp(operation, "treeshp") == 0 && nrhs == 5) {
        plhs[0] = tree_shap(prhs + 1);
        return;
    }
    if (strcmp(operation, "fanova") == 0 && nrhs == 9) {
        plhs[0] = fanova(prhs + 1);
        return;
    }
    if (strcmp(operation, "mixed") == 0 && nrhs == 5) {
        plhs[0] = mixed_effects(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_near") == 0 && nrhs == 6) {
        plhs[0] = preflight_neighbors(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_ctr") == 0 && nrhs == 5) {
        plhs[0] = preflight_contrast(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_pair") == 0 && nrhs == 7) {
        plhs[0] = preflight_pairs(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_fac") == 0 && nrhs == 6) {
        plhs[0] = preflight_factor(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_rep") == 0 && nrhs == 4) {
        plhs[0] = preflight_repeatability(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_noi") == 0 && nrhs == 5) {
        plhs[0] = preflight_noise_proxy(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_snv") == 0 && nrhs == 4) {
        plhs[0] = preflight_snv(prhs + 1);
        return;
    }
    if (strcmp(operation, "pf_pca") == 0 && nrhs == 3) {
        plhs[0] = preflight_pca(prhs[1], prhs[2]);
        return;
    }
    if (strcmp(operation, "pf_sum") == 0 && nrhs == 3) {
        plhs[0] = preflight_summary(prhs[1], prhs[2]);
        return;
    }
    if (strcmp(operation, "varcomp") == 0 && nrhs == 8) {
        plhs[0] = variance_components(prhs + 1);
        return;
    }
    if (strcmp(operation, "manova") == 0 && nrhs == 7) {
        plhs[0] = permanova(prhs + 1);
        return;
    }
    if (strcmp(operation, "disp") == 0 && nrhs == 5) {
        plhs[0] = permdisp(prhs + 1);
        return;
    }
    if (strcmp(operation, "pcamon") == 0 && nrhs == 6) {
        plhs[0] = pca_monitor(prhs + 1);
        return;
    }
    if (strcmp(operation, "linshap") == 0 && nrhs == 7) {
        plhs[0] = linear_shap(prhs + 1);
        return;
    }
    if (strcmp(operation, "energy") == 0 && nrhs == 6) {
        plhs[0] = energy_distance(prhs + 1);
        return;
    }
    if (strcmp(operation, "loss") == 0 && nrhs == 3) {
        plhs[0] = normalize_loss(prhs[1], prhs[2]);
        return;
    }
    if (strcmp(operation, "exact") == 0 && nrhs == 5) {
        plhs[0] = factor_association_exact(prhs + 1);
        return;
    }
    if (strcmp(operation, "corr") == 0 && nrhs == 6) {
        plhs[0] = correlation_test(prhs + 1);
        return;
    }
    if (strcmp(operation, "hdbscan") == 0 && nrhs == 6) {
        plhs[0] = hdbscan(prhs + 1);
        return;
    }
    if (strcmp(operation, "jaccard") == 0 && nrhs == 5) {
        plhs[0] = cluster_overlap(prhs + 1);
        return;
    }
    if (strcmp(operation, "assign") == 0 && nrhs == 3) {
        plhs[0] = linear_assignment(prhs[1], prhs[2]);
        return;
    }
    if (strcmp(operation, "means") == 0 && nrhs == 4) {
        plhs[0] = group_means(prhs[1], prhs[2], prhs[3]);
        return;
    }
    if (strcmp(operation, "scores") == 0 && nrhs == 3) {
        plhs[0] = regression_scores(prhs[1], prhs[2]);
        return;
    }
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
