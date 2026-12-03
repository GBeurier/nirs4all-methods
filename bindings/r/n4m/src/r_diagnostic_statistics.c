/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>

#include <math.h>
#include <stdio.h>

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
    if (status != N4M_OK) Rf_error("%s", message);
}

static SEXP adjusted_p_values(SEXP p_values,
                              n4m_status_t (*adjust)(n4m_context_t*, const double*,
                                                    int64_t, double*)) {
    const R_xlen_t size = XLENGTH(p_values);
    if (TYPEOF(p_values) != REALSXP || size == 0) Rf_error("Expected nonempty p-values");
    SEXP result = PROTECT(Rf_allocVector(REALSXP, size));
    const double* input = REAL(p_values);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) status = adjust(ctx, input, size, REAL(result));
    finish(ctx, status);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_holm_adjust(SEXP p_values) {
    return adjusted_p_values(p_values, n4m_preflight_holm_adjust);
}

SEXP r_n4m_bh_adjust(SEXP p_values) {
    return adjusted_p_values(p_values, n4m_stats_bh_adjust);
}

static int64_t* label_data(SEXP labels) {
    const R_xlen_t size = XLENGTH(labels);
    if (TYPEOF(labels) != REALSXP) Rf_error("Expected numeric labels");
    int64_t* data = (int64_t*)R_alloc(size ? (size_t)size : 1, sizeof(*data));
    const double* input = REAL(labels);
    for (R_xlen_t i = 0; i < size; ++i) {
        const double value = input[i];
        if (!R_FINITE(value) || fabs(value) > 0x1p53 || value != trunc(value))
            Rf_error("Labels must be finite integers in [-2^53, 2^53]");
        data[i] = (int64_t)value;
    }
    return data;
}

SEXP r_n4m_adjusted_rand_index(SEXP labels_a, SEXP labels_b) {
    const R_xlen_t size = XLENGTH(labels_a);
    if (XLENGTH(labels_b) != size) Rf_error("Label vectors must have equal length");
    const int64_t* a = label_data(labels_a);
    const int64_t* b = label_data(labels_b);
    double result;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) status = n4m_preflight_adjusted_rand_index(ctx, a, b, size, &result);
    finish(ctx, status);
    return Rf_ScalarReal(result);
}

static void set_names(SEXP result, const char* const* names, int count) {
    SEXP labels = PROTECT(Rf_allocVector(STRSXP, count));
    for (int i = 0; i < count; ++i) SET_STRING_ELT(labels, i, Rf_mkChar(names[i]));
    Rf_setAttrib(result, R_NamesSymbol, labels);
    UNPROTECT(1);
}

SEXP r_n4m_hdbscan(SEXP data, SEXP min_size, SEXP min_samples, SEXP leaf, SEXP single) {
    if (TYPEOF(data) != REALSXP || !Rf_isMatrix(data))
        Rf_error("Expected a numeric observation matrix");
    const int* shape = INTEGER(Rf_getAttrib(data, R_DimSymbol));
    const int64_t rows = shape[0], cols = shape[1];
    if (rows < 2 || cols < 1 || (long double)rows * rows * cols > 2500000000.0L)
        Rf_error("HDBSCAN shape exceeds the native input contract");
    const double mcs = Rf_asReal(min_size), ms = Rf_asReal(min_samples);
    if (!R_FINITE(mcs) || mcs < 2 || mcs > 0x1p53 || mcs != trunc(mcs) ||
        !R_FINITE(ms) || ms < 1 || ms > (double)rows || ms != trunc(ms))
        Rf_error("Invalid HDBSCAN cluster and sample counts");
    const n4m_matrix_view_t view = {REAL(data), rows, cols, 1, rows, N4M_DTYPE_F64, 0};

    const char* names[] = {"labels", "membership", "outlier_scores", "persistence",
                           "tree_parent", "tree_size", "tree_label", "tree_lambda_birth",
                           "tree_lambda_death", "tree_stability", "counts"};
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 11));
    for (int i = 0; i < 10; ++i)
        SET_VECTOR_ELT(result, i, Rf_allocVector(REALSXP, rows));
    SET_VECTOR_ELT(result, 10, Rf_allocVector(REALSXP, 2));
    int64_t* labels = (int64_t*)R_alloc(rows, sizeof(*labels));
    int64_t* parent = (int64_t*)R_alloc(rows, sizeof(*parent));
    int64_t* size = (int64_t*)R_alloc(rows, sizeof(*size));
    int64_t* tree_label = (int64_t*)R_alloc(rows, sizeof(*tree_label));
    int64_t n_clusters = 0, n_nodes = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_cluster_hdbscan(
            ctx, &view, (int64_t)mcs, (int64_t)ms,
            Rf_asLogical(leaf), Rf_asLogical(single),
            labels, REAL(VECTOR_ELT(result, 1)), REAL(VECTOR_ELT(result, 2)), &n_clusters,
            REAL(VECTOR_ELT(result, 3)), &n_nodes, parent, size, tree_label,
            REAL(VECTOR_ELT(result, 7)), REAL(VECTOR_ELT(result, 8)), REAL(VECTOR_ELT(result, 9)));
    finish(ctx, status);
    for (int64_t i = 0; i < rows; ++i)
        REAL(VECTOR_ELT(result, 0))[i] = (double)labels[i];
    for (int64_t i = 0; i < n_nodes; ++i) {
        REAL(VECTOR_ELT(result, 4))[i] = (double)parent[i];
        REAL(VECTOR_ELT(result, 5))[i] = (double)size[i];
        REAL(VECTOR_ELT(result, 6))[i] = (double)tree_label[i];
    }
    REAL(VECTOR_ELT(result, 10))[0] = (double)n_clusters;
    REAL(VECTOR_ELT(result, 10))[1] = (double)n_nodes;
    set_names(result, names, 11);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_cluster_jaccard_matrix(SEXP labels_a, SEXP labels_b, SEXP count_a, SEXP count_b) {
    const R_xlen_t size = XLENGTH(labels_a);
    const int n_a = Rf_asInteger(count_a), n_b = Rf_asInteger(count_b);
    if (XLENGTH(labels_b) != size || n_a < 0 || n_b < 0 || (int64_t)n_a * n_b > 100000000)
        Rf_error("Expected equal-length labels and a supported cluster matrix shape");
    const int64_t* a = label_data(labels_a);
    const int64_t* b = label_data(labels_b);
    const size_t cells = (size_t)n_a * (size_t)n_b;
    double* scores = (double*)R_alloc(cells ? cells : 1, sizeof(*scores));
    int64_t* counts = (int64_t*)R_alloc(cells ? cells : 1, sizeof(*counts));
    int64_t* sizes_a = (int64_t*)R_alloc(n_a ? (size_t)n_a : 1, sizeof(*sizes_a));
    int64_t* sizes_b = (int64_t*)R_alloc(n_b ? (size_t)n_b : 1, sizeof(*sizes_b));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_cluster_jaccard_matrix(ctx, a, b, size, n_a, n_b, scores, counts, sizes_a, sizes_b);
    finish(ctx, status);

    SEXP jaccard = PROTECT(Rf_allocMatrix(REALSXP, n_a, n_b));
    SEXP intersections = PROTECT(Rf_allocMatrix(REALSXP, n_a, n_b));
    for (int j = 0; j < n_b; ++j) {
        for (int i = 0; i < n_a; ++i) {
            REAL(jaccard)[i + (size_t)n_a * j] = scores[(size_t)i * n_b + j];
            REAL(intersections)[i + (size_t)n_a * j] = (double)counts[(size_t)i * n_b + j];
        }
    }
    SEXP margins_a = PROTECT(Rf_allocVector(REALSXP, n_a));
    SEXP margins_b = PROTECT(Rf_allocVector(REALSXP, n_b));
    for (int i = 0; i < n_a; ++i) REAL(margins_a)[i] = (double)sizes_a[i];
    for (int i = 0; i < n_b; ++i) REAL(margins_b)[i] = (double)sizes_b[i];
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(result, 0, jaccard);
    SET_VECTOR_ELT(result, 1, intersections);
    SET_VECTOR_ELT(result, 2, margins_a);
    SET_VECTOR_ELT(result, 3, margins_b);
    const char* const names[] = {"jaccard", "intersections", "sizes_a", "sizes_b"};
    set_names(result, names, 4);
    UNPROTECT(5);
    return result;
}

SEXP r_n4m_linear_sum_assignment(SEXP cost, SEXP maximize) {
    if (TYPEOF(cost) != REALSXP || !Rf_isMatrix(cost))
        Rf_error("Expected a numeric cost matrix");
    const int* shape = INTEGER(Rf_getAttrib(cost, R_DimSymbol));
    const int rows = shape[0], cols = shape[1], count = rows < cols ? rows : cols;
    n4m_matrix_view_t view = {REAL(cost), rows, cols, 1, rows ? rows : 1, N4M_DTYPE_F64, 0};
    int64_t* row_indices = (int64_t*)R_alloc(count ? (size_t)count : 1, sizeof(*row_indices));
    int64_t* col_indices = (int64_t*)R_alloc(count ? (size_t)count : 1, sizeof(*col_indices));
    int64_t assigned = 0;
    n4m_context_t* ctx = NULL;
    const int maximize_value = Rf_asLogical(maximize);
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_linear_sum_assignment(ctx, &view, maximize_value, row_indices, col_indices, &assigned);
    finish(ctx, status);

    SEXP rows_out = PROTECT(Rf_allocVector(INTSXP, assigned));
    SEXP cols_out = PROTECT(Rf_allocVector(INTSXP, assigned));
    for (int64_t i = 0; i < assigned; ++i) {
        INTEGER(rows_out)[i] = (int)(row_indices[i] + 1);
        INTEGER(cols_out)[i] = (int)(col_indices[i] + 1);
    }
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(result, 0, rows_out);
    SET_VECTOR_ELT(result, 1, cols_out);
    const char* const names[] = {"rows", "columns"};
    set_names(result, names, 2);
    UNPROTECT(3);
    return result;
}

SEXP r_n4m_group_means(SEXP x, SEXP group_codes, SEXP group_count) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1], n = Rf_asInteger(group_count);
    if (XLENGTH(group_codes) != rows || n < 1 || n > rows)
        Rf_error("Expected one code per row and a valid group count");
    const int64_t* groups = label_data(group_codes);
    n4m_matrix_view_t view = {REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    double* means = (double*)R_alloc(cols ? (size_t)n * cols : 1, sizeof(*means));
    int64_t* counts = (int64_t*)R_alloc(n, sizeof(*counts));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) status = n4m_stats_group_means(ctx, &view, groups, n, means, counts);
    finish(ctx, status);

    SEXP mean_matrix = PROTECT(Rf_allocMatrix(REALSXP, n, cols));
    SEXP count_vector = PROTECT(Rf_allocVector(INTSXP, n));
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < n; ++i)
            REAL(mean_matrix)[i + (size_t)n * j] = means[(size_t)i * cols + j];
    for (int i = 0; i < n; ++i) INTEGER(count_vector)[i] = (int)counts[i];
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(result, 0, mean_matrix);
    SET_VECTOR_ELT(result, 1, count_vector);
    const char* const names[] = {"means", "counts"};
    set_names(result, names, 2);
    UNPROTECT(3);
    return result;
}

SEXP r_n4m_regression_scores(SEXP actual, SEXP forecast) {
    const R_xlen_t n = XLENGTH(actual);
    if (TYPEOF(actual) != REALSXP || TYPEOF(forecast) != REALSXP ||
        n == 0 || XLENGTH(forecast) != n)
        Rf_error("Expected paired nonempty numeric vectors");
    SEXP result = PROTECT(Rf_allocVector(REALSXP, 4));
    const double* a = REAL(actual);
    const double* b = REAL(forecast);
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) status = n4m_stats_regression_scores(ctx, a, b, n, REAL(result));
    finish(ctx, status);
    const char* const names[] = {"rmse", "mae", "r2_significand", "r2_exponent"};
    set_names(result, names, 4);
    UNPROTECT(1);
    return result;
}

static uint64_t diagnostic_seed(SEXP seed) {
    if (XLENGTH(seed) != 1) Rf_error("Expected one uint64 seed");
    if (TYPEOF(seed) == STRSXP && STRING_ELT(seed, 0) != NA_STRING) {
        const unsigned char* p = (const unsigned char*)CHAR(STRING_ELT(seed, 0));
        if (!*p) Rf_error("Expected a decimal uint64 seed");
        uint64_t value = 0;
        for (; *p; ++p) {
            if (*p < '0' || *p > '9') Rf_error("Expected a decimal uint64 seed");
            const uint64_t digit = (uint64_t)(*p - '0');
            if (value > (UINT64_MAX - digit) / 10) Rf_error("Seed exceeds uint64");
            value = value * 10 + digit;
        }
        return value;
    }
    if (TYPEOF(seed) == INTSXP || TYPEOF(seed) == REALSXP) {
        const double value = Rf_asReal(seed);
        if (value >= 0 && value <= 9007199254740991.0 && value == trunc(value))
            return (uint64_t)value;
    }
    Rf_error("Use an exact nonnegative numeric seed or a decimal uint64 string");
    return 0;
}

SEXP r_n4m_correlation_test(SEXP x, SEXP y, SEXP method, SEXP permutations, SEXP seed) {
    const R_xlen_t n = XLENGTH(x);
    if (TYPEOF(x) != REALSXP || TYPEOF(y) != REALSXP || n < 2 || XLENGTH(y) != n)
        Rf_error("Expected paired numeric vectors of length at least two");
    const int kind = Rf_asInteger(method), draws = Rf_asInteger(permutations);
    const uint64_t rng_seed = diagnostic_seed(seed);
    const double* xp = REAL(x);
    const double* yp = REAL(y);
    SEXP result = PROTECT(Rf_allocVector(REALSXP, 7));
    int64_t counts[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_correlation_test(ctx, xp, yp, n, kind, draws, rng_seed, REAL(result), counts);
    finish(ctx, status);
    REAL(result)[5] = (double)counts[0];
    REAL(result)[6] = (double)counts[1];
    const char* const names[] = {"coefficient", "distinct_x", "distinct_y", "log10_permutation_bound",
                                  "p_value", "exceedances", "permutations_executed"};
    set_names(result, names, 7);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_factor_association_exact(SEXP codes, SEXP target, SEXP categorical, SEXP maximum) {
    const R_xlen_t n = XLENGTH(codes);
    if (TYPEOF(target) != REALSXP || XLENGTH(target) != n)
        Rf_error("Expected one factor code per target");
    const int64_t* groups = label_data(codes);
    const double* values = REAL(target);
    const int is_categorical = Rf_asLogical(categorical);
    const int max_arrangements = Rf_asInteger(maximum);
    SEXP result = PROTECT(Rf_allocVector(REALSXP, 4));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_factor_association_exact(ctx, groups, values, n, is_categorical,
                                                     max_arrangements, REAL(result));
    finish(ctx, status);
    const char* const names[] = {"arrangements", "p_value", "minimum_p_value", "maximum_statistic"};
    set_names(result, names, 4);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_normalize_loss(SEXP values, SEXP baselines) {
    const R_xlen_t n = XLENGTH(values);
    if (TYPEOF(values) != REALSXP || TYPEOF(baselines) != REALSXP ||
        n == 0 || XLENGTH(baselines) != n)
        Rf_error("Expected paired nonempty loss vectors");
    const double* losses = REAL(values);
    const double* reference = REAL(baselines);
    SEXP result = PROTECT(Rf_allocVector(REALSXP, n));
    const n4m_status_t status = n4m_component_normalize_loss_v1(losses, reference, n, REAL(result));
    if (status != N4M_OK) Rf_error("%s", n4m_status_to_string(status));
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_energy_distance(SEXP x, SEXP groups, SEXP n_groups, SEXP permutations, SEXP seed) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1], n = Rf_asInteger(n_groups);
    if (XLENGTH(groups) != rows || n < 2 || n > rows || (int64_t)n * n > 10000000)
        Rf_error("Expected one code per row and a supported group count");
    const int64_t* codes = label_data(groups);
    const int draws = Rf_asInteger(permutations);
    const uint64_t rng_seed = diagnostic_seed(seed);
    const n4m_matrix_view_t view = {REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};

    SEXP result = PROTECT(Rf_allocVector(VECSXP, 11));
    /* The three native result matrices are symmetric. Their row-major
       storage is identical to R's column-major representation. */
    for (int i = 0; i < 3; ++i) SET_VECTOR_ELT(result, i, Rf_allocMatrix(REALSXP, n, n));
    double* energy = REAL(VECTOR_ELT(result, 0));
    double* bounds = REAL(VECTOR_ELT(result, 1));
    double* distances = REAL(VECTOR_ELT(result, 2));
    double summary[5];
    int64_t counts[3];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_energy_distance(ctx, &view, codes, n, draws, rng_seed,
                                           energy, bounds, distances, summary, counts);
    finish(ctx, status);
    for (int i = 0; i < 5; ++i) SET_VECTOR_ELT(result, 3 + i, Rf_ScalarReal(summary[i]));
    for (int i = 0; i < 3; ++i) SET_VECTOR_ELT(result, 8 + i, Rf_ScalarReal((double)counts[i]));
    const char* const names[] = {"energy", "energy_bounds", "mean_distances", "statistic",
                                 "statistic_bound", "log10_permutation_bound", "p_value",
                                 "conservative_p_value", "exceedances", "permutations_executed",
                                 "undecidable"};
    set_names(result, names, 11);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_linear_shap(SEXP x, SEXP coefficients, SEXP reference, SEXP intercept, SEXP groups,
                       SEXP n_groups) {
    if (TYPEOF(x) != REALSXP || TYPEOF(coefficients) != REALSXP ||
        !Rf_isMatrix(x) || !Rf_isMatrix(coefficients) || TYPEOF(reference) != REALSXP)
        Rf_error("Expected real matrices and a numeric reference vector");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int* coef_shape = INTEGER(Rf_getAttrib(coefficients, R_DimSymbol));
    const int rows = shape[0], features = shape[1], outputs = coef_shape[1];
    const int count = Rf_asInteger(n_groups);
    if (rows < 1 || features < 1 || outputs < 1 || coef_shape[0] != features ||
        XLENGTH(reference) != features || count < 1 || count > features ||
        (groups == R_NilValue ? count != features : XLENGTH(groups) != features) ||
        (intercept != R_NilValue && (TYPEOF(intercept) != REALSXP || XLENGTH(intercept) != outputs)))
        Rf_error("Incompatible linear SHAP inputs");
    const int64_t n_predictions = (int64_t)rows * outputs;
    if (n_predictions > R_XLEN_T_MAX / count)
        Rf_error("Linear SHAP attribution dimensions exceed the R vector limit");
    const int64_t n_attributions = n_predictions * count;
    const int64_t* codes = groups == R_NilValue ? NULL : label_data(groups);
    const double* bias = intercept == R_NilValue ? NULL : REAL(intercept);
    const double* baseline = REAL(reference);
    const n4m_matrix_view_t x_view = {REAL(x), rows, features, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t coef_view = {REAL(coefficients), features, outputs, 1, features,
                                        N4M_DTYPE_F64, 0};

    /* The R wrapper permutes the row-major ABI results into R dimension order. */
    SEXP dims = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(dims)[0] = outputs;
    INTEGER(dims)[1] = count;
    INTEGER(dims)[2] = rows;
    SEXP attributions = PROTECT(Rf_allocArray(REALSXP, dims));
    SEXP expected = PROTECT(Rf_allocMatrix(REALSXP, outputs, rows));
    SEXP predictions = PROTECT(Rf_allocMatrix(REALSXP, outputs, rows));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_explain_linear_v1(ctx, &x_view, &coef_view, bias, baseline, codes, count,
                                      REAL(attributions), n_attributions,
                                      REAL(expected), n_predictions,
                                      REAL(predictions), n_predictions);
    finish(ctx, status);
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 3));
    SET_VECTOR_ELT(result, 0, attributions);
    SET_VECTOR_ELT(result, 1, expected);
    SET_VECTOR_ELT(result, 2, predictions);
    const char* const names[] = {"attributions", "expected", "predictions"};
    set_names(result, names, 3);
    UNPROTECT(5);
    return result;
}

SEXP r_n4m_pca_monitor(SEXP reference, SEXP monitored, SEXP max_components, SEXP folds, SEXP alpha) {
    if (TYPEOF(reference) != REALSXP || TYPEOF(monitored) != REALSXP ||
        !Rf_isMatrix(reference) || !Rf_isMatrix(monitored))
        Rf_error("Expected real reference and monitored matrices");
    const int* ref_shape = INTEGER(Rf_getAttrib(reference, R_DimSymbol));
    const int* mon_shape = INTEGER(Rf_getAttrib(monitored, R_DimSymbol));
    const int nr = ref_shape[0], nm = mon_shape[0], p = ref_shape[1];
    const int k = Rf_asInteger(max_components), n_folds = Rf_asInteger(folds);
    const double level = Rf_asReal(alpha);
    if (nr < 3 || nm < 1 || p != mon_shape[1] || k < 1 || k > p)
        Rf_error("Incompatible PCA monitoring matrices or component count");
    const n4m_matrix_view_t ref = {REAL(reference), nr, p, 1, nr, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t mon = {REAL(monitored), nm, p, 1, nm, N4M_DTYPE_F64, 0};
    int32_t effective = 0;
    int64_t counts[6];
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 9));
    const int sizes[] = {k, nr, nr, nm, nm};
    for (int i = 0; i < 5; ++i) SET_VECTOR_ELT(result, i, Rf_allocVector(REALSXP, sizes[i]));
    SEXP summary = PROTECT(Rf_allocVector(REALSXP, 13));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_pca_monitor(ctx, &ref, &mon, k, n_folds, level,
            REAL(VECTOR_ELT(result, 0)), REAL(VECTOR_ELT(result, 1)), REAL(VECTOR_ELT(result, 2)),
            REAL(VECTOR_ELT(result, 3)), REAL(VECTOR_ELT(result, 4)), &effective, counts, REAL(summary));
    finish(ctx, status);
    SET_VECTOR_ELT(result, 5, Rf_ScalarInteger(effective));
    for (int i = 0; i < 2; ++i) {
        SEXP count = PROTECT(Rf_allocVector(INTSXP, 3));
        for (int j = 0; j < 3; ++j) INTEGER(count)[j] = (int)counts[3 * i + j];
        SET_VECTOR_ELT(result, 6 + i, count);
        UNPROTECT(1);
    }
    SET_VECTOR_ELT(result, 8, summary);
    const char* const names[] = {"eigenvalues", "reference_t2", "reference_q", "monitored_t2",
                                 "monitored_q", "effective_components", "above_counts",
                                 "undetermined_counts", "summary"};
    const char* const summary_names[] = {"t2_limit", "q_limit", "reference_variance",
                                         "monitored_variance", "centroid_distance", "centroid_in_subspace",
                                         "centroid_residual", "centroid_t2", "retained_fraction", "tolerance",
                                         "condition_number", "q_tolerance_scale", "eigenvalue_resolution"};
    set_names(result, names, 9);
    set_names(summary, summary_names, 13);
    UNPROTECT(2);
    return result;
}

SEXP r_n4m_permdisp(SEXP x, SEXP groups, SEXP permutations, SEXP seed) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1];
    if (rows < 2 || XLENGTH(groups) != rows) Rf_error("Expected one group code per row");
    const int64_t* codes = label_data(groups);
    const int draws = Rf_asInteger(permutations);
    const uint64_t rng_seed = diagnostic_seed(seed);
    const n4m_matrix_view_t view = {REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    SEXP distances = PROTECT(Rf_allocVector(REALSXP, rows));
    double* means = (double*)R_alloc(rows, sizeof(*means));
    double summary[8];
    int64_t counts[2];
    int32_t exponent = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_permdisp(ctx, &view, codes, draws, rng_seed, REAL(distances),
                                    means, summary, counts, &exponent);
    finish(ctx, status);
    const R_xlen_t n_groups = (R_xlen_t)summary[3];
    SEXP group_means = PROTECT(Rf_allocVector(REALSXP, n_groups));
    for (R_xlen_t g = 0; g < n_groups; ++g) REAL(group_means)[g] = means[g];
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 12));
    SET_VECTOR_ELT(result, 0, distances);
    SET_VECTOR_ELT(result, 1, group_means);
    SET_VECTOR_ELT(result, 2, Rf_ScalarReal(summary[0]));
    SET_VECTOR_ELT(result, 3, Rf_ScalarInteger((int)summary[1]));
    SET_VECTOR_ELT(result, 4, Rf_ScalarInteger((int)summary[2]));
    SET_VECTOR_ELT(result, 5, Rf_ScalarReal(summary[4]));
    SET_VECTOR_ELT(result, 6, Rf_ScalarReal(summary[5]));
    SET_VECTOR_ELT(result, 7, Rf_ScalarReal(summary[6]));
    SET_VECTOR_ELT(result, 8, Rf_ScalarLogical(ISNAN(summary[7]) ? NA_LOGICAL : summary[7] == 1.0));
    SET_VECTOR_ELT(result, 9, Rf_ScalarInteger((int)counts[0]));
    SET_VECTOR_ELT(result, 10, Rf_ScalarInteger((int)counts[1]));
    SET_VECTOR_ELT(result, 11, Rf_ScalarInteger(exponent));
    const char* const names[] = {"distances", "group_mean_distances", "f", "df_between", "df_within",
                                 "log10_permutation_bound", "p_value", "resolution_ratio",
                                 "numerically_unresolved", "exceedances", "permutations_executed",
                                 "distance_exponent"};
    set_names(result, names, 12);
    UNPROTECT(3);
    return result;
}

SEXP r_n4m_permanova(SEXP x, SEXP groups, SEXP extra, SEXP n_conditions,
                      SEXP permutations, SEXP seed) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1], factors = Rf_asInteger(n_conditions);
    if (rows < 2 || XLENGTH(groups) != rows || factors < -1 ||
        (factors >= 0 && (extra == R_NilValue || XLENGTH(extra) != (int64_t)rows * factors)) ||
        (factors == -1 && extra != R_NilValue && XLENGTH(extra) != rows))
        Rf_error("Incompatible PERMANOVA label dimensions");
    const int64_t* term = label_data(groups);
    const int64_t* covariates = extra == R_NilValue || XLENGTH(extra) == 0 ? NULL : label_data(extra);
    const int draws = Rf_asInteger(permutations);
    const uint64_t rng_seed = diagnostic_seed(seed);
    const n4m_matrix_view_t view = {REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};

    const int count = factors < 0 ? 15 : 14;
    SEXP result = PROTECT(Rf_allocVector(REALSXP, count + 3));
    double* summary = REAL(result);
    int64_t counts[2];
    int32_t exponent = 0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK) {
        status = factors < 0
            ? n4m_stats_permanova(ctx, &view, term, covariates, draws, rng_seed,
                                  summary, counts, &exponent)
            : n4m_stats_permanova_freedman_lane(ctx, &view, term, covariates, factors, draws,
                                                rng_seed, summary, counts, &exponent);
    }
    finish(ctx, status);
    summary[count] = (double)counts[0];
    summary[count + 1] = (double)counts[1];
    summary[count + 2] = exponent;
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_variance_components(SEXP x, SEXP groups, SEXP clusters, SEXP mask,
                              SEXP confidence, SEXP bootstrap, SEXP seed) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1], draws = Rf_asInteger(bootstrap);
    if (rows < 1 || cols < 1 || XLENGTH(groups) != rows ||
        (clusters != R_NilValue && XLENGTH(clusters) != rows) ||
        (mask != R_NilValue && (TYPEOF(mask) != RAWSXP || XLENGTH(mask) != XLENGTH(x))) ||
        draws == NA_INTEGER)
        Rf_error("Incompatible variance components inputs");
    const int64_t* ids = label_data(groups);
    const int64_t* units = clusters == R_NilValue ? NULL : label_data(clusters);
    const uint8_t* flags = mask == R_NilValue ? NULL : RAW(mask);
    const double level = Rf_asReal(confidence);
    const uint64_t rng_seed = diagnostic_seed(seed);
    const n4m_matrix_view_t view = {REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 4));
    SEXP estimates = PROTECT(Rf_allocMatrix(REALSXP, 8, cols));
    SEXP bounds = PROTECT(Rf_allocMatrix(REALSXP, 8, cols));
    SEXP bands = PROTECT(Rf_allocVector(INTSXP, cols));
    SEXP counts = PROTECT(Rf_allocVector(INTSXP, cols));
    int64_t* valid = (int64_t*)R_alloc(cols, sizeof(*valid));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_stats_variance_components_reml(ctx, &view, ids, flags, REAL(estimates), INTEGER(bands));
    if (status == N4M_OK)
        status = n4m_stats_variance_components_intervals(ctx, &view, ids, units, flags, level,
                                                        draws, rng_seed, REAL(bounds), valid);
    finish(ctx, status);
    for (int col = 0; col < cols; ++col) INTEGER(counts)[col] = (int)valid[col];
    SET_VECTOR_ELT(result, 0, estimates);
    SET_VECTOR_ELT(result, 1, bounds);
    SET_VECTOR_ELT(result, 2, bands);
    SET_VECTOR_ELT(result, 3, counts);
    const char* const names[] = {"estimates", "bounds", "band_status", "valid_replicates"};
    set_names(result, names, 4);
    UNPROTECT(5);
    return result;
}

SEXP r_n4m_preflight_pca(SEXP x, SEXP components) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1], k = Rf_asInteger(components);
    if (rows < 2 || k < 1 || k > rows || k > cols) Rf_error("Invalid PCA component count");
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 6));
    SET_VECTOR_ELT(result, 0, Rf_allocMatrix(REALSXP, rows, k));
    SET_VECTOR_ELT(result, 1, Rf_allocMatrix(REALSXP, k, cols));
    SET_VECTOR_ELT(result, 2, Rf_allocVector(REALSXP, k));
    SET_VECTOR_ELT(result, 3, Rf_allocVector(REALSXP, 2));
    SET_VECTOR_ELT(result, 4, Rf_allocVector(REALSXP, 1));
    SET_VECTOR_ELT(result, 5, Rf_allocVector(LGLSXP, k));
    uint8_t* unresolved = (uint8_t*)R_alloc(k, sizeof(*unresolved));
    const n4m_matrix_view_t input = {REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t scores = {
        REAL(VECTOR_ELT(result, 0)), rows, k, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t loadings = {
        REAL(VECTOR_ELT(result, 1)), k, cols, 1, k, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_pca_compute_resolved(
            ctx, &input, k, &scores, &loadings, REAL(VECTOR_ELT(result, 2)),
            REAL(VECTOR_ELT(result, 3)), REAL(VECTOR_ELT(result, 4)), unresolved);
    finish(ctx, status);
    for (int i = 0; i < k; ++i) LOGICAL(VECTOR_ELT(result, 5))[i] = unresolved[i] != 0;
    const char* const names[] = {
        "scores", "loadings", "eigenvalues", "full_moments", "resolution", "unresolved"};
    set_names(result, names, 6);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_preflight_summary(SEXP values, SEXP mask) {
    const R_xlen_t size = XLENGTH(values);
    if (TYPEOF(values) != REALSXP ||
        (mask != R_NilValue && (TYPEOF(mask) != RAWSXP || XLENGTH(mask) != size)))
        Rf_error("Expected numeric values and an optional matching mask");
    SEXP result = PROTECT(Rf_allocVector(REALSXP, 8));
    const double empty = 0.0;
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_summary_compute(
            ctx, size ? REAL(values) : &empty, mask != R_NilValue ? RAW(mask) : NULL,
            size, REAL(result));
    finish(ctx, status);
    UNPROTECT(1);
    return result;
}

static n4m_matrix_view_t preflight_matrix_view(SEXP x) {
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rf_error("Expected a numeric matrix");
    const int* shape = INTEGER(Rf_getAttrib(x, R_DimSymbol));
    const int rows = shape[0], cols = shape[1];
    if (rows < 1 || cols < 1) Rf_error("Expected a nonempty matrix");
    return (n4m_matrix_view_t){REAL(x), rows, cols, 1, rows, N4M_DTYPE_F64, 0};
}

static const uint8_t* preflight_raw_mask(SEXP mask, SEXP x) {
    if (mask == R_NilValue) return NULL;
    if (TYPEOF(mask) != RAWSXP || XLENGTH(mask) != XLENGTH(x))
        Rf_error("Expected a row-major mask matching the input");
    return RAW(mask);
}

SEXP r_n4m_preflight_repeatability(SEXP x, SEXP groups, SEXP mask) {
    const n4m_matrix_view_t view = preflight_matrix_view(x);
    if (XLENGTH(groups) != view.rows) Rf_error("Expected one group per observation");
    const int64_t* ids = label_data(groups);
    const uint8_t* valid = preflight_raw_mask(mask, x);
    const int cols = (int)view.cols;
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(result, 0, Rf_allocVector(REALSXP, cols));
    SET_VECTOR_ELT(result, 1, Rf_allocVector(REALSXP, cols));
    SET_VECTOR_ELT(result, 2, Rf_allocVector(INTSXP, cols));
    SET_VECTOR_ELT(result, 3, Rf_allocVector(INTSXP, cols));
    int64_t* counts = (int64_t*)R_alloc(cols, sizeof(*counts));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_repeatability_compute(
            ctx, &view, ids, valid, REAL(VECTOR_ELT(result, 0)),
            REAL(VECTOR_ELT(result, 1)), counts, INTEGER(VECTOR_ELT(result, 3)));
    finish(ctx, status);
    for (int i = 0; i < cols; ++i) INTEGER(VECTOR_ELT(result, 2))[i] = (int)counts[i];
    const char* const names[] = {"pooled_sd", "icc", "n_complete_groups", "band_status"};
    set_names(result, names, 4);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_preflight_noise_proxy(SEXP x, SEXP mask, SEXP window, SEXP order) {
    const n4m_matrix_view_t view = preflight_matrix_view(x);
    const uint8_t* valid = preflight_raw_mask(mask, x);
    const int length = Rf_asInteger(window), polyorder = Rf_asInteger(order);
    const int cols = (int)view.cols;
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(result, 0, Rf_allocVector(REALSXP, cols));
    SET_VECTOR_ELT(result, 1, Rf_allocVector(INTSXP, cols));
    int64_t* counts = (int64_t*)R_alloc(cols, sizeof(*counts));
    double summary[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_noise_proxy_compute(
            ctx, &view, valid, length, polyorder, REAL(VECTOR_ELT(result, 0)), counts, summary);
    finish(ctx, status);
    for (int i = 0; i < cols; ++i) INTEGER(VECTOR_ELT(result, 1))[i] = (int)counts[i];
    SET_VECTOR_ELT(result, 2, Rf_ScalarReal(summary[0]));
    SET_VECTOR_ELT(result, 3, Rf_ScalarReal(summary[1]));
    const char* const names[] = {"band_noise", "band_counts", "pooled", "gain"};
    set_names(result, names, 4);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_preflight_snv(SEXP x, SEXP groups, SEXP count) {
    const n4m_matrix_view_t view = preflight_matrix_view(x);
    const int n = Rf_asInteger(count), cols = (int)view.cols;
    if (n < 1 || n > view.rows ||
        (groups == R_NilValue ? n != view.rows : XLENGTH(groups) != view.rows))
        Rf_error("Invalid SNV group dimensions");
    const int64_t* ids = groups == R_NilValue ? NULL : label_data(groups);
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(result, 0, Rf_allocMatrix(REALSXP, n, cols));
    SET_VECTOR_ELT(result, 1, Rf_allocVector(REALSXP, n));
    const n4m_matrix_view_t matrix = {
        REAL(VECTOR_ELT(result, 0)), n, cols, 1, n, N4M_DTYPE_F64, 0};
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_snv_compute(ctx, &view, ids, n, &matrix, REAL(VECTOR_ELT(result, 1)));
    finish(ctx, status);
    const char* const names[] = {"matrix", "error_bounds"};
    set_names(result, names, 2);
    UNPROTECT(1);
    return result;
}

static const int64_t* preflight_optional_groups(SEXP groups, int64_t rows) {
    if (groups == R_NilValue) return NULL;
    if (XLENGTH(groups) != rows) Rf_error("Expected one group per observation");
    return label_data(groups);
}

SEXP r_n4m_preflight_neighbors(SEXP query, SEXP reference, SEXP q_groups, SEXP r_groups, SEXP k) {
    const n4m_matrix_view_t q = preflight_matrix_view(query), r = preflight_matrix_view(reference);
    const int count = Rf_asInteger(k);
    if (count < 1) Rf_error("Expected a positive neighbor count");
    const int64_t* q_ids = preflight_optional_groups(q_groups, q.rows);
    const int64_t* r_ids = preflight_optional_groups(r_groups, r.rows);
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP indices = PROTECT(Rf_allocMatrix(INTSXP, count, (int)q.rows));
    SEXP distances = PROTECT(Rf_allocMatrix(REALSXP, count, (int)q.rows));
    int64_t* native_indices = (int64_t*)R_alloc(XLENGTH(indices), sizeof(*native_indices));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_nearest_neighbors(
            ctx, &q, &r, q_ids, r_ids, count, native_indices, REAL(distances));
    finish(ctx, status);
    for (R_xlen_t i = 0; i < XLENGTH(indices); ++i) INTEGER(indices)[i] = (int)native_indices[i];
    SET_VECTOR_ELT(result, 0, indices);
    SET_VECTOR_ELT(result, 1, distances);
    const char* const names[] = {"indices", "distances"};
    set_names(result, names, 2);
    UNPROTECT(3);
    return result;
}

SEXP r_n4m_preflight_contrast(SEXP targets, SEXP neighbors, SEXP groups, SEXP categorical) {
    const n4m_matrix_view_t transposed = preflight_matrix_view(neighbors);
    if (TYPEOF(targets) != REALSXP || XLENGTH(targets) != transposed.cols)
        Rf_error("Expected one target per neighbor-table row");
    const int64_t* indices = label_data(neighbors);
    const int64_t* ids = preflight_optional_groups(groups, transposed.cols);
    SEXP result = PROTECT(Rf_allocVector(REALSXP, 4));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_local_contrast(
            ctx, REAL(targets), indices, ids, transposed.cols, (int32_t)transposed.rows,
            Rf_asLogical(categorical), REAL(result));
    finish(ctx, status);
    UNPROTECT(1);
    return result;
}

SEXP r_n4m_preflight_pairs(SEXP query, SEXP reference, SEXP q_groups, SEXP r_groups,
                           SEXP tolerance, SEXP max_pairs) {
    const n4m_matrix_view_t q = preflight_matrix_view(query);
    const int self = reference == R_NilValue;
    const n4m_matrix_view_t r = self ? q : preflight_matrix_view(reference);
    const int64_t* q_ids = preflight_optional_groups(q_groups, q.rows);
    const int64_t* r_ids = self ? NULL : preflight_optional_groups(r_groups, r.rows);
    const int capacity = Rf_asInteger(max_pairs);
    const double limit = Rf_asReal(tolerance);
    if (capacity < 0) Rf_error("Invalid pair storage capacity");

    SEXP result = PROTECT(Rf_allocVector(VECSXP, 6));
    SEXP indices = PROTECT(Rf_allocMatrix(INTSXP, 2, capacity));
    SEXP distances = PROTECT(Rf_allocVector(REALSXP, capacity));
    SEXP query_flags = PROTECT(Rf_allocVector(LGLSXP, q.rows));
    SEXP reference_flags = PROTECT(Rf_allocVector(LGLSXP, self ? 0 : r.rows));
    int64_t* pairs = capacity ? (int64_t*)R_alloc(XLENGTH(indices), sizeof(*pairs)) : NULL;
    uint8_t* q_flags = (uint8_t*)R_alloc(q.rows, sizeof(*q_flags));
    uint8_t* r_flags = self ? NULL : (uint8_t*)R_alloc(r.rows, sizeof(*r_flags));
    int64_t counts[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_pairs_within_tolerance(
            ctx, &q, self ? NULL : &r, q_ids, r_ids, limit, capacity, pairs,
            capacity ? REAL(distances) : NULL, q_flags, r_flags, counts);
    finish(ctx, status);
    const int64_t stored = counts[0] < capacity ? counts[0] : capacity;
    for (R_xlen_t i = 0; i < 2 * stored; ++i) INTEGER(indices)[i] = (int)pairs[i];
    for (R_xlen_t i = 0; i < q.rows; ++i) LOGICAL(query_flags)[i] = q_flags[i];
    if (!self)
        for (R_xlen_t i = 0; i < r.rows; ++i) LOGICAL(reference_flags)[i] = r_flags[i];
    if (counts[0] > INT64_C(9007199254740992) || counts[1] > INT64_C(9007199254740992))
        Rf_error("Pair counts exceed the exact R numeric range");
    SET_VECTOR_ELT(result, 0, indices);
    SET_VECTOR_ELT(result, 1, distances);
    SET_VECTOR_ELT(result, 2, query_flags);
    SET_VECTOR_ELT(result, 3, reference_flags);
    SET_VECTOR_ELT(result, 4, Rf_ScalarReal((double)counts[0]));
    SET_VECTOR_ELT(result, 5, Rf_ScalarReal((double)counts[1]));
    const char* const names[] = {
        "pairs", "distances", "query_flags", "reference_flags", "total_pairs", "candidate_pairs"};
    set_names(result, names, 6);
    UNPROTECT(5);
    return result;
}

SEXP r_n4m_preflight_factor(SEXP codes, SEXP targets, SEXP categorical, SEXP permutations, SEXP seed) {
    const R_xlen_t n = XLENGTH(targets);
    if (TYPEOF(targets) != REALSXP || n < 2 || XLENGTH(codes) != n)
        Rf_error("Expected matching codes and targets");
    const int64_t* groups = label_data(codes);
    const int classes = Rf_asLogical(categorical), draws = Rf_asInteger(permutations);
    const uint64_t rng_seed = diagnostic_seed(seed);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, 10));
    int64_t counts[2];
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_preflight_factor_association(
            ctx, groups, REAL(targets), n, classes, draws, rng_seed, REAL(out), counts);
    finish(ctx, status);
    REAL(out)[8] = (double)counts[0];
    REAL(out)[9] = (double)counts[1];
    UNPROTECT(1);
    return out;
}

static const int64_t* mixed_group_codes(SEXP groups) {
    if (TYPEOF(groups) == REALSXP) {
        const double* values = REAL(groups);
        for (R_xlen_t i = 0; i < XLENGTH(groups); ++i)
            if (values[i] < 0 || values[i] > 9007199254740991.0)
                Rf_error("Use nonnegative exact group codes or decimal int64 strings");
        return label_data(groups);
    }
    if (TYPEOF(groups) != STRSXP) Rf_error("Expected numeric or decimal integer group codes");
    int64_t* codes = (int64_t*)R_alloc(XLENGTH(groups), sizeof(*codes));
    for (R_xlen_t i = 0; i < XLENGTH(groups); ++i) {
        SEXP text = STRING_ELT(groups, i);
        const char* p = text == NA_STRING ? "" : CHAR(text);
        if (!*p) Rf_error("Expected a nonnegative decimal int64 group code");
        int64_t value = 0;
        for (; *p; ++p) {
            if (*p < '0' || *p > '9' || value > (INT64_MAX - (*p - '0')) / 10)
                Rf_error("Expected a nonnegative decimal int64 group code");
            value = value * 10 + (*p - '0');
        }
        codes[i] = value;
    }
    return codes;
}

SEXP r_n4m_mixed_effects(SEXP x, SEXP y, SEXP groups, SEXP options) {
    if (!n4m_mixed_effects_backend_available_v1()) return R_NilValue;
    const n4m_matrix_view_t x_view = preflight_matrix_view(x);
    if (!Rf_isMatrix(groups) || TYPEOF(y) != REALSXP || TYPEOF(options) != VECSXP ||
        XLENGTH(options) != 5 || XLENGTH(y) != x_view.rows)
        Rf_error("Incompatible mixed-effects inputs");
    const int* g_dims = INTEGER(Rf_getAttrib(groups, R_DimSymbol));
    const int n = (int)x_view.rows, p = (int)x_view.cols, k = g_dims[1];
    if (g_dims[0] != n || n > 8192 || p > 64 || n * p > 262144 || k < 1 || k > 8)
        Rf_error("Invalid mixed-effects matrix dimensions");
    const int64_t* codes = mixed_group_codes(groups);
    const n4m_matrix_view_t y_view = {REAL(y), n, 1, 1, n, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t g_view = {(void*)codes, n, k, 1, n, N4M_DTYPE_I64, 0};
    n4m_mixed_effects_options_v1_t opt;
    finish(NULL, n4m_mixed_effects_options_init_v1(&opt));
    if (VECTOR_ELT(options, 0) != R_NilValue) opt.reml = Rf_asLogical(VECTOR_ELT(options, 0));
    if (VECTOR_ELT(options, 1) != R_NilValue) opt.max_evaluations = Rf_asInteger(VECTOR_ELT(options, 1));
    if (VECTOR_ELT(options, 2) != R_NilValue) opt.tolerance = Rf_asReal(VECTOR_ELT(options, 2));
    if (VECTOR_ELT(options, 3) != R_NilValue) opt.rank_tolerance = Rf_asReal(VECTOR_ELT(options, 3));
    if (VECTOR_ELT(options, 4) != R_NilValue) opt.boundary_tolerance = Rf_asReal(VECTOR_ELT(options, 4));

    SEXP result = PROTECT(Rf_allocVector(VECSXP, 5));
    SEXP beta = PROTECT(Rf_allocVector(REALSXP, p));
    SEXP covariance = PROTECT(Rf_allocMatrix(REALSXP, p, p));
    SEXP se = PROTECT(Rf_allocVector(REALSXP, p));
    SEXP variances = PROTECT(Rf_allocVector(REALSXP, k + 1));
    SEXP diagnostics = PROTECT(Rf_allocVector(REALSXP, 16));
    n4m_mixed_effects_summary_v1_t info = {0};
    info.struct_size = sizeof(info);
    finish(NULL, n4m_mixed_effects_fit_v1(
        &x_view, &y_view, &g_view, &opt, REAL(beta), p, REAL(covariance), p * p,
        REAL(se), p, REAL(variances), k + 1, &info));
    const double summary[] = {
        info.fit_state, info.reason, info.converged, info.singular, info.boundary,
        info.optimizer_status, (double)info.observations, (double)info.fixed_effects,
        (double)info.group_terms, (double)info.design_rank, (double)info.total_group_levels,
        (double)info.evaluations, info.objective, info.log_likelihood, info.residual_df,
        info.condition_number};
    for (int i = 0; i < 16; ++i) REAL(diagnostics)[i] = summary[i];
    SET_VECTOR_ELT(result, 0, beta);
    SET_VECTOR_ELT(result, 1, covariance);
    SET_VECTOR_ELT(result, 2, se);
    SET_VECTOR_ELT(result, 3, variances);
    SET_VECTOR_ELT(result, 4, diagnostics);
    const char* const names[] = {"beta", "covariance", "standard_errors", "variances", "diagnostics"};
    set_names(result, names, 5);
    UNPROTECT(6);
    return result;
}

SEXP r_n4m_fanova(SEXP x, SEXP y, SEXP feature_types, SEXP bounds,
                  SEXP x_validation, SEXP y_validation, SEXP counts, SEXP seed) {
    if (!n4m_fanova_backend_available_v1()) return R_NilValue;
    const n4m_matrix_view_t x_view = preflight_matrix_view(x);
    const n4m_matrix_view_t b_view = preflight_matrix_view(bounds);
    const int n = (int)x_view.rows, p = (int)x_view.cols;
    if (n < 2 || n > 8192 || p > 32 || TYPEOF(y) != REALSXP || XLENGTH(y) != n ||
        TYPEOF(feature_types) != REALSXP || XLENGTH(feature_types) != p ||
        TYPEOF(counts) != VECSXP || XLENGTH(counts) != 6 ||
        ((x_validation == R_NilValue) != (y_validation == R_NilValue)))
        Rf_error("Incompatible fANOVA inputs");
    uint32_t types[32];
    const double* selected_types = REAL(feature_types);
    for (int i = 0; i < p; ++i) {
        const double type = selected_types[i];
        if (!(type >= 0 && type <= 128) || trunc(type) != type)
            Rf_error("Expected feature codes from 0 to 128");
        types[i] = (uint32_t)type;
    }
    const n4m_matrix_view_t y_view = {REAL(y), n, 1, 1, n, N4M_DTYPE_F64, 0};
    n4m_matrix_view_t vx = {0}, vy = {0};
    const int validate = x_validation != R_NilValue;
    if (validate) {
        vx = preflight_matrix_view(x_validation);
        if (TYPEOF(y_validation) != REALSXP || XLENGTH(y_validation) != vx.rows)
            Rf_error("Expected one target per validation observation");
        vy = (n4m_matrix_view_t){REAL(y_validation), vx.rows, 1, 1, vx.rows, N4M_DTYPE_F64, 0};
    }
    n4m_fanova_options_v1_t options;
    finish(NULL, n4m_fanova_options_init_v1(&options));
    if (VECTOR_ELT(counts, 0) != R_NilValue) options.num_trees = Rf_asInteger(VECTOR_ELT(counts, 0));
    if (VECTOR_ELT(counts, 1) != R_NilValue) options.max_depth = Rf_asInteger(VECTOR_ELT(counts, 1));
    if (VECTOR_ELT(counts, 2) != R_NilValue) options.min_samples_leaf = Rf_asInteger(VECTOR_ELT(counts, 2));
    if (VECTOR_ELT(counts, 3) != R_NilValue) options.max_features = Rf_asInteger(VECTOR_ELT(counts, 3));
    if (VECTOR_ELT(counts, 4) != R_NilValue) options.max_order = Rf_asInteger(VECTOR_ELT(counts, 4));
    if (VECTOR_ELT(counts, 5) != R_NilValue) options.max_marginal_evaluations = Rf_asInteger(VECTOR_ELT(counts, 5));
    if (seed != R_NilValue) options.seed = diagnostic_seed(seed);

    SEXP result = PROTECT(Rf_allocVector(VECSXP, 3));
    SEXP main = PROTECT(Rf_allocMatrix(REALSXP, 2, p));
    SEXP shape = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(shape)[0] = 2;
    INTEGER(shape)[1] = p;
    INTEGER(shape)[2] = p;
    SEXP pairs = PROTECT(Rf_allocArray(REALSXP, shape));
    SEXP diagnostics = PROTECT(Rf_allocVector(REALSXP, 11));
    n4m_fanova_summary_v1_t info = {0};
    info.struct_size = sizeof(info);
    finish(NULL, n4m_fanova_fit_v1(
        &x_view, &y_view, &b_view, types, validate ? &vx : NULL, validate ? &vy : NULL,
        &options, REAL(main), p * 2, REAL(pairs), p * p * 2, &info));
    const double summary[] = {
        info.fit_state, (double)info.observations, (double)info.features, (double)info.trees,
        (double)info.informative_trees, (double)info.marginal_evaluations, info.mean_tree_variance,
        info.remainder_fraction, info.train_rmse, info.validation_rmse, info.validation_r2};
    for (int i = 0; i < 11; ++i) REAL(diagnostics)[i] = summary[i];
    SET_VECTOR_ELT(result, 0, main);
    SET_VECTOR_ELT(result, 1, pairs);
    SET_VECTOR_ELT(result, 2, diagnostics);
    const char* const names[] = {"main_effects", "pair_effects", "diagnostics"};
    set_names(result, names, 3);
    UNPROTECT(5);
    return result;
}

SEXP r_n4m_tree_shap(SEXP x, SEXP tree, SEXP feature_group, SEXP n_groups) {
    const n4m_matrix_view_t x_view = preflight_matrix_view(x);
    if (TYPEOF(tree) != VECSXP || XLENGTH(tree) != 11) Rf_error("Expected a flat tree ensemble");
    const SEXP offsets = VECTOR_ELT(tree, 0), feature = VECTOR_ELT(tree, 1);
    const SEXP threshold = VECTOR_ELT(tree, 2), left = VECTOR_ELT(tree, 3), right = VECTOR_ELT(tree, 4);
    const SEXP cover = VECTOR_ELT(tree, 5), values = VECTOR_ELT(tree, 6);
    const SEXP defaults = VECTOR_ELT(tree, 7), base = VECTOR_ELT(tree, 8);
    const n4m_matrix_view_t transposed_values = preflight_matrix_view(values);
    const int64_t nodes = XLENGTH(feature), trees = XLENGTH(offsets) - 1;
    const int count = Rf_asInteger(n_groups), outputs = (int)transposed_values.rows;
    if (trees < 1 || nodes < 1 || transposed_values.cols != nodes ||
        XLENGTH(left) != nodes || XLENGTH(right) != nodes ||
        TYPEOF(threshold) != REALSXP || XLENGTH(threshold) != nodes ||
        TYPEOF(cover) != REALSXP || XLENGTH(cover) != nodes ||
        (defaults != R_NilValue && (TYPEOF(defaults) != RAWSXP || XLENGTH(defaults) != nodes)) ||
        (base != R_NilValue && (TYPEOF(base) != REALSXP || XLENGTH(base) != outputs)) ||
        count < 1 || count > x_view.cols || (feature_group == R_NilValue && count != x_view.cols))
        Rf_error("Incompatible TreeSHAP inputs");
    const int64_t* tree_offsets = label_data(offsets);
    if (tree_offsets[trees] != nodes) Rf_error("Final tree offset must equal the node count");
    const int64_t* features = label_data(feature);
    const int64_t* children_l = label_data(left);
    const int64_t* children_r = label_data(right);
    const int64_t* groups = preflight_optional_groups(feature_group, x_view.cols);
    const int64_t n_predictions = x_view.rows * outputs;
    if (n_predictions > R_XLEN_T_MAX / count)
        Rf_error("TreeSHAP attribution dimensions exceed the R vector limit");
    const int64_t n_attributions = n_predictions * count;

    SEXP dims = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(dims)[0] = outputs;
    INTEGER(dims)[1] = count;
    INTEGER(dims)[2] = (int)x_view.rows;
    SEXP attributions = PROTECT(Rf_allocArray(REALSXP, dims));
    SEXP expected = PROTECT(Rf_allocMatrix(REALSXP, outputs, (int)x_view.rows));
    SEXP predictions = PROTECT(Rf_allocMatrix(REALSXP, outputs, (int)x_view.rows));
    const int decision = Rf_asInteger(VECTOR_ELT(tree, 9));
    const double scale = Rf_asReal(VECTOR_ELT(tree, 10));
    n4m_context_t* ctx = NULL;
    n4m_status_t status = n4m_context_create(&ctx);
    if (status == N4M_OK)
        status = n4m_explain_tree_path_dependent_v1(
            ctx, &x_view, trees, tree_offsets, features, REAL(threshold),
            children_l, children_r, defaults == R_NilValue ? NULL : RAW(defaults),
            REAL(cover), REAL(values), outputs, decision,
            base == R_NilValue ? NULL : REAL(base), scale, groups, count,
            REAL(attributions), n_attributions, REAL(expected), n_predictions,
            REAL(predictions), n_predictions);
    finish(ctx, status);
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 3));
    SET_VECTOR_ELT(result, 0, attributions);
    SET_VECTOR_ELT(result, 1, expected);
    SET_VECTOR_ELT(result, 2, predictions);
    const char* const names[] = {"attributions", "expected", "predictions"};
    set_names(result, names, 3);
    UNPROTECT(5);
    return result;
}

typedef struct {
    SEXP x, background, groups, options, predict;
    n4m_context_t* ctx;
    n4m_explain_session_t* session;
} shap_call_t;

static void shap_cleanup(void* data, Rboolean jump) {
    shap_call_t* call = data;
    (void)jump;
    n4m_explain_session_destroy(call->session);
    n4m_context_destroy(call->ctx);
}

static void shap_check(n4m_context_t* ctx, n4m_status_t status) {
    if (status != N4M_OK) {
        const char* message = ctx ? n4m_context_last_error(ctx) : NULL;
        Rf_error("%s: %s", n4m_status_to_string(status), message ? message : "");
    }
}

static R_xlen_t shap_cells(R_xlen_t outer, R_xlen_t inner) {
    if (inner > 0 && outer > R_XLEN_T_MAX / inner)
        Rf_error("SHAP allocation dimensions overflow");
    return outer * inner;
}

static SEXP run_shap(void* data) {
    shap_call_t* call = data;
    const int* shape = INTEGER(Rf_getAttrib(call->x, R_DimSymbol));
    const int* bg_shape = INTEGER(Rf_getAttrib(call->background, R_DimSymbol));
    const int rows = shape[0], features = shape[1];
    const n4m_matrix_view_t x = {REAL(call->x), rows, features, 1, rows, N4M_DTYPE_F64, 0};
    const n4m_matrix_view_t bg = {REAL(call->background), bg_shape[0], bg_shape[1],
                                  1, bg_shape[0], N4M_DTYPE_F64, 0};
    int groups = features;
    const int64_t* codes = NULL;
    if (call->groups != R_NilValue) {
        if (XLENGTH(call->groups) != features) Rf_error("Expected one group code per feature");
        codes = label_data(call->groups);
        groups = 0;
        for (int j = 0; j < features; ++j) {
            if (codes[j] < 0 || codes[j] >= features) Rf_error("Invalid SHAP group code");
            if (codes[j] >= groups) groups = (int)codes[j] + 1;
        }
    }

    n4m_explain_options_v1_t options;
    shap_check(NULL, n4m_explain_options_init_v1(&options));
    options.method = INTEGER(VECTOR_ELT(call->options, 0))[0];
    options.baseline = INTEGER(VECTOR_ELT(call->options, 1))[0];
    const int outputs = INTEGER(VECTOR_ELT(call->options, 2))[0];
    options.n_outputs = outputs;
    options.n_permutations = INTEGER(VECTOR_ELT(call->options, 3))[0];
    options.n_coalitions = INTEGER(VECTOR_ELT(call->options, 4))[0];
    options.max_batch_rows = INTEGER(VECTOR_ELT(call->options, 5))[0];
    options.seed = (uint64_t)REAL(VECTOR_ELT(call->options, 6))[0];

    shap_check(NULL, n4m_context_create(&call->ctx));
    shap_check(call->ctx, n4m_explain_session_create_v1(call->ctx, &x, &bg, codes, groups,
                                                       &options, &call->session));
    int64_t evaluations;
    shap_check(NULL, n4m_explain_session_info_v1(call->session, NULL, NULL, NULL, NULL,
                                                &evaluations));
    const int capacity = (int)(evaluations < options.max_batch_rows
                                    ? evaluations : options.max_batch_rows);
    double* batch = (double*)R_alloc(shap_cells(capacity, features), sizeof(double));
    double* predictions = (double*)R_alloc(shap_cells(capacity, outputs), sizeof(double));
    while (1) {
        int64_t written;
        R_CheckUserInterrupt();
        shap_check(call->ctx, n4m_explain_session_next_batch_v1(call->ctx, call->session,
                                                              batch, capacity, &written));
        if (written == 0) break;
        SEXP input = PROTECT(Rf_allocMatrix(REALSXP, (int)written, features));
        for (int64_t i = 0; i < written; ++i)
            for (int j = 0; j < features; ++j)
                REAL(input)[j * written + i] = batch[i * features + j];
        SEXP expression = PROTECT(Rf_lang2(call->predict, input));
        SEXP prediction = PROTECT(Rf_eval(expression, R_GlobalEnv));
        if (TYPEOF(prediction) != REALSXP || !Rf_isMatrix(prediction))
            Rf_error("Expected a numeric SHAP prediction matrix");
        const int* pred_shape = INTEGER(Rf_getAttrib(prediction, R_DimSymbol));
        if (pred_shape[0] != written || pred_shape[1] != outputs)
            Rf_error("SHAP predictor returned an incompatible prediction shape");
        const double* pred_data = REAL(prediction);
        for (int64_t i = 0; i < written; ++i)
            for (int o = 0; o < outputs; ++o)
                predictions[i * outputs + o] = pred_data[o * written + i];
        shap_check(call->ctx, n4m_explain_session_submit_v1(call->ctx, call->session,
                                                          predictions, written));
        UNPROTECT(3);
    }

    const R_xlen_t n_predictions = shap_cells(rows, outputs);
    const R_xlen_t n_attributions = shap_cells(n_predictions, groups);
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 4));
    const char* names[] = {"attributions", "expected", "predictions", "std_error"};
    set_names(result, names, 4);
    SEXP dims = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(dims)[0] = outputs;
    INTEGER(dims)[1] = groups;
    INTEGER(dims)[2] = rows;
    SEXP attributions = PROTECT(Rf_allocArray(REALSXP, dims));
    SEXP expected = PROTECT(Rf_allocMatrix(REALSXP, outputs, rows));
    SEXP predicted = PROTECT(Rf_allocMatrix(REALSXP, outputs, rows));
    const int has_error = options.method == N4M_EXPLAIN_PERMUTATION_SHAP;
    SEXP errors = PROTECT(has_error ? Rf_allocArray(REALSXP, dims) : R_NilValue);
    shap_check(call->ctx, n4m_explain_session_result_v1(
        call->ctx, call->session, REAL(attributions), n_attributions,
        REAL(expected), n_predictions, REAL(predicted), n_predictions,
        has_error ? REAL(errors) : NULL, has_error ? n_attributions : 0));
    SET_VECTOR_ELT(result, 0, attributions);
    SET_VECTOR_ELT(result, 1, expected);
    SET_VECTOR_ELT(result, 2, predicted);
    SET_VECTOR_ELT(result, 3, errors);
    UNPROTECT(6);
    return result;
}

SEXP r_n4m_model_agnostic_shap(SEXP x, SEXP background, SEXP groups, SEXP options,
                              SEXP predict) {
    shap_call_t call = {x, background, groups, options, predict, NULL, NULL};
    return R_UnwindProtect(run_shap, &call, shap_cleanup, &call, NULL);
}
