/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "nirs_metrics.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static n4m_status_t check_inputs(const double* y_true, const double* y_pred,
                                  int64_t n, const double* out) {
    if (y_true == NULL || y_pred == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n <= 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Reject nonfinite inputs before any kernel can write the caller's output.
     * Finite degenerate ratios may still intentionally produce +Inf. */
    for (int64_t i = 0; i < n; ++i) {
        if (!isfinite(y_true[i]) || !isfinite(y_pred[i])) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

n4m_status_t n4m_metric_rmse_impl(const double* y_true, const double* y_pred,
                                   int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    double sse = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = y_true[i] - y_pred[i];
        sse += d * d;
    }
    *out = sqrt(sse / (double)n);
    return N4M_OK;
}

n4m_status_t n4m_metric_mae_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    double sae = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sae += fabs(y_true[i] - y_pred[i]);
    }
    *out = sae / (double)n;
    return N4M_OK;
}

n4m_status_t n4m_metric_bias_impl(const double* y_true, const double* y_pred,
                                   int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    double sum_dev = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum_dev += y_pred[i] - y_true[i];
    }
    *out = sum_dev / (double)n;
    return N4M_OK;
}

n4m_regression_sums n4m_regression_sums_impl(const double* y_true, const double* y_pred,
                                           int64_t n) {
    // Shift by the first value before accumulating either mean. An exactly
    // constant target or residual then has exactly zero dispersion.
    const double y0 = y_true[0];
    const double e0 = y_pred[0] - y0;
    double y_sum = 0.0;
    double e_sum = 0.0;
    n4m_regression_sums sums = {0.0, 0.0, 0.0};
    for (int64_t i = 0; i < n; ++i) {
        const double e = y_pred[i] - y_true[i];
        y_sum += y_true[i] - y0;
        e_sum += e - e0;
        sums.sse += e * e;
    }
    const double mean_y = y_sum / (double)n;
    const double mean_e = e_sum / (double)n;
    for (int64_t i = 0; i < n; ++i) {
        const double y = (y_true[i] - y0) - mean_y;
        const double e = ((y_pred[i] - y_true[i]) - e0) - mean_e;
        sums.target_ss += y * y;
        sums.residual_ss += e * e;
    }
    return sums;
}

double n4m_metric_sd_from_ss(double centered_ss, int64_t n, int ddof) {
    return n > ddof ? sqrt(centered_ss / (double)(n - ddof)) : nan("");
}

double n4m_metric_rpd_from_sums(n4m_regression_sums sums, int64_t n) {
    if (sums.residual_ss == 0.0 && (n > 1 || sums.sse == 0.0)) return HUGE_VAL;
    return n4m_metric_sd_from_ss(sums.target_ss, n, 1)
        / n4m_metric_sd_from_ss(sums.residual_ss, n, 1);
}

double n4m_metric_r2_from_sums(double sse, double sst) {
    if (sst == 0.0) return sse == 0.0 ? 1.0 : 0.0;
    return 1.0 - sse / sst;
}

double n4m_metric_correlation_squared_impl(const double* y_true, const double* y_pred, int64_t n) {
    double sum_true = 0.0, sum_pred = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum_true += y_true[i] - y_true[0];
        sum_pred += y_pred[i] - y_pred[0];
    }
    const double mean_true = sum_true / (double)n;
    const double mean_pred = sum_pred / (double)n;
    double ss_true = 0.0, ss_pred = 0.0, cov = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double yt = (y_true[i] - y_true[0]) - mean_true;
        const double yp = (y_pred[i] - y_pred[0]) - mean_pred;
        ss_true += yt * yt;
        ss_pred += yp * yp;
        cov += yt * yp;
    }
    if (ss_true == 0.0 || ss_pred == 0.0) return nan("");
    const double r = (cov / sqrt(ss_true)) / sqrt(ss_pred);
    return fabs(r) > 1.0 ? 1.0 : r * r;
}

n4m_status_t n4m_metric_sep_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    *out = n4m_metric_sd_from_ss(n4m_regression_sums_impl(y_true, y_pred, n).residual_ss,
                                n, 1);
    return N4M_OK;
}

n4m_status_t n4m_metric_rpd_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    *out = n4m_metric_rpd_from_sums(n4m_regression_sums_impl(y_true, y_pred, n), n);
    return N4M_OK;
}

/* Helper: NumPy linear-interpolation percentile on a sorted array. */
static double linear_quantile(const double* sorted, int64_t n, double q) {
    /* q in [0, 1].  pos = q * (n - 1). */
    const double pos = q * (double)(n - 1);
    const int64_t lo = (int64_t)floor(pos);
    const int64_t hi = (int64_t)ceil(pos);
    if (lo == hi) return sorted[lo];
    const double frac = pos - (double)lo;
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

static int dbl_cmp(const void* a, const void* b) {
    const double da = *(const double*)a;
    const double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

n4m_status_t n4m_metric_rpiq_impl(const double* y_true, const double* y_pred,
                                   int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    /* RMSE. */
    double sse = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = y_true[i] - y_pred[i];
        sse += d * d;
    }
    const double rmse = sqrt(sse / (double)n);
    /* IQR = q75 - q25 via NumPy linear interpolation. */
    double* sorted = (double*)malloc((size_t)n * sizeof(double));
    if (sorted == NULL) return N4M_ERR_OUT_OF_MEMORY;
    memcpy(sorted, y_true, (size_t)n * sizeof(double));
    qsort(sorted, (size_t)n, sizeof(double), dbl_cmp);
    const double q25 = linear_quantile(sorted, n, 0.25);
    const double q75 = linear_quantile(sorted, n, 0.75);
    const double iqr = q75 - q25;
    free(sorted);
    if (rmse == 0.0) {
        *out = HUGE_VAL;
    } else {
        *out = iqr / rmse;
    }
    return N4M_OK;
}

n4m_status_t n4m_metric_r2_impl(const double* y_true, const double* y_pred,
                                 int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    const n4m_regression_sums sums = n4m_regression_sums_impl(y_true, y_pred, n);
    *out = n4m_metric_r2_from_sums(sums.sse, sums.target_ss);
    return N4M_OK;
}

n4m_status_t n4m_metric_nrmse_impl(const double* y_true, const double* y_pred,
                                    int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    double sse = 0.0;
    double sum_y = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = y_true[i] - y_pred[i];
        sse += d * d;
        sum_y += y_true[i];
    }
    const double rmse   = sqrt(sse / (double)n);
    const double mean_y = sum_y / (double)n;
    if (mean_y == 0.0) {
        *out = HUGE_VAL;
    } else {
        *out = rmse / mean_y;
    }
    return N4M_OK;
}
