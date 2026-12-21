/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
#include "nirs_metrics.h"

#include <float.h>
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

/* Normalize differences rather than operands when subtraction is representable.
 * This keeps small changes around a common offset and scales independently
 * for each series, including a tiny target paired with a large prediction. */
static double scaled_difference(double a, double b, int exponent) {
    const double d = a - b;
    if (isfinite(d)) return scalbn(d, -exponent);
    return scalbn(a, -exponent) - scalbn(b, -exponent);
}

static int difference_exponent(const double* a, const double* b, int64_t n, int shift) {
    double magnitude = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        magnitude = fmax(magnitude, fabs(a[i] - b[shift ? 0 : i]));
    }
    int exponent = 0;
    if (!isfinite(magnitude)) return DBL_MAX_EXP + 1;
    if (magnitude == 0.0) return DBL_MIN_EXP - DBL_MANT_DIG;
    frexp(magnitude, &exponent);
    return exponent;
}

static int value_exponent(const double* values, int64_t n) {
    double magnitude = 0.0;
    for (int64_t i = 0; i < n; ++i) magnitude = fmax(magnitude, fabs(values[i]));
    int exponent = 0;
    frexp(magnitude, &exponent);
    return exponent;
}

static n4m_regression_sums scaled_sums(const double* y, const double* p, int64_t n) {
    const int se = difference_exponent(p, y, n, 0);
    const int te = difference_exponent(y, y, n, 1);
    const int pe = difference_exponent(p, p, n, 1);
    const int re = pe > te ? pe : te;
    n4m_regression_sums sums = {{0.0, 2 * se}, {0.0, 2 * te}, {0.0, 2 * re}, 1};
    double ys = 0.0, rs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = scaled_difference(p[i], y[i], se);
        const double yd = scaled_difference(y[i], y[0], te);
        ys += yd;
        rs += scaled_difference(p[i], p[0], re) - scalbn(yd, te - re);
        sums.sse.value += e * e;
    }
    const double ym = ys / (double)n, rm = rs / (double)n;
    for (int64_t i = 0; i < n; ++i) {
        const double yd = scaled_difference(y[i], y[0], te);
        const double y_shift = yd - ym;
        const double r_shift = (scaled_difference(p[i], p[0], re) - scalbn(yd, te - re)) - rm;
        sums.target_ss.value += y_shift * y_shift;
        sums.residual_ss.value += r_shift * r_shift;
    }
    return sums;
}

n4m_regression_sums n4m_regression_sums_impl(const double* y_true, const double* y_pred,
                                           int64_t n) {
    // Shift by the first value before accumulating either mean. An exactly
    // constant target or residual then has exactly zero dispersion.
    const double y0 = y_true[0];
    const double e0 = y_pred[0] - y0;
    double y_sum = 0.0, e_sum = 0.0;
    int target_varies = 0, residual_varies = 0, imperfect = 0;
    n4m_regression_sums sums = {{0.0, 0}, {0.0, 0}, {0.0, 0}, 0};
    for (int64_t i = 0; i < n; ++i) {
        const double e = y_pred[i] - y_true[i];
        target_varies |= y_true[i] != y0;
        residual_varies |= e != e0;
        imperfect |= e != 0.0;
        y_sum += y_true[i] - y0;
        e_sum += e - e0;
        sums.sse.value += e * e;
    }
    const double mean_y = y_sum / (double)n;
    const double mean_e = e_sum / (double)n;
    for (int64_t i = 0; i < n; ++i) {
        const double y = (y_true[i] - y0) - mean_y;
        const double e = ((y_pred[i] - y_true[i]) - e0) - mean_e;
        sums.target_ss.value += y * y;
        sums.residual_ss.value += e * e;
    }
    // Preserve the original accumulation order at ordinary scales.
    // Retry before forming ratios or RMS values from rounded subnormal sums.
    const double floor = 16.0 * DBL_MIN * (double)n;
    if (!isfinite(sums.sse.value) || !isfinite(sums.target_ss.value) ||
        !isfinite(sums.residual_ss.value) || (imperfect && sums.sse.value < floor) ||
        (target_varies && sums.target_ss.value < floor) ||
        (residual_varies && sums.residual_ss.value < floor)) {
        return scaled_sums(y_true, y_pred, n);
    }
    return sums;
}

double n4m_metric_sd_from_ss(n4m_squared_sum ss, int64_t n, int ddof) {
    return n > ddof ? scalbn(sqrt(ss.value / (double)(n - ddof)), ss.exponent / 2) : nan("");
}

double n4m_metric_sd_ratio(n4m_squared_sum num, int num_ddof, n4m_squared_sum den, int den_ddof,
                           int64_t n) {
    const double a = n4m_metric_sd_from_ss((n4m_squared_sum){num.value, 0}, n, num_ddof);
    const double b = n4m_metric_sd_from_ss((n4m_squared_sum){den.value, 0}, n, den_ddof);
    return scalbn(a / b, (num.exponent - den.exponent) / 2);
}

double n4m_metric_rpd_from_sums(n4m_regression_sums sums, int64_t n) {
    if (sums.residual_ss.value == 0.0 && (n > 1 || sums.sse.value == 0.0)) return HUGE_VAL;
    return n4m_metric_sd_ratio(sums.target_ss, 1, sums.residual_ss, 1, n);
}

void n4m_metric_r2_scaled(n4m_squared_sum sse, n4m_squared_sum sst, double* value, double* exp2) {
    *exp2 = 0.0;
    if (sst.value == 0.0 || sse.value == 0.0) {
        *value = sse.value == 0.0 ? 1.0 : 0.0;
        return;
    }
    int es = 0, et = 0;
    const double ms = frexp(sse.value, &es), mt = frexp(sst.value, &et);
    const int exponent = es - et + sse.exponent - sst.exponent;
    if (exponent < 1000) {
        const double ratio = sse.exponent == sst.exponent ? sse.value / sst.value
                                                        : scalbn(ms / mt, exponent);
        *value = 1.0 - ratio;
    } else {
        // At this magnitude subtracting from one rounds to the negated ratio.
        int e = 0;
        *value = -frexp(ms / mt, &e);
        *exp2 = (double)(exponent + e);
    }
}

double n4m_metric_r2_from_sums(n4m_regression_sums sums) {
    double value, exp2;
    n4m_metric_r2_scaled(sums.sse, sums.target_ss, &value, &exp2);
    return scalbn(value, (int)exp2);
}

static double residual_mean(const double* y, const double* p, int64_t n, int absolute) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = p[i] - y[i];
        sum += absolute ? fabs(e) : e;
    }
    if (isfinite(sum)) return sum / (double)n;
    const int exponent = difference_exponent(p, y, n, 0);
    sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = scaled_difference(p[i], y[i], exponent);
        sum += absolute ? fabs(e) : e;
    }
    return scalbn(sum / (double)n, exponent);
}

n4m_status_t n4m_metric_rmse_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    *out = n4m_metric_sd_from_ss(n4m_regression_sums_impl(y_true, y_pred, n).sse, n, 0);
    return N4M_OK;
}

n4m_status_t n4m_metric_mae_impl(const double* y_true, const double* y_pred,
                                 int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    *out = residual_mean(y_true, y_pred, n, 1);
    return N4M_OK;
}

n4m_status_t n4m_metric_bias_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    *out = residual_mean(y_true, y_pred, n, 0);
    return N4M_OK;
}

static double scaled_mean(const double* y, int64_t n, int exponent) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += scalbn(y[i], -exponent);
    return sum / (double)n;
}

static double clamped_correlation(double cov, double ss_true, double ss_pred) {
    const double r = (cov / sqrt(ss_true)) / sqrt(ss_pred);
    return fabs(r) > 1.0 ? copysign(1.0, r) : r;
}

/* Signed correlation, or the regression of y on p in the scaled units. */
static double standardized_covariance(const double* y, const double* p, int64_t n,
                                      int te, int pe, int correlation) {
    double ys = 0.0, ps = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        ys += scaled_difference(y[i], y[0], te);
        ps += scaled_difference(p[i], p[0], pe);
    }
    const double ym = ys / (double)n, pm = ps / (double)n;
    double yt = 0.0, pt = 0.0, cov = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double dy = scaled_difference(y[i], y[0], te) - ym;
        const double dp = scaled_difference(p[i], p[0], pe) - pm;
        yt += dy * dy;
        pt += dp * dp;
        cov += dy * dp;
    }
    if (!correlation) return pt == 0.0 ? 0.0 : cov / pt;
    if (yt == 0.0 || pt == 0.0) return nan("");
    return clamped_correlation(cov, yt, pt);
}

void n4m_metric_calibration_scaled(const double* y, const double* p, int64_t n,
                                  double* slope, double* intercept) {
    const int te = difference_exponent(y, y, n, 1), pe = difference_exponent(p, p, n, 1);
    const double ratio = standardized_covariance(y, p, n, te, pe, 0);
    *slope = scalbn(ratio, te - pe);
    const int ym = value_exponent(y, n), pm = value_exponent(p, n);
    const int sp = ratio == 0.0 ? ym : pm + te - pe;
    const int ie = ym > sp ? ym : sp;
    *intercept = scalbn(scalbn(scaled_mean(y, n, ym), ym - ie) -
                        scalbn(ratio * scaled_mean(p, n, pm), sp - ie), ie);
}

double n4m_metric_correlation_impl(const double* y_true, const double* y_pred, int64_t n) {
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
    const double floor = 16.0 * DBL_MIN * (double)n;
    if (ss_true < floor || ss_pred < floor || !isfinite(ss_true) || !isfinite(ss_pred)) {
        return standardized_covariance(y_true, y_pred, n, difference_exponent(y_true, y_true, n, 1),
                                       difference_exponent(y_pred, y_pred, n, 1), 1);
    }
    return clamped_correlation(cov, ss_true, ss_pred);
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
    const n4m_regression_sums sums = n4m_regression_sums_impl(y_true, y_pred, n);
    const double rmse = sqrt(sums.sse.value / (double)n);
    /* IQR = q75 - q25 via NumPy linear interpolation. */
    double* sorted = (double*)malloc((size_t)n * sizeof(double));
    if (sorted == NULL) return N4M_ERR_OUT_OF_MEMORY;
    memcpy(sorted, y_true, (size_t)n * sizeof(double));
    qsort(sorted, (size_t)n, sizeof(double), dbl_cmp);
    int exponent = 0;
    if (sums.scaled) {
        exponent = value_exponent(y_true, n);
        for (int64_t i = 0; i < n; ++i) sorted[i] = scalbn(sorted[i], -exponent);
    }
    const double q25 = linear_quantile(sorted, n, 0.25);
    const double q75 = linear_quantile(sorted, n, 0.75);
    const double iqr = q75 - q25;
    free(sorted);
    if (rmse == 0.0) {
        *out = HUGE_VAL;
    } else {
        *out = scalbn(iqr / rmse, exponent - sums.sse.exponent / 2);
    }
    return N4M_OK;
}

n4m_status_t n4m_metric_r2_impl(const double* y_true, const double* y_pred,
                                 int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    const n4m_regression_sums sums = n4m_regression_sums_impl(y_true, y_pred, n);
    *out = n4m_metric_r2_from_sums(sums);
    return N4M_OK;
}

n4m_status_t n4m_metric_nrmse_impl(const double* y_true, const double* y_pred,
                                    int64_t n, double* out) {
    const n4m_status_t s = check_inputs(y_true, y_pred, n, out);
    if (s != N4M_OK) return s;
    const n4m_regression_sums sums = n4m_regression_sums_impl(y_true, y_pred, n);
    double sum_y = 0.0;
    for (int64_t i = 0; i < n; ++i) sum_y += y_true[i];
    int exponent = 0;
    double mean = sum_y / (double)n;
    if (sums.scaled || !isfinite(sum_y)) {
        exponent = value_exponent(y_true, n);
        mean = scaled_mean(y_true, n, exponent);
    }
    *out = mean == 0.0 ? HUGE_VAL : scalbn(sqrt(sums.sse.value / (double)n) / mean,
                                          sums.sse.exponent / 2 - exponent);
    return N4M_OK;
}

n4m_status_t n4m_metric_descriptive_impl(const double* y_true, const double* y_pred, int64_t n,
                                         n4m_regression_sums sums, double mae,
                                         n4m_descriptive_metrics* out) {
    double* errors = (double*)malloc((size_t)n * sizeof(double));
    if (errors == NULL) return N4M_ERR_OUT_OF_MEMORY;
    double largest = 0.0, relative = 0.0, low = y_true[0], high = y_true[0];
    for (int64_t i = 0; i < n; ++i) {
        const double e = fabs(y_pred[i] - y_true[i]);
        errors[i] = e;
        largest = fmax(largest, e);
        const double denominator = fmax(fabs(y_true[i]), DBL_EPSILON);
        relative += isfinite(e) ? e / denominator
                                : fabs(y_pred[i] / denominator - y_true[i] / denominator);
        low = fmin(low, y_true[i]);
        high = fmax(high, y_true[i]);
    }
    /* Halving is enough to represent any difference of two finite doubles. */
    const int error_exponent = isfinite(largest) ? 0 : 1;
    if (error_exponent != 0) {
        for (int64_t i = 0; i < n; ++i) {
            errors[i] = fabs(scaled_difference(y_pred[i], y_true[i], error_exponent));
        }
    }
    if (!isfinite(relative)) {
        /* The mean may be representable even when the sum of ratios is not. */
        relative = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double denominator = fmax(fabs(y_true[i]), DBL_EPSILON);
            relative += scalbn((errors[i] / (double)n) / denominator, error_exponent);
        }
        out->mape = relative;
    } else {
        out->mape = relative / (double)n;
    }
    qsort(errors, (size_t)n, sizeof(double), dbl_cmp);
    out->median_ae = scalbn(linear_quantile(errors, n, 0.5), error_exponent);
    free(errors);
    out->max_error = largest;
    out->mse = scalbn(sums.sse.value / (double)n, sums.sse.exponent);

    /* Same zero-numerator and zero-denominator convention as R², on centred residuals. */
    n4m_regression_sums centred = sums;
    centred.sse = sums.residual_ss;
    out->explained_variance = n4m_metric_r2_from_sums(centred);

    if (sums.target_ss.value == 0.0) {
        out->consistency = 0.0;
        out->nmse = HUGE_VAL;
        out->nmae = HUGE_VAL;
        out->nrmse_range = HUGE_VAL;
        return N4M_OK;
    }
    out->consistency = 1.0 - n4m_metric_sd_ratio(sums.sse, 0, sums.target_ss, 0, n);
    out->nmse = scalbn(sums.sse.value / sums.target_ss.value,
                       sums.sse.exponent - sums.target_ss.exponent);
    const int range_exponent = difference_exponent(&high, &low, 1, 0);
    const double range = scaled_difference(high, low, range_exponent);
    if (!isfinite(mae) || (mae < DBL_MIN && largest > 0.0)) {
        /* Normalize before forming a mean outside the normal binary64 range. */
        double scaled_sum = 0.0;
        for (int64_t i = 0; i < n; ++i)
            scaled_sum += fabs(scaled_difference(y_pred[i], y_true[i], range_exponent));
        out->nmae = (scaled_sum / (double)n) / range;
    } else {
        out->nmae = scalbn(mae, -range_exponent) / range;
    }
    out->nrmse_range = scalbn(sqrt(sums.sse.value / (double)n) / range,
                              sums.sse.exponent / 2 - range_exponent);
    return N4M_OK;
}
