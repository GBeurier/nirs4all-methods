/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * NIRS regression metrics — pure closed-form arithmetic over (y_true, y_pred).
 *
 * Default SD and SEP use the sample divisor (n - 1).
 *
 * All functions:
 *   - Return N4M_ERR_NULL_POINTER when any of y_true, y_pred, out is NULL.
 *   - Return N4M_ERR_INVALID_ARGUMENT when n <= 0.
 *   - Write the metric into *out and return N4M_OK on success.
 *   - Use NumPy "divide by zero → +inf, 0/0 → nan" semantics where the
 *     reference Python helper does the same; documented per function below.
 */
#ifndef N4M_CORE_UTILITIES_NIRS_METRICS_H
#define N4M_CORE_UTILITIES_NIRS_METRICS_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RMSE = sqrt(mean((y_pred - y_true)^2)). */
n4m_status_t n4m_metric_rmse_impl(const double* y_true, const double* y_pred,
                                   int64_t n, double* out);

/* MAE = mean(|y_pred - y_true|). */
n4m_status_t n4m_metric_mae_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out);

/* Bias = mean(y_pred - y_true). */
n4m_status_t n4m_metric_bias_impl(const double* y_true, const double* y_pred,
                                   int64_t n, double* out);

typedef struct {
    double value;
    int exponent;
} n4m_squared_sum;

typedef struct {
    n4m_squared_sum sse;
    n4m_squared_sum target_ss;
    n4m_squared_sum residual_ss;
    int scaled;
} n4m_regression_sums;

/* Inputs must already have been validated as finite and n must be positive. */
n4m_regression_sums n4m_regression_sums_impl(const double* y_true, const double* y_pred,
                                           int64_t n);
double n4m_metric_sd_from_ss(n4m_squared_sum ss, int64_t n, int ddof);
double n4m_metric_sd_ratio(n4m_squared_sum num, int num_ddof, n4m_squared_sum den, int den_ddof,
                           int64_t n);
double n4m_metric_rpd_from_sums(n4m_regression_sums sums, int64_t n);
double n4m_metric_r2_from_sums(n4m_regression_sums sums);
void n4m_metric_r2_scaled(n4m_squared_sum sse, n4m_squared_sum sst, double* value, double* exp2);
void n4m_metric_calibration_scaled(const double* y_true, const double* y_pred, int64_t n,
                                  double* slope, double* intercept);
/* Signed Pearson correlation in [-1, 1]; NaN when either series is constant. */
double n4m_metric_correlation_impl(const double* y_true, const double* y_pred, int64_t n);

typedef struct {
    double mse;                /* SSE / n */
    double max_error;          /* max |error| */
    double median_ae;          /* median |error|, midpoint for even n */
    double mape;               /* mean |error| / max(|y_true|, DBL_EPSILON), a fraction */
    double explained_variance; /* 1 - Var(error) / Var(y_true); constant target: 1 or 0 */
    double consistency;        /* 1 - RMSE / population SD(y_true); constant target: 0 */
    double nmse;               /* MSE / population Var(y_true); constant target: +inf */
    double nrmse_range;        /* RMSE / target range, +inf for a constant target */
    double nmae;               /* MAE / (max - min of y_true); constant target: +inf */
} n4m_descriptive_metrics;

/* Inputs must already have been validated as finite and n must be positive.
 * `sums` and `mae` are the values n4m_regression_sums_impl and
 * n4m_metric_mae_impl give for the same series. */
n4m_status_t n4m_metric_descriptive_impl(const double* y_true, const double* y_pred, int64_t n,
                                         n4m_regression_sums sums, double mae,
                                         n4m_descriptive_metrics* out);

/* SEP = sample SD(y_pred - y_true), undefined for one observation. */
n4m_status_t n4m_metric_sep_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out);

/* RPD = sample SD(y_true) / SEP, with zero SEP mapped to +infinity.
 * A perfect singleton also returns +infinity. */
n4m_status_t n4m_metric_rpd_impl(const double* y_true, const double* y_pred,
                                  int64_t n, double* out);

/* RPIQ = IQR(y_true) / RMSE. IQR via NumPy's "linear" interpolation
 * (np.percentile default).  If RMSE == 0 returns +inf. */
n4m_status_t n4m_metric_rpiq_impl(const double* y_true, const double* y_pred,
                                   int64_t n, double* out);

/* R² = 1 - SSE / SST. SST = sum((y_true - mean(y_true))^2). Constant-y
 * case (SST == 0) follows the sklearn convention: returns 1.0 when SSE == 0
 * (perfect prediction of a constant), 0.0 when SSE > 0 (any non-zero
 * residual against a constant ground truth gets no credit). */
n4m_status_t n4m_metric_r2_impl(const double* y_true, const double* y_pred,
                                 int64_t n, double* out);

/* NRMSE = RMSE / mean(y_true). If mean == 0 returns +inf. Matches the
 * Python implementation which divides by `np.mean(y_true)`. */
n4m_status_t n4m_metric_nrmse_impl(const double* y_true, const double* y_pred,
                                    int64_t n, double* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_UTILITIES_NIRS_METRICS_H */
