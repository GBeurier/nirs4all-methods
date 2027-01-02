/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * XOutlierFilter — reference engine for six X-based outlier detectors.
 *
 * Each method holds its own fitted-state branch and shares only the
 * matrix-shape bookkeeping. See x_outlier.h for the public contract.
 *
 * Threshold semantics:
 *   - mahalanobis / robust_mahalanobis : if !use_threshold,
 *       threshold = sqrt(chi2_inv(0.975, p)) where p = effective dimension.
 *   - pca_residual / pca_leverage      : if !use_threshold,
 *       threshold = 95th percentile of training distance.
 *   - isolation_forest / lof           : threshold is the contamination
 *       quantile of training scores; user-supplied threshold overrides.
 *
 * Pure C, INTERNAL.
 */

#include "x_outlier.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/distributions.h"
#include "core/common/linalg.h"
#include "core/common/pca_helper.h"

#include "_vendored/isolation_forest.h"
#include "_vendored/lof.h"
#include "_vendored/min_cov_det.h"

/* Default caps mirrored from nirs4all.operators.filters.XOutlierFilter. */
#define N4M_X_OUTLIER_PCA_DEFAULT_K        10
#define N4M_X_OUTLIER_MAHAL_DEFAULT_K      20
#define N4M_X_OUTLIER_ROBUST_MAHAL_DEFAULT_K 20
#define N4M_X_OUTLIER_DEFAULT_N_ESTIMATORS 100
#define N4M_X_OUTLIER_DEFAULT_MAX_SAMPLES  256

struct n4m_filter_x_outlier_state_t {
    /* Constructor params. */
    int32_t  method;
    int      use_threshold;
    double   threshold;
    int32_t  n_components;
    double   contamination;
    uint64_t seed;
    int32_t  n_estimators;
    int64_t  max_samples;
    n4m_mcd_options mcd_options;
    int32_t lof_neighbors;
    int32_t lof_include_ties;
    double lof_density_offset;

    /* Fitted state. */
    int      fitted;
    int64_t  fit_rows;
    int64_t  fit_cols;
    double   threshold_value;  /* final threshold after fit */

    /* Mahalanobis / robust Mahalanobis. */
    n4m_pca_fit_t* maha_pca;       /* optional PCA reduction */
    double*  maha_mean;             /* (eff_dim,) — center in (reduced) space */
    double*  maha_cov_qr;           /* (eff_dim, eff_dim) Householder factor */
    double*  maha_cov_tau;          /* (eff_dim,) */
    double*  maha_precision;        /* (eff_dim, eff_dim) inverse covariance */
    int64_t  maha_eff_dim;
    n4m_mcd_t* maha_mcd;           /* robust path only */

    /* PCA methods. */
    n4m_pca_fit_t* pca_fit;

    /* Isolation Forest. */
    n4m_iforest_t* iforest;

    /* LOF. */
    n4m_lof_t* lof;
};

/* ---------------------------------------------------------------------------
 * Exact 0.975 quantile of the chi-squared distribution with p degrees of
 * freedom (scipy.stats.chi2.ppf(0.975, p), R qchisq(0.975, p)): the upper
 * tail 0.025 of core/common/distributions (relative error below 1e-10).
 * ------------------------------------------------------------------------- */
static double chi2_inv_975(int64_t p) {
    if (p < 1) return 0.0;
    return n4m_chi2_quantile_c(0.025, (double)p, 1);
}

/* ---------------------------------------------------------------------------
 * Percentile of a buffer using linear interpolation (numpy method="linear").
 * Sorts the buffer in place — callers should pass a scratch copy.
 * ------------------------------------------------------------------------- */
static int dbl_cmp(const void* a, const void* b) {
    const double da = *(const double*)a;
    const double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return  1;
    return 0;
}

static double percentile_linear(double* sorted_buf, int64_t n, double pct) {
    if (n <= 0) return 0.0;
    if (n == 1) return sorted_buf[0];
    qsort(sorted_buf, (size_t)n, sizeof(double), dbl_cmp);
    const double q = pct / 100.0;
    const double idx = q * (double)(n - 1);
    const int64_t lo = (int64_t)floor(idx);
    const int64_t hi = (int64_t)ceil(idx);
    if (lo == hi) return sorted_buf[lo];
    const double w = idx - (double)lo;
    return sorted_buf[lo] * (1.0 - w) + sorted_buf[hi] * w;
}

/* Upper-tail order statistic. Reversing the historical low-tail isolation depth
 * preserves its contamination rank and tie rule after exponentiation. */
static double contamination_quantile_high(double* sorted_buf, int64_t n,
                                           double contamination) {
    if (n <= 0) return 0.0;
    qsort(sorted_buf, (size_t)n, sizeof(double), dbl_cmp);
    int64_t idx = n - (int64_t)floor(contamination * (double)n) - 1;
    if (idx < 0) idx = 0;
    if (idx > n - 1) idx = n - 1;
    return sorted_buf[idx];
}

/* ===========================================================================
 * Constructor / destructor
 * ========================================================================= */

n4m_filter_x_outlier_state_t* n4m_filter_x_outlier_state_new(
    int32_t method,
    int     use_threshold,
    double  threshold,
    int32_t n_components,
    double  contamination,
    uint64_t seed,
    int32_t n_estimators,
    int64_t max_samples) {
    if (method < 0 || method > 5) return NULL;
    if (use_threshold && threshold < 0.0) return NULL;
    if (!(contamination > 0.0 && contamination <= 0.5)) return NULL;
    if (n_components < 0) return NULL;
    if (n_estimators <= 0) n_estimators = N4M_X_OUTLIER_DEFAULT_N_ESTIMATORS;
    if (max_samples  <= 0) max_samples  = N4M_X_OUTLIER_DEFAULT_MAX_SAMPLES;
    n4m_filter_x_outlier_state_t* s =
        (n4m_filter_x_outlier_state_t*)calloc(1, sizeof(*s));
    if (s == NULL) return NULL;
    s->method        = method;
    s->use_threshold = use_threshold ? 1 : 0;
    s->threshold     = threshold;
    s->n_components  = n_components;
    s->contamination = contamination;
    s->seed          = seed;
    s->n_estimators  = n_estimators;
    s->max_samples   = max_samples;
    s->mcd_options = n4m_mcd_defaults();
    s->lof_neighbors = 20;
    s->lof_include_ties = 1;
    s->lof_density_offset = 0.0;
    s->threshold_value = (double)NAN;
    return s;
}

n4m_status_t n4m_filter_x_outlier_state_set_lof(n4m_filter_x_outlier_state_t* state,
                                                int32_t n_neighbors, int include_ties,
                                                double density_offset) {
    if (state == NULL) return N4M_ERR_NULL_POINTER;
    if (n_neighbors < 1 || !isfinite(density_offset) || density_offset < 0.0)
        return N4M_ERR_INVALID_ARGUMENT;
    state->lof_neighbors = n_neighbors;
    state->lof_include_ties = include_ties != 0;
    state->lof_density_offset = density_offset;
    return N4M_OK;
}

void n4m_filter_x_outlier_state_set_mcd(n4m_filter_x_outlier_state_t* state,
                                        n4m_mcd_options options) {
    state->mcd_options = options;
}

const n4m_mcd_summary* n4m_filter_x_outlier_state_mcd_summary(
    const n4m_filter_x_outlier_state_t* state) {
    return n4m_mcd_get_summary(state->maha_mcd);
}

static void clear_fit(n4m_filter_x_outlier_state_t* s) {
    if (s->maha_pca) { n4m_pca_fit_free(s->maha_pca); free(s->maha_pca); s->maha_pca = NULL; }
    free(s->maha_mean);   s->maha_mean = NULL;
    free(s->maha_cov_qr); s->maha_cov_qr = NULL;
    free(s->maha_cov_tau); s->maha_cov_tau = NULL;
    free(s->maha_precision); s->maha_precision = NULL;
    s->maha_eff_dim = 0;
    if (s->maha_mcd) { n4m_mcd_free(s->maha_mcd); s->maha_mcd = NULL; }
    if (s->pca_fit)  { n4m_pca_fit_free(s->pca_fit); free(s->pca_fit); s->pca_fit = NULL; }
    if (s->iforest)  { n4m_iforest_free(s->iforest); s->iforest = NULL; }
    if (s->lof)      { n4m_lof_free(s->lof); s->lof = NULL; }
    s->fitted = 0;
    s->fit_rows = 0;
    s->fit_cols = 0;
    s->threshold_value = (double)NAN;
}

void n4m_filter_x_outlier_state_free(n4m_filter_x_outlier_state_t* state) {
    if (state == NULL) return;
    clear_fit(state);
    free(state);
}

int n4m_filter_x_outlier_state_is_fitted(
    const n4m_filter_x_outlier_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

/* ===========================================================================
 * Helper: build per-row Mahalanobis distances against (mean, precision-of-cov)
 * factor encoded in (M, tau).
 * ========================================================================= */
static n4m_status_t mahal_distances(const double* X, int64_t rows, int64_t cols,
                                     const double* mean,
                                     const double* M, const double* tau,
                                     double* dist_out) {
    double* diff = (double*)malloc((size_t)cols * sizeof(double));
    double* tmp  = (double*)malloc((size_t)cols * sizeof(double));
    double* sol  = (double*)malloc((size_t)cols * sizeof(double));
    if (diff == NULL || tmp == NULL || sol == NULL) {
        free(diff); free(tmp); free(sol);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const double* row = X + (size_t)r * (size_t)cols;
        for (int64_t j = 0; j < cols; ++j) diff[j] = row[j] - mean[j];
        memcpy(tmp, diff, (size_t)cols * sizeof(double));
        const n4m_status_t qst = n4m_apply_qt(M, cols, cols, tau, tmp);
        if (qst != N4M_OK) { free(diff); free(tmp); free(sol); return qst; }
        const n4m_status_t bst = n4m_back_solve_R(M, cols, cols, tmp, sol);
        if (bst != N4M_OK) { free(diff); free(tmp); free(sol); return bst; }
        double s = 0.0;
        for (int64_t j = 0; j < cols; ++j) s += diff[j] * sol[j];
        if (s < 0.0) s = 0.0;  /* numerical floor */
        dist_out[r] = sqrt(s);
    }
    free(diff); free(tmp); free(sol);
    return N4M_OK;
}

static n4m_status_t covariance_precision_from_qr(const double* M,
                                                  const double* tau,
                                                  int64_t cols,
                                                  double* precision) {
    double* tmp = (double*)malloc((size_t)cols * sizeof(double));
    double* sol = (double*)malloc((size_t)cols * sizeof(double));
    if (tmp == NULL || sol == NULL) {
        free(tmp); free(sol);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t rhs = 0; rhs < cols; ++rhs) {
        for (int64_t j = 0; j < cols; ++j) tmp[j] = 0.0;
        tmp[rhs] = 1.0;
        n4m_status_t st = n4m_apply_qt(M, cols, cols, tau, tmp);
        if (st != N4M_OK) { free(tmp); free(sol); return st; }
        st = n4m_back_solve_R(M, cols, cols, tmp, sol);
        if (st != N4M_OK) { free(tmp); free(sol); return st; }
        for (int64_t row = 0; row < cols; ++row) {
            precision[(size_t)row * (size_t)cols + (size_t)rhs] = sol[row];
        }
    }
    free(tmp); free(sol);
    return N4M_OK;
}

static void mahal_distances_precision(const double* X, int64_t rows,
                                       int64_t cols, const double* mean,
                                       const double* precision,
                                       double* dist_out) {
    for (int64_t r = 0; r < rows; ++r) {
        const double* row = X + (size_t)r * (size_t)cols;
        double s = 0.0;
        for (int64_t a = 0; a < cols; ++a) {
            const double da = row[a] - mean[a];
            double acc = 0.0;
            const double* prow = precision + (size_t)a * (size_t)cols;
            for (int64_t b = 0; b < cols; ++b) {
                acc += prow[b] * (row[b] - mean[b]);
            }
            s += da * acc;
        }
        if (s < 0.0) s = 0.0;
        dist_out[r] = sqrt(s);
    }
}

/* ===========================================================================
 * Fitters per method.
 * ========================================================================= */

static int64_t mahal_width(const n4m_filter_x_outlier_state_t* s, int64_t rows, int64_t cols,
                           int robust) {
    /* Determine effective dimensionality. */
    int64_t max_components = s->n_components > 0
        ? (int64_t)s->n_components
        : (robust ? N4M_X_OUTLIER_ROBUST_MAHAL_DEFAULT_K
                  : N4M_X_OUTLIER_MAHAL_DEFAULT_K);
    int64_t max_stable = rows / 3;
    if (max_stable < 2) max_stable = 2;
    int64_t eff_max = (max_components < max_stable) ? max_components : max_stable;
    return cols < eff_max ? cols : eff_max;
}

static n4m_status_t fit_mahalanobis(n4m_filter_x_outlier_state_t* s,
                                      const double* X, int64_t rows,
                                      int64_t cols, int robust, n4m_draws* draws) {
    const int64_t eff_max = mahal_width(s, rows, cols, robust);
    /* Use PCA reduction if cols exceed eff_max. */
    const double* X_used = X;
    int64_t cols_used = cols;
    double* scores = NULL;
    if (cols > eff_max) {
        s->maha_pca = (n4m_pca_fit_t*)calloc(1, sizeof(n4m_pca_fit_t));
        if (s->maha_pca == NULL) return N4M_ERR_OUT_OF_MEMORY;
        n4m_status_t ps = n4m_pca_fit(X, rows, cols, eff_max, 1, s->maha_pca);
        if (ps != N4M_OK) return ps;
        const int64_t eff_dim = s->maha_pca->k;
        if (s->maha_pca->scores != NULL) {
            X_used = s->maha_pca->scores;
        } else {
            scores = (double*)malloc((size_t)rows * (size_t)eff_dim * sizeof(double));
            if (scores == NULL) return N4M_ERR_OUT_OF_MEMORY;
            const n4m_status_t ts =
                n4m_pca_transform(s->maha_pca, X, rows, scores);
            if (ts != N4M_OK) { free(scores); return ts; }
            X_used = scores;
        }
        cols_used = eff_dim;
    }

    s->maha_eff_dim = cols_used;
    n4m_status_t st = N4M_OK;
    if (robust) {
        s->maha_mcd = n4m_mcd_new();
        if (s->maha_mcd == NULL) {
            free(scores);
            return N4M_ERR_OUT_OF_MEMORY;
        }
        n4m_draws seeded;
        if (draws == NULL) {
            n4m_draws_init_pcg64(&seeded, s->seed);
            draws = &seeded;
        }
        st = n4m_mcd_fit(s->maha_mcd, X_used, rows, cols_used, &s->mcd_options, draws);
        if (st != N4M_OK) { free(scores); return st; }
    } else {
        s->maha_mean   = (double*)malloc((size_t)cols_used * sizeof(double));
        s->maha_cov_qr = (double*)malloc((size_t)cols_used * (size_t)cols_used * sizeof(double));
        s->maha_cov_tau= (double*)malloc((size_t)cols_used * sizeof(double));
        s->maha_precision = (double*)malloc((size_t)cols_used * (size_t)cols_used * sizeof(double));
        if (s->maha_mean == NULL || s->maha_cov_qr == NULL ||
            s->maha_cov_tau == NULL || s->maha_precision == NULL) {
            free(scores);
            return N4M_ERR_OUT_OF_MEMORY;
        }
        for (int64_t j = 0; j < cols_used; ++j) {
            double sm = 0.0;
            for (int64_t i = 0; i < rows; ++i) {
                sm += X_used[(size_t)i * (size_t)cols_used + (size_t)j];
            }
            s->maha_mean[j] = sm / (double)rows;
        }
        /* Sample covariance: 1/(n-1) * sum (x-mu)(x-mu)^T (ddof=1, R cov(),
         * NumPy np.cov; the chemometric Mahalanobis convention). */
        for (int64_t a = 0; a < cols_used; ++a) {
            for (int64_t b = a; b < cols_used; ++b) {
                double sa = 0.0;
                for (int64_t i = 0; i < rows; ++i) {
                    const double da = X_used[(size_t)i * (size_t)cols_used + (size_t)a] - s->maha_mean[a];
                    const double db = X_used[(size_t)i * (size_t)cols_used + (size_t)b] - s->maha_mean[b];
                    sa += da * db;
                }
                const double v = sa / (double)(rows - 1);
                s->maha_cov_qr[(size_t)a * (size_t)cols_used + (size_t)b] = v;
                s->maha_cov_qr[(size_t)b * (size_t)cols_used + (size_t)a] = v;
            }
        }
        /* Tikhonov + factor in place. */
        double trace = 0.0;
        for (int64_t i = 0; i < cols_used; ++i) {
            trace += s->maha_cov_qr[(size_t)i * (size_t)cols_used + (size_t)i];
        }
        const double reg = 1e-10 * trace / (double)cols_used;
        for (int64_t i = 0; i < cols_used; ++i) {
            s->maha_cov_qr[(size_t)i * (size_t)cols_used + (size_t)i] += reg;
        }
        st = n4m_householder_qr(s->maha_cov_qr, cols_used, cols_used,
                                  s->maha_cov_tau);
        if (st != N4M_OK) { free(scores); return st; }
        st = covariance_precision_from_qr(s->maha_cov_qr, s->maha_cov_tau,
                                          cols_used, s->maha_precision);
        if (st != N4M_OK) { free(scores); return st; }
    }

    if (s->use_threshold) {
        s->threshold_value = s->threshold;
    } else {
        /* Compare automatic MCD scores and cutoffs in squared units, as in
         * reweighting, to preserve the boundary through binary64 rounding. */
        const double cutoff = chi2_inv_975(cols_used);
        s->threshold_value = robust ? cutoff : sqrt(cutoff);
    }
    free(scores);
    return N4M_OK;
}

static n4m_status_t fit_pca_residual(n4m_filter_x_outlier_state_t* s,
                                       const double* X, int64_t rows,
                                       int64_t cols) {
    int64_t want_k = (s->n_components > 0)
        ? s->n_components
        : N4M_X_OUTLIER_PCA_DEFAULT_K;
    if (want_k > rows) want_k = rows;
    if (want_k > cols) want_k = cols;
    if (want_k < 1) want_k = 1;
    s->pca_fit = (n4m_pca_fit_t*)calloc(1, sizeof(n4m_pca_fit_t));
    if (s->pca_fit == NULL) return N4M_ERR_OUT_OF_MEMORY;
    n4m_status_t st = n4m_pca_fit(X, rows, cols, want_k, 1, s->pca_fit);
    if (st != N4M_OK) return st;
    /* Compute training Q for threshold. */
    double* scores = (double*)malloc((size_t)rows * (size_t)s->pca_fit->k * sizeof(double));
    double* recon  = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    double* q      = (double*)malloc((size_t)rows * sizeof(double));
    if (scores == NULL || recon == NULL || q == NULL) {
        free(scores); free(recon); free(q);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    st = n4m_pca_transform(s->pca_fit, X, rows, scores);
    if (st != N4M_OK) { free(scores); free(recon); free(q); return st; }
    st = n4m_pca_inverse_transform(s->pca_fit, scores, rows, recon);
    if (st != N4M_OK) { free(scores); free(recon); free(q); return st; }
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            const double d = X[(size_t)r * (size_t)cols + (size_t)j]
                          - recon[(size_t)r * (size_t)cols + (size_t)j];
            sum += d * d;
        }
        q[r] = sum;
    }
    if (s->use_threshold) {
        s->threshold_value = s->threshold;
    } else {
        s->threshold_value = percentile_linear(q, rows, 95.0);
    }
    free(scores); free(recon); free(q);
    return N4M_OK;
}

static n4m_status_t fit_pca_leverage(n4m_filter_x_outlier_state_t* s,
                                       const double* X, int64_t rows,
                                       int64_t cols) {
    int64_t want_k = (s->n_components > 0)
        ? s->n_components
        : N4M_X_OUTLIER_PCA_DEFAULT_K;
    if (want_k > rows) want_k = rows;
    if (want_k > cols) want_k = cols;
    if (want_k < 1) want_k = 1;
    s->pca_fit = (n4m_pca_fit_t*)calloc(1, sizeof(n4m_pca_fit_t));
    if (s->pca_fit == NULL) return N4M_ERR_OUT_OF_MEMORY;
    n4m_status_t st = n4m_pca_fit(X, rows, cols, want_k, 1, s->pca_fit);
    if (st != N4M_OK) return st;
    double* scores = (double*)malloc((size_t)rows * (size_t)s->pca_fit->k * sizeof(double));
    double* t2     = (double*)malloc((size_t)rows * sizeof(double));
    if (scores == NULL || t2 == NULL) {
        free(scores); free(t2);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    st = n4m_pca_transform(s->pca_fit, X, rows, scores);
    if (st != N4M_OK) { free(scores); free(t2); return st; }
    const int64_t k = s->pca_fit->k;
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            const double v = scores[(size_t)r * (size_t)k + (size_t)i];
            const double ev = s->pca_fit->explained_var[i];
            const double w = (ev > 0.0) ? (v * v / ev) : 0.0;
            sum += w;
        }
        t2[r] = sum;
    }
    if (s->use_threshold) {
        s->threshold_value = s->threshold;
    } else {
        s->threshold_value = percentile_linear(t2, rows, 95.0);
    }
    free(scores); free(t2);
    return N4M_OK;
}

static n4m_status_t fit_iforest(n4m_filter_x_outlier_state_t* s,
                                  const double* X, int64_t rows,
                                  int64_t cols) {
    s->iforest = n4m_iforest_new();
    if (s->iforest == NULL) return N4M_ERR_OUT_OF_MEMORY;
    int64_t sub_n = s->max_samples;
    if (sub_n > rows) sub_n = rows;
    n4m_status_t st = n4m_iforest_fit(s->iforest, X, rows, cols,
                                          s->n_estimators, sub_n, s->seed);
    if (st != N4M_OK) return st;
    double* scores = (double*)malloc((size_t)rows * sizeof(double));
    if (scores == NULL) return N4M_ERR_OUT_OF_MEMORY;
    st = n4m_iforest_score(s->iforest, X, rows, cols, scores);
    if (st != N4M_OK) { free(scores); return st; }
    /* Higher paper scores are more anomalous. Keep scores below the cutoff. */
    if (s->use_threshold) {
        s->threshold_value = s->threshold;
    } else {
        s->threshold_value = contamination_quantile_high(scores, rows,
                                                          s->contamination);
    }
    free(scores);
    return N4M_OK;
}

static n4m_status_t fit_lof(n4m_filter_x_outlier_state_t* s,
                              const double* X, int64_t rows, int64_t cols) {
    s->lof = n4m_lof_new();
    if (s->lof == NULL) return N4M_ERR_OUT_OF_MEMORY;
    int k = s->lof_neighbors;
    if ((int64_t)k > rows - 1) k = (int)(rows - 1);
    if (k < 1) k = 1;
    n4m_status_t st = s->lof_include_ties
        ? n4m_lof_fit_with_ties(s->lof, X, rows, cols, k, s->lof_density_offset)
        : n4m_lof_fit(s->lof, X, rows, cols, k, s->lof_density_offset);
    if (st != N4M_OK) return st;
    double* scores = (double*)malloc((size_t)rows * sizeof(double));
    if (scores == NULL) return N4M_ERR_OUT_OF_MEMORY;
    st = n4m_lof_training_scores(s->lof, scores);
    if (st != N4M_OK) { free(scores); return st; }
    /* LOF: higher = more anomalous. Outlier threshold is the
     * (1 - contamination) quantile (upper tail). Mask: keep iff score < threshold. */
    if (s->use_threshold) {
        s->threshold_value = s->threshold;
    } else {
        s->threshold_value = contamination_quantile_high(scores, rows,
                                                           s->contamination);
    }
    free(scores);
    return N4M_OK;
}

/* ===========================================================================
 * Public fit / apply
 * ========================================================================= */

n4m_status_t n4m_filter_x_outlier_state_fit(
    n4m_filter_x_outlier_state_t* state,
    const double* X, int64_t rows, int64_t cols) {
    return n4m_filter_x_outlier_state_fit_draws(state, X, rows, cols, NULL);
}

n4m_status_t n4m_filter_x_outlier_state_fit_draws(
    n4m_filter_x_outlier_state_t* state,
    const double* X, int64_t rows, int64_t cols, n4m_draws* draws) {
    if (state == NULL) return N4M_ERR_NULL_POINTER;
    if (rows < 2 || cols < 1) return N4M_ERR_INVALID_ARGUMENT;
    if (X == NULL) return N4M_ERR_NULL_POINTER;
    clear_fit(state);
    state->fit_rows = rows;
    state->fit_cols = cols;
    n4m_status_t st;
    switch (state->method) {
        case N4M_CORE_X_OUTLIER_MAHALANOBIS:
            st = fit_mahalanobis(state, X, rows, cols, 0, NULL);
            break;
        case N4M_CORE_X_OUTLIER_ROBUST_MAHALANOBIS:
            st = fit_mahalanobis(state, X, rows, cols, 1, draws);
            break;
        case N4M_CORE_X_OUTLIER_PCA_RESIDUAL:
            st = fit_pca_residual(state, X, rows, cols);
            break;
        case N4M_CORE_X_OUTLIER_PCA_LEVERAGE:
            st = fit_pca_leverage(state, X, rows, cols);
            break;
        case N4M_CORE_X_OUTLIER_ISOLATION_FOREST:
            st = fit_iforest(state, X, rows, cols);
            break;
        case N4M_CORE_X_OUTLIER_LOF:
            st = fit_lof(state, X, rows, cols);
            break;
        default:
            return N4M_ERR_INVALID_ARGUMENT;
    }
    if (st != N4M_OK) {
        clear_fit(state);
        return st;
    }
    state->fitted = 1;
    return N4M_OK;
}

/* ---------------------------------------------------------------------------
 * Apply per method — fills a per-row score, then thresholds.
 * ------------------------------------------------------------------------- */

static n4m_status_t apply_mahalanobis(const n4m_filter_x_outlier_state_t* s,
                                        const double* X, int64_t rows,
                                        int64_t cols, int squared, double* dist_out) {
    const double* X_used = X;
    double* scores = NULL;
    int64_t cols_used = cols;
    if (s->maha_pca != NULL) {
        scores = (double*)malloc((size_t)rows * (size_t)s->maha_pca->k * sizeof(double));
        if (scores == NULL) return N4M_ERR_OUT_OF_MEMORY;
        const n4m_status_t st = n4m_pca_transform(s->maha_pca, X, rows, scores);
        if (st != N4M_OK) { free(scores); return st; }
        X_used = scores;
        cols_used = s->maha_pca->k;
    }
    n4m_status_t st;
    if (s->maha_mcd != NULL) {
        st = n4m_mcd_mahalanobis_sq(s->maha_mcd, X_used, rows, cols_used, dist_out);
        if (st == N4M_OK) {
            for (int64_t i = 0; i < rows; ++i) {
                if (dist_out[i] < 0.0) dist_out[i] = 0.0;
                if (!squared) dist_out[i] = sqrt(dist_out[i]);
            }
        }
    } else {
        if (s->maha_precision != NULL) {
            mahal_distances_precision(X_used, rows, cols_used, s->maha_mean,
                                      s->maha_precision, dist_out);
            st = N4M_OK;
        } else {
            st = mahal_distances(X_used, rows, cols_used, s->maha_mean,
                                  s->maha_cov_qr, s->maha_cov_tau, dist_out);
        }
    }
    free(scores);
    return st;
}

n4m_status_t n4m_filter_x_outlier_state_distances(
    const n4m_filter_x_outlier_state_t* state, const double* X, int64_t rows, int64_t cols,
    double* out) {
    return apply_mahalanobis(state, X, rows, cols, 0, out);
}

static n4m_status_t apply_pca_residual(const n4m_filter_x_outlier_state_t* s,
                                         const double* X, int64_t rows,
                                         int64_t cols, double* q_out) {
    double* scores = (double*)malloc((size_t)rows * (size_t)s->pca_fit->k * sizeof(double));
    double* recon  = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    if (scores == NULL || recon == NULL) {
        free(scores); free(recon);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    n4m_status_t st = n4m_pca_transform(s->pca_fit, X, rows, scores);
    if (st != N4M_OK) { free(scores); free(recon); return st; }
    st = n4m_pca_inverse_transform(s->pca_fit, scores, rows, recon);
    if (st != N4M_OK) { free(scores); free(recon); return st; }
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            const double d = X[(size_t)r * (size_t)cols + (size_t)j]
                          - recon[(size_t)r * (size_t)cols + (size_t)j];
            sum += d * d;
        }
        q_out[r] = sum;
    }
    free(scores); free(recon);
    return N4M_OK;
}

static n4m_status_t apply_pca_leverage(const n4m_filter_x_outlier_state_t* s,
                                         const double* X, int64_t rows,
                                         int64_t cols, double* t2_out) {
    (void)cols;
    double* scores = (double*)malloc((size_t)rows * (size_t)s->pca_fit->k * sizeof(double));
    if (scores == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const n4m_status_t st = n4m_pca_transform(s->pca_fit, X, rows, scores);
    if (st != N4M_OK) { free(scores); return st; }
    const int64_t k = s->pca_fit->k;
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            const double v = scores[(size_t)r * (size_t)k + (size_t)i];
            const double ev = s->pca_fit->explained_var[i];
            const double w = (ev > 0.0) ? (v * v / ev) : 0.0;
            sum += w;
        }
        t2_out[r] = sum;
    }
    free(scores);
    return N4M_OK;
}

n4m_status_t n4m_filter_x_outlier_scores(
    const n4m_filter_x_outlier_state_t* state, const double* X,
    int64_t rows, int64_t cols, double* scores, double* threshold) {
    if (!state || !scores || (rows && !X)) return N4M_ERR_NULL_POINTER;
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    if (cols != state->fit_cols) return N4M_ERR_SHAPE_MISMATCH;
    if (rows < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (threshold) *threshold = state->threshold_value;
    if (!rows) return N4M_OK;
    n4m_status_t st = N4M_OK;
    switch (state->method) {
        case N4M_CORE_X_OUTLIER_MAHALANOBIS:
            st = apply_mahalanobis(state, X, rows, cols, 0, scores);
            break;
        case N4M_CORE_X_OUTLIER_ROBUST_MAHALANOBIS:
            st = apply_mahalanobis(state, X, rows, cols, !state->use_threshold, scores);
            break;
        case N4M_CORE_X_OUTLIER_PCA_RESIDUAL:
            st = apply_pca_residual(state, X, rows, cols, scores);
            break;
        case N4M_CORE_X_OUTLIER_PCA_LEVERAGE:
            st = apply_pca_leverage(state, X, rows, cols, scores);
            break;
        case N4M_CORE_X_OUTLIER_ISOLATION_FOREST:
            st = n4m_iforest_score(state->iforest, X, rows, cols, scores);
            break;
        case N4M_CORE_X_OUTLIER_LOF:
            st = n4m_lof_matches_training(state->lof, X, rows, cols)
                ? n4m_lof_training_scores(state->lof, scores)
                : n4m_lof_score(state->lof, X, rows, cols, scores);
            break;
        default:
            st = N4M_ERR_INVALID_ARGUMENT;
    }
    return st;
}

n4m_status_t n4m_filter_x_outlier_state_apply(
    const n4m_filter_x_outlier_state_t* state,
    const double* X, int64_t rows, int64_t cols,
    uint8_t* mask_out,
    n4m_core_x_filter_stats_t* stats_out) {
    if (state == NULL || mask_out == NULL) return N4M_ERR_NULL_POINTER;
    if (!state->fitted) return N4M_ERR_NOT_FITTED;
    if (rows < 0 || cols < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (cols != state->fit_cols) return N4M_ERR_SHAPE_MISMATCH;
    if (rows == 0) {
        if (stats_out) {
            stats_out->n_samples = 0;
            stats_out->n_kept = 0;
            stats_out->n_excluded = 0;
            stats_out->exclusion_rate = 0.0;
        }
        return N4M_OK;
    }
    if (X == NULL) return N4M_ERR_NULL_POINTER;
    double* scores = (double*)malloc((size_t)rows * sizeof(double));
    if (scores == NULL) return N4M_ERR_OUT_OF_MEMORY;
    const n4m_status_t st = n4m_filter_x_outlier_scores(state, X, rows, cols, scores, NULL);
    if (st != N4M_OK) { free(scores); return st; }

    /* Thresholding:
     *   - Mahalanobis and default MCD use an inclusive cutoff
     *   - compatibility MCD uses a strict automatic cutoff
     *   - pca_residual:       keep iff score <= threshold
     *   - pca_leverage:       keep iff score <= threshold
     *   - iforest and LOF:    keep iff score < threshold
     */
    int64_t kept = 0;
    for (int64_t i = 0; i < rows; ++i) {
        uint8_t keep = 0;
        const double v = scores[i];
        switch (state->method) {
            case N4M_CORE_X_OUTLIER_ROBUST_MAHALANOBIS:
                if (isfinite(v)) {
                    keep = !state->use_threshold && state->mcd_options.cutoff == 1
                        ? v < state->threshold_value : v <= state->threshold_value;
                }
                break;
            case N4M_CORE_X_OUTLIER_MAHALANOBIS:
            case N4M_CORE_X_OUTLIER_PCA_RESIDUAL:
            case N4M_CORE_X_OUTLIER_PCA_LEVERAGE:
                keep = (v <= state->threshold_value) ? 1 : 0;
                break;
            case N4M_CORE_X_OUTLIER_ISOLATION_FOREST:
            case N4M_CORE_X_OUTLIER_LOF:
                keep = (v < state->threshold_value) ? 1 : 0;
                break;
            default:
                break;
        }
        if (isnan(v)) keep = 0;
        mask_out[i] = keep;
        kept += keep;
    }
    if (stats_out) {
        stats_out->n_samples = rows;
        stats_out->n_kept = kept;
        stats_out->n_excluded = rows - kept;
        stats_out->exclusion_rate = (rows > 0)
            ? (double)(rows - kept) / (double)rows
            : 0.0;
    }
    free(scores);
    return N4M_OK;
}

int n4m_filter_x_outlier_retains_rows(const n4m_filter_x_outlier_state_t* s) {
    return s && s->lof != NULL;
}

/* XOF1 embeds only inference quantities, never training projections. The
 * constructor settings also let the standalone handle be refitted. */
#define XOF1 0x31464f58

static void save_projection(const n4m_pca_fit_t* p, n4m_state_writer_t* w) {
    n4m_state_write_f64_array(w, p->mean, p->cols);
    n4m_state_write_f64_array(w, p->components, p->cols * p->k);
    n4m_state_write_f64_array(w, p->explained_var, p->k);
}

n4m_status_t n4m_filter_x_outlier_state_save(const n4m_filter_x_outlier_state_t* s,
                                             n4m_state_writer_t* w) {
    if (!s->fitted)
        return N4M_ERR_NOT_FITTED;
    if (!(s->threshold_value >= 0))
        return N4M_ERR_NUMERICAL_FAILURE;
    n4m_state_write_i64(w, XOF1);
    n4m_state_write_i64(w, s->method);
    n4m_state_write_i64(w, s->fit_cols);
    n4m_state_write_i64(w, s->fit_rows);
    n4m_state_write_i64(w, s->use_threshold);
    n4m_state_write_f64(w, s->threshold_value);
    n4m_state_write_i64(w, s->n_components);
    n4m_state_write_f64(w, s->contamination);
    n4m_state_write_i64(w, (int64_t)s->seed);
    n4m_state_write_i64(w, s->n_estimators);
    n4m_state_write_i64(w, s->max_samples);
    if (s->maha_pca)
        save_projection(s->maha_pca, w);
    if (s->maha_mcd) {
        n4m_state_write_i64(w, s->mcd_options.cutoff);
        n4m_mcd_save(s->maha_mcd, w);
    } else if (s->maha_precision) {
        const int64_t p = s->maha_eff_dim;
        n4m_state_write_f64_array(w, s->maha_mean, p);
        n4m_state_write_f64_array(w, s->maha_precision, p * p);
    } else if (s->pca_fit) {
        save_projection(s->pca_fit, w);
    } else if (s->iforest) {
        n4m_iforest_save(s->iforest, w);
    } else {
        n4m_lof_save(s->lof, w);
    }
    return N4M_OK;
}

static n4m_status_t
load_projection(n4m_pca_fit_t** out, n4m_state_reader_t* r, int64_t rows, int64_t cols, int64_t k) {
    n4m_pca_fit_t* p = *out = calloc(1, sizeof(*p));
    if (!p)
        return N4M_ERR_OUT_OF_MEMORY;
    p->rows = rows;
    p->cols = cols;
    p->k = k;
    n4m_status_t st = n4m_state_read_finite_array_new(r, cols, &p->mean);
    if (st == N4M_OK)
        st = n4m_state_read_finite_array_new(r, cols * k, &p->components);
    if (st == N4M_OK)
        st = n4m_state_read_finite_array_new(r, k, &p->explained_var);
    if (st != N4M_OK)
        return st;
    for (int64_t i = 0; i < k; ++i)
        if (p->explained_var[i] < 0)
            return N4M_ERR_CORRUPT_BUFFER;
    return N4M_OK;
}

static n4m_status_t load_model(n4m_filter_x_outlier_state_t* s, n4m_state_reader_t* r) {
    const int64_t rows = s->fit_rows, cols = s->fit_cols;
    switch (s->method) {
    case N4M_CORE_X_OUTLIER_MAHALANOBIS:
    case N4M_CORE_X_OUTLIER_ROBUST_MAHALANOBIS: {
        const int robust = s->method == N4M_CORE_X_OUTLIER_ROBUST_MAHALANOBIS;
        const int64_t p = mahal_width(s, rows, cols, robust);
        s->maha_eff_dim = p;
        if (p < cols) {
            n4m_status_t st = load_projection(&s->maha_pca, r, rows, cols, p);
            if (st != N4M_OK)
                return st;
        }
        if (robust) {
            int64_t cutoff;
            if (rows <= p || !n4m_state_read_i64(r, &cutoff) || cutoff != s->mcd_options.cutoff)
                return N4M_ERR_CORRUPT_BUFFER;
            s->maha_mcd = n4m_mcd_new();
            if (!s->maha_mcd)
                return N4M_ERR_OUT_OF_MEMORY;
            return n4m_mcd_load(s->maha_mcd, r, p);
        }
        n4m_status_t st = n4m_state_read_finite_array_new(r, p, &s->maha_mean);
        if (st != N4M_OK)
            return st;
        return n4m_state_read_finite_array_new(r, p * p, &s->maha_precision);
    }
    case N4M_CORE_X_OUTLIER_PCA_RESIDUAL:
    case N4M_CORE_X_OUTLIER_PCA_LEVERAGE: {
        int64_t k = s->n_components ? s->n_components : N4M_X_OUTLIER_PCA_DEFAULT_K;
        if (k > rows)
            k = rows;
        if (k > cols)
            k = cols;
        return load_projection(&s->pca_fit, r, rows, cols, k);
    }
    case N4M_CORE_X_OUTLIER_ISOLATION_FOREST:
        s->iforest = n4m_iforest_new();
        if (!s->iforest)
            return N4M_ERR_OUT_OF_MEMORY;
        return n4m_iforest_load(
            s->iforest, r, cols, s->n_estimators, rows < s->max_samples ? rows : s->max_samples);
    case N4M_CORE_X_OUTLIER_LOF:
        s->lof = n4m_lof_new();
        if (!s->lof)
            return N4M_ERR_OUT_OF_MEMORY;
        return n4m_lof_load(
            s->lof, r, rows, cols, s->lof_neighbors, s->lof_include_ties, s->lof_density_offset);
    default:
        return N4M_ERR_CORRUPT_BUFFER;
    }
}

/* N4ME supplies a fresh configured kernel. The handle API supplies NULL. */
static n4m_status_t
read_filter(n4m_filter_x_outlier_state_t** out, n4m_state_reader_t* r, int64_t width) {
    int64_t tag, method, cols, rows, use, components, seed, trees, samples;
    double threshold, contamination;
    if (!n4m_state_read_i64(r, &tag) || tag != XOF1 || !n4m_state_read_i64(r, &method) || method < 0
        || method > N4M_CORE_X_OUTLIER_LOF || !n4m_state_read_i64(r, &cols) || cols < 1
        || cols > INT32_MAX || !n4m_state_read_i64(r, &rows) || rows < 2
        || !n4m_state_read_i64(r, &use) || (use != 0 && use != 1)
        || !n4m_state_read_f64(r, &threshold) || !(threshold >= 0)
        || !n4m_state_read_i64(r, &components) || components < 0 || components > INT32_MAX
        || !n4m_state_read_f64(r, &contamination) || !(contamination > 0 && contamination <= 0.5)
        || !n4m_state_read_i64(r, &seed) || !n4m_state_read_i64(r, &trees) || trees < 1
        || trees > INT32_MAX || !n4m_state_read_i64(r, &samples) || samples < 1)
        return N4M_ERR_CORRUPT_BUFFER;

    /* Tied duplicates can give a positive infinite automatic LOF cutoff. */
    if (!use && method != N4M_CORE_X_OUTLIER_LOF && !isfinite(threshold))
        return N4M_ERR_CORRUPT_BUFFER;
    n4m_filter_x_outlier_state_t* s = *out;
    if (s) {
        if (width != cols || s->method != method || s->use_threshold != use
            || (use && s->threshold != threshold) || components != s->n_components
            || contamination != s->contamination || (uint64_t)seed != s->seed
            || trees != s->n_estimators || samples != s->max_samples)
            return N4M_ERR_CORRUPT_BUFFER;
    } else {
        s = n4m_filter_x_outlier_state_new((int32_t)method,
                                           (int)use,
                                           threshold,
                                           (int32_t)components,
                                           contamination,
                                           (uint64_t)seed,
                                           (int32_t)trees,
                                           samples);
        if (!s)
            return N4M_ERR_OUT_OF_MEMORY;
    }
    s->fit_cols = cols;
    s->fit_rows = rows;
    s->threshold_value = threshold;
    n4m_status_t st = load_model(s, r);
    if (st == N4M_OK && n4m_state_remaining(r))
        st = N4M_ERR_CORRUPT_BUFFER;
    if (st != N4M_OK) {
        if (!*out)
            n4m_filter_x_outlier_state_free(s);
        return st;
    }
    s->fitted = 1;
    *out = s;
    return N4M_OK;
}

n4m_status_t n4m_filter_x_outlier_state_load(n4m_filter_x_outlier_state_t* s,
                                             n4m_state_reader_t* r,
                                             int64_t cols) {
    return read_filter(&s, r, cols);
}

n4m_status_t n4m_filter_x_outlier_restore(n4m_state_reader_t* r,
                                          n4m_filter_x_outlier_state_t** out) {
    *out = NULL;
    return read_filter(out, r, 0);
}
