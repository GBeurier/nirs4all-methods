/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* FAST-MCD concentration, consistency correction, and reweighting. */

#include "min_cov_det.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/distributions.h"
#include "core/common/linalg.h"

#define N4M_MCD_STARTS 500
#define N4M_MCD_FINALISTS 10

struct n4m_mcd_t {
    int64_t cols;
    int     fitted;
    double* location;          /* (cols,) */
    double* precision_qr;      /* (cols, cols) QR factor of the reweighted covariance */
    double* precision_tau;     /* (cols,) */
};

static void compute_mean(const double* X, const int64_t* idx, int64_t h,
                          int64_t cols, double* mean) {
    for (int64_t j = 0; j < cols; ++j) {
        double s = 0.0;
        for (int64_t t = 0; t < h; ++t) {
            s += X[(size_t)idx[t] * (size_t)cols + (size_t)j];
        }
        mean[j] = s / (double)h;
    }
}

static void compute_cov(const double* X, const int64_t* idx, int64_t h,
                         int64_t cols, const double* mean, double* cov) {
    for (int64_t a = 0; a < cols; ++a) {
        for (int64_t b = a; b < cols; ++b) {
            double s = 0.0;
            for (int64_t t = 0; t < h; ++t) {
                const int64_t r = idx[t];
                const double da = X[(size_t)r * (size_t)cols + (size_t)a] - mean[a];
                const double db = X[(size_t)r * (size_t)cols + (size_t)b] - mean[b];
                s += da * db;
            }
            const double v = s / (double)h;
            cov[(size_t)a * (size_t)cols + (size_t)b] = v;
            cov[(size_t)b * (size_t)cols + (size_t)a] = v;
        }
    }
}

/* Factor a candidate and reject numerically singular covariance matrices. */
static n4m_status_t factor_cov(const double* cov, int64_t cols, double* qr, double* tau,
                               double* log_det) {
    double max_diag = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        max_diag = fmax(max_diag, cov[i * cols + i]);
    }
    memcpy(qr, cov, (size_t)cols * (size_t)cols * sizeof(double));
    const n4m_status_t st = n4m_householder_qr(qr, cols, cols, tau);
    if (st != N4M_OK) return st;
    double sum = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        const double diagonal = fabs(qr[i * cols + i]);
        if (!(diagonal > DBL_EPSILON * (double)cols * max_diag))
            return N4M_ERR_NUMERICAL_FAILURE;
        sum += log(diagonal);
    }
    *log_det = sum;
    return N4M_OK;
}

static n4m_status_t mahal_sq_row(const double* row, const double* mean, const double* qr,
                                  const double* tau, int64_t cols, double* work, double* out) {
    double* diff = work;
    double* sol = work + cols;
    for (int64_t j = 0; j < cols; ++j) diff[j] = row[j] - mean[j];
    n4m_status_t st = n4m_apply_qt(qr, cols, cols, tau, diff);
    if (st != N4M_OK) return st;
    st = n4m_back_solve_R(qr, cols, cols, diff, sol);
    if (st != N4M_OK) return st;
    double sum = 0.0;
    for (int64_t j = 0; j < cols; ++j) sum += (row[j] - mean[j]) * sol[j];
    *out = sum;
    return N4M_OK;
}

n4m_mcd_t* n4m_mcd_new(void) {
    return (n4m_mcd_t*)calloc(1, sizeof(n4m_mcd_t));
}

void n4m_mcd_free(n4m_mcd_t* mcd) {
    if (mcd == NULL) return;
    free(mcd->location);
    free(mcd->precision_qr);
    free(mcd->precision_tau);
    free(mcd);
}

/* Comparator for double via stable index sort. */
typedef struct mcd_pair_t { double d; int64_t i; } mcd_pair_t;
static int mcd_pair_cmp(const void* a, const void* b) {
    const mcd_pair_t* pa = (const mcd_pair_t*)a;
    const mcd_pair_t* pb = (const mcd_pair_t*)b;
    if (pa->d < pb->d) return -1;
    if (pa->d > pb->d) return  1;
    if (pa->i < pb->i) return -1;
    if (pa->i > pb->i) return  1;
    return 0;
}

typedef struct mcd_search_t {
    const double* X;
    int64_t rows;
    int64_t cols;
    int64_t h;
    double* mean;
    double* cov;
    double* qr;
    double* tau;
    double* work;
    int64_t* indices;
    mcd_pair_t* distances;
} mcd_search_t;

static n4m_status_t fit_subset(mcd_search_t* s, int64_t size, double* log_det) {
    compute_mean(s->X, s->indices, size, s->cols, s->mean);
    compute_cov(s->X, s->indices, size, s->cols, s->mean, s->cov);
    return factor_cov(s->cov, s->cols, s->qr, s->tau, log_det);
}

static n4m_status_t compute_distances(mcd_search_t* s) {
    for (int64_t i = 0; i < s->rows; ++i) {
        s->distances[i].i = i;
        const n4m_status_t st = mahal_sq_row(s->X + i * s->cols, s->mean, s->qr, s->tau,
                                             s->cols, s->work, &s->distances[i].d);
        if (st != N4M_OK) return st;
    }
    return N4M_OK;
}

static n4m_status_t concentration_step(mcd_search_t* s, double* log_det) {
    const n4m_status_t st = compute_distances(s);
    if (st != N4M_OK) return st;
    qsort(s->distances, (size_t)s->rows, sizeof(*s->distances), mcd_pair_cmp);
    for (int64_t i = 0; i < s->h; ++i) s->indices[i] = s->distances[i].i;
    return fit_subset(s, s->h, log_det);
}

static n4m_status_t reweight(mcd_search_t* s, double* log_det) {
    n4m_status_t st = compute_distances(s);
    if (st != N4M_OK) return st;
    qsort(s->distances, (size_t)s->rows, sizeof(*s->distances), mcd_pair_cmp);
    const int64_t mid = s->rows / 2;
    const double median = 0.5 * (s->distances[mid].d + s->distances[(s->rows - 1) / 2].d);
    const double df = (double)s->cols;
    const double correction = median / n4m_chi2_quantile_c(0.5, df, 0);
    const double cutoff = n4m_chi2_quantile_c(0.025, df, 1);
    if (!(correction > 0.0)) return N4M_ERR_NUMERICAL_FAILURE;
    int64_t count = 0;
    for (int64_t i = 0; i < s->rows && s->distances[i].d < cutoff * correction; ++i) {
        s->indices[count++] = s->distances[i].i;
    }
    if (count <= s->cols) return N4M_ERR_NUMERICAL_FAILURE;
    compute_mean(s->X, s->indices, count, s->cols, s->mean);
    compute_cov(s->X, s->indices, count, s->cols, s->mean, s->cov);
    /* Normal-consistency correction for the covariance truncated at chi-square 0.975. */
    const double scale = 0.975 / n4m_chi2_cdf_c(cutoff, df + 2.0);
    for (int64_t i = 0; i < s->cols * s->cols; ++i) s->cov[i] *= scale;
    return factor_cov(s->cov, s->cols, s->qr, s->tau, log_det);
}

n4m_status_t n4m_mcd_fit(n4m_mcd_t* mcd, const double* X, int64_t rows, int64_t cols,
                         n4m_draws* draws) {
    if (mcd == NULL || X == NULL || draws == NULL) return N4M_ERR_NULL_POINTER;
    if (cols < 1 || rows <= cols) return N4M_ERR_INVALID_ARGUMENT;
    free(mcd->location);
    free(mcd->precision_qr);
    free(mcd->precision_tau);
    mcd->location = NULL;
    mcd->precision_qr = NULL;
    mcd->precision_tau = NULL;
    mcd->fitted = 0;

    /* Minimum support with a 50% breakdown point, rounded up. */
    const int64_t h = (rows + cols + 2) / 2;
    const size_t width = (size_t)cols;
    const size_t square = width * width;
    mcd_search_t s = {X, rows, cols, h,
                      (double*)malloc(width * sizeof(double)),
                      (double*)malloc(square * sizeof(double)),
                      (double*)malloc(square * sizeof(double)),
                      (double*)malloc(width * sizeof(double)),
                      (double*)malloc(2 * width * sizeof(double)),
                      (int64_t*)malloc((size_t)rows * sizeof(int64_t)),
                      (mcd_pair_t*)malloc((size_t)rows * sizeof(mcd_pair_t))};
    int64_t* order = (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    int64_t* finalists = (int64_t*)malloc(N4M_MCD_FINALISTS * (size_t)h * sizeof(int64_t));
    int64_t* best = (int64_t*)malloc((size_t)h * sizeof(int64_t));
    double determinants[N4M_MCD_FINALISTS];
    for (int i = 0; i < N4M_MCD_FINALISTS; ++i) determinants[i] = HUGE_VAL;
    n4m_status_t st = N4M_ERR_OUT_OF_MEMORY;
    if (!order || !finalists || !best || !s.mean || !s.cov || !s.qr || !s.tau ||
        !s.work || !s.indices || !s.distances) goto cleanup;

    for (int start = 0; start < N4M_MCD_STARTS; ++start) {
        st = n4m_draws_permutation(draws, "mcd.start", rows, order);
        if (st != N4M_OK) goto cleanup;
        memcpy(s.indices, order, (size_t)h * sizeof(int64_t));
        double det;
        /* Extend a singular elemental start in draw order until full rank. */
        for (int64_t size = cols + 1; size <= h; ++size) {
            st = fit_subset(&s, size, &det);
            if (st != N4M_ERR_NUMERICAL_FAILURE) break;
        }
        for (int step = 0; step < 2 && st == N4M_OK; ++step) {
            st = concentration_step(&s, &det);
        }
        if (st == N4M_ERR_NUMERICAL_FAILURE) continue;
        if (st != N4M_OK) goto cleanup;
        int worst = 0;
        for (int i = 1; i < N4M_MCD_FINALISTS; ++i) {
            if (determinants[i] > determinants[worst]) worst = i;
        }
        if (det < determinants[worst]) {
            determinants[worst] = det;
            memcpy(finalists + (size_t)worst * (size_t)h, s.indices, (size_t)h * sizeof(int64_t));
        }
    }

    double best_det = HUGE_VAL;
    for (int i = 0; i < N4M_MCD_FINALISTS; ++i) {
        if (!isfinite(determinants[i])) continue;
        memcpy(s.indices, finalists + (size_t)i * (size_t)h, (size_t)h * sizeof(int64_t));
        double det;
        st = fit_subset(&s, h, &det);
        while (st == N4M_OK) {
            if (det < best_det) {
                best_det = det;
                memcpy(best, s.indices, (size_t)h * sizeof(int64_t));
            }
            const double previous = det;
            st = concentration_step(&s, &det);
            if (!(det < previous - 1e-12)) break;
        }
        if (st != N4M_OK && st != N4M_ERR_NUMERICAL_FAILURE) goto cleanup;
    }
    if (!isfinite(best_det)) {
        st = N4M_ERR_NUMERICAL_FAILURE;
        goto cleanup;
    }
    memcpy(s.indices, best, (size_t)h * sizeof(int64_t));
    st = fit_subset(&s, h, &best_det);
    if (st == N4M_OK) st = reweight(&s, &best_det);
    if (st != N4M_OK) goto cleanup;

    mcd->cols = cols;
    mcd->location = s.mean;
    mcd->precision_qr = s.qr;
    mcd->precision_tau = s.tau;
    s.mean = NULL;
    s.qr = NULL;
    s.tau = NULL;
    mcd->fitted = 1;

cleanup:
    free(order);
    free(finalists);
    free(best);
    free(s.mean);
    free(s.cov);
    free(s.qr);
    free(s.tau);
    free(s.work);
    free(s.indices);
    free(s.distances);
    return st;
}

n4m_status_t n4m_mcd_mahalanobis_sq(const n4m_mcd_t* mcd,
                                     const double* X, int64_t X_rows,
                                     int64_t cols, double* mahal_sq) {
    if (mcd == NULL || mahal_sq == NULL) return N4M_ERR_NULL_POINTER;
    if (X_rows < 0 || cols < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (X_rows == 0) return N4M_OK;
    if (X == NULL) return N4M_ERR_NULL_POINTER;
    if (!mcd->fitted) return N4M_ERR_NOT_FITTED;
    if (cols != mcd->cols) return N4M_ERR_SHAPE_MISMATCH;
    double* work = (double*)malloc(2 * (size_t)cols * sizeof(double));
    if (work == NULL) return N4M_ERR_OUT_OF_MEMORY;
    n4m_status_t st = N4M_OK;
    for (int64_t r = 0; r < X_rows && st == N4M_OK; ++r) {
        st = mahal_sq_row(X + r * cols, mcd->location, mcd->precision_qr,
                          mcd->precision_tau, cols, work, &mahal_sq[r]);
    }
    free(work);
    return st;
}

const double* n4m_mcd_location(const n4m_mcd_t* mcd) {
    if (mcd == NULL || !mcd->fitted) return NULL;
    return mcd->location;
}
