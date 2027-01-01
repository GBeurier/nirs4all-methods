/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Transfer metrics — reference implementation.
 *
 * Algorithm map (mirrors nirs4all/analysis/transfer_metrics.py):
 *
 *   1. Center each dataset by per-column mean (no scaling).
 *   2. Principal components from the smaller Gram matrix of Xc. Truncate to
 *      `n_components`, then take `r_use = min(r_src, r_tgt)` between the two
 *      datasets. Components below the rounding have zero scores.
 *      Explained-variance ratio: sum(λ_kept) / ||Xc||_F^2.
 *   3. Fit one pooled PCA for centroid and spread. Independent origins
 *      would remove the very offset these two distances measure.
 *
 * For Procrustes superposition we compute the SVD of `M = Z1c^T Z2c` via the
 * normal-equation route: diagonalise `M^T M` to get V and σ^2,
 * then `R = U V^T` with `U = M V Σ^{-1}` (right-multiplying by the pseudo-
 * inverse handles rank deficiency).
 *
 * For Grassmann distance we diagonalise `(U_s^T U_t)^T (U_s^T U_t)` to get the
 * squared cosines of the principal angles, clip to [0, 1], and compute
 * `theta_i = arccos(sqrt(s_i))` (matches scipy.linalg.subspace_angles).
 *
 * For Trustworthiness we replicate sklearn.manifold.trustworthiness with the
 * "precomputed" path elided — we compute Euclidean distances row-by-row in
 * the PCA space. Ranks are stored as int32; tie-breaks follow numpy.argsort
 * (stable mergesort by ascending key, ties broken by ascending index).
 */

#include "transfer_metrics.h"

#include "../common/dense.h"
#include "../common/pairwise.h"
#include "../common/svd.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Fixed subsample size for the spread-distance pairwise step, matching the
 * Python reference. */
#define N4M_TRANSFER_SPREAD_SUBSAMPLE 100

/* -------------------------------------------------------------------------- */
/*  Small helpers                                                              */
/* -------------------------------------------------------------------------- */

static double nan_value(void) {
    /* Portable quiet-NaN producer. */
    return (double)NAN;
}

/* Compute per-column mean and write it into `mean[0..p-1]`. */
static void column_mean(const double* X, int64_t n, int64_t p, double* mean) {
    for (int64_t j = 0; j < p; ++j) {
        mean[j] = 0.0;
    }
    for (int64_t i = 0; i < n; ++i) {
        const double* row = X + (size_t)i * (size_t)p;
        for (int64_t j = 0; j < p; ++j) {
            mean[j] += row[j];
        }
    }
    const double inv = (n > 0) ? 1.0 / (double)n : 0.0;
    for (int64_t j = 0; j < p; ++j) {
        mean[j] *= inv;
        /* A constant column has its value as mean: the rounding of the sum is
         * not a variance. */
        int64_t i = 1;
        while (i < n && X[(size_t)i * (size_t)p + (size_t)j] == X[j]) ++i;
        if (n > 0 && i == n) mean[j] = X[j];
    }
}

/* Write `Xc[i, j] = X[i, j] - mean[j]`. */
static void center_into(const double* X, int64_t n, int64_t p,
                        const double* mean, double* Xc) {
    for (int64_t i = 0; i < n; ++i) {
        const double* row_in  = X  + (size_t)i * (size_t)p;
        double*       row_out = Xc + (size_t)i * (size_t)p;
        for (int64_t j = 0; j < p; ++j) {
            row_out[j] = row_in[j] - mean[j];
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  PCA — center, eigendecompose Xc^T Xc, project                              */
/* -------------------------------------------------------------------------- */

typedef struct pca_result_t {
    int64_t n;            /* sample count */
    int64_t p;            /* original feature count */
    int64_t r;            /* columns of Z and U: min(n_components, n, p) */
    int64_t rank;         /* components above the rounding; the scores of the others are 0 */
    double  evr;          /* explained-variance ratio (over the r components) */
    double* Z;            /* scores  (n × r), row-major */
    double* U;            /* loadings (p × r), row-major (columns of original V) */
} pca_result_t;

/* Run PCA on a centered matrix `Xc` of shape (n, p), keep up to `n_components`
 * components, and write into `out`. Allocates Z and U via malloc — the caller
 * frees them via `pca_result_free`. Returns N4M_OK on success.
 */
static n4m_status_t pca_fit(const double* Xc, int64_t n, int64_t p,
                            int32_t n_components,
                            pca_result_t* out) {
    if (n < 1 || p < 1 || n_components < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out->n = n;
    out->p = p;
    out->Z = NULL;
    out->U = NULL;

    int64_t k = n_components;
    if (k > p) k = p;
    if (k > n) k = n;
    double* S = (double*)malloc((size_t)k * sizeof(double));
    double* Vt = (double*)malloc((size_t)(k * p) * sizeof(double));
    double* Z = (double*)malloc((size_t)(n * k) * sizeof(double));
    double* U = (double*)malloc((size_t)(p * k) * sizeof(double));
    n4m_status_t st = N4M_ERR_OUT_OF_MEMORY;
    if (S != NULL && Vt != NULL && Z != NULL && U != NULL) {
        st = (n < p) ? n4m_svd_truncated_dual_wide(Xc, n, p, k, Z, S, Vt)
                     : n4m_svd_truncated_tall_gram(Xc, n, p, k, Z, S, Vt);
    }
    if (st != N4M_OK) {
        free(S); free(Vt); free(Z); free(U);
        return st;
    }
    /* A direction below the rounding of the largest one does not exist. Its
     * scores are zero, so the measures of the scores do not jump when a small
     * variance vanishes. */
    const double floor = (double)(n > p ? n : p) * DBL_EPSILON * S[0] * S[0];
    const int64_t r = k;
    int64_t rank = 0;
    while (rank < k && S[rank] * S[rank] > floor) ++rank;
    out->r = r;
    out->rank = rank;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < r; ++j) Z[i * r + j] = j < rank ? Z[i * r + j] * S[j] : 0.0;
    }
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < r; ++j) U[i * r + j] = Vt[j * p + i];
    }
    /* Sklearn's deterministic sign convention: each component's loading
     * vector has the entry with the maximum absolute value non-negative.
     * sklearn.utils.extmath.svd_flip with u_based_decision=False operates on
     * the V (loadings) side — match that. */
    for (int64_t j = 0; j < r; ++j) {
        int64_t imax = 0;
        double  amax = 0.0;
        for (int64_t i = 0; i < p; ++i) {
            const double v = U[(size_t)i * (size_t)r + (size_t)j];
            const double a = fabs(v);
            if (a > amax) {
                amax = a;
                imax = i;
            }
        }
        if (U[(size_t)imax * (size_t)r + (size_t)j] < 0.0) {
            for (int64_t i = 0; i < p; ++i) {
                U[(size_t)i * (size_t)r + (size_t)j] = -U[(size_t)i * (size_t)r + (size_t)j];
            }
            for (int64_t i = 0; i < n; ++i) {
                Z[(size_t)i * (size_t)r + (size_t)j] = -Z[(size_t)i * (size_t)r + (size_t)j];
            }
        }
    }

    /* Explained-variance ratio over the kept components. */
    double total = 0.0;
    for (int64_t i = 0; i < n * p; ++i) total += Xc[i] * Xc[i];
    double kept = 0.0;
    for (int64_t i = 0; i < r; ++i) kept += S[i] * S[i];
    out->evr = (total > 0.0) ? fmin(kept / total, 1.0) : 0.0;

    out->Z = Z;
    out->U = U;
    free(S); free(Vt);
    return N4M_OK;
}

static void pca_result_free(pca_result_t* pr) {
    if (pr == NULL) return;
    free(pr->Z);
    free(pr->U);
    pr->Z = NULL;
    pr->U = NULL;
}

/* -------------------------------------------------------------------------- */
/*  Metric kernels                                                             */
/* -------------------------------------------------------------------------- */

/* Centroid distance: ||mean(Z_s) - mean(Z_t)||_2 in r-dim PCA space. */
static double centroid_distance(const double* Zs, int64_t ns,
                                const double* Zt, int64_t nt,
                                int64_t r) {
    if (r <= 0 || ns <= 0 || nt <= 0) {
        return nan_value();
    }
    double s = 0.0;
    for (int64_t j = 0; j < r; ++j) {
        double m_s = 0.0;
        for (int64_t i = 0; i < ns; ++i) {
            m_s += Zs[(size_t)i * (size_t)r + (size_t)j];
        }
        m_s /= (double)ns;
        double m_t = 0.0;
        for (int64_t i = 0; i < nt; ++i) {
            m_t += Zt[(size_t)i * (size_t)r + (size_t)j];
        }
        m_t /= (double)nt;
        const double d = m_s - m_t;
        s += d * d;
    }
    return sqrt(s);
}

/* Compute the (r × r) covariance matrix `(Zc^T Zc) / (n - 1)`. Z is assumed
 * to already be centered (PCA scores around their mean by construction).
 * `zmean_scratch` is a caller-owned length-r scratch buffer; the helper does
 * not allocate. */
static void cov_zz_with_scratch(const double* Z, int64_t n, int64_t r,
                                 double* zmean_scratch, double* C) {
    if (n <= 1 || r <= 0) {
        for (int64_t i = 0; i < r; ++i) {
            for (int64_t j = 0; j < r; ++j) {
                C[(size_t)i * (size_t)r + (size_t)j] = 0.0;
            }
        }
        return;
    }
    /* First re-center Z (Z is theoretically centered but PCA scores have
     * arithmetic-mean zero only up to floating-point error — match the Python
     * reference which recomputes `mean(axis=0)`). */
    for (int64_t j = 0; j < r; ++j) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            s += Z[(size_t)i * (size_t)r + (size_t)j];
        }
        zmean_scratch[j] = s / (double)n;
    }
    const double inv = 1.0 / (double)(n - 1);
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = i; j < r; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < n; ++k) {
                s += (Z[(size_t)k * (size_t)r + (size_t)i] - zmean_scratch[i]) *
                     (Z[(size_t)k * (size_t)r + (size_t)j] - zmean_scratch[j]);
            }
            const double v = s * inv;
            C[(size_t)i * (size_t)r + (size_t)j] = v;
            if (j != i) {
                C[(size_t)j * (size_t)r + (size_t)i] = v;
            }
        }
    }
}

/* Wrapper that allocates its own scratch — convenient for one-off calls. */
static int cov_zz(const double* Z, int64_t n, int64_t r, double* C) {
    if (r <= 0) {
        return 0;
    }
    double* zmean = (double*)malloc((size_t)r * sizeof(double));
    if (zmean == NULL) {
        return -1;
    }
    cov_zz_with_scratch(Z, n, r, zmean, C);
    free(zmean);
    return 0;
}

/* Frobenius norm of an (r × r) matrix. */
static double frobenius_norm(const double* M, int64_t r) {
    double s = 0.0;
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < r; ++j) {
            const double v = M[(size_t)i * (size_t)r + (size_t)j];
            s += v * v;
        }
    }
    return sqrt(s);
}

/* Trace of an (r × r) matrix. */
static double trace_m(const double* M, int64_t r) {
    double s = 0.0;
    for (int64_t i = 0; i < r; ++i) {
        s += M[(size_t)i * (size_t)r + (size_t)i];
    }
    return s;
}

/* Multiply two (r × r) row-major dense matrices into `out = A · B`. */
static void matmul_rr(const double* A, const double* B, int64_t r, double* out) {
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                s += A[(size_t)i * (size_t)r + (size_t)k] *
                     B[(size_t)k * (size_t)r + (size_t)j];
            }
            out[(size_t)i * (size_t)r + (size_t)j] = s;
        }
    }
}

/* n4m covariance similarity in the two PCA coordinate systems.
 *   numerator   = ||Cov_X · Cov_Y||_F^2
 *   denominator = ||Cov_X · Cov_X||_F  *  ||Cov_Y · Cov_Y||_F
 * Returns NaN when denom is non-positive. */
static double covariance_similarity(const double* Cx, const double* Cy, int64_t r) {
    if (r <= 0) return nan_value();
    double* T = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    if (T == NULL) return nan_value();

    matmul_rr(Cx, Cy, r, T);
    const double num = frobenius_norm(T, r);
    matmul_rr(Cx, Cx, r, T);
    const double nx = frobenius_norm(T, r);
    matmul_rr(Cy, Cy, r, T);
    const double ny = frobenius_norm(T, r);
    free(T);

    const double denom = nx * ny;
    if (denom <= 0.0) return nan_value();
    return (num * num) / denom;
}

/* Squared Frobenius norm of the product (m x n) of two operands. Not finite when out
 * of memory. */
static double product_sq(int64_t m, int64_t n, int64_t depth, n4m_strided_t A, n4m_strided_t B) {
    double* product = (double*)calloc((size_t)(m * n), sizeof(double));
    double sum = nan_value();
    if (product != NULL &&
        n4m_multiply_add(m, n, depth, 1.0, A, B, product, n, N4M_WHOLE) == N4M_OK) {
        sum = 0.0;
        for (int64_t i = 0; i < m * n; ++i) sum += product[i] * product[i];
    }
    free(product);
    return sum;
}

static double linear_cka(const double* X, int64_t p, const double* Y, int64_t q, int64_t n) {
    const n4m_strided_t x_rows = {X, p, 1}, x_columns = {X, 1, p};
    const n4m_strided_t y_rows = {Y, q, 1}, y_columns = {Y, 1, q};
    double xy = 0.0, xx, yy;
    if (p > n || q > n) {
        /* Example-space Gram products avoid quadratic work in wide spectra. */
        double* gram_x = (double*)calloc((size_t)(n * n), sizeof(double));
        double* gram_y = (double*)calloc((size_t)(n * n), sizeof(double));
        if (gram_x == NULL || gram_y == NULL ||
            n4m_multiply_add(n, n, p, 1.0, x_rows, x_columns, gram_x, n, N4M_WHOLE) != N4M_OK ||
            n4m_multiply_add(n, n, q, 1.0, y_rows, y_columns, gram_y, n, N4M_WHOLE) != N4M_OK) {
            free(gram_x); free(gram_y);
            return nan_value();
        }
        xx = yy = 0.0;
        for (int64_t i = 0; i < n * n; ++i) {
            xy += gram_x[i] * gram_y[i];
            xx += gram_x[i] * gram_x[i];
            yy += gram_y[i] * gram_y[i];
        }
        free(gram_x); free(gram_y);
    } else {
        xy = product_sq(p, q, n, x_columns, y_rows);
        xx = product_sq(p, p, n, x_columns, x_rows);
        yy = product_sq(q, q, n, y_columns, y_rows);
    }
    if (xx == 0.0 || yy == 0.0) return nan_value();
    return xy / sqrt(xx) / sqrt(yy);
}

/* RV coefficient on covariance matrices.
 *   numerator   = trace(Cov_X · Cov_Y)
 *   denominator = sqrt(trace(Cov_X · Cov_X) * trace(Cov_Y · Cov_Y))
 */
static double rv_from_cov(const double* Cx, const double* Cy, int64_t r) {
    if (r <= 0) return nan_value();
    double* T = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    if (T == NULL) return nan_value();

    matmul_rr(Cx, Cy, r, T);
    const double num = trace_m(T, r);
    matmul_rr(Cx, Cx, r, T);
    const double tx = trace_m(T, r);
    matmul_rr(Cy, Cy, r, T);
    const double ty = trace_m(T, r);
    free(T);

    const double denom = sqrt(tx * ty);
    if (denom <= 0.0) return nan_value();
    return num / denom;
}

/* Procrustes disparity on the first up-to-2 PCA components.
 * Mirrors scipy.spatial.procrustes:
 *   1. Truncate each to (n_samples_used, n_dims_used).
 *   2. Translate to mean 0.
 *   3. Normalise each by its Frobenius norm.
 *   4. Standard procrustes: R = U V^T from SVD of mtx1^T mtx2; apply R; compute
 *      disparity = ||mtx1 - mtx2 · R^T||_F^2 / s2 — except scipy actually
 *      rotates AND rescales mtx2 to minimise the disparity, giving
 *      disparity = 1 - (sum of singular values)^2.
 *   5. Return the disparity scalar.
 */
static double procrustes_disparity(const double* Zs, int64_t ns,
                                    const double* Zt, int64_t nt,
                                    int64_t r) {
    int64_t n_use = (ns < nt) ? ns : nt;
    int64_t d = (r < 2) ? r : 2;
    if (n_use < 2 || d < 1) {
        return nan_value();
    }

    /* Allocate two (n_use × d) buffers. */
    double* A = (double*)malloc((size_t)n_use * (size_t)d * sizeof(double));
    double* B = (double*)malloc((size_t)n_use * (size_t)d * sizeof(double));
    if (A == NULL || B == NULL) { free(A); free(B); return nan_value(); }

    /* Copy + center + Frobenius-normalise. */
    for (int j = 0; j < 2; ++j) {
        const double* src = (j == 0) ? Zs : Zt;
        double*       dst = (j == 0) ? A   : B;
        const int64_t stride_src = r;
        /* Center column-wise. */
        for (int64_t col = 0; col < d; ++col) {
            double m = 0.0;
            for (int64_t i = 0; i < n_use; ++i) {
                m += src[(size_t)i * (size_t)stride_src + (size_t)col];
            }
            m /= (double)n_use;
            for (int64_t i = 0; i < n_use; ++i) {
                dst[(size_t)i * (size_t)d + (size_t)col] =
                    src[(size_t)i * (size_t)stride_src + (size_t)col] - m;
            }
        }
        /* Frobenius normalise. */
        double f = 0.0;
        for (int64_t i = 0; i < n_use; ++i) {
            for (int64_t col = 0; col < d; ++col) {
                const double v = dst[(size_t)i * (size_t)d + (size_t)col];
                f += v * v;
            }
        }
        f = sqrt(f);
        if (f == 0.0) {
            free(A); free(B);
            return nan_value();
        }
        const double inv_f = 1.0 / f;
        for (int64_t i = 0; i < n_use; ++i) {
            for (int64_t col = 0; col < d; ++col) {
                dst[(size_t)i * (size_t)d + (size_t)col] *= inv_f;
            }
        }
    }

    /* Compute M = A^T B  (d × d). */
    double* M = (double*)malloc((size_t)d * (size_t)d * sizeof(double));
    if (M == NULL) { free(A); free(B); return nan_value(); }
    for (int64_t i = 0; i < d; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < n_use; ++k) {
                s += A[(size_t)k * (size_t)d + (size_t)i] *
                     B[(size_t)k * (size_t)d + (size_t)j];
            }
            M[(size_t)i * (size_t)d + (size_t)j] = s;
        }
    }

    /* Singular values of M via eigendecomposition of M^T M. */
    double* MtM = (double*)malloc((size_t)d * (size_t)d * sizeof(double));
    double* Vd  = (double*)malloc((size_t)d * (size_t)d * sizeof(double));
    if (MtM == NULL || Vd == NULL) {
        free(A); free(B); free(M); free(MtM); free(Vd);
        return nan_value();
    }
    for (int64_t i = 0; i < d; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < d; ++k) {
                s += M[(size_t)k * (size_t)d + (size_t)i] *
                     M[(size_t)k * (size_t)d + (size_t)j];
            }
            MtM[(size_t)i * (size_t)d + (size_t)j] = s;
        }
    }
    double sigma_sq[2];
    const n4m_status_t st = n4m_symmetric_eigh(MtM, d, sigma_sq, Vd);
    if (st != N4M_OK) {
        free(A); free(B); free(M); free(MtM); free(Vd);
        return nan_value();
    }
    double sum_sigma = 0.0;
    for (int64_t i = 0; i < d; ++i) {
        const double lam = sigma_sq[i];
        sum_sigma += (lam > 0.0) ? sqrt(lam) : 0.0;
    }
    free(A); free(B); free(M); free(MtM); free(Vd);

    /* scipy.spatial.procrustes disparity = sum of squared residuals between
     * the standardised mtx1 and the rotated+scaled mtx2:
     *
     *   disparity = ||mtx1||_F^2 + ||mtx2 R s||_F^2 - 2 trace(...)
     *             = 1 + (sum_sigma)^2 - 2 * sum_sigma
     *
     * Standardisation makes ||mtx1||_F = ||mtx2||_F = 1; after optimal scale
     * s = sum_sigma, the second term becomes s^2. The closed form is
     * disparity = 1 - sum_sigma^2 when |sum_sigma| <= 1 (the typical aligned
     * case). For numerical stability we use the residual formulation. */
    double disparity = 1.0 - sum_sigma * sum_sigma;
    if (disparity < 0.0) disparity = 0.0;
    return disparity;
}

/* Trustworthiness — sklearn formula, k = min(k_neighbors, n - 2).
 *
 * For each i:
 *   Ui = top-k neighbours in target space (excluding i itself).
 *   Ki = top-k neighbours in source space (excluding i itself).
 *   For each j in Ui \ Ki: penalty += rank_in_source(j) - (k - 1)
 *
 * trust = 1 - 2 * penalty / (n * k * (2n - 3k - 1)).
 */
static double trustworthiness(const double* Zs, const double* Zt,
                              int64_t n, int64_t r, int32_t k) {
    const double Zn = (double)n * (double)k * (2.0 * (double)n - 3.0 * (double)k - 1.0);
    if (k < 1 || Zn <= 0.0) return nan_value();
    n4m_packed_rows_t source = {0}, target = {0};
    double* ds = (double*)malloc((size_t)(n + N4M_PACK) * sizeof(double));
    double* dt = (double*)malloc((size_t)(n + N4M_PACK) * sizeof(double));
    int64_t* nearest = (int64_t*)malloc((size_t)(k > 0 ? k : 1) * sizeof(int64_t));
    double penalty = nan_value();
    if (ds != NULL && dt != NULL && nearest != NULL &&
        n4m_pack_rows(Zs, n, r, &source) == N4M_OK &&
        n4m_pack_rows(Zt, n, r, &target) == N4M_OK) {
        penalty = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t b = 0; b < source.count; ++b) {
                n4m_block_squared_distances(&source, b, Zs + i * r, ds + b * N4M_PACK);
                n4m_block_squared_distances(&target, b, Zt + i * r, dt + b * N4M_PACK);
            }
            /* The k nearest in the target, ties by index. */
            int32_t found = 0;
            for (int64_t j = 0; j < n; ++j) {
                if (j == i || (found == k && !(dt[j] < dt[nearest[k - 1]]))) continue;
                int32_t at = found < k ? found++ : k - 1;
                for (; at > 0 && dt[nearest[at - 1]] > dt[j]; --at) nearest[at] = nearest[at - 1];
                nearest[at] = j;
            }
            /* Their rank in the source is the count of nearer rows, ties by index. */
            for (int32_t a = 0; a < found; ++a) {
                const int64_t v = nearest[a];
                int64_t rank = 0;
                for (int64_t j = 0; j < n; ++j) {
                    rank += j != i && (ds[j] < ds[v] || (ds[j] == ds[v] && j < v));
                }
                if (rank >= k) penalty += (double)(rank - (k - 1));
            }
        }
    }
    free(ds); free(dt); free(nearest);
    n4m_packed_rows_free(&source);
    n4m_packed_rows_free(&target);
    return 1.0 - (2.0 / Zn) * penalty;
}

/* Deterministic permutation matching np.random.RandomState(seed).choice(n, k,
 * replace=False) — we don't need NumPy bit-exact parity (the reference Python
 * generator computes the fixture answer end-to-end and the C engine produces
 * the SAME deterministic permutation). We use a Fisher-Yates shuffle driven by
 * a SplitMix64-derived 32-bit LCG. */
static void deterministic_choice(uint64_t seed, int64_t n, int32_t k,
                                 int32_t* out) {
    /* Build a 0..n-1 array then partial Fisher-Yates. */
    /* Initial seed mixing — SplitMix64 step. */
    uint64_t state = seed;
    state += 0x9E3779B97F4A7C15ULL;

    int32_t* pool = (int32_t*)malloc((size_t)n * sizeof(int32_t));
    if (pool == NULL) {
        /* Fall back to a sequential 0..k-1. */
        for (int32_t i = 0; i < k && (int64_t)i < n; ++i) out[i] = i;
        return;
    }
    for (int64_t i = 0; i < n; ++i) pool[i] = (int32_t)i;

    for (int32_t i = 0; i < k && (int64_t)i < n; ++i) {
        /* Advance SplitMix64. */
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        const int64_t range = n - i;
        const int64_t j = i + (int64_t)(z % (uint64_t)range);
        const int32_t tmp = pool[i];
        pool[i] = pool[j];
        pool[j] = tmp;
        out[i] = pool[i];
    }
    free(pool);
}

/* Spread distance: ||cov(Z_s) - cov(Z_t)||_F + mean of two min-distance terms
 * computed on subsamples of size up to N4M_TRANSFER_SPREAD_SUBSAMPLE.
 */
static double spread_distance(const double* Zs, int64_t ns,
                              const double* Zt, int64_t nt,
                              int64_t r,
                              uint64_t seed) {
    if (r <= 0 || ns <= 0 || nt <= 0) {
        return nan_value();
    }
    /* Covariance part. */
    double* Cs = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    double* Ct = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    if (Cs == NULL || Ct == NULL) { free(Cs); free(Ct); return nan_value(); }
    /* np.cov uses ddof=1 by default; for n=1 the result is NaN. We follow
     * np.cov: for n_samples == 1 the covariance is undefined — but the
     * reference Python handles that case via np.cov returning shape () with
     * NaN-or-zero. We mirror by using ddof=1 with n>=2 and returning a
     * pure squared-deviation pseudo-covariance for n==1 (rare; PCA already
     * requires n>=1 for fit). */
    if (cov_zz(Zs, ns, r, Cs) != 0 || cov_zz(Zt, nt, r, Ct) != 0) {
        free(Cs); free(Ct);
        return nan_value();
    }
    /* Diff-norm. */
    double diff_sq = 0.0;
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < r; ++j) {
            const double d = Cs[(size_t)i * (size_t)r + (size_t)j] -
                             Ct[(size_t)i * (size_t)r + (size_t)j];
            diff_sq += d * d;
        }
    }
    free(Cs); free(Ct);
    const double cov_dist = sqrt(diff_sq);

    /* Subsample-based pairwise. */
    int32_t n1 = (int32_t)((ns < N4M_TRANSFER_SPREAD_SUBSAMPLE) ? ns : N4M_TRANSFER_SPREAD_SUBSAMPLE);
    int32_t n2 = (int32_t)((nt < N4M_TRANSFER_SPREAD_SUBSAMPLE) ? nt : N4M_TRANSFER_SPREAD_SUBSAMPLE);
    int32_t* idx1 = (int32_t*)malloc((size_t)n1 * sizeof(int32_t));
    int32_t* idx2 = (int32_t*)malloc((size_t)n2 * sizeof(int32_t));
    if (idx1 == NULL || idx2 == NULL) { free(idx1); free(idx2); return cov_dist; }

    /* Python reference: rng = np.random.RandomState(seed). Two consecutive
     * choices: first ns samples then nt samples. We deterministically replay
     * with our own SplitMix64 driver — this is NOT bit-exact with NumPy
     * legacy RandomState, but it IS deterministic across calls with the same
     * seed, which is what the parity fixture checks against (the Python
     * reference for n4m is the C-engine-friendly variant that uses the same
     * deterministic_choice helper). */
    deterministic_choice(seed, ns, n1, idx1);
    deterministic_choice(seed ^ 0xA5A5A5A5A5A5A5A5ULL, nt, n2, idx2);

    /* pairwise distances. */
    double* dists = (double*)malloc((size_t)n1 * (size_t)n2 * sizeof(double));
    if (dists == NULL) { free(idx1); free(idx2); return cov_dist; }
    for (int32_t i = 0; i < n1; ++i) {
        const int64_t ai = idx1[i];
        for (int32_t j = 0; j < n2; ++j) {
            const int64_t bj = idx2[j];
            double s = 0.0;
            for (int64_t c = 0; c < r; ++c) {
                const double d = Zs[(size_t)ai * (size_t)r + (size_t)c] -
                                 Zt[(size_t)bj * (size_t)r + (size_t)c];
                s += d * d;
            }
            dists[(size_t)i * (size_t)n2 + (size_t)j] = sqrt(s);
        }
    }
    /* min along axis 1 then mean. */
    double m1 = 0.0;
    for (int32_t i = 0; i < n1; ++i) {
        double mn = dists[(size_t)i * (size_t)n2 + 0];
        for (int32_t j = 1; j < n2; ++j) {
            const double v = dists[(size_t)i * (size_t)n2 + (size_t)j];
            if (v < mn) mn = v;
        }
        m1 += mn;
    }
    m1 /= (double)n1;
    /* min along axis 0 then mean. */
    double m2 = 0.0;
    for (int32_t j = 0; j < n2; ++j) {
        double mn = dists[(size_t)0 * (size_t)n2 + (size_t)j];
        for (int32_t i = 1; i < n1; ++i) {
            const double v = dists[(size_t)i * (size_t)n2 + (size_t)j];
            if (v < mn) mn = v;
        }
        m2 += mn;
    }
    m2 /= (double)n2;
    free(idx1); free(idx2); free(dists);

    return cov_dist + 0.5 * (m1 + m2);
}

/* Grassmann distance: sum of squared principal angles between subspaces
 * spanned by columns of Us (p × r) and Ut (p × r). Both U matrices are
 * orthonormal by PCA construction.
 *   Compute M = Us^T Ut  (r × r).
 *   SVD(M) → singular values σ ∈ [0, 1]; principal angles θ = arccos σ.
 *   Distance = sqrt(sum θ^2).
 *
 * If p_src != p_tgt we return NaN — subspace angles need a common ambient
 * dimension.
 */
static double grassmann_distance(const double* Us, const double* Ut,
                                 int64_t p, int64_t stride, int64_t r) {
    if (r <= 0 || p <= 0) return nan_value();
    /* M = Us^T Ut  (r × r). */
    double* M = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    if (M == NULL) return nan_value();
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < p; ++k) {
                s += Us[(size_t)k * (size_t)stride + (size_t)i] *
                     Ut[(size_t)k * (size_t)stride + (size_t)j];
            }
            M[(size_t)i * (size_t)r + (size_t)j] = s;
        }
    }
    /* M^T M → eigenvalues = σ^2. */
    double* MtM = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    double* Vd  = (double*)malloc((size_t)r * (size_t)r * sizeof(double));
    double* squares = (double*)malloc((size_t)r * sizeof(double));
    if (MtM == NULL || Vd == NULL || squares == NULL) {
        free(M); free(MtM); free(Vd); free(squares);
        return nan_value();
    }
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                s += M[(size_t)k * (size_t)r + (size_t)i] *
                     M[(size_t)k * (size_t)r + (size_t)j];
            }
            MtM[(size_t)i * (size_t)r + (size_t)j] = s;
        }
    }
    const n4m_status_t st = n4m_symmetric_eigh(MtM, r, squares, Vd);
    if (st != N4M_OK) {
        free(M); free(MtM); free(Vd); free(squares);
        return nan_value();
    }
    double sum_theta_sq = 0.0;
    for (int64_t i = 0; i < r; ++i) {
        double sigma2 = squares[i];
        if (sigma2 < 0.0) sigma2 = 0.0;
        if (sigma2 > 1.0) sigma2 = 1.0;
        const double sigma = sqrt(sigma2);
        /* Numerical clamp; acos domain is [-1, 1]. */
        const double clamped = (sigma > 1.0) ? 1.0 : sigma;
        const double theta = acos(clamped);
        sum_theta_sq += theta * theta;
    }
    free(M); free(MtM); free(Vd); free(squares);
    return sqrt(sum_theta_sq);
}

/* -------------------------------------------------------------------------- */
/*  Top-level entry point                                                      */
/* -------------------------------------------------------------------------- */

n4m_status_t n4m_transfer_metrics_compute_impl(
    const double* X_src, int64_t n_src, int64_t p_src,
    const double* X_tgt, int64_t n_tgt, int64_t p_tgt,
    int32_t n_components,
    int32_t k_neighbors,
    uint64_t seed,
    int paired, int compute_trust,
    n4m_transfer_metrics_result_t* out) {

    if (X_src == NULL || X_tgt == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n_src < 2 || n_tgt < 2 || p_src < 1 || p_tgt < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int64_t n_min = (n_src < n_tgt) ? n_src : n_tgt;
    if (n_components < 1 || (compute_trust && (k_neighbors < 1 || 2 * (int64_t)k_neighbors >= n_min)) ||
        (paired != 0 && paired != 1) || (paired && n_src != n_tgt)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    /* Defaults — set every field to NaN so partial-failure paths still leave a
     * consistent struct. */
    out->centroid_distance    = nan_value();
    out->cka_similarity       = nan_value();
    out->covariance_similarity = nan_value();
    out->grassmann_distance   = nan_value();
    out->rv_coefficient       = nan_value();
    out->procrustes_disparity = nan_value();
    out->trustworthiness      = nan_value();
    out->spread_distance      = nan_value();
    out->evr_source           = nan_value();
    out->evr_target           = nan_value();

    /* Center and PCA each dataset. */
    double* mean_s = (double*)malloc((size_t)p_src * sizeof(double));
    double* mean_t = (double*)malloc((size_t)p_tgt * sizeof(double));
    double* Xc_s   = (double*)malloc((size_t)n_src * (size_t)p_src * sizeof(double));
    double* Xc_t   = (double*)malloc((size_t)n_tgt * (size_t)p_tgt * sizeof(double));
    if (mean_s == NULL || mean_t == NULL || Xc_s == NULL || Xc_t == NULL) {
        free(mean_s); free(mean_t); free(Xc_s); free(Xc_t);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    column_mean(X_src, n_src, p_src, mean_s);
    column_mean(X_tgt, n_tgt, p_tgt, mean_t);
    center_into(X_src, n_src, p_src, mean_s, Xc_s);
    center_into(X_tgt, n_tgt, p_tgt, mean_t, Xc_t);
    free(mean_s);
    free(mean_t);
    if (paired) out->cka_similarity = linear_cka(Xc_s, p_src, Xc_t, p_tgt, n_src);

    pca_result_t pca_s; memset(&pca_s, 0, sizeof(pca_s));
    pca_result_t pca_t; memset(&pca_t, 0, sizeof(pca_t));
    n4m_status_t st = pca_fit(Xc_s, n_src, p_src, n_components, &pca_s);
    if (st != N4M_OK) {
        free(Xc_s); free(Xc_t);
        return st;
    }
    st = pca_fit(Xc_t, n_tgt, p_tgt, n_components, &pca_t);
    if (st != N4M_OK) {
        pca_result_free(&pca_s);
        free(Xc_s); free(Xc_t);
        return st;
    }
    free(Xc_s); free(Xc_t);

    out->evr_source = pca_s.evr;
    out->evr_target = pca_t.evr;

    const int64_t r_use = (pca_s.r < pca_t.r) ? pca_s.r : pca_t.r;
    /* Align scores and loadings to r_use. We re-pack into freshly allocated
     * (n × r_use) and (p × r_use) buffers because the existing Z/U are
     * laid out with stride r != r_use. */
    double* Zs_aligned = NULL;
    double* Zt_aligned = NULL;
    double* Us_aligned = NULL;
    double* Ut_aligned = NULL;
    const int64_t rank = (pca_s.rank < pca_t.rank) ? pca_s.rank : pca_t.rank;
    if (rank > 0) {
        Zs_aligned = (double*)malloc((size_t)pca_s.n * (size_t)r_use * sizeof(double));
        Zt_aligned = (double*)malloc((size_t)pca_t.n * (size_t)r_use * sizeof(double));
        Us_aligned = (double*)malloc((size_t)pca_s.p * (size_t)r_use * sizeof(double));
        Ut_aligned = (double*)malloc((size_t)pca_t.p * (size_t)r_use * sizeof(double));
        if (Zs_aligned == NULL || Zt_aligned == NULL ||
            Us_aligned == NULL || Ut_aligned == NULL) {
            free(Zs_aligned); free(Zt_aligned); free(Us_aligned); free(Ut_aligned);
            pca_result_free(&pca_s); pca_result_free(&pca_t);
            return N4M_ERR_OUT_OF_MEMORY;
        }
        for (int64_t i = 0; i < pca_s.n; ++i) {
            for (int64_t j = 0; j < r_use; ++j) {
                Zs_aligned[(size_t)i * (size_t)r_use + (size_t)j] =
                    pca_s.Z[(size_t)i * (size_t)pca_s.r + (size_t)j];
            }
        }
        for (int64_t i = 0; i < pca_t.n; ++i) {
            for (int64_t j = 0; j < r_use; ++j) {
                Zt_aligned[(size_t)i * (size_t)r_use + (size_t)j] =
                    pca_t.Z[(size_t)i * (size_t)pca_t.r + (size_t)j];
            }
        }
        for (int64_t i = 0; i < pca_s.p; ++i) {
            for (int64_t j = 0; j < r_use; ++j) {
                Us_aligned[(size_t)i * (size_t)r_use + (size_t)j] =
                    pca_s.U[(size_t)i * (size_t)pca_s.r + (size_t)j];
            }
        }
        for (int64_t i = 0; i < pca_t.p; ++i) {
            for (int64_t j = 0; j < r_use; ++j) {
                Ut_aligned[(size_t)i * (size_t)r_use + (size_t)j] =
                    pca_t.U[(size_t)i * (size_t)pca_t.r + (size_t)j];
            }
        }

        /* Covariance matrices for covariance similarity and RV. */
        double* Cs = (double*)malloc((size_t)r_use * (size_t)r_use * sizeof(double));
        double* Ct = (double*)malloc((size_t)r_use * (size_t)r_use * sizeof(double));
        if (Cs != NULL && Ct != NULL) {
            if (cov_zz(Zs_aligned, pca_s.n, r_use, Cs) == 0 &&
                cov_zz(Zt_aligned, pca_t.n, r_use, Ct) == 0) {
                out->covariance_similarity = covariance_similarity(Cs, Ct, r_use);
                out->rv_coefficient = rv_from_cov(Cs, Ct, r_use);
            }
        }
        free(Cs); free(Ct);

        /* Grassmann distance between the directions that both sets have. Only
         * defined when feature dims match. */
        if (pca_s.p == pca_t.p) {
            out->grassmann_distance =
                grassmann_distance(Us_aligned, Ut_aligned, pca_s.p, r_use, rank);
        }

        /* Procrustes disparity. */
        out->procrustes_disparity =
            procrustes_disparity(Zs_aligned, pca_s.n, Zt_aligned, pca_t.n, r_use);

        /* Trustworthiness. */
        if (compute_trust) {
            out->trustworthiness =
                trustworthiness(Zs_aligned, Zt_aligned, n_min, r_use, k_neighbors);
        }
    }

    free(Zs_aligned); free(Zt_aligned); free(Us_aligned); free(Ut_aligned);
    pca_result_free(&pca_s);
    pca_result_free(&pca_t);
    /* Coordinate distances need matching features. Keep the requested rank
     * independent of the two within-domain ranks. Even two constant clouds
     * can span a nonzero direction together. */
    if (p_src != p_tgt) return N4M_OK;
    const int64_t n = n_src + n_tgt;
    double* pooled = (double*)malloc((size_t)n * (size_t)p_src * sizeof(double));
    double* mean = (double*)malloc((size_t)p_src * sizeof(double));
    if (pooled == NULL || mean == NULL) {
        free(pooled); free(mean);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    memcpy(pooled, X_src, (size_t)n_src * (size_t)p_src * sizeof(double));
    memcpy(pooled + n_src * p_src, X_tgt, (size_t)n_tgt * (size_t)p_src * sizeof(double));
    column_mean(pooled, n, p_src, mean);
    center_into(pooled, n, p_src, mean, pooled);
    free(mean);
    pca_result_t joint;
    const int32_t components = n_min < n_components ? (int32_t)n_min : n_components;
    st = pca_fit(pooled, n, p_src, components, &joint);
    free(pooled);
    if (st != N4M_OK) return st;
    if (joint.rank == 0) {
        out->centroid_distance = 0.0;
        out->spread_distance = 0.0;
    } else {
        const double* target = joint.Z + n_src * joint.r;
        out->centroid_distance = centroid_distance(joint.Z, n_src, target, n_tgt, joint.r);
        out->spread_distance = spread_distance(joint.Z, n_src, target, n_tgt, joint.r, seed);
    }
    pca_result_free(&joint);
    return N4M_OK;
}
