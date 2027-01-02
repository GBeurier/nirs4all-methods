/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* FAST-MCD concentration, consistency correction, and reweighting. */

#include "min_cov_det.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/common/dense.h"
#include "core/common/distributions.h"
#include "core/common/linalg.h"
#include "core/common/svd.h"

#define N4M_MCD_STARTS 500
#define N4M_MCD_FINALISTS 10

struct n4m_mcd_t {
    n4m_mcd_summary summary;
    double* locations;
    double* scatters;
    double* qr;
    double* tau;
    int64_t* supports;
    int fitted;
};

static void compute_mean(const double* X, const int64_t* idx, int64_t h,
                          int64_t cols, double* mean) {
    for (int64_t j = 0; j < cols; ++j) {
        /* Center the sum on a data point to retain small spreads at large offsets. */
        const double origin = X[idx[0] * cols + j];
        double sum = 0.0;
        for (int64_t t = 1; t < h; ++t) sum += X[idx[t] * cols + j] - origin;
        mean[j] = origin + sum / (double)h;
    }
}

static n4m_status_t compute_cov(const double* X, const int64_t* idx, int64_t h, int64_t cols,
                                int ddof, const double* mean, double* centred, double* cov) {
    for (int64_t t = 0; t < h; ++t) {
        const double* row = X + idx[t] * cols;
        for (int64_t j = 0; j < cols; ++j) centred[t * cols + j] = row[j] - mean[j];
    }
    memset(cov, 0, (size_t)cols * (size_t)cols * sizeof(double));
    const n4m_strided_t left = {centred, 1, cols}, right = {centred, cols, 1};
    const n4m_status_t st = n4m_multiply_add(cols, cols, h, 1.0, left, right, cov, cols,
                                             N4M_UPPER);
    if (st != N4M_OK) return st;
    for (int64_t a = 0; a < cols; ++a) {
        for (int64_t b = a; b < cols; ++b) {
            cov[a * cols + b] /= (double)(h - ddof);
            cov[b * cols + a] = cov[a * cols + b];
        }
    }
    return N4M_OK;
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

/* Squared Mahalanobis distances of `count` rows, at most MCD_BLOCK, from the factor QR of
 * the scatter. The rows advance together through the operations of one row. `work` holds
 * 3 * cols * MCD_BLOCK values. */
enum { MCD_BLOCK = 32 };

static n4m_status_t mahal_sq_rows(const double* const* rows, int64_t count, const double* mean,
                                  const double* qr, const double* tau, int64_t cols,
                                  double* work, double* out) {
    double* diff = work;
    double* y = work + cols * MCD_BLOCK;
    double* sol = y + cols * MCD_BLOCK;
    double sums[MCD_BLOCK];
    for (int64_t j = 0; j < cols; ++j) {
        double* d = diff + j * MCD_BLOCK;
        for (int64_t r = 0; r < MCD_BLOCK; ++r) d[r] = r < count ? rows[r][j] - mean[j] : 0.0;
    }
    memcpy(y, diff, (size_t)cols * MCD_BLOCK * sizeof(double));
    for (int64_t k = 0; k < cols; ++k) {
        if (tau[k] == 0.0) continue;
        double* pivot = y + k * MCD_BLOCK;
        memcpy(sums, pivot, sizeof(sums));
        for (int64_t i = k + 1; i < cols; ++i) {
            const double v = qr[i * cols + k];
            const double* yi = y + i * MCD_BLOCK;
            for (int r = 0; r < MCD_BLOCK; ++r) sums[r] += v * yi[r];
        }
        for (int r = 0; r < MCD_BLOCK; ++r) {
            sums[r] *= tau[k];
            pivot[r] -= sums[r];
        }
        for (int64_t i = k + 1; i < cols; ++i) {
            const double v = qr[i * cols + k];
            double* yi = y + i * MCD_BLOCK;
            for (int r = 0; r < MCD_BLOCK; ++r) yi[r] -= sums[r] * v;
        }
    }
    double largest = 0.0;
    for (int64_t i = 0; i < cols; ++i) largest = fmax(largest, fabs(qr[i * cols + i]));
    for (int64_t i = cols - 1; i >= 0; --i) {
        const double diagonal = qr[i * cols + i];
        if (fabs(diagonal) <= DBL_EPSILON * (double)cols * largest) return N4M_ERR_NUMERICAL_FAILURE;
        memcpy(sums, y + i * MCD_BLOCK, sizeof(sums));
        for (int64_t j = i + 1; j < cols; ++j) {
            const double v = qr[i * cols + j];
            const double* xj = sol + j * MCD_BLOCK;
            for (int r = 0; r < MCD_BLOCK; ++r) sums[r] -= v * xj[r];
        }
        double* xi = sol + i * MCD_BLOCK;
        for (int r = 0; r < MCD_BLOCK; ++r) xi[r] = sums[r] / diagonal;
    }
    memset(sums, 0, sizeof(sums));
    for (int64_t j = 0; j < cols; ++j) {
        const double* d = diff + j * MCD_BLOCK;
        const double* xj = sol + j * MCD_BLOCK;
        for (int r = 0; r < MCD_BLOCK; ++r) sums[r] += d[r] * xj[r];
    }
    memcpy(out, sums, (size_t)count * sizeof(double));
    return N4M_OK;
}

n4m_mcd_options n4m_mcd_defaults(void) {
    return (n4m_mcd_options){
        .input = MCD_PERMUTATIONS, .support_fraction = (double)NAN, .alpha = 0.5,
        .nsamp = N4M_MCD_STARTS, .nmini = 300, .kmini = 5, .reweight_ddof = 1};
}

n4m_mcd_t* n4m_mcd_new(void) {
    return (n4m_mcd_t*)calloc(1, sizeof(n4m_mcd_t));
}

static void clear_mcd(n4m_mcd_t* mcd) {
    free(mcd->locations);
    free(mcd->scatters);
    free(mcd->qr);
    free(mcd->tau);
    free(mcd->supports);
    memset(mcd, 0, sizeof(*mcd));
}

void n4m_mcd_free(n4m_mcd_t* mcd) {
    if (mcd == NULL) return;
    clear_mcd(mcd);
    free(mcd);
}

typedef struct {
    double d;
    int64_t i;
} mcd_pair;

static int compare_distance(const void* a, const void* b) {
    const mcd_pair* left = (const mcd_pair*)a;
    const mcd_pair* right = (const mcd_pair*)b;
    if (left->d != right->d) return left->d < right->d ? -1 : 1;
    return (left->i > right->i) - (left->i < right->i);
}

static int compare_index(const void* a, const void* b) {
    const int64_t left = *(const int64_t*)a;
    const int64_t right = *(const int64_t*)b;
    return (left > right) - (left < right);
}

typedef struct {
    const double* X;
    int64_t rows, cols, h;
    int raw_ddof;
    const n4m_mcd_options* options;
    double *mean, *cov, *qr, *tau, *work, *centred;
    int64_t *indices, *order, *best;
    mcd_pair* distances;
    int singular;
    int64_t best_count;
    double best_det;
} mcd_search;

typedef struct {
    const int64_t* rows; /* NULL for the full input in row order */
    int64_t size;
    int64_t h;
} mcd_domain;

typedef struct {
    int64_t* supports;
    int64_t h;
    int count;
    double determinants[N4M_MCD_FINALISTS];
} mcd_pool;

static n4m_status_t factor_estimate(mcd_search* s, double* det) {
    n4m_status_t st = factor_cov(s->cov, s->cols, s->qr, s->tau, det);
    s->singular = st == N4M_ERR_NUMERICAL_FAILURE;
    if (!s->singular) return st;
    *det = -HUGE_VAL;
    return n4m_symmetric_eigh(s->cov, s->cols, s->tau, s->qr);
}

static n4m_status_t fit_subset(mcd_search* s, int64_t size, int ddof, int centered,
                               double* det) {
    if (centered) memset(s->mean, 0, (size_t)s->cols * sizeof(double));
    else compute_mean(s->X, s->indices, size, s->cols, s->mean);
    const n4m_status_t st = compute_cov(s->X, s->indices, size, s->cols, ddof, s->mean, s->centred,
                                        s->cov);
    if (st != N4M_OK) return st;
    return factor_estimate(s, det);
}

/* Resolve all normal directions when the exact fit has codimension > 1. */
static double orthogonal_distance(const double* row, const double* center, const double* basis,
                                  const double* eigenvalues, int64_t cols) {
    double largest = 0.0;
    for (int64_t j = 0; j < cols; ++j) largest = fmax(largest, eigenvalues[j]);
    const double rank_cutoff = largest * DBL_EPSILON * (double)cols;
    double scale = sqrt(largest);
    for (int64_t j = 0; j < cols; ++j) scale = fmax(scale, fabs(row[j] - center[j]));
    double distance = 0.0;
    for (int64_t k = 0; k < cols; ++k) {
        if (eigenvalues[k] > rank_cutoff) continue;
        double projection = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            projection += (row[j] - center[j]) * basis[j * cols + k];
        }
        distance = hypot(distance, projection);
    }
    return distance <= 64.0 * DBL_EPSILON * (double)cols * scale ? 0.0 : distance;
}

static int64_t row_at(mcd_domain domain, int64_t i) {
    return domain.rows == NULL ? i : domain.rows[i];
}

static n4m_status_t distances_in(mcd_search* s, mcd_domain domain) {
    for (int64_t start = 0; start < domain.size; start += MCD_BLOCK) {
        const int64_t count = domain.size - start < MCD_BLOCK ? domain.size - start : MCD_BLOCK;
        const double* rows[MCD_BLOCK];
        double values[MCD_BLOCK];
        for (int64_t r = 0; r < count; ++r) {
            const int64_t row = row_at(domain, start + r);
            rows[r] = s->X + row * s->cols;
            s->distances[start + r].i = row;
        }
        if (s->singular) {
            for (int64_t r = 0; r < count; ++r)
                values[r] = orthogonal_distance(rows[r], s->mean, s->qr, s->tau, s->cols);
        } else {
            const n4m_status_t st =
                mahal_sq_rows(rows, count, s->mean, s->qr, s->tau, s->cols, s->work, values);
            if (st != N4M_OK) return st;
        }
        for (int64_t r = 0; r < count; ++r) {
            if (!isfinite(values[r])) return N4M_ERR_NUMERICAL_FAILURE;
            s->distances[start + r].d = values[r];
        }
    }
    return N4M_OK;
}

static n4m_status_t concentrate(mcd_search* s, mcd_domain domain, double* det) {
    n4m_status_t st = distances_in(s, domain);
    if (st != N4M_OK) return st;
    qsort(s->distances, (size_t)domain.size, sizeof(*s->distances), compare_distance);
    for (int64_t i = 0; i < domain.h; ++i) s->indices[i] = s->distances[i].i;
    qsort(s->indices, (size_t)domain.h, sizeof(*s->indices), compare_index);
    return fit_subset(s, domain.h, s->raw_ddof, 0, det);
}

static void keep_best(mcd_search* s, int64_t count, double det) {
    if (det >= s->best_det) return;
    s->best_det = det;
    s->best_count = count;
    memcpy(s->best, s->indices, (size_t)count * sizeof(*s->best));
}

static void check_exact_fit(mcd_search* s) {
    if (!s->singular) return;
    int64_t count = 0;
    for (int64_t i = 0; i < s->rows; ++i) {
        if (orthogonal_distance(s->X + i * s->cols, s->mean, s->qr, s->tau, s->cols) == 0.0) {
            s->order[count++] = i;
        }
    }
    if (count < s->h) return;
    s->best_det = -HUGE_VAL;
    s->best_count = count;
    memcpy(s->best, s->order, (size_t)count * sizeof(*s->best));
}

static void keep_finalist(mcd_pool* pool, const int64_t* rows, double det, int unique) {
    int worst = 0;
    const size_t width = (size_t)pool->h;
    for (int i = 0; i < pool->count; ++i) {
        if (unique && memcmp(rows, pool->supports + (size_t)i * width, width * sizeof(*rows)) == 0) return;
        if (pool->determinants[i] > pool->determinants[worst]) worst = i;
    }
    if (pool->count < N4M_MCD_FINALISTS) worst = pool->count++;
    else if (det >= pool->determinants[worst]) return;
    pool->determinants[worst] = det;
    memcpy(pool->supports + (size_t)worst * width, rows, width * sizeof(*rows));
}

static n4m_status_t start_search(mcd_search* s, mcd_domain domain, n4m_draws* draws,
                                 double* det) {
    if (s->options->input == MCD_INITIAL_SUPPORTS) {
        n4m_status_t st = n4m_draws_choice(draws, "mcd.initial_support", domain.size, domain.h,
                                            0, s->indices);
        if (st != N4M_OK) return st;
        qsort(s->indices, (size_t)domain.h, sizeof(*s->indices), compare_index);
        return fit_subset(s, domain.h, s->raw_ddof, 0, det);
    }

    if (s->options->input == MCD_INITIAL_ESTIMATES) {
        const size_t width = (size_t)s->cols;
        n4m_status_t st = n4m_draws_uniform(draws, "mcd.initial_estimate", -DBL_MAX, DBL_MAX,
                                             s->work, width * (width + 1));
        if (st != N4M_OK) return st;
        memcpy(s->mean, s->work, width * sizeof(double));
        memcpy(s->cov, s->work + width, width * width * sizeof(double));
        for (int64_t i = 0; i < s->cols; ++i) {
            for (int64_t j = 0; j < i; ++j) {
                if (s->cov[i * s->cols + j] != s->cov[j * s->cols + i])
                    return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        st = n4m_symmetric_eigh(s->cov, s->cols, s->tau, s->qr);
        if (st != N4M_OK) return st;
        double largest = 0.0;
        for (int64_t i = 0; i < s->cols; ++i) largest = fmax(largest, s->tau[i]);
        for (int64_t i = 0; i < s->cols; ++i) {
            if (s->tau[i] < -DBL_EPSILON * (double)s->cols * largest)
                return N4M_ERR_INVALID_ARGUMENT;
        }
        st = factor_estimate(s, det);
        return st == N4M_OK ? concentrate(s, domain, det) : st;
    }

    n4m_status_t st = n4m_draws_permutation(draws, "mcd.start", domain.size, s->order);
    if (st != N4M_OK) return st;
    for (int64_t i = 0; i < domain.h; ++i) s->indices[i] = row_at(domain, s->order[i]);
    if (s->options->start == 1) {
        qsort(s->indices, (size_t)domain.h, sizeof(*s->indices), compare_index);
        return fit_subset(s, domain.h, s->raw_ddof, 0, det);
    }

    /* Construct H1 from an elemental fit. A singular J is augmented in draw
     * order, up to h, where a singular fit is already a local optimum. */
    for (int64_t size = s->cols + 1; size <= domain.h; ++size) {
        st = fit_subset(s, size, s->raw_ddof, 0, det);
        if (st != N4M_OK) return st;
        if (!s->singular) return concentrate(s, domain, det);
        check_exact_fit(s);
        if (s->best_det == -HUGE_VAL) return N4M_OK;
    }
    qsort(s->indices, (size_t)domain.h, sizeof(*s->indices), compare_index);
    return N4M_OK;
}

static n4m_status_t screen_starts(mcd_search* s, mcd_domain domain, int64_t starts,
                                  n4m_draws* draws, mcd_pool* pool) {
    for (int64_t i = 0; i < starts; ++i) {
        double det;
        n4m_status_t st = start_search(s, domain, draws, &det);
        if (st != N4M_OK) return st;
        for (int step = 0; step < 2 && !s->singular; ++step) {
            st = concentrate(s, domain, &det);
            if (st != N4M_OK) return st;
        }
        check_exact_fit(s);
        if (s->best_det == -HUGE_VAL) return N4M_OK;
        keep_finalist(pool, s->indices, det, s->options->schedule != 1);
    }
    return N4M_OK;
}

static n4m_status_t extend_pool(mcd_search* s, const mcd_pool* source,
                                mcd_domain target, int new_domain, mcd_pool* finalists,
                                int64_t limit) {
    for (int i = 0; i < source->count; ++i) {
        memcpy(s->indices, source->supports + i * source->h,
               (size_t)source->h * sizeof(*s->indices));
        double det;
        n4m_status_t st = fit_subset(s, source->h, s->raw_ddof, 0, &det);
        if (st != N4M_OK) return st;

        /* Crossing a domain boundary requires a new support, even if both
         * support sizes happen to coincide. Singular starts use orthogonal
         * distances for this extension (paper, section 5). */
        if (new_domain) {
            st = concentrate(s, target, &det);
            if (st != N4M_OK) return st;
        }
        if (finalists == NULL) keep_best(s, target.h, det);
        for (int64_t step = 0; step < limit && !s->singular; ++step) {
            const double previous = det;
            st = concentrate(s, target, &det);
            if (st != N4M_OK) return st;
            if (finalists == NULL) {
                keep_best(s, target.h, det);
                if (det >= previous) break;
            } else if (s->options->schedule == 1 && det >= previous) {
                break;
            }
        }
        check_exact_fit(s);
        if (s->best_det == -HUGE_VAL) return N4M_OK;
        if (finalists != NULL) keep_finalist(finalists, s->indices, det, s->options->schedule != 1);
    }
    return N4M_OK;
}

static int64_t scaled_support(const mcd_search* s, int64_t size) {
    const int64_t h = (int64_t)floorl((long double)size * s->h / s->rows);
    return h > s->cols ? h : s->cols + 1;
}

/* DetMCD with explicit initHsets compares every converged start. There
 * is no two-step screening or ten-candidate cutoff on this route. */
static n4m_status_t refine_all(mcd_search* s, n4m_draws* draws, mcd_domain full,
                                int64_t starts, int64_t limit) {
    if (s->options->input != MCD_INITIAL_SUPPORTS) return N4M_ERR_INVALID_ARGUMENT;
    for (int64_t trial = 0; trial < starts; ++trial) {
        double det;
        n4m_status_t st = start_search(s, full, draws, &det);
        if (st != N4M_OK) return st;
        for (int64_t step = 1; step < limit && !s->singular; ++step) {
            memcpy(s->order, s->indices, (size_t)s->h * sizeof(int64_t));
            st = concentrate(s, full, &det);
            if (st != N4M_OK) return st;
            if (memcmp(s->order, s->indices, (size_t)s->h * sizeof(int64_t)) == 0) break;
        }
        if (s->singular) return N4M_ERR_NUMERICAL_FAILURE;
        keep_best(s, s->h, det);
    }
    return N4M_OK;
}

/* MinCovDet draws the merge permutation after screening the disjoint
 * partitions. Retain the ten h-subsets per partition until that draw. */
static n4m_status_t partition_500(mcd_search* s, n4m_draws* draws, int64_t limit) {
    const int64_t blocks = s->rows / 300;
    const int64_t size = s->rows / blocks;
    const double fraction = (double)s->h / (double)s->rows;
    const int64_t h = (int64_t)ceil((double)size * fraction);
    const int64_t total = s->rows < 1500 ? s->rows : 1500;
    int64_t* order = malloc((size_t)s->rows * sizeof(*order));
    const mcd_domain merged = {order, total, total == s->rows ? s->h :
                                            (int64_t)ceil((double)total * fraction)};
    if (h <= s->cols || merged.h <= s->cols) {
        free(order);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const size_t stride = N4M_MCD_FINALISTS * (size_t)h;
    int64_t* sets = malloc((size_t)blocks * stride * sizeof(*sets));
    mcd_pool pool = {malloc(N4M_MCD_FINALISTS * (size_t)merged.h * sizeof(int64_t)),
                     merged.h, 0, {0}};
    n4m_status_t st = N4M_ERR_OUT_OF_MEMORY;
    if (order && sets && pool.supports) {
        st = n4m_draws_permutation(draws, "mcd.partition", s->rows, order);
        const int64_t trials = 500 / blocks < 10 ? 10 : 500 / blocks;
        for (int64_t i = 0; i < blocks && st == N4M_OK; ++i) {
            const mcd_domain block = {order + i * size, size, h};
            mcd_pool local = {sets + (size_t)i * stride, h, 0, {0}};
            st = screen_starts(s, block, trials, draws, &local);
            if (st == N4M_OK && local.count != N4M_MCD_FINALISTS)
                st = N4M_ERR_NUMERICAL_FAILURE;
        }
        if (st == N4M_OK)
            st = n4m_draws_permutation(draws, "mcd.merge", s->rows, order);
        for (int64_t i = 0; i < blocks && st == N4M_OK; ++i) {
            const mcd_pool local = {sets + (size_t)i * stride, h, N4M_MCD_FINALISTS, {0}};
            st = extend_pool(s, &local, merged, 1, total == s->rows ? NULL : &pool, limit);
        }
        if (st == N4M_OK && total < s->rows) {
            const mcd_domain full = {NULL, s->rows, s->h};
            st = extend_pool(s, &pool, full, 1, NULL, limit);
        }
    }
    free(order);
    free(sets);
    free(pool.supports);
    return st;
}

static n4m_status_t search_multivariate(mcd_search* s, n4m_draws* draws, int64_t starts,
                                       int64_t limit) {
    const mcd_domain full = {NULL, s->rows, s->h};
    if (s->options->schedule == 2) return refine_all(s, draws, full, starts, limit);
    if (s->options->schedule == 1 && s->rows > 500 && s->options->input == MCD_PERMUTATIONS)
        return partition_500(s, draws, limit);
    int64_t blocks = 1, merged_size = s->rows;
    const int64_t nmini = s->options->nmini, kmini = s->options->kmini;
    if (s->options->input == MCD_PERMUTATIONS && (s->rows - 1) / nmini >= 2 &&
        nmini > s->cols) {
        blocks = (s->rows - 1) / nmini;
        if (s->rows / nmini >= kmini) blocks = kmini;
        if (blocks > starts) blocks = starts;
        if (s->rows / nmini >= blocks) merged_size = blocks * nmini;
        if (s->rows / nmini < kmini) merged_size = s->rows;
    }
    if (blocks == 1) {
        mcd_pool pool = {malloc(N4M_MCD_FINALISTS * (size_t)s->h * sizeof(int64_t)), s->h,
                         0, {0}};
        if (!pool.supports) return N4M_ERR_OUT_OF_MEMORY;
        n4m_status_t st = screen_starts(s, full, starts, draws, &pool);
        if (st == N4M_OK && s->best_det != -HUGE_VAL)
            st = extend_pool(s, &pool, full, s->options->schedule == 1, NULL, limit);
        free(pool.supports);
        return st;
    }

    int64_t* partition = malloc((size_t)s->rows * sizeof(*partition));
    const mcd_domain merged = {partition, merged_size, scaled_support(s, merged_size)};
    mcd_pool pool = {malloc(N4M_MCD_FINALISTS * (size_t)merged.h * sizeof(int64_t)), merged.h,
                     0, {0}};
    const int64_t largest_block = merged_size / blocks + (merged_size % blocks != 0);
    int64_t* local_sets = malloc(N4M_MCD_FINALISTS * (size_t)scaled_support(s, largest_block) *
                                  sizeof(*local_sets));
    n4m_status_t st = N4M_ERR_OUT_OF_MEMORY;
    if (partition && pool.supports && local_sets) {
        st = n4m_draws_permutation(draws, "mcd.partition", s->rows, partition);
        int64_t offset = 0;
        for (int64_t b = 0; b < blocks && st == N4M_OK && s->best_det != -HUGE_VAL; ++b) {
            const int64_t size = merged_size / blocks + (b < merged_size % blocks);
            const mcd_domain block = {partition + offset, size, scaled_support(s, size)};
            mcd_pool local = {local_sets, block.h, 0, {0}};
            const int64_t trials = starts / blocks + (b < starts % blocks);
            st = screen_starts(s, block, trials, draws, &local);
            /* The first concentration into the merged domain is C-step one. */
            if (st == N4M_OK && s->best_det != -HUGE_VAL)
                st = extend_pool(s, &local, merged, 1, &pool, 1);
            offset += size;
        }
        if (st == N4M_OK && s->best_det != -HUGE_VAL)
            st = extend_pool(s, &pool, full, merged_size != s->rows, NULL, limit);
    }
    free(partition);
    free(pool.supports);
    free(local_sets);
    return st;
}

typedef struct {
    long double mean;
    long double sum_sq;
} window_moments;

static void add_value(window_moments* moments, long double value, int64_t count) {
    const long double delta = value - moments->mean;
    moments->mean += delta / count;
    moments->sum_sq += delta * (value - moments->mean);
}

/* The minimum-variance subset is a contiguous window in sorted order.
 * Split sorted rows into h-row blocks and combine suffix and prefix moments
 * as a window crosses a boundary. This takes linear time after sorting and
 * avoids cancellation when an extreme point leaves the window. */
static n4m_status_t search_univariate(mcd_search* s) {
    for (int64_t i = 0; i < s->rows; ++i) s->distances[i] = (mcd_pair){s->X[i], i};
    qsort(s->distances, (size_t)s->rows, sizeof(*s->distances), compare_distance);

    window_moments* suffix = malloc((size_t)s->h * sizeof(*suffix));
    if (suffix == NULL) return N4M_ERR_OUT_OF_MEMORY;
    int64_t best = 0;
    long double minimum = HUGE_VALL;
    for (int64_t block = 0; block <= s->rows - s->h && minimum != 0; block += s->h) {
        const long double origin = (long double)s->distances[block + s->h - 1].d;
        window_moments left = {0, 0}, right = {0, 0};
        for (int64_t j = s->h - 1; j >= 0; --j) {
            add_value(&left, (long double)s->distances[block + j].d - origin, s->h - j);
            suffix[j] = left;
        }
        for (int64_t j = 0; j < s->h && block + j <= s->rows - s->h; ++j) {
            if (j != 0) {
                add_value(&right, (long double)s->distances[block + s->h + j - 1].d - origin, j);
            }
            const long double delta = right.mean - suffix[j].mean;
            const long double sum_sq = suffix[j].sum_sq + right.sum_sq +
                (delta * delta) * ((long double)j * (s->h - j) / s->h);
            if (sum_sq < minimum) {
                minimum = sum_sq;
                best = block + j;
            }
        }
    }
    free(suffix);
    s->best_count = s->h;
    for (int64_t i = 0; i < s->h; ++i) s->best[i] = s->distances[best + i].i;
    qsort(s->best, (size_t)s->h, sizeof(*s->best), compare_index);
    return N4M_OK;
}

/* Empirical small-sample coefficients and simulation results used by
 * robustbase 0.99-7 (.MCDcnp2, .MCDcnp2.rew and MCDcnp2s). The power-law
 * approximation and interpolation are from Pison et al. (2002). */
static double small_sample_factor(int64_t p, int64_t n, double alpha, int reweighted) {
    static const double simulated[2][9][7] = {
        {{1, 3.075819},
         {3.153420, 1.799889, 2.258497},
         {2.127770, 2.718898, 1.993509, 2.220433, 1.820585},
         {2.950549, 2.145387, 2.382224, 1.927077, 2.032489, 1.837100},
         {2.229573, 2.494447, 2.016117, 2.190061, 1.877996, 1.978964, 1.767284},
         {2.580264, 2.109121, 2.240741, 1.944719, 2.043397, 1.821808, 1.897250},
         {2.165233, 2.320281, 2.007836, 2.086471, 1.884052, 1.950563, 1.769260},
         {2.340443, 2.048262, 2.161097, 1.926082, 1.995422},
         {2.093386, 2.185793, 1.948989}},
        {{1, 0.984724},
         {2.216302, 1.418526, 1.635601},
         {1.735110, 2.066810, 1.545905, 1.659655, 1.456835},
         {2.388892, 1.847626, 1.969980, 1.630723, 1.701272, 1.521008},
         {1.968153, 2.168931, 1.784373, 1.894409, 1.667912, 1.693007, 1.545176},
         {2.275891, 1.866587, 2.014249, 1.750567, 1.829363, 1.650019, 1.689043},
         {1.957710, 2.074066, 1.847385, 1.905408, 1.713930, 1.768425, 1.639080},
         {2.164121, 1.871024, 1.979485, 1.782417, 1.844890},
         {1.938822, 2.050409, 1.834863}}};
    const int64_t first = p == 1 ? 1 : 2 * p;
    if (alpha == 0.5 && p <= 9 && n >= first && n - first < 7) {
        const double factor = simulated[reweighted][p - 1][n - first];
        if (factor != 0.0) return factor;
    }

    /* Each row gives log amplitude and exponent for p=1,2. For p>2,
     * the two fitted amplitudes correspond to n=2p² and n=3p². */
    static const double low_dim[2][2][2][2] = {
        {{{0.262024211897096, 0.604756680630497}, {0.673292623522027, 0.691365864961895}},
         {{-0.351584646688712, 1.01646567502486}, {0.446537815635445, 1.06690782995919}}},
        {{{1.11098143415027, 1.5182890270453}, {3.11101712909049, 1.91401056721863}},
         {{-0.66046776772861, 0.88939595831888}, {0.79473550581058, 1.10081930350091}}}};
    static const double high_dim[2][2][2][2] = {
        {{{1.42764571687802, 1.26263336932151}, {1.06141115981725, 1.28907991440387}},
         {{0.455179464070565, 1.11192541278794}, {0.294241208320834, 1.09649329149811}}},
        {{{1.02842572724793, 1.67659883081926}, {0.26800273450853, 1.35968562893582}},
         {{0.544482443573914, 1.25994483222292}, {0.343791072183285, 1.25159004257133}}}};
    double bias[2];
    for (int i = 0; i < 2; ++i) {
        double log_amplitude, exponent;
        if (p <= 2) {
            log_amplitude = low_dim[reweighted][i][p - 1][0];
            exponent = low_dim[reweighted][i][p - 1][1];
        } else {
            const double (*parameters)[2] = high_dim[reweighted][i];
            const double log_p = log((double)p);
            const double y2 = log(parameters[0][0]) - parameters[0][1] * log_p;
            const double y3 = log(parameters[1][0]) - parameters[1][1] * log_p;
            exponent = (y2 - y3) / log(1.5);
            log_amplitude = y2 + exponent * (log(2.0) + 2.0 * log_p);
        }
        bias[i] = 1.0 - exp(log_amplitude - exponent * log((double)n));
    }
    const double b = alpha <= 0.875
        ? bias[0] + (bias[1] - bias[0]) * ((alpha - 0.5) / 0.375)
        : bias[1] + (1.0 - bias[1]) * ((alpha - 0.875) / 0.125);
    return 1.0 / b;
}

static double normal_factor(double df, double fraction) {
    if (fraction == 1.0) return 1.0;
    const int upper = fraction > 0.5;
    const double quantile = n4m_chi2_quantile_c(upper ? 1.0 - fraction : fraction, df, upper);
    return fraction / n4m_chi2_cdf_c(quantile, df + 2.0);
}

static int zero_scatter_column(const double* cov, int64_t cols) {
    for (int64_t j = 0; j < cols; ++j) {
        if (cov[j * cols + j] == 0.0) return 1;
    }
    return 0;
}

static n4m_status_t finish_estimate(mcd_search* s, n4m_mcd_t* mcd) {
    n4m_mcd_summary* result = &mcd->summary;
    const n4m_mcd_options* o = s->options;
    const int conditional_refit = o->reweight_consistency == 2;
    const double df = (double)s->cols;
    const size_t width = (size_t)s->cols;
    const size_t square = width * width;
    double det;

    memcpy(s->indices, s->best, (size_t)s->best_count * sizeof(*s->indices));
    n4m_status_t st = fit_subset(s, s->best_count, s->raw_ddof, o->assume_centered, &det);
    if (st != N4M_OK) return st;
    if (s->singular && o->exact_fit_support == 0 && s->best_count == s->h && s->h < s->rows) {
        check_exact_fit(s);
        memcpy(s->indices, s->best, (size_t)s->best_count * sizeof(*s->indices));
        st = fit_subset(s, s->best_count, s->raw_ddof, 0, &det);
        if (st != N4M_OK) return st;
    }

    result->raw_count = s->best_count;
    memcpy(mcd->supports, s->indices, (size_t)result->raw_count * sizeof(*s->indices));
    memcpy(mcd->locations, s->mean, width * sizeof(double));
    memcpy(mcd->scatters, s->cov, square * sizeof(double));
    for (int i = 0; i < 4; ++i) result->factors[i] = 1.0;
    int64_t count = result->raw_count;
    if (!s->singular && (o->correct_trivial_fits || (s->h != s->rows && s->cols != 1))) {
        const mcd_domain full = {NULL, s->rows, s->h};
        st = distances_in(s, full);
        if (st != N4M_OK) return st;
        qsort(s->distances, (size_t)s->rows, sizeof(*s->distances), compare_distance);
        if (o->raw_consistency == 0) {
            const double median = 0.5 * (s->distances[s->rows / 2].d +
                                         s->distances[(s->rows - 1) / 2].d);
            result->factors[0] = median / n4m_chi2_quantile_c(0.5, df, 0);
        } else {
            result->factors[0] = normal_factor(df, (double)s->h / (double)s->rows);
            if (o->finite_sample_correction && s->h < s->rows)
                result->factors[1] = small_sample_factor(s->cols, s->rows, o->alpha, 0);
        }
        const double correction = result->factors[0] * result->factors[1];
        if (!(correction > 0.0) || !isfinite(correction)) return N4M_ERR_NUMERICAL_FAILURE;
        const double cutoff = n4m_chi2_quantile_c(0.025, df, 1);
        count = 0;
        for (int64_t i = 0; i < s->rows; ++i) {
            const double d = s->distances[i].d / correction;
            if (d < cutoff || (o->cutoff == 0 && d == cutoff)) s->indices[count++] = s->distances[i].i;
        }
        const int ddof = o->reweight_ddof;
        if (count <= ddof) return N4M_ERR_NUMERICAL_FAILURE;
        qsort(s->indices, (size_t)count, sizeof(*s->indices), compare_index);
        st = fit_subset(s, count, ddof, o->assume_centered, &det);
        if (st != N4M_OK) return st;
        if (o->reweight_consistency == 1 ||
            (conditional_refit && count != s->rows && !zero_scatter_column(s->cov, s->cols))) {
            const double fraction = conditional_refit && s->h == s->rows
                ? (double)count / (double)s->rows : 0.975;
            result->factors[2] = normal_factor(df, fraction);
            if (o->finite_sample_correction && s->h < s->rows)
                result->factors[3] = small_sample_factor(s->cols, s->rows, o->alpha, 1);
            const double scale = result->factors[2] * result->factors[3];
            if (!(scale > 0.0) || !isfinite(scale)) return N4M_ERR_NUMERICAL_FAILURE;
            for (size_t i = 0; i < square; ++i) s->cov[i] *= scale;
            st = factor_estimate(s, &det);
            if (st != N4M_OK) return st;
        }
    }

    result->reweight_count = count;
    result->exact_fit = s->singular;
    memcpy(mcd->supports + s->rows, s->indices, (size_t)count * sizeof(*s->indices));
    return N4M_OK;
}

static int64_t support_size(int64_t rows, int64_t cols, const n4m_mcd_options* o) {
    const int64_t half = rows - (rows - cols) / 2; /* floor((n+p+1)/2) */
    if (o->h != 0) return o->h;
    if (!isnan(o->support_fraction)) return (int64_t)(o->support_fraction * (double)rows);
    if (o->h_rounding == 1) return half + ((rows - cols) % 2 == 0);
    return (int64_t)floor((double)(half - (rows - half)) +
                          2.0 * (double)(rows - half) * o->alpha);
}

n4m_status_t n4m_mcd_fit(n4m_mcd_t* mcd, const double* X, int64_t rows, int64_t cols,
                         const n4m_mcd_options* o, n4m_draws* draws) {
    if (mcd == NULL || X == NULL || o == NULL || draws == NULL) return N4M_ERR_NULL_POINTER;
    if (cols < 1 || rows <= cols || o->nmini < 2 || o->kmini < 1 || o->nsamp < 1 ||
        o->max_c_steps < 0 || o->alpha < 0.5 || !(o->alpha <= 1.0) ||
        (!isnan(o->support_fraction) && !(o->support_fraction > 0 && o->support_fraction <= 1)) ||
        (o->h_rounding == 1 && o->alpha != 0.5) ||
        (o->schedule == 2 && o->input != MCD_INITIAL_SUPPORTS) ||
        (o->input != MCD_PERMUTATIONS && !n4m_draws_is_external(draws)))
        return N4M_ERR_INVALID_ARGUMENT;
    const int64_t h = support_size(rows, cols, o);
    if (h <= cols || h > rows) return N4M_ERR_INVALID_ARGUMENT;
    if ((uint64_t)rows > SIZE_MAX / (N4M_MCD_FINALISTS * sizeof(int64_t)) ||
        (uint64_t)rows > SIZE_MAX / sizeof(double) / (uint64_t)cols ||
        (uint64_t)cols > SIZE_MAX / (2 * sizeof(double)) / (uint64_t)cols)
        return N4M_ERR_INVALID_ARGUMENT;

    const size_t n = (size_t)rows, p = (size_t)cols, pp = p * p;
    for (size_t i = 0; i < n * p; ++i) {
        if (!isfinite(X[i])) return N4M_ERR_INVALID_ARGUMENT;
    }
    clear_mcd(mcd);
    mcd->locations = malloc(2 * p * sizeof(double));
    mcd->scatters = malloc(2 * pp * sizeof(double));
    mcd->qr = malloc(pp * sizeof(double));
    mcd->tau = malloc(p * sizeof(double));
    mcd->supports = malloc(2 * n * sizeof(int64_t));
    if (!mcd->locations || !mcd->scatters || !mcd->qr || !mcd->tau || !mcd->supports) {
        clear_mcd(mcd);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    mcd->summary = (n4m_mcd_summary){rows, cols, 0, 0, mcd->supports, mcd->supports + n,
                                     mcd->locations, mcd->scatters, mcd->locations + p,
                                     mcd->scatters + pp, {0}, 0};
    mcd_search s = {
        X, rows, cols, h, o->raw_ddof, o,
        mcd->locations + p, mcd->scatters + pp, mcd->qr, mcd->tau,
        malloc((p * (p + 1) + 3 * p * MCD_BLOCK) * sizeof(double)), malloc(n * p * sizeof(double)),
        malloc(n * sizeof(int64_t)), malloc(n * sizeof(int64_t)), malloc(n * sizeof(int64_t)),
        malloc(n * sizeof(mcd_pair)), 0, 0, HUGE_VAL};
    n4m_status_t st = N4M_ERR_OUT_OF_MEMORY;
    if (s.work && s.centred && s.indices && s.order && s.best && s.distances) {
        st = N4M_OK;
        if (o->input == MCD_RAW_SUPPORT) {
            st = n4m_draws_choice(draws, "mcd.raw_support", rows, h, 0, s.best);
            s.best_count = h;
            if (st == N4M_OK) qsort(s.best, (size_t)h, sizeof(*s.best), compare_index);
        } else if (h == rows) {
            s.best_count = h;
            for (int64_t i = 0; i < h; ++i) s.best[i] = i;
        } else if (cols == 1 && o->input == MCD_PERMUTATIONS) {
            st = search_univariate(&s);
        } else {
            const int64_t starts = o->input == MCD_PERMUTATIONS
                ? o->nsamp : n4m_draws_record_count(draws);
            const int64_t limit = o->max_c_steps != 0 ? o->max_c_steps : INT64_MAX;
            if (starts == 0) st = N4M_ERR_INVALID_ARGUMENT;
            else st = search_multivariate(&s, draws, starts, limit);
        }
        if (st == N4M_OK) {
            st = s.best_count != 0 ? finish_estimate(&s, mcd) : N4M_ERR_NUMERICAL_FAILURE;
        }
    }
    free(s.work);
    free(s.centred);
    free(s.indices);
    free(s.order);
    free(s.best);
    free(s.distances);
    if (st == N4M_OK) mcd->fitted = 1;
    else clear_mcd(mcd);
    return st;
}

n4m_status_t n4m_mcd_mahalanobis_sq(const n4m_mcd_t* mcd, const double* X, int64_t rows,
                                    int64_t cols, double* mahal_sq) {
    if (mcd == NULL || mahal_sq == NULL) return N4M_ERR_NULL_POINTER;
    if (rows < 0 || cols < 0) return N4M_ERR_INVALID_ARGUMENT;
    if (rows == 0) return N4M_OK;
    if (X == NULL) return N4M_ERR_NULL_POINTER;
    if (!mcd->fitted) return N4M_ERR_NOT_FITTED;
    if (cols != mcd->summary.cols) return N4M_ERR_SHAPE_MISMATCH;
    double* work = malloc(3 * (size_t)cols * MCD_BLOCK * sizeof(double));
    if (work == NULL) return N4M_ERR_OUT_OF_MEMORY;
    n4m_status_t st = N4M_OK;
    for (int64_t start = 0; !mcd->summary.exact_fit && start < rows && st == N4M_OK;
         start += MCD_BLOCK) {
        const int64_t count = rows - start < MCD_BLOCK ? rows - start : MCD_BLOCK;
        const double* block[MCD_BLOCK];
        for (int64_t r = 0; r < count; ++r) block[r] = X + (start + r) * cols;
        st = mahal_sq_rows(block, count, mcd->summary.location, mcd->qr, mcd->tau, cols, work,
                           mahal_sq + start);
    }
    for (int64_t i = 0; mcd->summary.exact_fit && i < rows; ++i) {
        const double* row = X + i * cols;
        int finite = 1;
        for (int64_t j = 0; j < cols; ++j) finite &= isfinite(row[j]) != 0;
        if (!finite) {
            mahal_sq[i] = (double)NAN;
            continue;
        }
        const double d = orthogonal_distance(row, mcd->summary.location, mcd->qr, mcd->tau, cols);
        mahal_sq[i] = d == 0.0 ? 0.0 : HUGE_VAL;
    }
    free(work);
    return st;
}

const n4m_mcd_summary* n4m_mcd_get_summary(const n4m_mcd_t* mcd) {
    return mcd != NULL && mcd->fitted ? &mcd->summary : NULL;
}

/* Keep the actual scoring factors. For an exact fit these are the eigenbasis
 * and eigenvalues of the scatter. Search supports are fit diagnostics only. */
void n4m_mcd_save(const n4m_mcd_t* mcd, n4m_state_writer_t* w) {
    const int64_t p = mcd->summary.cols;
    n4m_state_write_i64(w, mcd->summary.exact_fit);
    n4m_state_write_f64_array(w, mcd->summary.location, p);
    n4m_state_write_f64_array(w, mcd->qr, p * p);
    n4m_state_write_f64_array(w, mcd->tau, p);
}

n4m_status_t n4m_mcd_load(n4m_mcd_t* mcd, n4m_state_reader_t* r, int64_t cols) {
    int64_t exact;
    if (!n4m_state_read_i64(r, &exact) || (exact != 0 && exact != 1))
        return N4M_ERR_CORRUPT_BUFFER;
    n4m_status_t st = n4m_state_read_finite_array_new(r, cols, &mcd->locations);
    if (st == N4M_OK)
        st = n4m_state_read_finite_array_new(r, cols * cols, &mcd->qr);
    if (st == N4M_OK)
        st = n4m_state_read_finite_array_new(r, cols, &mcd->tau);
    if (st != N4M_OK)
        return st;
    mcd->summary.cols = cols;
    mcd->summary.location = mcd->locations;
    mcd->summary.exact_fit = (int)exact;
    mcd->fitted = 1;
    return N4M_OK;
}
