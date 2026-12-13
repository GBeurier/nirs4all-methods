/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Local Outlier Factor — vendored minimal implementation.
 *
 * Per Breunig, Kriegel, Ng & Sander (2000). For each training sample i
 * with k-nearest-neighbour set N_k(i):
 *
 *   k-distance(i)        = distance to its k-th nearest neighbour.
 *   reach-distance(i,j)  = max(k-distance(j), dist(i, j)).
 *   lrd_i                = 1 / mean_{j in N_k(i)} reach-distance(i, j).
 *   LOF_i                = mean_{j in N_k(i)} lrd_j / lrd_i.
 *
 * For prediction on new points we use the sklearn ``novelty=True`` mode
 * with the training-set neighbourhood; scoring is the same formula with
 * ``i`` now coming from ``X_test`` and ``N_k(i)`` selected from the
 * training matrix.
 *
 * For NIRS-typical n (<= a few thousand) we use a brute-force k-NN: O(n^2 d)
 * to fit, O(m * n * d) to score. A kd-tree is deferred to Phase 22+.
 *
 * Pure C, INTERNAL. Deterministic given fixed k and a stable tie-break
 * (we use sample index on equal distance).
 */
#ifndef N4M_CORE_FILTERS_VENDORED_LOF_H
#define N4M_CORE_FILTERS_VENDORED_LOF_H

#include <stdint.h>

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_lof_t n4m_lof_t;

n4m_lof_t* n4m_lof_new(void);
void       n4m_lof_free(n4m_lof_t* lof);

/* Fit on training matrix ``X`` (rows, cols). ``k`` is the neighbourhood size
 * (sklearn default min(20, rows - 1)). */
n4m_status_t n4m_lof_fit(n4m_lof_t* lof,
                          const double* X, int64_t rows, int64_t cols,
                          int k);

/* Stock dbscan profile: training neighborhoods include every k-distance tie. */
n4m_status_t n4m_lof_fit_dbscan(n4m_lof_t* lof, const double* X,
                               int64_t rows, int64_t cols, int k);

/* Score samples in ``X_new`` against the training neighbourhood, writing
 * LOF_i to ``scores[rows_new]``. Higher = more anomalous (LOF > 1 means a
 * sample is in a region less dense than its neighbours'). */
n4m_status_t n4m_lof_score(const n4m_lof_t* lof,
                            const double* X_new, int64_t rows_new,
                            int64_t cols,
                            double* scores);

/* Training LOF excludes self, using the fitted neighbourhood. Internal only. */
n4m_status_t n4m_lof_training_scores(const n4m_lof_t* lof, double* scores);

/* Full training matrix in fitted row order selects transductive scoring. */
int n4m_lof_matches_training(const n4m_lof_t* lof, const double* X, int64_t rows, int64_t cols);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_FILTERS_VENDORED_LOF_H */
