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
 * New points are scored with the same formula, ``i`` now coming from
 * ``X_test`` and ``N_k(i)`` selected from the training matrix (scikit-learn's
 * ``novelty=True`` mode for the fixed-k neighbourhood).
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

#include "core/estimator/state_io.h"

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
                          int k, double density_offset);

/* Paper neighbourhoods (Breunig et al. 2000): every neighbour at or within the
 * k-distance. With zero offset an infinite density over an infinite
 * density gives LOF 1. Training rows exclude themselves; queries scored by
 * n4m_lof_score use the same neighbourhood rule against the training rows. */
n4m_status_t n4m_lof_fit_with_ties(n4m_lof_t* lof, const double* X,
                                  int64_t rows, int64_t cols, int k, double density_offset);

/* Score samples in ``X_new`` against the training neighbourhood, writing
 * LOF_i to ``scores[rows_new]``. Higher = more anomalous (LOF > 1 means a
 * sample is in a region less dense than its neighbours'). The neighbourhood and
 * density offset are those used during fitting. */
n4m_status_t n4m_lof_score(const n4m_lof_t* lof,
                            const double* X_new, int64_t rows_new,
                            int64_t cols,
                            double* scores);

/* Training LOF excludes self, using the fitted neighbourhood. Internal only. */
n4m_status_t n4m_lof_training_scores(const n4m_lof_t* lof, double* scores);

/* Full training matrix in fitted row order selects transductive scoring. */
int n4m_lof_matches_training(const n4m_lof_t* lof, const double* X, int64_t rows, int64_t cols);

void n4m_lof_save(const n4m_lof_t* lof, n4m_state_writer_t* w);
n4m_status_t n4m_lof_load(n4m_lof_t* lof, n4m_state_reader_t* r, int64_t rows, int64_t cols,
                         int neighbors, int ties, double offset);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_FILTERS_VENDORED_LOF_H */
