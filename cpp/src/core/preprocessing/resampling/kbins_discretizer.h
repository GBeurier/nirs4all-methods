/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for IntegerKBinsDiscretizer (sklearn KBinsDiscretizer
 * with integer-labelled output). The public C ABI lives in n4m.h and is
 * implemented in c_api/c_api_resampling.cpp.
 *
 * Reference: nirs4all.operators.transforms.targets.IntegerKBinsDiscretizer
 *            (which wraps sklearn.preprocessing.KBinsDiscretizer
 *             with `encode='ordinal'`).
 *
 * fit(X):  per column j, compute `bin_edges_[j]` of length n_bins + 1:
 *   strategy = uniform :  edges = linspace(col.min(), col.max(), n_bins + 1)
 *   strategy = quantile:  edges = percentile(col, linspace(0, 100, n_bins + 1))
 *                                using linear interpolation
 * After computing, sklearn drops bins whose width is <= 1e-8 (per column).
 *
 * transform(X):  per column j,
 *   out[:, j] = searchsorted(bin_edges_[j][1:-1], X[:, j], side='right')
 *   (clipped naturally to [0, n_bins_[j] - 1] since side='right' on inner
 *    edges produces exactly that range).
 *
 * Output dtype is int32 (nirs4all casts the float result back to int32).
 *
 * Strategy codes:
 *   0 — uniform
 *   1 — quantile
 */
#ifndef N4M_CORE_PP_RESAMPLING_KBINS_DISCRETIZER_H
#define N4M_CORE_PP_RESAMPLING_KBINS_DISCRETIZER_H

#include "n4m/n4m.h"
#include "core/estimator/state_io.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_kbins_disc_state_t n4m_pp_kbins_disc_state_t;

/* Allocate an IntegerKBinsDiscretizer state. `n_bins >= 2`. `strategy`:
 *   0 — uniform
 *   1 — quantile  */
n4m_pp_kbins_disc_state_t* n4m_pp_kbins_disc_state_new(int32_t n_bins,
                                                        int32_t strategy);

void n4m_pp_kbins_disc_state_free(n4m_pp_kbins_disc_state_t* state);

const double* n4m_pp_kbins_disc_edges(const n4m_pp_kbins_disc_state_t* state,
                                      int64_t column, int32_t* length);

int n4m_pp_kbins_disc_state_is_fitted(const n4m_pp_kbins_disc_state_t* state);

/* Fit edges from the training matrix (rows x cols). The state stores
 * `bin_edges_[j]` per column. NaN and infinite values give
 * N4M_ERR_INVALID_ARGUMENT and keep the prior fit. */
n4m_status_t n4m_pp_kbins_disc_state_fit(n4m_pp_kbins_disc_state_t* state,
                                          const double* X,
                                          int64_t rows, int64_t cols);

/* Apply per-column digitization. Output is row-major int32, same shape as
 * input (rows x cols). NaN gives N4M_ERR_INVALID_ARGUMENT. */
n4m_status_t n4m_pp_kbins_disc_state_apply(
    const n4m_pp_kbins_disc_state_t* state,
    const double* X,
    int64_t rows, int64_t cols,
    int32_t* out);

/* Fitted-state serialization (core/estimator/state_io.h): the per-column
 * bin edges (ragged, after the width dedup). */
n4m_status_t n4m_pp_kbins_disc_state_save(const n4m_pp_kbins_disc_state_t* state,
                                          n4m_state_writer_t* w);
n4m_status_t n4m_pp_kbins_disc_state_load(n4m_pp_kbins_disc_state_t* state,
                                          n4m_state_reader_t* r, int64_t n_features);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_PP_RESAMPLING_KBINS_DISCRETIZER_H */
