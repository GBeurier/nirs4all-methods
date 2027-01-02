/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* FAST-MCD (Rousseeuw and Van Driessen, 1999), internal. */
#ifndef N4M_CORE_FILTERS_VENDORED_MIN_COV_DET_H
#define N4M_CORE_FILTERS_VENDORED_MIN_COV_DET_H

#include <stdint.h>

#include "core/estimator/state_io.h"

#include "core/common/draws.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_mcd_t n4m_mcd_t;

typedef enum {
    MCD_PERMUTATIONS,
    MCD_INITIAL_SUPPORTS,
    MCD_RAW_SUPPORT,
    MCD_INITIAL_ESTIMATES
} n4m_mcd_input;

typedef struct {
    int start; /* elemental, random_subset */
    int h_rounding; /* floor, ceiling */
    int raw_ddof;
    int exact_fit_support; /* subspace, subset */
    int correct_trivial_fits;
    int raw_consistency; /* median, normal */
    int cutoff; /* inclusive, strict */
    int reweight_ddof;
    int reweight_consistency; /* none, normal, normal_if_trimmed */
    n4m_mcd_input input;
    int64_t h;                 /* 0: derive from rounding and alpha */
    double support_fraction;   /* NaN: derive from rounding and alpha */
    double alpha;              /* defaults to 0.5 */
    int64_t nsamp;             /* permutation starts */
    int64_t max_c_steps;       /* 0: to convergence */
    int64_t nmini;
    int64_t kmini;
    int assume_centered;
    int finite_sample_correction;
    int schedule; /* paper, partition_500, refine_all */
} n4m_mcd_options;

typedef struct {
    int64_t rows;
    int64_t cols;
    int64_t raw_count;
    int64_t reweight_count;
    const int64_t* raw_support;
    const int64_t* reweight_support;
    const double* raw_location;
    const double* raw_scatter; /* uncorrected */
    const double* location;
    const double* scatter;
    double factors[4];        /* raw consistency, raw finite sample, then reweighted pair */
    int exact_fit;
} n4m_mcd_summary;

n4m_mcd_t* n4m_mcd_new(void);
void n4m_mcd_free(n4m_mcd_t* mcd);
n4m_mcd_options n4m_mcd_defaults(void);

/* External draws are zero-based. Permutations use a global partition
 * permutation first if partitioning, then one local permutation per start.
 * Initial supports are distinct h-subsets of full-data row indices, one per
 * start. Raw support is one h-subset, replayed without any C-steps. Initial
 * estimates carry p location values followed by row-major p-by-p scatter. */
n4m_status_t n4m_mcd_fit(n4m_mcd_t* mcd, const double* X, int64_t rows, int64_t cols,
                         const n4m_mcd_options* options, n4m_draws* draws);

/* Exact-fit distances are zero on the fitted affine subspace and +Inf off it. */
n4m_status_t n4m_mcd_mahalanobis_sq(const n4m_mcd_t* mcd, const double* X, int64_t rows,
                                    int64_t cols, double* mahal_sq);
const n4m_mcd_summary* n4m_mcd_get_summary(const n4m_mcd_t* mcd);

void n4m_mcd_save(const n4m_mcd_t* mcd, n4m_state_writer_t* w);
n4m_status_t n4m_mcd_load(n4m_mcd_t* mcd, n4m_state_reader_t* r, int64_t cols);

#ifdef __cplusplus
}
#endif

#endif
