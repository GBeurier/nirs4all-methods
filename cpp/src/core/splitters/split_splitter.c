/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * SPlit splitter — data twinning (Vakayil & Joseph 2022).
 *
 * Bit-exact equivalent of nirs4all.operators.splitters._twin with the
 * starting index drawn from PCG64 (instead of np.random.randint) so the
 * C engine and the Python reference fixture (which mirrors this exact
 * PCG64 draw) reproduce the same twin indices.
 */

#include "split_splitter.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

n4m_split_splt_state_t* n4m_split_splt_state_new(double test_size,
                                                  uint64_t seed) {
    n4m_split_splt_state_t* s =
        (n4m_split_splt_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->test_size = test_size;
    s->seed      = seed;
    return s;
}

void n4m_split_splt_state_free(n4m_split_splt_state_t* state) {
    free(state);
}

n4m_status_t n4m_split_splt_apply(const n4m_split_splt_state_t* state,
                                   const double* X, int64_t rows, int64_t cols,
                                   n4m_split_result_t* out) {
    return n4m_split_splt_run(state, X, rows, cols, NULL, out);
}

n4m_status_t n4m_split_splt_run(const n4m_split_splt_state_t* state,
                                   const double* X, int64_t rows, int64_t cols,
                                   n4m_draws* draws, n4m_split_result_t* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 4 || cols < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (!(state->test_size > 0.0) || !(state->test_size < 1.0)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Test size: ceil(test_size * n), the scikit-learn train_test_split /
     * ShuffleSplit rule, evaluated as scikit-learn does (one product, one
     * ceil). The test twin is the smaller twin: 2 <= n_test <= ceil(n / 2). */
    const double n_test_real = ceil(state->test_size * (double)rows);
    if (!(n_test_real >= 2.0) || n_test_real > (double)((rows + 1) / 2)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int64_t n_test = (int64_t)n_test_real;
    /* Largest group: r = ceil(n / n_test) >= 2. When ceil(n / r) == n_test
     * the split is the twinning of Vakayil & Joseph with that integer r
     * (groups of r, the remainder forming the last pick; R twinning::twin).
     * Otherwise each pick takes ceil(m / k) rows, m the active rows and k the
     * picks still due, so the groups have r or r - 1 rows. */
    const int64_t r = (rows + n_test - 1) / n_test;
    const int twinning_groups = ((rows + r - 1) / r) == n_test;

    /* Step 1: preprocess X — drop constant columns, z-score (population). */
    char* keep_col = (char*)malloc((size_t)cols * sizeof(char));
    if (keep_col == NULL) return N4M_ERR_OUT_OF_MEMORY;
    int64_t kept = 0;
    for (int64_t c = 0; c < cols; ++c) {
        const double v0 = X[c];
        int constant = 1;
        for (int64_t i = 1; i < rows; ++i) {
            if (X[i * cols + c] != v0) { constant = 0; break; }
        }
        keep_col[c] = (char)(constant ? 0 : 1);
        if (!constant) ++kept;
    }
    if (kept == 0) {
        /* All constant — twin = first n_test indices in order (since all
         * distances are zero, ties break to first occurrence everywhere). */
        free(keep_col);
        const int64_t n_train = rows - n_test;
        n4m_status_t st = n4m_split_result_alloc(out, n_train, n_test);
        if (st != N4M_OK) return st;
        for (int64_t i = 0; i < n_test; ++i) out->test_idx[i] = i;
        for (int64_t i = 0; i < n_train; ++i) out->train_idx[i] = n_test + i;
        return N4M_OK;
    }

    double* Xz = (double*)malloc((size_t)rows * (size_t)kept * sizeof(double));
    if (Xz == NULL) { free(keep_col); return N4M_ERR_OUT_OF_MEMORY; }
    {
        int64_t k = 0;
        for (int64_t c = 0; c < cols; ++c) {
            if (!keep_col[c]) continue;
            double mean = 0.0;
            for (int64_t i = 0; i < rows; ++i) mean += X[i * cols + c];
            mean /= (double)rows;
            double var = 0.0;
            for (int64_t i = 0; i < rows; ++i) {
                const double d = X[i * cols + c] - mean;
                var += d * d;
            }
            const double sd = sqrt(var / (double)rows);
            const double inv = (sd > 0.0) ? 1.0 / sd : 1.0;
            for (int64_t i = 0; i < rows; ++i) {
                Xz[i * kept + k] = (X[i * cols + c] - mean) * inv;
            }
            ++k;
        }
    }
    free(keep_col);

    int64_t current;
    if (draws != NULL) {
        const n4m_status_t status =
            n4m_draws_integers(draws, "twinning.start", 0, rows, &current, 1);
        if (status != N4M_OK) {
            free(Xz);
            return status;
        }
    } else {
        n4m_rng_pcg64 rng;
        n4m_pcg64_engine_seed(&rng, state->seed);
        const double u_start = n4m_split_rng_uniform01(&rng);
        current = (int64_t)floor(u_start * (double)rows);
        if (current >= rows) current = rows - 1;
    }

    const int64_t n_twin = n_test;
    int64_t* twin_idx = (int64_t*)malloc((size_t)n_twin * sizeof(int64_t));
    char*    active   = (char*)malloc((size_t)rows * sizeof(char));
    double*  sq_dists = (double*)malloc((size_t)rows * sizeof(double));
    int64_t* active_list = (int64_t*)malloc((size_t)rows * sizeof(int64_t));
    int64_t* nearest = (int64_t*)malloc((size_t)r * sizeof(int64_t));
    double* near_d = (double*)malloc((size_t)r * sizeof(double));
    if (twin_idx == NULL || active == NULL || sq_dists == NULL ||
        active_list == NULL || nearest == NULL || near_d == NULL) {
        free(Xz); free(twin_idx); free(active); free(sq_dists); free(active_list);
        free(nearest); free(near_d);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    memset(active, 1, (size_t)rows);
    int64_t n_active = rows;
    int64_t count = 0;

    while (count < n_twin) {
        /* Group size of this pick (see the n_test comment above). */
        int64_t g = r;
        if (!twinning_groups) {
            const int64_t due = n_twin - count;
            g = (n_active + due - 1) / due;
        } else if (n_active < r) {
            break; /* remainder: the current row is the last pick */
        }
        /* Collect active_list. */
        int64_t alen = 0;
        for (int64_t i = 0; i < rows; ++i) if (active[i]) active_list[alen++] = i;

        /* sq_dists[a] = ||Xz[current] - Xz[active_list[a]]||^2. */
        for (int64_t a = 0; a < alen; ++a) {
            const int64_t j = active_list[a];
            double s = 0.0;
            for (int64_t c = 0; c < kept; ++c) {
                const double d = Xz[j * kept + c] - Xz[current * kept + c];
                s += d * d;
            }
            sq_dists[a] = s;
        }

        /* Find the g nearest active samples, sorted by distance ascending.
         * For ties, NumPy's argpartition followed by argsort within the top
         * group resolves by underlying index (since stable sort breaks
         * ties by position). Sort the first g entries via insertion sort
         * on (sq_dist, active_index). */
        /* Partial selection: find g smallest sq_dists. We do an O(r * alen)
         * scan via a small heap kept as a sorted array of size g. */
        for (int64_t k = 0; k < g; ++k) {
            nearest[k] = active_list[k];
            near_d[k]  = sq_dists[k];
        }
        /* Sort initial g ascending by (near_d, nearest). */
        for (int64_t i = 1; i < g; ++i) {
            int64_t ni = nearest[i];
            double  di = near_d[i];
            int64_t k = i - 1;
            while (k >= 0 && (near_d[k] > di ||
                              (near_d[k] == di && nearest[k] > ni))) {
                nearest[k + 1] = nearest[k];
                near_d[k + 1]  = near_d[k];
                --k;
            }
            nearest[k + 1] = ni;
            near_d[k + 1]  = di;
        }
        double worst = near_d[g - 1];
        int64_t worst_idx = nearest[g - 1];
        for (int64_t a = g; a < alen; ++a) {
            const double  d = sq_dists[a];
            const int64_t j = active_list[a];
            if (d < worst || (d == worst && j < worst_idx)) {
                /* Replace worst, then sift up. */
                nearest[g - 1] = j;
                near_d[g - 1]  = d;
                int64_t k = g - 2;
                while (k >= 0 && (near_d[k] > near_d[k + 1] ||
                                  (near_d[k] == near_d[k + 1] &&
                                   nearest[k] > nearest[k + 1]))) {
                    int64_t tn = nearest[k];
                    double  td = near_d[k];
                    nearest[k] = nearest[k + 1];
                    near_d[k]  = near_d[k + 1];
                    nearest[k + 1] = tn;
                    near_d[k + 1]  = td;
                    --k;
                }
                worst = near_d[g - 1];
                worst_idx = nearest[g - 1];
            }
        }

        /* Closest neighbour goes into the twin. */
        twin_idx[count++] = nearest[0];

        /* Deactivate all g nearest. */
        for (int64_t k = 0; k < g; ++k) active[nearest[k]] = 0;
        n_active -= g;
        const int64_t farthest = nearest[g - 1];

        /* Pick next current = nearest active to `farthest`. */
        if (n_active > 0) {
            int64_t best_j  = -1;
            double  best_d  = 0.0;
            for (int64_t i = 0; i < rows; ++i) {
                if (!active[i]) continue;
                double s = 0.0;
                for (int64_t c = 0; c < kept; ++c) {
                    const double d = Xz[i * kept + c] - Xz[farthest * kept + c];
                    s += d * d;
                }
                if (best_j == -1 || s < best_d ||
                    (s == best_d && i < best_j)) {
                    best_j = i;
                    best_d = s;
                }
            }
            current = best_j;
        }
    }
    free(nearest); free(near_d);
    /* Twinning remainder (fewer than r active rows): append current. */
    if (count < n_twin) {
        twin_idx[count++] = current;
    }

    /* Build train (complement, sorted ascending) and test (twin in pick order). */
    char* in_test = (char*)calloc((size_t)rows, sizeof(char));
    if (in_test == NULL) {
        free(Xz); free(twin_idx); free(active); free(sq_dists); free(active_list);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t i = 0; i < count; ++i) in_test[twin_idx[i]] = 1;
    const int64_t n_test_actual  = count;
    const int64_t n_train_actual = rows - count;
    n4m_status_t st = n4m_split_result_alloc(out, n_train_actual, n_test_actual);
    if (st != N4M_OK) {
        free(Xz); free(twin_idx); free(active); free(sq_dists);
        free(active_list); free(in_test);
        return st;
    }
    /* Test in pick order (matches Python's _twin returning twin_idx). */
    for (int64_t i = 0; i < count; ++i) out->test_idx[i] = twin_idx[i];
    /* Train as complement, ascending (matches np.delete(np.arange(N), idx)). */
    int64_t ti = 0;
    for (int64_t i = 0; i < rows; ++i) {
        if (!in_test[i]) out->train_idx[ti++] = i;
    }

    free(Xz); free(twin_idx); free(active); free(sq_dists);
    free(active_list); free(in_test);
    return N4M_OK;
}
