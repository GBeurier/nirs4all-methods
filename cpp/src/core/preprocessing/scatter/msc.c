/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Multiplicative Scatter Correction using the conventional row-wise contract:
 * each spectrum is regressed against a fitted reference spectrum, then
 * corrected by subtracting the row offset and dividing by the row slope.
 */

#include "msc.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct n4m_pp_msc_state_t {
    int      fitted;
    int64_t  cols;
    double*  reference;       /* reference spectrum, length cols */
    double   reference_mean;
    double   reference_den;
    int64_t  last_rows;
    double*  last_offsets;    /* row offsets from last transform */
    double*  last_slopes;     /* row slopes from last transform */
};

static void clear_last_transform(n4m_pp_msc_state_t* state) {
    if (state == NULL) return;
    free(state->last_offsets);
    free(state->last_slopes);
    state->last_offsets = NULL;
    state->last_slopes = NULL;
    state->last_rows = 0;
}

n4m_pp_msc_state_t* n4m_pp_msc_state_new(void) {
    n4m_pp_msc_state_t* s = (n4m_pp_msc_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->fitted = 0;
    s->cols = 0;
    s->reference = NULL;
    s->reference_mean = 0.0;
    s->reference_den = 0.0;
    s->last_rows = 0;
    s->last_offsets = NULL;
    s->last_slopes = NULL;
    return s;
}

void n4m_pp_msc_state_free(n4m_pp_msc_state_t* state) {
    if (state == NULL) return;
    free(state->reference);
    clear_last_transform(state);
    free(state);
}

int n4m_pp_msc_state_is_fitted(const n4m_pp_msc_state_t* state) {
    return (state != NULL && state->fitted) ? 1 : 0;
}

n4m_status_t n4m_pp_msc_fit_reference(const double* X, size_t rows, size_t cols,
                                       double* reference) {
    if (cols < 2) return N4M_ERR_INVALID_ARGUMENT;
    double lower = -DBL_MAX;
    double upper = DBL_MAX;
    const double threshold = DBL_EPSILON / (double)rows;
    const double scale = sqrt(threshold);
    double input_floor = 0.0;
    for (size_t j = 0; j < cols; ++j) {
        double sum = 0.0;
        double magnitude = 0.0;
        for (size_t i = 0; i < rows; ++i) {
            const double x = X[i * cols + j];
            sum += x;
            magnitude += fabs(x);
            const double scaled = scale * x;
            input_floor += scaled * scaled;
        }
        if (!isfinite(magnitude)) return N4M_ERR_NUMERICAL_FAILURE;
        reference[j] = sum / (double)rows;
        /* Summing n terms and dividing by n gives a first-order error of
         * n * unit roundoff * sum(|x|) / n. Allow twice that error. If all
         * intervals overlap, even a constant reference fits the data. */
        const double error = DBL_EPSILON * magnitude;
        if (reference[j] - error > lower) lower = reference[j] - error;
        if (reference[j] + error < upper) upper = reference[j] + error;
    }
    if (lower <= upper) return N4M_ERR_NUMERICAL_FAILURE;

    /* A previous centering of much larger values can leave residuals well
     * above the rounding of our own sums. Compare the energy of the mean
     * spectral shape with the dispersion of the shapes between rows. */
    double mean = 0.0;
    double reference_ss = 0.0;
    for (size_t j = 0; j < cols; ++j) {
        mean += reference[j];
        reference_ss += reference[j] * reference[j];
    }
    /* A gain-only series can become flat rows after standardization. Check
     * that the reference itself is resolved before removing row offsets. */
    if (reference_ss <= input_floor) return N4M_ERR_NUMERICAL_FAILURE;
    mean /= (double)cols;
    double contrast = 0.0;
    for (size_t j = 0; j < cols; ++j) {
        const double delta = reference[j] - mean;
        contrast += delta * delta;
    }
    /* Total input energy bounds the dispersion. Only weak contrasts need
     * the tighter comparison, which removes the row offsets fitted by MSC. */
    if (contrast > input_floor) return N4M_OK;
    double scatter = 0.0;
    for (size_t i = 0; i < rows; ++i) {
        const double* row = X + i * cols;
        double offset = 0.0;
        for (size_t j = 0; j < cols; ++j) offset += row[j] - reference[j];
        offset /= (double)cols;
        for (size_t j = 0; j < cols; ++j) {
            const double delta = scale * ((row[j] - reference[j]) - offset);
            scatter += delta * delta;
        }
    }
    return contrast > scatter ? N4M_OK : N4M_ERR_NUMERICAL_FAILURE;
}

n4m_status_t n4m_pp_msc_state_fit(n4m_pp_msc_state_t* state,
                                   const double* X,
                                   int64_t rows, int64_t cols) {
    if (state == NULL || X == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 1 || cols < 2) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    double* reference = (double*)calloc((size_t)cols, sizeof(double));
    if (reference == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }

    const n4m_status_t status =
        n4m_pp_msc_fit_reference(X, (size_t)rows, (size_t)cols, reference);
    if (status != N4M_OK) {
        free(reference);
        return status;
    }

    double ref_mean = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        ref_mean += reference[j];
    }
    ref_mean /= (double)cols;

    double ref_den = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double centered = reference[j] - ref_mean;
        ref_den += centered * centered;
    }
    if (!isfinite(ref_den) || ref_den <= 0.0) {
        free(reference);
        return N4M_ERR_NUMERICAL_FAILURE;
    }

    free(state->reference);
    clear_last_transform(state);
    state->reference = reference;
    state->reference_mean = ref_mean;
    state->reference_den = ref_den;
    state->cols = cols;
    state->fitted = 1;
    return N4M_OK;
}

n4m_status_t n4m_pp_msc_state_apply(n4m_pp_msc_state_t* state,
                                     const double* X,
                                     int64_t rows, int64_t cols,
                                     double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted) {
        return N4M_ERR_NOT_FITTED;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cols != state->cols) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (rows == 0 || cols == 0) {
        clear_last_transform(state);
        return N4M_OK;
    }

    double* offsets = (double*)malloc((size_t)rows * sizeof(double));
    double* slopes = (double*)malloc((size_t)rows * sizeof(double));
    if (offsets == NULL || slopes == NULL) {
        free(offsets);
        free(slopes);
        return N4M_ERR_OUT_OF_MEMORY;
    }

    for (int64_t i = 0; i < rows; ++i) {
        const size_t base = (size_t)i * (size_t)cols;
        double row_mean = 0.0;
        int constant = 1;
        for (int64_t j = 0; j < cols; ++j) {
            row_mean += X[base + (size_t)j];
            if (X[base + (size_t)j] != X[base]) constant = 0;
        }
        row_mean /= (double)cols;

        double numer = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            numer += (X[base + (size_t)j] - row_mean)
                   * (state->reference[j] - state->reference_mean);
        }
        const double slope = numer / state->reference_den;
        /* As in EMSC: the slope of a constant row is a rounding error, not always 0. */
        if (constant || fabs(slope) <= DBL_EPSILON || !isfinite(slope)) {
            free(offsets);
            free(slopes);
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        const double offset = row_mean - slope * state->reference_mean;
        offsets[i] = offset;
        slopes[i] = slope;
        for (int64_t j = 0; j < cols; ++j) {
            out[base + (size_t)j] = (X[base + (size_t)j] - offset) / slope;
        }
    }

    clear_last_transform(state);
    state->last_offsets = offsets;
    state->last_slopes = slopes;
    state->last_rows = rows;
    return N4M_OK;
}

n4m_status_t n4m_pp_msc_state_inverse_apply(const n4m_pp_msc_state_t* state,
                                             const double* X,
                                             int64_t rows, int64_t cols,
                                             double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted) {
        return N4M_ERR_NOT_FITTED;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (cols != state->cols || rows != state->last_rows ||
        state->last_offsets == NULL || state->last_slopes == NULL) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const size_t base = (size_t)i * (size_t)cols;
        const double offset = state->last_offsets[i];
        const double slope = state->last_slopes[i];
        for (int64_t j = 0; j < cols; ++j) {
            out[base + (size_t)j] = X[base + (size_t)j] * slope + offset;
        }
    }
    return N4M_OK;
}

int64_t n4m_pp_msc_state_n_features(const n4m_pp_msc_state_t* state) {
    return (state != NULL && state->fitted) ? state->cols : 0;
}

n4m_status_t n4m_pp_msc_state_get_reference(const n4m_pp_msc_state_t* state,
                                             double* out, int64_t cols) {
    if (state == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (!state->fitted || state->reference == NULL) {
        return N4M_ERR_NOT_FITTED;
    }
    if (cols != state->cols) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    for (int64_t j = 0; j < cols; ++j) {
        out[j] = state->reference[j];
    }
    return N4M_OK;
}

n4m_status_t n4m_pp_msc_state_set_reference(n4m_pp_msc_state_t* state,
                                             const double* reference,
                                             int64_t cols) {
    if (state == NULL || reference == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (cols < 2) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    double* ref_copy = (double*)calloc((size_t)cols, sizeof(double));
    if (ref_copy == NULL) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    for (int64_t j = 0; j < cols; ++j) {
        if (!isfinite(reference[j])) {
            free(ref_copy);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        ref_copy[j] = reference[j];
    }

    /* Recompute the cached mean/denominator exactly as _fit does, so apply()
     * produces identical results to a state fitted on the source data. */
    double ref_mean = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        ref_mean += ref_copy[j];
    }
    ref_mean /= (double)cols;

    double ref_den = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double centered = ref_copy[j] - ref_mean;
        ref_den += centered * centered;
    }
    if (!isfinite(ref_mean) || !isfinite(ref_den) || ref_den <= 0.0) {
        free(ref_copy);
        return N4M_ERR_NUMERICAL_FAILURE;
    }

    free(state->reference);
    clear_last_transform(state);
    state->reference = ref_copy;
    state->reference_mean = ref_mean;
    state->reference_den = ref_den;
    state->cols = cols;
    state->fitted = 1;
    return N4M_OK;
}
