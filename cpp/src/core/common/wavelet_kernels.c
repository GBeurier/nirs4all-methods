/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Filter banks + single/multi-level DWT and IDWT kernels for the Phase 6
 * wavelets operators.  Coefficients are vendored from PyWavelets 1.6.0;
 * algorithms mirror ``pywt.dwt`` / ``pywt.wavedec`` / ``pywt.idwt`` /
 * ``pywt.waverec`` for the {haar, db4, sym4, coif1} families and the
 * {periodization, symmetric, zero} boundary modes.
 *
 * Output-length conventions:
 *
 *   periodization : ceil(n / 2)
 *                    (PyWavelets pads odd-length inputs internally with one
 *                    extra copy of the trailing sample before periodising.
 *                    We do the same: ``n_eff = n + (n & 1)``.)
 *   symmetric     : floor((n + L - 1) / 2)
 *   zero          : same as symmetric (the extension shape changes but the
 *                    output length is identical).
 *
 * Single-level DWT — closed form (no scratch allocation):
 *
 *   periodization: out[k] = sum_{i=0}^{L-1} h_rev[i] * x_eff[(2*k + i - (L/2 - 1)) mod n_eff]
 *                  where x_eff = x for even n, and x with x[n-1] appended for odd n.
 *   symmetric:    extend x by L-1 with edge-repeat reflection on each side,
 *                  then out[k] = sum_{i=0}^{L-1} h[i] * x_ext[2*k + 2*(L-1) - i - 1]
 *                  (equivalent to ``np.convolve(x_ext, h)[L::2][:out_len]``).
 *   zero:         identical to symmetric but with zero padding instead of
 *                  edge-repeat reflection.  Reduces to
 *                  ``np.convolve(x, h)[1::2][:out_len]``.
 *
 * IDWT (inverse):
 *
 *   Upsample cA / cD by inserting zeros at odd indices (2*m taps); convolve
 *   with the reconstruction low / high filters; sum.  The full convolution
 *   has length 2*m + L - 1.  For symmetric / zero modes we trim ``[L-2 :
 *   L-2 + n_out]``.  For periodization we fold the convolution modulo 2*m
 *   and roll by ``L/2 - 1`` before taking the first ``n_out`` samples.
 */

#include "wavelet_kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------- Filter banks ------------------------------ */

static const double k_haar_dec_lo[2] = {
     0.7071067811865476,  0.7071067811865476
};
static const double k_haar_dec_hi[2] = {
    -0.7071067811865476,  0.7071067811865476
};
static const double k_haar_rec_lo[2] = {
     0.7071067811865476,  0.7071067811865476
};
static const double k_haar_rec_hi[2] = {
     0.7071067811865476, -0.7071067811865476
};

/* Daubechies D4 (db2). The reconstruction low-pass coefficients are
 * (1+sqrt(3), 3+sqrt(3), 3-sqrt(3), 1-sqrt(3)) / (4 sqrt(2)).
 * Reverse for analysis and alternate signs for the quadrature mirror. */
static const double k_db2_dec_lo[4] = {
    -0.12940952255126037, 0.2241438680420134, 0.8365163037378079, 0.48296291314453416
};
static const double k_db2_dec_hi[4] = {
    -0.48296291314453416, 0.8365163037378079, -0.2241438680420134, -0.12940952255126037
};
static const double k_db2_rec_lo[4] = {
    0.48296291314453416, 0.8365163037378079, 0.2241438680420134, -0.12940952255126037
};
static const double k_db2_rec_hi[4] = {
    -0.12940952255126037, -0.2241438680420134, 0.8365163037378079, -0.48296291314453416
};

/* db4 (Daubechies-4, order 8). Vendored from PyWavelets 1.6.0. */
static const double k_db4_dec_lo[8] = {
    -0.010597401785069032,  0.0328830116668852,
     0.030841381835560764, -0.18703481171909309,
    -0.027983769416859854,  0.6308807679298589,
     0.7148465705529157,    0.2303778133088965
};
static const double k_db4_dec_hi[8] = {
    -0.2303778133088965,    0.7148465705529157,
    -0.6308807679298589,   -0.027983769416859854,
     0.18703481171909309,   0.030841381835560764,
    -0.0328830116668852,   -0.010597401785069032
};
static const double k_db4_rec_lo[8] = {
     0.2303778133088965,    0.7148465705529157,
     0.6308807679298589,   -0.027983769416859854,
    -0.18703481171909309,   0.030841381835560764,
     0.0328830116668852,   -0.010597401785069032
};
static const double k_db4_rec_hi[8] = {
    -0.010597401785069032, -0.0328830116668852,
     0.030841381835560764,  0.18703481171909309,
    -0.027983769416859854, -0.6308807679298589,
     0.7148465705529157,   -0.2303778133088965
};

/* sym4 (Symlet-4, order 8).  Vendored from PyWavelets 1.6.0. */
static const double k_sym4_dec_lo[8] = {
    -0.07576571478927333,  -0.02963552764599851,
     0.49761866763201545,   0.8037387518059161,
     0.29785779560527736,  -0.09921954357684722,
    -0.012603967262037833,  0.0322231006040427
};
static const double k_sym4_dec_hi[8] = {
    -0.0322231006040427,   -0.012603967262037833,
     0.09921954357684722,   0.29785779560527736,
    -0.8037387518059161,    0.49761866763201545,
     0.02963552764599851,  -0.07576571478927333
};
static const double k_sym4_rec_lo[8] = {
     0.0322231006040427,   -0.012603967262037833,
    -0.09921954357684722,   0.29785779560527736,
     0.8037387518059161,    0.49761866763201545,
    -0.02963552764599851,  -0.07576571478927333
};
static const double k_sym4_rec_hi[8] = {
    -0.07576571478927333,   0.02963552764599851,
     0.49761866763201545,  -0.8037387518059161,
     0.29785779560527736,   0.09921954357684722,
    -0.012603967262037833, -0.0322231006040427
};

/* coif1 (Coiflet-1, order 6).  Vendored from PyWavelets 1.6.0. */
static const double k_coif1_dec_lo[6] = {
    -0.015655728135791993, -0.07273261951252645,
     0.3848648468648578,    0.8525720202116004,
     0.3378976624574818,   -0.07273261951252645
};
static const double k_coif1_dec_hi[6] = {
     0.07273261951252645,   0.3378976624574818,
    -0.8525720202116004,    0.3848648468648578,
     0.07273261951252645,  -0.015655728135791993
};
static const double k_coif1_rec_lo[6] = {
    -0.07273261951252645,   0.3378976624574818,
     0.8525720202116004,    0.3848648468648578,
    -0.07273261951252645,  -0.015655728135791993
};
static const double k_coif1_rec_hi[6] = {
    -0.015655728135791993,  0.07273261951252645,
     0.3848648468648578,   -0.8525720202116004,
     0.3378976624574818,    0.07273261951252645
};

/* ------------------------ Public helper functions ------------------------ */

static void dec_filter_ptrs(n4m_wavelet_family_t family,
                             const double** out_lo,
                             const double** out_hi) {
    const double* lo = NULL;
    const double* hi = NULL;
    switch (family) {
        case N4M_WAVELET_HAAR:  lo = k_haar_dec_lo;  hi = k_haar_dec_hi;  break;
        case N4M_WAVELET_DB4:   lo = k_db4_dec_lo;   hi = k_db4_dec_hi;   break;
        case N4M_WAVELET_DB2:   lo = k_db2_dec_lo;   hi = k_db2_dec_hi;   break;
        case N4M_WAVELET_SYM4:  lo = k_sym4_dec_lo;  hi = k_sym4_dec_hi;  break;
        case N4M_WAVELET_COIF1: lo = k_coif1_dec_lo; hi = k_coif1_dec_hi; break;
    }
    if (out_lo != NULL) *out_lo = lo;
    if (out_hi != NULL) *out_hi = hi;
}

static void rec_filter_ptrs(n4m_wavelet_family_t family,
                             const double** out_lo,
                             const double** out_hi) {
    const double* lo = NULL;
    const double* hi = NULL;
    switch (family) {
        case N4M_WAVELET_HAAR:  lo = k_haar_rec_lo;  hi = k_haar_rec_hi;  break;
        case N4M_WAVELET_DB4:   lo = k_db4_rec_lo;   hi = k_db4_rec_hi;   break;
        case N4M_WAVELET_DB2:   lo = k_db2_rec_lo;   hi = k_db2_rec_hi;   break;
        case N4M_WAVELET_SYM4:  lo = k_sym4_rec_lo;  hi = k_sym4_rec_hi;  break;
        case N4M_WAVELET_COIF1: lo = k_coif1_rec_lo; hi = k_coif1_rec_hi; break;
    }
    if (out_lo != NULL) *out_lo = lo;
    if (out_hi != NULL) *out_hi = hi;
}

int n4m_wavelet_family_from_name(const char* name, n4m_wavelet_family_t* out) {
    if (name == NULL || out == NULL) return -1;
    if (strcmp(name, "haar")  == 0) { *out = N4M_WAVELET_HAAR;  return 0; }
    if (strcmp(name, "db1")   == 0) { *out = N4M_WAVELET_HAAR;  return 0; }
    if (strcmp(name, "db4")   == 0) { *out = N4M_WAVELET_DB4;   return 0; }
    if (strcmp(name, "sym4")  == 0) { *out = N4M_WAVELET_SYM4;  return 0; }
    if (strcmp(name, "db2") == 0) { *out = N4M_WAVELET_DB2; return 0; }
    if (strcmp(name, "coif1") == 0) { *out = N4M_WAVELET_COIF1; return 0; }
    return -1;
}

int n4m_wavelet_mode_from_name(const char* name, n4m_wavelet_mode_t* out) {
    if (name == NULL || out == NULL) return -1;
    if (strcmp(name, "periodization") == 0) { *out = N4M_WAVELET_MODE_PERIODIZATION; return 0; }
    if (strcmp(name, "symmetric")     == 0) { *out = N4M_WAVELET_MODE_SYMMETRIC;     return 0; }
    if (strcmp(name, "reflect") == 0) { *out = N4M_WAVELET_MODE_REFLECT; return 0; }
    if (strcmp(name, "zero")          == 0) { *out = N4M_WAVELET_MODE_ZERO;          return 0; }
    return -1;
}

int32_t n4m_wavelet_filter_length(n4m_wavelet_family_t family) {
    switch (family) {
        case N4M_WAVELET_HAAR:  return 2;
        case N4M_WAVELET_DB4:   return 8;
        case N4M_WAVELET_SYM4:  return 8;
        case N4M_WAVELET_DB2: return 4;
        case N4M_WAVELET_COIF1: return 6;
    }
    return 0;
}

void n4m_wavelet_dec_filters(n4m_wavelet_family_t family,
                              double* out_lo, double* out_hi) {
    const int32_t L = n4m_wavelet_filter_length(family);
    const double* lo = NULL;
    const double* hi = NULL;
    dec_filter_ptrs(family, &lo, &hi);
    if (out_lo && lo) memcpy(out_lo, lo, (size_t)L * sizeof(double));
    if (out_hi && hi) memcpy(out_hi, hi, (size_t)L * sizeof(double));
}

void n4m_wavelet_rec_filters(n4m_wavelet_family_t family,
                              double* out_lo, double* out_hi) {
    const int32_t L = n4m_wavelet_filter_length(family);
    const double* lo = NULL;
    const double* hi = NULL;
    rec_filter_ptrs(family, &lo, &hi);
    if (out_lo && lo) memcpy(out_lo, lo, (size_t)L * sizeof(double));
    if (out_hi && hi) memcpy(out_hi, hi, (size_t)L * sizeof(double));
}

int64_t n4m_wavelet_dwt_output_length(int64_t n,
                                       n4m_wavelet_family_t family,
                                       n4m_wavelet_mode_t mode) {
    if (n <= 0) return 0;
    const int32_t L = n4m_wavelet_filter_length(family);
    if (L <= 0) return 0;
    if (mode == N4M_WAVELET_MODE_PERIODIZATION) {
        return (n + 1) / 2;   /* ceil(n / 2) */
    }
    return (n + L - 1) / 2;   /* floor((n + L - 1) / 2) */
}

int32_t n4m_wavelet_dwt_max_level(int64_t n, n4m_wavelet_family_t family) {
    const int32_t L = n4m_wavelet_filter_length(family);
    if (n <= 0 || L <= 1) return 0;
    /* pywt: max_level = floor(log2(n / (L - 1))).  For n < L - 1 this is
     * negative -> clamped to 0. */
    if (n < (int64_t)(L - 1)) return 0;
    int32_t lvl = 0;
    int64_t cur = n;
    const int64_t threshold = (int64_t)(L - 1);
    while ((cur / 2) >= threshold) {
        cur /= 2;
        ++lvl;
    }
    return lvl;
}

/* ---------------- Mode-specific single-level DWT cores -------------------
 *
 * Each helper writes ``out_len`` doubles to ``out_cA`` / ``out_cD`` (or
 * just to a single output buffer when used inside multi-level loops).
 */

static int64_t periodization_index(int64_t k, int64_t n_eff) {
    /* Euclidean modulus — works for any sign of k. */
    int64_t r = k % n_eff;
    return (r < 0) ? r + n_eff : r;
}

static void dwt_haar_periodization(const double* in, int64_t n,
                                    double* out_cA, double* out_cD) {
    const double s = 0.7071067811865476;
    const int64_t pairs = n / 2;
    for (int64_t k = 0; k < pairs; ++k) {
        const int64_t j = 2 * k;
        const double a = in[j];
        const double b = in[j + 1];
        out_cA[k] = (a + b) * s;
        out_cD[k] = (a - b) * s;
    }
    if ((n & 1) != 0) {
        const double a = in[n - 1];
        out_cA[pairs] = (a + a) * s;
        out_cD[pairs] = 0.0;
    }
}

static void dwt_periodization(const double* in, int64_t n,
                               const double* h_lo, const double* h_hi,
                               int32_t L,
                               double* out_cA, double* out_cD) {
    /* When n is odd, pywt appends the last sample so n_eff = n + 1. */
    const int64_t n_eff = n + (n & 1);
    const int64_t out_len = n_eff / 2;
    const int32_t half_offset = L / 2 - 1;
    for (int64_t k = 0; k < out_len; ++k) {
        const int64_t base = (int64_t)(2 * k) - (int64_t)half_offset;
        double accA = 0.0;
        double accD = 0.0;
        if (base >= 0 && base + (int64_t)L <= n) {
            for (int32_t i = 0; i < L; ++i) {
                const double v = in[base + i];
                accA += h_lo[L - 1 - i] * v;
                accD += h_hi[L - 1 - i] * v;
            }
        } else {
            for (int32_t i = 0; i < L; ++i) {
                int64_t idx = base + i;
                if (idx < 0 || idx >= n) {
                    idx = periodization_index(idx, n_eff);
                }
                const double v = (idx == n) ? in[n - 1] : in[idx];
                /* h_lo / h_hi are stored in forward order (low-pass and
                 * high-pass analysis filters).  The DWT formula uses the
                 * reversed filter. */
                accA += h_lo[L - 1 - i] * v;
                accD += h_hi[L - 1 - i] * v;
            }
        }
        out_cA[k] = accA;
        out_cD[k] = accD;
    }
}

static void dwt_symmetric_or_zero(const double* in, int64_t n,
                                   const double* h_lo, const double* h_hi,
                                   int32_t L,
                                   n4m_wavelet_mode_t mode,
                                   double* out_cA, double* out_cD) {
    /* Build the extended row of length n + 2*(L - 1).  For symmetric mode
     * the extension is edge-repeat reflection; for zero mode it is zeros.
     * The convolution of the forward filter with the extended row, taken
     * at positions ``L, L+2, L+4, ...``, gives the standard DWT output. */
    const int64_t ext_len = n + 2 * (int64_t)(L - 1);
    /* The convolution full length is ext_len + L - 1; we only need the
     * positions [L, L+2, ..., L + 2*(out_len-1)] which sit at offsets
     * (ext_idx, filter_idx) with ext_idx + filter_idx == sample index.
     * Each output sample touches at most L extended-row taps.  Instead of
     * materialising the extended row, we evaluate the indices on the fly.
     */
    const int64_t out_len = (n + L - 1) / 2;
    for (int64_t k = 0; k < out_len; ++k) {
        const int64_t base = (int64_t)L + 2 * k;  /* full-conv output index */
        double accA = 0.0;
        double accD = 0.0;
        for (int32_t i = 0; i < L; ++i) {
            /* extended index = base - i, accessing x_ext[ext_idx] */
            const int64_t ext_idx = base - i;
            if (ext_idx < 0 || ext_idx >= ext_len) continue;  /* leading zeros */
            double v;
            if (mode == N4M_WAVELET_MODE_REFLECT) {
                /* Whole-sample symmetry, excluding both endpoints. */
                const int64_t period = 2 * (n - 1);
                int64_t pos = (ext_idx - (L - 1)) % period;
                if (pos < 0) pos += period;
                v = in[pos < n ? pos : period - pos];
            } else if (ext_idx < (int64_t)(L - 1)) {
                /* Left pad. */
                if (mode == N4M_WAVELET_MODE_ZERO) {
                    v = 0.0;
                } else {
                    /* Edge-repeat reflection: index in the left pad is
                     * (L-2-ext_idx); maps to in[L-2-ext_idx]. */
                    const int64_t pos = (int64_t)(L - 2) - ext_idx;
                    if (pos < 0 || pos >= n) continue;
                    v = in[pos];
                }
            } else if (ext_idx < (int64_t)(L - 1) + n) {
                v = in[ext_idx - (int64_t)(L - 1)];
            } else {
                /* Right pad. */
                if (mode == N4M_WAVELET_MODE_ZERO) {
                    v = 0.0;
                } else {
                    /* Edge-repeat reflection: position past last sample is
                     * (ext_idx - (L-1) - n), maps to in[n - 1 - q]. */
                    const int64_t q = ext_idx - (int64_t)(L - 1) - n;
                    const int64_t pos = (int64_t)(n - 1) - q;
                    if (pos < 0 || pos >= n) continue;
                    v = in[pos];
                }
            }
            accA += h_lo[i] * v;
            accD += h_hi[i] * v;
        }
        out_cA[k] = accA;
        out_cD[k] = accD;
    }
}

n4m_status_t n4m_wavelet_dwt(const double* in, int64_t n,
                              n4m_wavelet_family_t family,
                              n4m_wavelet_mode_t mode,
                              double* out_cA, double* out_cD) {
    if (in == NULL || out_cA == NULL || out_cD == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int32_t L = n4m_wavelet_filter_length(family);
    if (L <= 0) return N4M_ERR_INVALID_ARGUMENT;
    if (mode == N4M_WAVELET_MODE_PERIODIZATION) {
        if (family == N4M_WAVELET_HAAR) {
            dwt_haar_periodization(in, n, out_cA, out_cD);
            return N4M_OK;
        }
        const double* h_lo = NULL;
        const double* h_hi = NULL;
        dec_filter_ptrs(family, &h_lo, &h_hi);
        if (h_lo == NULL || h_hi == NULL) return N4M_ERR_INVALID_ARGUMENT;
        dwt_periodization(in, n, h_lo, h_hi, L, out_cA, out_cD);
        return N4M_OK;
    }
    if (mode == N4M_WAVELET_MODE_SYMMETRIC || mode == N4M_WAVELET_MODE_ZERO ||
        mode == N4M_WAVELET_MODE_REFLECT) {
        const double* h_lo = NULL;
        const double* h_hi = NULL;
        dec_filter_ptrs(family, &h_lo, &h_hi);
        if (h_lo == NULL || h_hi == NULL) return N4M_ERR_INVALID_ARGUMENT;
        if (mode == N4M_WAVELET_MODE_REFLECT && n < 2) return N4M_ERR_INVALID_ARGUMENT;
        dwt_symmetric_or_zero(in, n, h_lo, h_hi, L, mode, out_cA, out_cD);
        return N4M_OK;
    }
    return N4M_ERR_INVALID_ARGUMENT;
}

/* ----------------------- Single-level IDWT cores ------------------------- */

n4m_status_t n4m_wavelet_idwt(const double* cA, const double* cD, int64_t m,
                               int64_t n_out,
                               n4m_wavelet_family_t family,
                               n4m_wavelet_mode_t mode,
                               double* out) {
    if (cA == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (m < 1 || n_out < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int32_t L = n4m_wavelet_filter_length(family);
    if (L <= 0) return N4M_ERR_INVALID_ARGUMENT;
    const double* g_lo = NULL;
    const double* g_hi = NULL;
    rec_filter_ptrs(family, &g_lo, &g_hi);
    if (g_lo == NULL || g_hi == NULL) return N4M_ERR_INVALID_ARGUMENT;

    /* For symmetric / zero modes we need to compute the full-convolution
     * of the upsampled coefficients with the reconstruction filters and
     * trim ``[L-2 : L-2 + n_out]``.  For periodization we wrap the
     * convolution modulo 2*m and roll by L/2 - 1.
     *
     * Implementation: iterate over output positions, accumulating the
     * contribution of each upsampled tap (taps live at even positions in
     * the upsampled domain) without materialising the upsampled signal.
     */
    if (mode == N4M_WAVELET_MODE_SYMMETRIC || mode == N4M_WAVELET_MODE_ZERO ||
        mode == N4M_WAVELET_MODE_REFLECT) {
        /* full_conv has length 2*m + L - 1 == 2*m + L - 1, indexed
         * 0 .. 2*m + L - 2.  We need indices [L-2 .. L-2 + n_out - 1].
         * For each full-conv index ``f``, the upsample taps that contribute
         * are at ``f - i`` for i in [0, L), constrained to even,
         * non-negative, < 2*m. */
        for (int64_t out_idx = 0; out_idx < n_out; ++out_idx) {
            const int64_t f = (int64_t)(L - 2) + out_idx;
            double acc = 0.0;
            for (int32_t i = 0; i < L; ++i) {
                const int64_t up_idx = f - i;
                if (up_idx < 0 || up_idx >= 2 * m) continue;
                if ((up_idx & 1) != 0) continue;  /* zero at odd positions */
                const int64_t tap = up_idx / 2;
                const double v_cA = cA[tap];
                const double v_cD = (cD != NULL) ? cD[tap] : 0.0;
                acc += g_lo[i] * v_cA + g_hi[i] * v_cD;
            }
            out[out_idx] = acc;
        }
        return N4M_OK;
    }

    if (mode == N4M_WAVELET_MODE_PERIODIZATION) {
        const int64_t period = 2 * m;
        /* Fold each non-zero upsampled tap directly into the rolled output.
         * This halves the inner work versus scanning full-convolution indices
         * and removes the per-call wrapped buffer for the common even case. */
        if (period <= 0) return N4M_ERR_INVALID_ARGUMENT;
        const int32_t roll = L / 2 - 1;
        double  stack_wrapped[64];
        double* wrapped = NULL;
        if (n_out == period) {
            wrapped = out;
            memset(wrapped, 0, (size_t)period * sizeof(double));
        } else {
            if (period <= (int64_t)(sizeof(stack_wrapped) / sizeof(stack_wrapped[0]))) {
                wrapped = stack_wrapped;
            } else {
                wrapped = (double*)malloc((size_t)period * sizeof(double));
                if (wrapped == NULL) return N4M_ERR_OUT_OF_MEMORY;
            }
            memset(wrapped, 0, (size_t)period * sizeof(double));
        }
        for (int64_t tap = 0; tap < m; ++tap) {
            const double v_cA = cA[tap];
            const double v_cD = (cD != NULL) ? cD[tap] : 0.0;
            const int64_t up_idx = 2 * tap;
            for (int32_t i = 0; i < L; ++i) {
                int64_t pos = up_idx + (int64_t)i - (int64_t)roll;
                if (pos < 0) {
                    pos += period;
                } else if (pos >= period) {
                    pos -= period;
                }
                wrapped[pos] += g_lo[i] * v_cA + g_hi[i] * v_cD;
            }
        }
        if (wrapped != out) {
            for (int64_t k = 0; k < n_out; ++k) {
                out[k] = wrapped[k % period];
            }
        }
        if (wrapped != out && wrapped != stack_wrapped) free(wrapped);
        return N4M_OK;
    }

    return N4M_ERR_INVALID_ARGUMENT;
}

/* ---------------------- Multi-level decomposition ------------------------ */

n4m_status_t n4m_wavelet_wavedec_lengths(int64_t n,
                                          n4m_wavelet_family_t family,
                                          n4m_wavelet_mode_t mode,
                                          int32_t level,
                                          int64_t* out_total,
                                          int64_t* out_coef_lengths) {
    if (out_total == NULL || out_coef_lengths == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 1 || level < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    /* Compute per-level approximation lengths: a_0 = n, a_{k+1} = dwt_out(a_k). */
    int64_t cur = n;
    int64_t total = 0;
    /* The downward chain produces detail lengths d_1, d_2, ..., d_level.
     * Store them at out_coef_lengths[level], [level-1], ..., [1]. */
    for (int32_t k = 0; k < level; ++k) {
        const int64_t out_len =
            n4m_wavelet_dwt_output_length(cur, family, mode);
        out_coef_lengths[(int32_t)level - k] = out_len;
        cur = out_len;
        total += out_len;
    }
    /* Top-level approximation has the same length as the last detail. */
    out_coef_lengths[0] = cur;
    total += cur;
    *out_total = total;
    return N4M_OK;
}

n4m_status_t n4m_wavelet_wavedec(const double* in, int64_t n,
                                  n4m_wavelet_family_t family,
                                  n4m_wavelet_mode_t mode,
                                  int32_t level,
                                  double* coeffs,
                                  int64_t* coef_lengths,
                                  int64_t* offsets,
                                  int64_t coeffs_capacity) {
    if (in == NULL || coeffs == NULL || coef_lengths == NULL || offsets == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 1 || level < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    int64_t work_len = 0;
    n4m_status_t st = n4m_wavelet_wavedec_workspace_length(
        n, family, mode, level, &work_len);
    if (st != N4M_OK) return st;
    double* work = NULL;
    if (work_len > 0) {
        work = (double*)malloc((size_t)work_len * sizeof(double));
        if (work == NULL) return N4M_ERR_OUT_OF_MEMORY;
    }
    st = n4m_wavelet_wavedec_with_workspace(
        in, n, family, mode, level, coeffs, coef_lengths, offsets,
        coeffs_capacity, work, work_len);
    free(work);
    return st;
}

n4m_status_t n4m_wavelet_wavedec_workspace_length(
    int64_t n,
    n4m_wavelet_family_t family,
    n4m_wavelet_mode_t mode,
    int32_t level,
    int64_t* out_work_len) {
    if (out_work_len == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 1 || level < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (level == 0) {
        *out_work_len = 0;
        return N4M_OK;
    }
    const int64_t max_step = n4m_wavelet_dwt_output_length(n, family, mode);
    if (max_step < 1) return N4M_ERR_INVALID_ARGUMENT;
    *out_work_len = 2 * max_step;
    return N4M_OK;
}

n4m_status_t n4m_wavelet_wavedec_with_workspace(
    const double* in, int64_t n,
    n4m_wavelet_family_t family,
    n4m_wavelet_mode_t mode,
    int32_t level,
    double* coeffs,
    int64_t* coef_lengths,
    int64_t* offsets,
    int64_t coeffs_capacity,
    double* work,
    int64_t work_capacity) {
    if (in == NULL || coeffs == NULL || coef_lengths == NULL || offsets == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (n < 1 || level < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    int64_t total = 0;
    const n4m_status_t lst =
        n4m_wavelet_wavedec_lengths(n, family, mode, level, &total, coef_lengths);
    if (lst != N4M_OK) return lst;
    if (coeffs_capacity < total) return N4M_ERR_SHAPE_MISMATCH;

    /* Detail buffers go from finest to coarsest, but the output is laid
     * out coarsest-first.  We compute level by level and stage detail
     * coefficients at the right offset using the lengths table. */
    /* Compute offsets: offsets[0] = 0 -> top cA; offsets[1] -> top cD;
     * offsets[2] -> cD_{top-1}; ... offsets[level] -> cD_1. */
    offsets[0] = 0;
    int64_t acc = coef_lengths[0];
    for (int32_t k = 1; k <= level; ++k) {
        offsets[k] = acc;
        acc += coef_lengths[k];
    }

    if (level == 0) {
        memcpy(coeffs + offsets[0], in, (size_t)n * sizeof(double));
        return N4M_OK;
    }

    const int64_t max_step = n4m_wavelet_dwt_output_length(n, family, mode);
    if (max_step < 1) return N4M_ERR_INVALID_ARGUMENT;
    const int64_t needed_work = 2 * max_step;
    if (work == NULL || work_capacity < needed_work) {
        return N4M_ERR_OUT_OF_MEMORY;
    }

    const double* cur = in;
    int64_t cur_len = n;
    double* buf_a = work;
    double* buf_b = work + max_step;
    double* next_cA = buf_a;

    for (int32_t k = 0; k < level; ++k) {
        const int64_t out_len =
            n4m_wavelet_dwt_output_length(cur_len, family, mode);
        /* Detail at iteration k corresponds to detail level (level - k). */
        const int32_t out_slot = level - k;
        const n4m_status_t st = n4m_wavelet_dwt(
            cur, cur_len, family, mode, next_cA, coeffs + offsets[out_slot]);
        if (st != N4M_OK) return st;
        /* Approximation becomes the next input. */
        cur = next_cA;
        cur_len = out_len;
        next_cA = (next_cA == buf_a) ? buf_b : buf_a;
    }
    /* Final approximation -> coeffs[offsets[0] : offsets[0] + cur_len]. */
    memcpy(coeffs + offsets[0], cur, (size_t)cur_len * sizeof(double));

    return N4M_OK;
}

n4m_status_t n4m_wavelet_waverec(const double* coeffs,
                                  const int64_t* coef_lengths,
                                  const int64_t* offsets,
                                  int32_t level,
                                  n4m_wavelet_family_t family,
                                  n4m_wavelet_mode_t mode,
                                  int64_t n_out,
                                  double* out) {
    if (coeffs == NULL || coef_lengths == NULL || offsets == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (level < 0 || n_out < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    int64_t work_len = 0;
    n4m_status_t st = n4m_wavelet_waverec_workspace_length(
        n_out, level, &work_len);
    if (st != N4M_OK) return st;
    double* work = NULL;
    if (work_len > 0) {
        work = (double*)malloc((size_t)work_len * sizeof(double));
        if (work == NULL) return N4M_ERR_OUT_OF_MEMORY;
    }
    st = n4m_wavelet_waverec_with_workspace(
        coeffs, coef_lengths, offsets, level, family, mode, n_out, out,
        work, work_len);
    free(work);
    return st;
}

n4m_status_t n4m_wavelet_waverec_workspace_length(
    int64_t n_out,
    int32_t level,
    int64_t* out_work_len) {
    if (out_work_len == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (level < 0 || n_out < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    *out_work_len = (level == 0) ? 0 : 2 * n_out;
    return N4M_OK;
}

n4m_status_t n4m_wavelet_waverec_with_workspace(
    const double* coeffs,
    const int64_t* coef_lengths,
    const int64_t* offsets,
    int32_t level,
    n4m_wavelet_family_t family,
    n4m_wavelet_mode_t mode,
    int64_t n_out,
    double* out,
    double* work,
    int64_t work_capacity) {
    if (coeffs == NULL || coef_lengths == NULL || offsets == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (level < 0 || n_out < 1) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (level == 0) {
        /* Trivial: copy approximation. */
        memcpy(out, coeffs + offsets[0], (size_t)n_out * sizeof(double));
        return N4M_OK;
    }
    /* Start with the top-level approximation, then iteratively idwt
     * against each detail level from coarsest to finest.  The
     * intermediate reconstruction length at step k follows the same
     * chain as forward DWT, but in reverse. */

    /* We need to know the intermediate signal lengths.  Forward chain
     * produced approximation lengths a_0 = n_out, a_1, ..., a_level
     * where a_k = n4m_wavelet_dwt_output_length(a_{k-1}, family, mode).
     * coef_lengths[0] = a_level (top approx + top detail length).
     * The reconstruction at step k (for k = level-1 down to 0) yields
     * length a_k. */
    int64_t  approx_lens[64];
    if (level + 1 > (int32_t)(sizeof(approx_lens) / sizeof(approx_lens[0]))) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    approx_lens[0] = n_out;
    for (int32_t k = 1; k <= level; ++k) {
        approx_lens[k] = n4m_wavelet_dwt_output_length(
            approx_lens[k - 1], family, mode);
    }
    if (approx_lens[level] != coef_lengths[0]) {
        return N4M_ERR_SHAPE_MISMATCH;
    }

    const int64_t needed_work = 2 * n_out;
    if (work == NULL || work_capacity < needed_work) {
        return N4M_ERR_OUT_OF_MEMORY;
    }

    /* Use two caller-owned scratch buffers and ping-pong between them. */
    double* cur = work;
    double* next = work + n_out;
    int64_t cur_len = coef_lengths[0];
    memcpy(cur, coeffs + offsets[0], (size_t)cur_len * sizeof(double));

    /* Reconstruction iterates from the top of the tree down to the
     * leaves.  ``coef_lengths`` is laid out as
     *   [cA_top, cD_level, cD_{level-1}, ..., cD_1]
     * so at step ``step`` (1-based) we read the detail at index
     * ``step`` and aim for the approximation length at level
     * ``level - step`` (== approx_lens[level - step]). */
    for (int32_t step = 1; step <= level; ++step) {
        const int64_t det_len = coef_lengths[step];
        if (det_len != cur_len) {
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const int64_t target_len = approx_lens[level - step];
        double* target = (step == level) ? out : next;
        const n4m_status_t st = n4m_wavelet_idwt(
            cur, coeffs + offsets[step], cur_len, target_len,
            family, mode, target);
        if (st != N4M_OK) {
            return st;
        }
        if (step != level) {
            double* tmp = cur;
            cur = next;
            next = tmp;
            cur_len = target_len;
        }
    }
    return N4M_OK;
}
