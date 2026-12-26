/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Standard Normal Variate (SNV) — row-wise center + scale.
 *
 * Mean and standard deviation (ddof) over each row, as numpy.mean / numpy.std
 * over axis=1, with the nirs4all.StandardNormalVariate `std[std == 0] = 1.0`
 * guard. Agreement with numpy is within rounding (parity tolerance 1e-12),
 * not bit-for-bit: the moments are computed more accurately.
 *
 * Numerical scheme (ABI 2.20), for a finite row x of n values:
 *   - constant rows (all values equal) map to exact zeros when centred and
 *     are never scaled;
 *   - y = x * 2^-e with e = ilogb(max|x|), an exact power-of-two rescaling
 *     (|y| < 2), so no sum overflows and subnormal rows are not lost (values
 *     below 2^-1074 relative to max|x| are not representable after scaling);
 *   - the mean is a double-double m_hi + m_lo from the unevaluated
 *     compensated (Neumaier) pair and the exact fma division remainder, so
 *     neither a large offset nor cancelling values leak into the deviations;
 *   - deviations d = (y - m_hi) - m_lo are rescaled again by 2^-ilogb(max|d|)
 *     before squaring, so squares cannot underflow;
 *   - centred and scaled output is t / sd_t, never reconstructed at the
 *     original scale; other modes rescale back and must stay finite.
 * A non-finite result for a finite row returns N4M_ERR_NUMERICAL_FAILURE.
 * Rows containing NaN/Inf propagate them through the plain formulas.
 *
 * First-order rounding bound (u = 2^-53) on every entry of a centred and
 * scaled row, reported by n4m_pp_snv_apply_bounded:
 *   B = (3 u A + n^2 u^2 mean|y| + 2 u^2 |m|) / sd_y + 8 u max|z|,
 * with A = mean|y - m|, sd_y the SD in y units and z the output row.
 */

#include "snv.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>

struct n4m_pp_snv_state_t {
    int with_mean;
    int with_std;
    int ddof;
    int nan_on_zero_spread;
};

n4m_pp_snv_state_t* n4m_pp_snv_state_new(int with_mean, int with_std, int ddof) {
    return n4m_pp_snv_state_new_with_policy(with_mean, with_std, ddof, 0);
}

n4m_pp_snv_state_t* n4m_pp_snv_state_new_with_policy(
    int with_mean, int with_std, int ddof, int nan_on_zero_spread) {
    n4m_pp_snv_state_t* s = (n4m_pp_snv_state_t*)malloc(sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->with_mean = with_mean ? 1 : 0;
    s->with_std  = with_std  ? 1 : 0;
    s->ddof      = ddof;
    s->nan_on_zero_spread = nan_on_zero_spread;
    return s;
}

void n4m_pp_snv_state_free(n4m_pp_snv_state_t* state) {
    free(state);
}

/* Neumaier compensated summation. */
typedef struct { double sum, comp; } snv_acc_t;

static void snv_acc_add(snv_acc_t* a, double v) {
    const double t = a->sum + v;
    if (fabs(a->sum) >= fabs(v)) {
        a->comp += (a->sum - t) + v;
    } else {
        a->comp += (v - t) + a->sum;
    }
    a->sum = t;
}

/* fmax for values that are not NaN: compilers call libm for fmax. */
static double snv_max(double a, double b) {
    return b > a ? b : a;
}

/* Exact power-of-two scaling. ldexp is a libm call (no WebAssembly instruction), so
 * the hot loops multiply by a precomputed 2^k instead. Multiplying by an exactly
 * representable power of two is one correctly rounded operation, bit-identical to
 * ldexp(x, k) in every case (including subnormal results); ldexp is kept only when 2^k
 * itself is not a normal double. */
typedef struct { double factor; int k; int exact; } snv_pow2_t;
static snv_pow2_t snv_pow2(int k) {
    snv_pow2_t p;
    p.k = k;
    p.exact = k >= -1022 && k <= 1023;
    p.factor = p.exact ? ldexp(1.0, k) : 0.0;
    return p;
}
static double snv_scale(double x, snv_pow2_t p) {
    return p.exact ? x * p.factor : ldexp(x, p.k);
}

/* Plain two-pass formulas for rows holding NaN/Inf (unchanged contract). */
static void snv_row_nonfinite(const n4m_pp_snv_state_t* state, const double* x,
                              int64_t cols, int64_t denom_count, double* out) {
    double acc = 0.0, sq = 0.0;
    for (int64_t j = 0; j < cols; ++j) acc += x[j];
    const double mean = acc / (double)cols;
    for (int64_t j = 0; j < cols; ++j) sq += (x[j] - mean) * (x[j] - mean);
    const double sd = denom_count > 0 ? sqrt(sq / (double)denom_count) : 0.0;
    const int scale = state->with_std && sd != 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double v = state->with_mean ? x[j] - mean : x[j];
        out[j] = scale ? v / sd : v;
    }
}

/* One finite, non-constant row. `bound` (may be NULL) receives the rounding
 * bound of the centred-and-scaled output, NaN for other modes. */
static n4m_status_t snv_row_finite(const n4m_pp_snv_state_t* state, const double* x,
                                   int64_t cols, int64_t denom_count, double* out,
                                   double* bound) {
    const double n = (double)cols;
    const double u = 0x1p-53;
    double amax = 0.0;
    for (int64_t j = 0; j < cols; ++j) amax = snv_max(amax, fabs(x[j]));
    const int e = ilogb(amax);
    const snv_pow2_t down_e = snv_pow2(-e);
    /* Mean as a double-double m_hi + m_lo from the unevaluated Neumaier pair
     * (exact sum within (n u)^2 sum|y|) and the exact fma division remainder.
     * No refinement pass: it would add u mean|y - m|, which dominates when
     * the row's values cancel. */
    snv_acc_t s0 = {0.0, 0.0};
    double abs_sum = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double y = snv_scale(x[j], down_e);
        snv_acc_add(&s0, y);
        abs_sum += fabs(y);
    }
    const double m_hi = s0.sum / n;
    const double m_lo = (fma(-m_hi, n, s0.sum) + s0.comp) / n;
    double abs_dev = 0.0, dmax = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double d = fabs((snv_scale(x[j], down_e) - m_hi) - m_lo);
        abs_dev += d;
        dmax = snv_max(dmax, d);
    }
    if (bound) *bound = (double)NAN;
    /* The apply boundary requires a positive denominator when scaling. */
    const int scale = state->with_std && denom_count > 0 && dmax > 0.0;
    if (!scale) {
        /* Centre only (or no SD available): x - mean at the original scale. */
        const snv_pow2_t up_e = snv_pow2(e);
        for (int64_t j = 0; j < cols; ++j) {
            const double v = state->with_mean
                ? snv_scale((snv_scale(x[j], down_e) - m_hi) - m_lo, up_e) : x[j];
            if (!isfinite(v)) return N4M_ERR_NUMERICAL_FAILURE;
            out[j] = v;
        }
        return N4M_OK;
    }
    /* Deviations rescaled by 2^-k (k = ilogb(max|d|)) before squaring. */
    const int k = ilogb(dmax);
    const snv_pow2_t down_k = snv_pow2(-k);
    snv_acc_t ss = {0.0, 0.0};
    for (int64_t j = 0; j < cols; ++j) {
        const double t = snv_scale((snv_scale(x[j], down_e) - m_hi) - m_lo, down_k);
        snv_acc_add(&ss, t * t);
    }
    const double sd_t = sqrt((ss.sum + ss.comp) / (double)denom_count);
    if (!(sd_t > 0.0) || !isfinite(sd_t)) return N4M_ERR_NUMERICAL_FAILURE;
    double zmax = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        const double y = snv_scale(x[j], down_e);
        double v;
        if (state->with_mean) {
            v = snv_scale((y - m_hi) - m_lo, down_k) / sd_t;
        } else {
            /* x / sd = (y / sd_t) * 2^-k; may legitimately overflow. */
            v = snv_scale(y / sd_t, down_k);
        }
        if (!isfinite(v)) return N4M_ERR_NUMERICAL_FAILURE;
        zmax = snv_max(zmax, fabs(v));
        out[j] = v;
    }
    if (bound && state->with_mean) {
        /* Mean error <= (n u)^2 mean|y| + 2 u^2 |m| (plus 3u A kept as a
         * margin for the deviations); deviation and SD roundings add at most
         * 8u |z|. A = mean|y - m|, sd_y = sd_t 2^k. */
        const double a = abs_dev / n, sd_y = ldexp(sd_t, k);
        *bound = (3.0 * u * a + n * n * u * u * (abs_sum / n) + 2.0 * u * u * fabs(m_hi)) / sd_y +
                 8.0 * u * zmax;
    }
    return N4M_OK;
}

/* Rows and columns that the loops below treat together. */
enum { SNV_LANES = 4, SNV_CHUNK = 64 };

/* Adds the rows of `v` to the accumulators of the lanes. */
static void snv_lanes_sum(const double* v, int64_t cols, double* sum, double* comp) {
    double s[SNV_LANES], c[SNV_LANES];
    for (int l = 0; l < SNV_LANES; ++l) {
        s[l] = sum[l];
        c[l] = comp[l];
    }
    for (int64_t j = 0; j < cols; ++j, v += SNV_LANES) {
        double t[SNV_LANES], z[SNV_LANES];
        /* Knuth's TwoSum: the error of the branches of snv_acc_add, exact too. */
        for (int l = 0; l < SNV_LANES; ++l) t[l] = s[l] + v[l];
        for (int l = 0; l < SNV_LANES; ++l) z[l] = t[l] - s[l];
        for (int l = 0; l < SNV_LANES; ++l) c[l] += (s[l] - (t[l] - z[l])) + (v[l] - z[l]);
        for (int l = 0; l < SNV_LANES; ++l) s[l] = t[l];
    }
    for (int l = 0; l < SNV_LANES; ++l) {
        sum[l] = s[l];
        comp[l] = c[l];
    }
}

/* Four finite, non-constant rows at once, centred and scaled: the operations of
 * snv_row_finite in the same order for each row, so the same bits. The sums of
 * one row are a chain that a processor cannot shorten; four independent chains
 * run together. Returns 0 when a row needs the general path. */
static int snv_four_rows(const double* x, int64_t cols, int64_t denom_count, double* work,
                         double* out) {
    const double n = (double)cols;
    double down[SNV_LANES], sum[SNV_LANES] = {0}, comp[SNV_LANES] = {0};
    double m_hi[SNV_LANES], m_lo[SNV_LANES], dmax[SNV_LANES] = {0};
    for (int l = 0; l < SNV_LANES; ++l) {
        const double* row = x + l * cols;
        double top[4] = {0};
        int constant = 1, finite = 1;
        int64_t j = 0;
        for (; j + 4 <= cols; j += 4) {
            for (int i = 0; i < 4; ++i) {
                const double a = fabs(row[j + i]);
                top[i] = snv_max(top[i], a);
                finite &= a <= DBL_MAX;
                constant &= row[j + i] == row[0];
            }
        }
        for (; j < cols; ++j) {
            const double a = fabs(row[j]);
            top[0] = snv_max(top[0], a);
            finite &= a <= DBL_MAX;
            constant &= row[j] == row[0];
        }
        for (int i = 1; i < 4; ++i) top[0] = snv_max(top[0], top[i]);
        if (!finite || constant) return 0;
        const snv_pow2_t scale = snv_pow2(-ilogb(top[0]));
        if (!scale.exact) return 0;
        down[l] = scale.factor;
    }
    const double *x0 = x, *x1 = x + cols, *x2 = x + 2 * cols, *x3 = x + 3 * cols;
    for (int64_t j = 0; j < cols; ++j) {
        double* y = work + SNV_LANES * j;
        y[0] = x0[j] * down[0];
        y[1] = x1[j] * down[1];
        y[2] = x2[j] * down[2];
        y[3] = x3[j] * down[3];
    }
    snv_lanes_sum(work, cols, sum, comp);
    for (int l = 0; l < SNV_LANES; ++l) {
        m_hi[l] = sum[l] / n;
        m_lo[l] = (fma(-m_hi[l], n, sum[l]) + comp[l]) / n;
        sum[l] = comp[l] = 0.0;
    }
    for (int64_t j = 0; j < cols; ++j) {
        double* y = work + SNV_LANES * j;
        for (int l = 0; l < SNV_LANES; ++l) {
            y[l] = (y[l] - m_hi[l]) - m_lo[l];
            const double d = fabs(y[l]);
            dmax[l] = snv_max(dmax[l], d);
        }
    }
    for (int l = 0; l < SNV_LANES; ++l) {
        const snv_pow2_t scale = snv_pow2(dmax[l] > 0.0 ? -ilogb(dmax[l]) : -2000);
        if (!scale.exact) return 0;
        down[l] = scale.factor;
    }
    for (int64_t j = 0; j < cols; j += SNV_CHUNK) {
        double square[SNV_LANES * SNV_CHUNK];
        const int64_t width = cols - j < SNV_CHUNK ? cols - j : SNV_CHUNK;
        double* y = work + SNV_LANES * j;
        for (int64_t i = 0; i < width; ++i) {
            for (int l = 0; l < SNV_LANES; ++l) {
                const double t = y[SNV_LANES * i + l] * down[l];
                y[SNV_LANES * i + l] = t;
                square[SNV_LANES * i + l] = t * t;
            }
        }
        snv_lanes_sum(square, width, sum, comp);
    }
    for (int l = 0; l < SNV_LANES; ++l) {
        sum[l] = sqrt((sum[l] + comp[l]) / (double)denom_count);
    }
    /* The largest |t| of a row lies in [1, 2), so its SD is positive and t / SD finite. */
    for (int64_t j = 0; j < cols; ++j) {
        double* y = work + SNV_LANES * j;
        for (int l = 0; l < SNV_LANES; ++l) y[l] /= sum[l];
        out[j] = y[0];
        out[cols + j] = y[1];
        out[2 * cols + j] = y[2];
        out[3 * cols + j] = y[3];
    }
    return 1;
}

n4m_status_t n4m_pp_snv_apply_bounded(const n4m_pp_snv_state_t* state,
                                      const double* X, int64_t rows, int64_t cols,
                                      double* out, double* row_bounds) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows > 0 && cols > 0 && state->with_std && state->ddof >= cols) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const int64_t denom_count = (int64_t)cols - (int64_t)state->ddof;
    /* Without the memory for it, the rows go one by one. */
    const int four = state->with_mean && state->with_std && row_bounds == NULL && cols > 0 &&
                     rows >= SNV_LANES;
    double* work = four ? (double*)malloc((size_t)cols * SNV_LANES * sizeof(double)) : NULL;
    n4m_status_t st = N4M_OK;
    int64_t one_by_one = 0; /* rows of a group of four that needs the general path */
    for (int64_t i = 0; i < rows && st == N4M_OK; ++i) {
        if (work != NULL && one_by_one == 0 && rows - i >= SNV_LANES) {
            if (snv_four_rows(X + (size_t)i * (size_t)cols, cols, denom_count, work,
                              out + (size_t)i * (size_t)cols)) {
                i += SNV_LANES - 1;
                continue;
            }
            one_by_one = SNV_LANES;
        }
        if (one_by_one > 0) --one_by_one;
        const double* row_in = X + (size_t)i * (size_t)cols;
        double*       row_out = out + (size_t)i * (size_t)cols;
        double* bound = row_bounds ? row_bounds + i : NULL;
        if (bound) *bound = (double)NAN;
        if (cols == 0) continue;
        int finite = 1;
        for (int64_t j = 0; j < cols && finite; ++j) finite = isfinite(row_in[j]);
        if (!finite) {
            snv_row_nonfinite(state, row_in, cols, denom_count, row_out);
            continue;
        }
        int constant = 1;
        for (int64_t j = 1; j < cols && constant; ++j) constant = row_in[j] == row_in[0];
        if (constant) {
            const int undefined = state->with_std && state->nan_on_zero_spread;
            const double value = undefined ? (double)NAN : state->with_mean ? 0.0 : row_in[0];
            for (int64_t j = 0; j < cols; ++j)
                row_out[j] = undefined || state->with_mean ? value : row_in[j];
            if (bound && state->with_mean && !undefined) *bound = 0.0;
            continue;
        }
        if (!state->with_mean && !state->with_std) {
            for (int64_t j = 0; j < cols; ++j) row_out[j] = row_in[j];
            continue;
        }
        st = snv_row_finite(state, row_in, cols, denom_count, row_out, bound);
    }
    free(work);
    return st;
}

n4m_status_t n4m_pp_snv_apply(const n4m_pp_snv_state_t* state,
                              const double* X, int64_t rows, int64_t cols,
                              double* out) {
    return n4m_pp_snv_apply_bounded(state, X, rows, cols, out, NULL);
}
