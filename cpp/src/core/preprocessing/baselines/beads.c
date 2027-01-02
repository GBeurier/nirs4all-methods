/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * BEADS — Ning & Selesnick 2014.
 *
 * Order-one, L1_v2 recurrence of Ning, Selesnick and Duval,
 * doi:10.1016/j.chemolab.2014.09.014. The host profile also subtracts
 * an endpoint parabola and supports relative-cost early termination.
 */

#include "beads.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define N4M_BEADS_FREQ_CUTOFF 0.005
#define N4M_BEADS_ASYMMETRY 6.0
#define N4M_BEADS_EPS0 1.0e-6
#define N4M_BEADS_EPS1 1.0e-6
#define N4M_BEADS_PI 3.141592653589793238462643383279502884

struct n4m_pp_beads_state_t {
    double  lam_0;
    double  lam_1;
    double  lam_2;
    int32_t max_iter;
    double  tol;
};

n4m_pp_beads_state_t* n4m_pp_beads_state_new(double lam_0, double lam_1,
                                              double lam_2,
                                              int32_t max_iter, double tol) {
    if (!(lam_0 > 0.0) || !(lam_1 > 0.0) || !(lam_2 > 0.0) ||
        max_iter < 0 || !(tol >= 0.0)) {
        return NULL;
    }
    n4m_pp_beads_state_t* s =
        (n4m_pp_beads_state_t*)malloc(sizeof(*s));
    if (s == NULL) return NULL;
    s->lam_0    = lam_0;
    s->lam_1    = lam_1;
    s->lam_2    = lam_2;
    s->max_iter = max_iter;
    s->tol      = tol;
    return s;
}

void n4m_pp_beads_state_free(n4m_pp_beads_state_t* state) {
    free(state);
}

static void tridiagonal_dot(double off, double diag, const double* x, int64_t n,
                            double* out) {
    for (int64_t i = 0; i < n; ++i) {
        double value = diag * x[i];
        if (i > 0) value += off * x[i - 1];
        if (i + 1 < n) value += off * x[i + 1];
        out[i] = value;
    }
}

/* A = B + t C, with C = tridiag(1,2,1). Evaluate H = B A^{-1}
 * as I - t C A^{-1}: differencing the large, smooth solution loses
 * the high-frequency residual. Store each Thomas pivot as w + delta,
 * w = 1-t, so its excess over w never comes from a subtraction. */
static void high_pass(double t, const double* rhs, int64_t n, double* ratios,
                      double* sol, double* out) {
    const double w = 1.0 - t;
    double delta = 1.0 + 3.0 * t;
    for (int64_t i = 0; i < n; ++i) {
        const double pivot = w + delta;
        ratios[i] = w / pivot;
        sol[i] = (rhs[i] + (i ? w * sol[i - 1] : 0.0)) / pivot;
        delta = 4.0 * t + ratios[i] * delta;
    }
    for (int64_t i = n - 2; i >= 0; --i) sol[i] += ratios[i] * sol[i + 1];
    for (int64_t i = 0; i < n; ++i) {
        double low = 2.0 * sol[i];
        if (i > 0) low += sol[i - 1];
        if (i + 1 < n) low += sol[i + 1];
        out[i] = rhs[i] - t * low;
    }
}

static void subtract_endpoint_parabola(const double* y, int64_t n, double* centered) {
    double ymin = y[0];
    for (int64_t i = 1; i < n; ++i) {
        if (y[i] < ymin) ymin = y[i];
    }
    const double y1 = y[0] - ymin;
    const double y2 = y[n - 1] - ymin;
    const double c = 0.5 * (y2 + y1);
    const double b = c - y1;
    const double scale = 2.0 / (double)(n - 1);
    for (int64_t i = 0; i < n; ++i) {
        const double x = -1.0 + scale * (double)i;
        centered[i] = y[i] - (ymin + b * x + c * x * x);
    }
}

/* The longest row of D2*A spans five consecutive columns. Inserting rows
 * by increasing first column confines both the row workspace and R to that
 * bandwidth. The right-hand side is rotated with each row of the operator. */
enum { BEADS_BAND = 5 };

/* The refinement has exactly the same operator. Record its Givens
 * rotations once, including skipped entries and the first pivot of a row. */
typedef struct {
    double c, s;
} rotation;

typedef struct {
    rotation rows[4][BEADS_BAND];
    double gamma, scale, scale2;
} step_rotations;

static void qr_insert(rotation* turns, double* r, double* qty, int64_t n, int64_t first,
                      double row[BEADS_BAND], double target) {
    const int64_t width = n - first < BEADS_BAND ? n - first : BEADS_BAND;
    for (int64_t j = 0; j < width; ++j) {
        if (row[j] == 0.0) {
            turns[j].c = -1.0;
            continue;
        }
        double* rj = r + (size_t)(first + j) * BEADS_BAND;
        if (rj[0] == 0.0) {
            const double sign = copysign(1.0, row[j]);
            for (int64_t k = j; k < width; ++k) rj[k - j] = sign * row[k];
            turns[j] = (rotation){-2.0, sign};
            qty[first + j] = sign * target;
            return;
        }
        double c;
        double s;
        /* Divide by the larger magnitude before taking the norm. */
        if (rj[0] >= fabs(row[j])) {
            const double ratio = row[j] / rj[0];
            c = 1.0 / sqrt(1.0 + ratio * ratio);
            s = c * ratio;
            rj[0] /= c;
        } else {
            const double ratio = rj[0] / row[j];
            s = copysign(1.0 / sqrt(1.0 + ratio * ratio), row[j]);
            c = s * ratio;
            rj[0] = row[j] / s;
        }
        turns[j] = (rotation){c, s};
        for (int64_t k = j + 1; k < width; ++k) {
            double top = rj[k - j];
            rj[k - j] = c * top + s * row[k];
            row[k] = c * row[k] - s * top;
        }
        const double top = qty[first + j];
        qty[first + j] = c * top + s * target;
        target = c * target - s * top;
    }
}

static void rotate_target(const rotation* turns, double* qty, int64_t width, double target) {
    for (int64_t j = 0; j < width; ++j) {
        const double c = turns[j].c;
        if (c == -1.0) continue;
        const double s = turns[j].s;
        if (c == -2.0) {
            qty[j] = s * target;
            return;
        }
        const double top = qty[j];
        qty[j] = c * top + s * target;
        target = c * target - s * top;
    }
}

static void add_tridiagonal_row(double row[BEADS_BAND], int64_t first, int64_t i,
                                int64_t n, double off, double diag, double scale) {
    if (i > 0) row[i - first - 1] += off * scale;
    row[i - first] += diag * scale;
    if (i + 1 < n) row[i - first + 1] += off * scale;
}

/* For u = A^{-1}x, the paper's normal equations have the stacked operator
 * [B; sqrt(2*lam_0*Gamma)*A; sqrt(Lambda)*D*A]. Factor the operator directly
 * to avoid squaring its condition number. The stacked targets reproduce
 * the paper's right-hand side. */
static n4m_status_t beads_step(const n4m_pp_beads_state_t* state, double off,
                              double diag, const double* hy, int64_t n, const double* x,
                              const double* origin, double* r, double* qty, double* sol,
                              double* update, step_rotations* rotations) {
    if (!origin) memset(r, 0, (size_t)n * BEADS_BAND * sizeof(*r));
    memset(qty, 0, (size_t)n * sizeof(*qty));
    const double amplitude = state->lam_0 * (1.0 + N4M_BEADS_ASYMMETRY) / 2.0;
    const double asym_shift = -state->lam_0 * (1.0 - N4M_BEADS_ASYMMETRY) / 2.0;

    for (int64_t i = 0; i < n; ++i) {
        const int64_t first = i > 0 ? i - 1 : 0;
        step_rotations* step = rotations + i;
        if (origin) {
            const int64_t width = n - first < BEADS_BAND ? n - first : BEADS_BAND;
            rotate_target(step->rows[0], qty + first, width, hy[i]);
            rotate_target(step->rows[1], qty + first, width,
                          asym_shift / step->gamma - step->gamma * origin[i]);
            if (i + 1 < n) {
                const double shift = origin[i + 1] - origin[i];
                rotate_target(step->rows[2], qty + first, width, -step->scale * shift);
                if (i + 2 < n) {
                    const double shift2 = (origin[i + 2] - origin[i + 1]) - shift;
                    rotate_target(step->rows[3], qty + first, width, -step->scale2 * shift2);
                }
            }
            continue;
        }
        double row[BEADS_BAND] = {0};
        add_tridiagonal_row(row, first, i, n, -1.0, 2.0, 1.0);
        qr_insert(step->rows[0], r, qty, n, first, row, hy[i]);

        memset(row, 0, sizeof(row));
        const double gamma = sqrt(amplitude / fmax(fabs(x[i]), N4M_BEADS_EPS0));
        add_tridiagonal_row(row, first, i, n, off, diag, gamma);
        const double target = asym_shift / gamma;
        step->gamma = gamma;
        qr_insert(step->rows[1], r, qty, n, first, row, target);

        if (i + 1 < n) {
            const double d1 = x[i + 1] - x[i];
            const double scale = sqrt(state->lam_1 / (fabs(d1) + N4M_BEADS_EPS1));
            memset(row, 0, sizeof(row));
            add_tridiagonal_row(row, first, i, n, off, diag, -1.0);
            add_tridiagonal_row(row, first, i + 1, n, off, diag, 1.0);
            for (int j = 0; j < BEADS_BAND; ++j) row[j] *= scale;
            step->scale = scale;
            qr_insert(step->rows[2], r, qty, n, first, row, -scale * 0.0);
            if (i + 2 < n) {
                const double d2 = (x[i + 2] - x[i + 1]) - d1;
                const double scale2 = sqrt(state->lam_2 / (fabs(d2) + N4M_BEADS_EPS1));
                memset(row, 0, sizeof(row));
                add_tridiagonal_row(row, first, i, n, off, diag, 1.0);
                add_tridiagonal_row(row, first, i + 1, n, off, diag, -2.0);
                add_tridiagonal_row(row, first, i + 2, n, off, diag, 1.0);
                for (int j = 0; j < BEADS_BAND; ++j) row[j] *= scale2;
                step->scale2 = scale2;
                qr_insert(step->rows[3], r, qty, n, first, row, -scale2 * 0.0);
            }
        }
    }

    for (int64_t i = n - 1; i >= 0; --i) {
        const double* ri = r + (size_t)i * BEADS_BAND;
        if (!(ri[0] > DBL_EPSILON)) return N4M_ERR_INVALID_ARGUMENT;
        double value = qty[i];
        for (int64_t k = 1; k < BEADS_BAND && k < n - i; ++k) {
            value -= ri[k] * sol[i + k];
        }
        sol[i] = value / ri[0];
    }
    tridiagonal_dot(off, diag, sol, n, update);
    return N4M_OK;
}

static double beads_theta(const double* x, int64_t n) {
    const double asym = N4M_BEADS_ASYMMETRY;
    double theta = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double xi = x[i];
        if (xi > N4M_BEADS_EPS0) {
            theta += xi;
        } else if (xi < -N4M_BEADS_EPS0) {
            theta -= asym * xi;
        } else {
            theta += ((1.0 + asym) / (4.0 * N4M_BEADS_EPS0)) * xi * xi
                + ((1.0 - asym) / 2.0) * xi
                + N4M_BEADS_EPS0 * (1.0 + asym) / 4.0;
        }
    }
    return theta;
}

static double beads_loss(double difference) {
    const double x = fabs(difference);
    return x - N4M_BEADS_EPS1 * log(x + N4M_BEADS_EPS1);
}

static double beads_difference_cost(const n4m_pp_beads_state_t* state,
                                    const double* x, int64_t n) {
    double d1 = x[1] - x[0];
    double first = beads_loss(d1);
    double second = 0.0;
    for (int64_t i = 2; i < n; ++i) {
        const double next = x[i] - x[i - 1];
        first += beads_loss(next);
        second += beads_loss(next - d1);
        d1 = next;
    }
    return state->lam_1 * first + state->lam_2 * second;
}

static double dot_self(const double* x, int64_t n) {
    double total = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        total += x[i] * x[i];
    }
    return total;
}
n4m_status_t n4m_pp_beads_state_apply(const n4m_pp_beads_state_t* state,
                                       const double* X,
                                       int64_t rows, int64_t cols,
                                       double* out) {
    if (state == NULL || X == NULL || out == NULL) {
        return N4M_ERR_NULL_POINTER;
    }
    if (rows < 0 || cols < 0) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (rows == 0 || cols == 0) {
        return N4M_OK;
    }
    if (cols < 3) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    const int64_t n = cols;
    enum { WORK_COLS = BEADS_BAND + 8 };
    if ((uint64_t)n > SIZE_MAX / (WORK_COLS * sizeof(double) + sizeof(step_rotations))) {
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double* work = (double*)malloc((size_t)n * WORK_COLS * sizeof(double));
    if (work == NULL) return N4M_ERR_OUT_OF_MEMORY;
    step_rotations* rotations = (step_rotations*)malloc((size_t)n * sizeof(step_rotations));
    if (rotations == NULL) {
        free(work);
        return N4M_ERR_OUT_OF_MEMORY;
    }
    double* centered = work;
    double* x = centered + n;
    double* hy = x + n;
    double* diff = hy + n;
    double* hd = diff + n;
    double* sol = hd + n;
    double* cprime = sol + n;
    double* peaks = cprime + n;
    double* r = peaks + n;

    const double tangent = tan(N4M_BEADS_PI * N4M_BEADS_FREQ_CUTOFF);
    const double t = tangent * tangent;
    const double off = -1.0 + t;
    const double diag = 2.0 + 2.0 * t;
    n4m_status_t st = N4M_OK;
    for (int64_t row = 0; row < rows; ++row) {
        const double* y = X + (size_t)row * (size_t)n;
        subtract_endpoint_parabola(y, n, centered);
        memcpy(x, centered, (size_t)n * sizeof(double));

        high_pass(t, centered, n, cprime, sol, hy);

        double cost_old = 0.0;
        for (int64_t it = 0; it <= state->max_iter; ++it) {
            st = beads_step(state, off, diag, hy, n, x, NULL, r, diff, sol, peaks, rotations);
            if (st != N4M_OK) break;
            /* A*u cancels large neighbouring values. Refine in peak coordinates
             * with the same weights, solving for a small correction instead of
             * propagating the reconstruction error into the next reweighting. */
            for (int64_t i = 0; i < n; ++i) diff[i] = centered[i] - peaks[i];
            high_pass(t, diff, n, cprime, sol, hd);
            st = beads_step(state, off, diag, hd, n, x, peaks, r, diff, sol, x, rotations);
            if (st != N4M_OK) break;
            for (int64_t i = 0; i < n; ++i) x[i] += peaks[i];
            if (it == state->max_iter || state->tol > 0.0) {
                for (int64_t i = 0; i < n; ++i) diff[i] = centered[i] - x[i];
                high_pass(t, diff, n, cprime, sol, hd);
            }
            if (state->tol > 0.0) {
                const double cost = 0.5 * dot_self(hd, n)
                    + state->lam_0 * beads_theta(x, n) + beads_difference_cost(state, x, n);
                const double denom = fmax(fabs(cost_old), DBL_EPSILON);
                if (fabs(cost - cost_old) / denom < state->tol) break;
                cost_old = cost;
            }
        }
        if (st != N4M_OK) break;

        double* output = out + (size_t)row * (size_t)n;
        for (int64_t i = 0; i < n; ++i) output[i] = x[i] + hd[i];
    }

    free(rotations);
    free(work);
    return st;
}
