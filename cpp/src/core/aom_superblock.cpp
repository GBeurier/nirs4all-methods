// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Sums, means and the argmin follow the numpy order of the n4m reference
// (pairwise sums over contiguous buffers, sequential column means, first
// minimum); the Ridge, PLS and Ridge-PLS heads are the native kernels the
// reference calls.

#include "core/aom_superblock.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "core/aom_operators.hpp"
#include "core/common/linalg.hpp"
#include "core/common/nonnegative_qp.hpp"
#include "core/common/pairwise.h"
#include "core/common/pairwise_sum.h"
#include "core/common/svd.h"
#include "core/config.hpp"
#include "core/extra_pls.hpp"
#include "core/model.hpp"
#include "core/ridge.hpp"
#include <string>
#include "core/sweep.hpp"

namespace n4m::core {
namespace {

using Vec = std::vector<double>;
using Index = std::vector<std::size_t>;


n4m_matrix_view_t view_of(Vec& v, std::size_t rows, std::size_t cols) noexcept {
    n4m_matrix_view_t view{};
    view.data = v.data();
    view.rows = static_cast<std::int64_t>(rows);
    view.cols = static_cast<std::int64_t>(cols);
    view.row_stride = view.cols;
    view.col_stride = 1;
    view.dtype = N4M_DTYPE_F64;
    return view;
}

n4m_status_t dense(Context& ctx, const n4m_matrix_view_t& V, const char* name, Vec& out) {
    if (V.dtype != N4M_DTYPE_F64 || V.data == nullptr || V.rows <= 0 || V.cols <= 0) {
        ctx.set_errorf("%s must be a non-empty float64 matrix", name);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto* src = static_cast<const double*>(V.data);
    out.resize(static_cast<std::size_t>(V.rows * V.cols));
    for (std::int64_t i = 0; i < V.rows; ++i) {
        for (std::int64_t j = 0; j < V.cols; ++j) {
            out[static_cast<std::size_t>(i * V.cols + j)] =
                src[i * V.row_stride + j * V.col_stride];
        }
    }
    return N4M_OK;
}

double mean_of(const Vec& v) {
    return n4m_pairwise_sum(v.data(), v.size()) / static_cast<double>(v.size());
}

// Column means with rows accumulated in order (numpy mean over axis 0).
Vec column_means(const Vec& A, std::size_t rows, std::size_t cols) {
    Vec m(cols, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) m[j] += A[i * cols + j];
    }
    for (double& v : m) v /= static_cast<double>(rows);
    return m;
}

Vec centered(const Vec& A, std::size_t rows, std::size_t cols, bool center) {
    Vec out(A);
    if (!center) return out;
    const Vec m = column_means(A, rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) out[i * cols + j] -= m[j];
    }
    return out;
}

Vec take_rows(const Vec& A, std::size_t cols, const Index& rows) {
    Vec out(rows.size() * cols);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::copy_n(A.begin() + static_cast<std::ptrdiff_t>(rows[r] * cols), cols,
                    out.begin() + static_cast<std::ptrdiff_t>(r * cols));
    }
    return out;
}

double inner_product_of(const Vec& a, const Vec& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

double frobenius(const Vec& A) {
    double acc = 0.0;
    for (double v : A) acc += v * v;
    return std::sqrt(acc);
}

// A A^T of a rows x cols matrix, exactly symmetric.
Vec gram(const Vec& A, std::size_t rows, std::size_t cols) {
    Vec K(rows * rows);
    const auto n = static_cast<std::int64_t>(rows);
    const auto p = static_cast<std::int64_t>(cols);
    if (n4m_multiply_add(n, n, p, 1.0, {A.data(), p, 1}, {A.data(), 1, p}, K.data(), n,
                         N4M_UPPER) != N4M_OK) {
        throw std::bad_alloc();
    }
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = 0; k < i; ++k) K[i * rows + k] = K[k * rows + i];
    }
    return K;
}

// ||A A^T||_F = ||A^T A||_F, from the smaller of the two.
double gram_norm(const Vec& A, std::size_t rows, std::size_t cols) {
    if (rows <= cols) return frobenius(gram(A, rows, cols));
    Vec G(cols * cols);
    linalg::gemm(linalg::Trans_Yes, linalg::Trans_No, cols, cols, rows, 1.0, A.data(), cols,
                 A.data(), cols, 0.0, G.data(), cols);
    return frobenius(G);
}

// A^T B for A (rows x p) and B (rows x q).
Vec cross_product(const Vec& A, const Vec& B, std::size_t rows, std::size_t p, std::size_t q) {
    Vec C(p * q);
    linalg::gemm(linalg::Trans_Yes, linalg::Trans_No, p, q, rows, 1.0, A.data(), p, B.data(), q, 0.0,
                 C.data(), q);
    return C;
}

// Alignment of the kernels K = X X^T and T = Y Y^T, <K, T>_F / (||K|| ||T||), zero when
// either norm vanishes. <K, T>_F = ||X^T Y||_F^2 needs no matrix of rows x rows.
double alignment(double product_norm, double k_norm, double t_norm) {
    if (!(k_norm > 0.0 && t_norm > 0.0)) return 0.0;
    return product_norm * product_norm / (k_norm * t_norm);
}

// Indices by decreasing score, ties in index order.
Index order_desc(const Vec& scores) {
    Index idx(scores.size());
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::stable_sort(idx.begin(), idx.end(),
                     [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
    return idx;
}

struct Fold {
    Index train;
    Index valid;
};

n4m_status_t make_folds(Context& ctx, const std::vector<std::int32_t>& ids, std::size_t n,
                        std::vector<Fold>& out) {
    if (ids.size() != n) {
        ctx.set_error("fold_ids length must match X rows");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const std::int32_t k = 1 + *std::max_element(ids.begin(), ids.end());
    std::vector<Fold> folds(static_cast<std::size_t>(k));
    for (std::size_t f = 0; f < folds.size(); ++f) {
        for (std::size_t i = 0; i < n; ++i) {
            (static_cast<std::size_t>(ids[i]) == f ? folds[f].valid : folds[f].train).push_back(i);
        }
        if (folds[f].train.empty() || folds[f].valid.empty()) {
            ctx.set_error("every fold must contain train and validation rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    out = std::move(folds);
    return N4M_OK;
}

std::size_t min_train_rows(const std::vector<Fold>& folds) {
    std::size_t m = std::numeric_limits<std::size_t>::max();
    for (const Fold& f : folds) m = std::min(m, f.train.size());
    return m;
}

n4m_status_t check_components(Context& ctx, const std::vector<std::int32_t>& components,
                              std::size_t min_train, std::size_t width) {
    if (components.empty()) {
        ctx.set_error("pls_components must contain at least one value");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (min_train < 2) {
        ctx.set_error("every train fold must contain at least 2 rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::size_t max_components = std::min(min_train - 1, width);
    for (std::int32_t c : components) {
        if (c < 1 || static_cast<std::size_t>(c) > max_components) {
            ctx.set_error("PLS components must be in [1, min(train_rows - 1, features)]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

n4m_status_t check_lambdas(Context& ctx, const std::vector<double>& lambdas, bool strict,
                           const char* message) {
    bool ok = !lambdas.empty();
    for (double v : lambdas) ok = ok && std::isfinite(v) && (strict ? v > 0.0 : v >= 0.0);
    if (!ok) {
        ctx.set_error(message);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

// Outputs of `ops[which[k]]` on A (rows x cols), one row-major block each.
n4m_status_t operator_outputs(Context& ctx, const std::vector<OperatorEntry>& ops,
                              const Index& which, Vec& A, std::size_t rows, std::size_t cols,
                              std::vector<Vec>& out) {
    std::vector<Vec> blocks(which.size());
    const n4m_matrix_view_t view = view_of(A, rows, cols);
    for (std::size_t k = 0; k < which.size(); ++k) {
        const n4m_status_t st = transform_aom_strict_operator(ctx, ops[which[k]], view, blocks[k]);
        if (st != N4M_OK) return st;
    }
    out = std::move(blocks);
    return N4M_OK;
}

// Blocks side by side: row i of block k at columns k * p .. (k + 1) * p.
Vec superblock(const std::vector<Vec>& blocks, std::size_t rows, std::size_t p) {
    const std::size_t width = blocks.size() * p;
    Vec Z(rows * width);
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        for (std::size_t i = 0; i < rows; ++i) {
            std::copy_n(blocks[k].begin() + static_cast<std::ptrdiff_t>(i * p), p,
                        Z.begin() + static_cast<std::ptrdiff_t>(i * width + k * p));
        }
    }
    return Z;
}

// Train-fold column means and per-block factors; a factor multiplies its block
// after centering.
struct Scaling {
    Vec mean;
    Vec factors;
};

void scale_blocks(Vec& Z, std::size_t rows, std::size_t p, const Vec& factors) {
    const std::size_t width = factors.size() * p;
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = 0; k < factors.size(); ++k) {
            for (std::size_t j = 0; j < p; ++j) Z[i * width + k * p + j] *= factors[k];
        }
    }
}

void subtract_mean(Vec& Z, std::size_t rows, const Vec& mean) {
    const std::size_t width = mean.size();
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < width; ++j) Z[i * width + j] -= mean[j];
    }
}

// The RMS below which a block holds only the rounding of the largest one.
double block_rms_floor(double largest_mean_square) { return 1e-12 * std::sqrt(largest_mean_square); }

// Centers Z in place (when center) and scales each block to unit RMS (when
// rms and the block is above the rounding of the largest one).
Scaling center_scale(Vec& Z, std::size_t rows, std::size_t n_blocks, std::size_t p, bool center,
                     bool rms) {
    const std::size_t width = n_blocks * p;
    Scaling s;
    double largest = 0.0;
    if (rms) {
        Vec squares(n_blocks, 0.0);
        for (std::size_t i = 0; i < Z.size(); ++i) squares[i % width / p] += Z[i] * Z[i];
        largest = *std::max_element(squares.begin(), squares.end()) / static_cast<double>(rows * p);
    }
    s.mean = center ? column_means(Z, rows, width) : Vec(width, 0.0);
    subtract_mean(Z, rows, s.mean);
    s.factors.assign(n_blocks, 1.0);
    if (rms) {
        Vec sq(rows * p);
        for (std::size_t k = 0; k < n_blocks; ++k) {
            for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t j = 0; j < p; ++j) {
                    const double v = Z[i * width + k * p + j];
                    sq[i * p + j] = v * v;
                }
            }
            const double r = std::sqrt(mean_of(sq));
            if (r > block_rms_floor(largest)) s.factors[k] = 1.0 / r;
        }
    }
    scale_blocks(Z, rows, p, s.factors);
    return s;
}

// Kernel-target alignment of every block and the non-negative simplex weights
// of the top_k blocks.
void mkl_weights(const std::vector<Vec>& blocks, std::size_t rows, std::size_t p, const Vec& Y,
                 std::size_t q, std::int32_t top_k, bool center_x, bool center_y, Vec& weights,
                 Vec& scores) {
    const std::size_t n_ops = blocks.size();
    const std::size_t keep = std::min(static_cast<std::size_t>(top_k), n_ops);
    const Vec yc = centered(Y, rows, q, center_y);
    const double yy_norm = gram_norm(yc, rows, q);
    scores.assign(n_ops, 0.0);
    for (std::size_t b = 0; b < n_ops; ++b) {
        const Vec block = centered(blocks[b], rows, p, center_x);
        scores[b] = alignment(frobenius(cross_product(block, yc, rows, p, q)),
                              gram_norm(block, rows, p), yy_norm);
    }
    const Index order = order_desc(scores);
    Vec positive(n_ops, 0.0);
    for (std::size_t r = 0; r < keep; ++r) positive[order[r]] = std::max(scores[order[r]], 0.0);
    const double total = n4m_pairwise_sum(positive.data(), n_ops);
    weights.assign(n_ops, 0.0);
    if (total > 0.0) {
        for (std::size_t b = 0; b < n_ops; ++b) weights[b] = positive[b] / total;
    } else {
        for (std::size_t r = 0; r < keep; ++r) weights[order[r]] = 1.0 / static_cast<double>(keep);
    }
}

// Operator family of a strict-linear kind (per-family cap of the screen).
int family_of(n4m_operator_kind_t kind) {
    switch (kind) {
        case N4M_OP_IDENTITY: return 0;
        case N4M_OP_SAVGOL_SMOOTH: return 1;
        case N4M_OP_SAVGOL_DERIVATIVE: return 2;
        case N4M_OP_NORRIS_WILLIAMS: return 3;
        case N4M_OP_FINITE_DIFFERENCE: return 4;
        case N4M_OP_DETREND_POLY: return 5;
        case N4M_OP_WHITTAKER: return 6;
        case N4M_OP_GAUSSIAN: return 7;
        case N4M_OP_FCK: return 8;
        default: return 9;
    }
}

Vec unit_interval(const Vec& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    Vec out(v.size(), 0.0);
    if (*hi <= *lo) return out;
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = (v[i] - *lo) / (*hi - *lo);
    return out;
}

// Active screen: response signatures scale_b * Z_b' y_c scored by squared
// norm, kernel-target alignment or both, then a greedy pick by decreasing
// score that skips a block whose unit signature is too collinear with a kept
// one or whose family is full. Identity is kept first when requested.
Index active_screen(const std::vector<Vec>& blocks, const std::vector<OperatorEntry>& ops,
                    std::size_t rows, std::size_t p, const Vec& Y, std::size_t q,
                    const SuperblockOptions& o, Vec& scores) {
    const std::size_t n_ops = blocks.size();
    const std::size_t cap = std::min(static_cast<std::size_t>(o.active_top_m), n_ops);
    const Vec yc = centered(Y, rows, q, o.center_y);
    const double yy_norm = gram_norm(yc, rows, q);
    const bool with_kta = o.active_score != ActiveScore::kNorm;
    Vec norm_scores(n_ops, 0.0), kta_scores(n_ops, 0.0);
    std::vector<Vec> signatures(n_ops);
    double largest = 0.0;
    for (const Vec& block : blocks) {
        largest = std::max(largest, inner_product_of(block, block) / static_cast<double>(block.size()));
    }
    for (std::size_t b = 0; b < n_ops; ++b) {
        const Vec block = centered(blocks[b], rows, p, o.center_x);
        double scale = 1.0;
        if (o.rms_scaling) {
            Vec sq(block.size());
            for (std::size_t i = 0; i < block.size(); ++i) sq[i] = block[i] * block[i];
            const double r = std::sqrt(mean_of(sq));
            if (r > block_rms_floor(largest)) scale = 1.0 / r;
        }
        Vec& sig = signatures[b];
        sig = cross_product(block, yc, rows, p, q);
        for (double& v : sig) v *= scale;
        const double norm = frobenius(sig);
        norm_scores[b] = norm * norm;
        if (with_kta)
            kta_scores[b] = alignment(norm, scale * scale * gram_norm(block, rows, p), yy_norm);
    }
    if (o.active_score == ActiveScore::kNorm) {
        scores = norm_scores;
    } else if (o.active_score == ActiveScore::kKta) {
        scores = kta_scores;
    } else {
        const Vec a = unit_interval(norm_scores), b = unit_interval(kta_scores);
        scores.assign(n_ops, 0.0);
        for (std::size_t i = 0; i < n_ops; ++i) scores[i] = a[i] + b[i];
    }

    Index selected;
    std::vector<Vec> units;
    std::vector<std::int32_t> family_count(10, 0);
    auto add = [&](std::size_t idx) {
        if (std::find(selected.begin(), selected.end(), idx) != selected.end()) return;
        const Vec& sig = signatures[idx];
        const double norm = frobenius(sig);
        Vec unit(sig);
        if (norm > 0.0) {
            for (double& v : unit) v /= norm;
        }
        for (const Vec& prev : units) {
            double dot = 0.0;
            for (std::size_t i = 0; i < unit.size(); ++i) dot += unit[i] * prev[i];
            if (norm > 0.0 && std::fabs(dot) >= o.active_diversity_threshold) return;
        }
        if (o.active_max_per_family > 0) {
            std::int32_t& count =
                family_count[static_cast<std::size_t>(family_of(ops[idx].kind))];
            if (count >= o.active_max_per_family) return;
            ++count;
        }
        selected.push_back(idx);
        units.push_back(std::move(unit));
    };
    if (o.keep_identity) {
        for (std::size_t b = 0; b < n_ops; ++b) {
            if (ops[b].kind == N4M_OP_IDENTITY) {
                add(b);
                break;
            }
        }
    }
    for (std::size_t idx : order_desc(scores)) {
        if (selected.size() >= cap) break;
        add(idx);
    }
    if (selected.empty()) {
        selected.push_back(static_cast<std::size_t>(
            std::max_element(scores.begin(), scores.end()) - scores.begin()));
    }
    selected.resize(std::min(selected.size(), cap));
    return selected;
}

// A fitted head: predictions on its design are Z beta + offset.
struct Head {
    Vec beta;
    Vec offset;
};

struct HeadSpec {
    SuperblockHead kind;
    bool center_x;  // Ridge-PLS
    bool center_y;
    std::int32_t components;
    double lambda;
    bool score_ridge{false};
    bool relative_alpha{false};
    double exponent{0};
};

// What the heads of a grid on the same Z have in common.
struct SharedFit {
    Vec product;             // Ridge
    RowReduction reduction;  // Ridge-PLS
};

// `prefixes` receives the heads with 1, 2, ... components, when the solver has them.
n4m_status_t fit_head(Context& ctx, const HeadSpec& h, Vec& Z, std::size_t rows, std::size_t cols,
                      const Vec& Y, std::size_t q, Head& out,
                      std::vector<Head>* prefixes = nullptr, SharedFit* shared = nullptr) {
    Config cfg;
    cfg.scale_x = 0;
    cfg.scale_y = 0;
    const n4m_matrix_view_t Zv = view_of(Z, rows, cols);
    if (h.kind == SuperblockHead::kRidge) {
        out.offset = h.center_y ? column_means(Y, rows, q) : Vec(q, 0.0);
        Vec Yc(Y);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t t = 0; t < q; ++t) Yc[i * q + t] -= out.offset[t];
        }
        cfg.center_x = 0;
        cfg.center_y = 0;
        RidgeResult r;
        const n4m_status_t st = fit_ridge(ctx, cfg, Zv, view_of(Yc, rows, q), h.lambda,
                                          RidgeSolver::kAuto, cfg.ridge_fit_intercept != 0, r,
                                          shared != nullptr ? &shared->product : nullptr);
        out.beta = std::move(r.coefficients);
        return st;
    }
    Vec Ym(Y);
    if (h.kind == SuperblockHead::kPls) {
        cfg.center_x = 0;
        cfg.center_y = h.center_y ? 1 : 0;
        SweepResult r;
        std::vector<std::pair<Vec, Vec>> path;
        const n4m_status_t st = run_moment_final_fit(ctx, cfg, Zv, view_of(Ym, rows, q), 1,
                                                     static_cast<double>(h.components), r, &path);
        if (st == N4M_OK && prefixes != nullptr) {
            for (auto& [beta, offset] : path) prefixes->push_back({std::move(beta), std::move(offset)});
        }
        out.beta = std::move(r.coefficients);
        out.offset = std::move(r.intercept);
        return st;
    }
    cfg.n_components = h.components;
    cfg.center_x = h.center_x ? 1 : 0;
    cfg.center_y = h.center_y ? 1 : 0;
    if (h.score_ridge) {
        cfg.store_scores = 1;
        cfg.solver = N4M_SOLVER_NIPALS;
        cfg.algorithm = N4M_ALGO_PLS_REGRESSION;
        std::unique_ptr<Model> model;
        const auto st = fit_model(ctx, cfg, Zv, view_of(Ym, rows, q), model);
        if (st != N4M_OK) return st;
        const auto k = static_cast<std::size_t>(h.components);
        Vec energy(k);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t a = 0; a < k; ++a) {
                const double t = model->scores_t[i * k + a];
                energy[a] += t * t;
            }
        double penalty = h.lambda;
        if (h.relative_alpha) {
            Vec ordered(energy);
            std::sort(ordered.begin(), ordered.end());
            penalty *= 0.5 * ordered[k / 2] + 0.5 * ordered[(k - 1) / 2];
        }
        // Orthogonal scores make the ridge normal matrix diagonal.
        out.beta.assign(cols * q, 0.0);
        out.offset = model->y_mean;
        for (std::size_t a = 0; a < k; ++a) {
            if (!(energy[a] > 0.0)) continue;
            const double lambda = penalty * std::pow(static_cast<double>(a + 1), h.exponent);
            if (!std::isfinite(lambda)) return N4M_ERR_NUMERICAL_FAILURE;
            const double factor = energy[a] / (energy[a] + lambda);
            for (std::size_t j = 0; j < cols; ++j)
                for (std::size_t t = 0; t < q; ++t)
                    out.beta[j * q + t] += model->rotations_r[j * k + a] * factor
                        * model->y_loadings_q[t * k + a];
        }
        for (std::size_t j = 0; j < cols; ++j)
            for (std::size_t t = 0; t < q; ++t)
                out.offset[t] -= model->x_mean[j] * out.beta[j * q + t];
        return N4M_OK;
    }
    WeightedPlsResult r;
    std::vector<Vec> path;
    const n4m_status_t st = fit_ridge_pls(ctx, cfg, Zv, view_of(Ym, rows, q), h.lambda, r,
                                          prefixes != nullptr ? &path : nullptr,
                                          shared != nullptr ? &shared->reduction : nullptr);
    if (st != N4M_OK) return st;
    const auto head_of = [&](Vec beta) {
        Vec offset(q);
        for (std::size_t t = 0; t < q; ++t) {
            double dot = 0.0;
            for (std::size_t j = 0; j < cols; ++j) dot += r.x_mean[j] * beta[j * q + t];
            offset[t] = r.y_mean[t] - dot;
        }
        return Head{std::move(beta), std::move(offset)};
    };
    out = head_of(std::move(r.coefficients));
    for (Vec& beta : path) prefixes->push_back(head_of(std::move(beta)));
    return N4M_OK;
}

// Every head of the grid on one training set. The first components of a PLS do
// not depend on the next ones, so one fit of the largest count gives the smaller
// counts of the same lambda. With `skip_failed`, a count above one that the
// solver cannot compute leaves an empty head.
n4m_status_t fit_heads(Context& ctx, const std::vector<HeadSpec>& grid, bool skip_failed, Vec& Z,
                       std::size_t rows, std::size_t cols, const Vec& Y, std::size_t q,
                       std::vector<Head>& heads) {
    heads.assign(grid.size(), {});
    Index order(grid.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return grid[a].components > grid[b].components;
    });
    SharedFit shared;
    for (std::size_t c : order) {
        if (!heads[c].beta.empty()) continue;
        std::vector<Head> prefixes;
        const auto st = fit_head(ctx, grid[c], Z, rows, cols, Y, q, heads[c], &prefixes, &shared);
        if (st == N4M_ERR_NUMERICAL_FAILURE && skip_failed && grid[c].components > 1) {
            heads[c] = {};
            continue;
        }
        if (st != N4M_OK) return st;
        for (std::size_t s = 0; s < grid.size() && !prefixes.empty(); ++s) {
            const auto k = static_cast<std::size_t>(grid[s].components);
            if (heads[s].beta.empty() && grid[s].lambda == grid[c].lambda && k <= prefixes.size())
                heads[s] = prefixes[k - 1];
        }
    }
    return N4M_OK;
}

// Z beta + offset for rows of Z, written at `rows_out` of `out` (n x q).
void predict_rows(const Vec& Z, std::size_t cols, const Head& h, std::size_t q,
                  const Index& rows_out, Vec& out) {
    for (std::size_t r = 0; r < rows_out.size(); ++r) {
        for (std::size_t t = 0; t < q; ++t) {
            double acc = 0.0;
            for (std::size_t j = 0; j < cols; ++j) acc += Z[r * cols + j] * h.beta[j * q + t];
            out[rows_out[r] * q + t] = acc + h.offset[t];
        }
    }
}

// Held-out rows (`rows_out` of each oof) of every Ridge candidate from the smaller Gram
// matrix G of the training rows:
// wide block: Zva Ztr' (G + lambda I)^-1 (Y - mean) + mean, with G = Ztr Ztr',
// otherwise:  Zva (G + lambda I)^-1 Ztr' (Y - mean) + mean, with G = Ztr' Ztr.
// A few penalties take one Cholesky factor each. Many of them, or a G + lambda I that is
// not positive definite to rounding, share one eigendecomposition of G.
n4m_status_t ridge_path(const std::vector<HeadSpec>& grid, const Vec& Ztr, const Vec& Zva,
                        std::size_t cols, const Vec& Y, std::size_t q, const Index& rows_out,
                        std::vector<Vec>& oof) {
    const std::size_t n = Y.size() / q, m = rows_out.size(), k = std::min(n, cols);
    const bool wide = cols > n;
    Vec G(k * k);
    linalg::gemm(wide ? linalg::Trans_No : linalg::Trans_Yes,
                 wide ? linalg::Trans_Yes : linalg::Trans_No, k, k, wide ? cols : n, 1.0,
                 Ztr.data(), cols, Ztr.data(), cols, 0.0, G.data(), k);
    const Vec mean = grid.front().center_y ? column_means(Y, n, q) : Vec(q, 0.0);
    Vec Yc(Y);
    subtract_mean(Yc, n, mean);
    Vec valid, target;  // Zva and Y - mean in the coordinates of the Gram matrix
    if (wide) {
        valid.resize(m * k);
        linalg::gemm(linalg::Trans_No, linalg::Trans_Yes, m, k, cols, 1.0, Zva.data(), cols,
                     Ztr.data(), cols, 0.0, valid.data(), k);
    } else {
        target.resize(k * q);
        linalg::gemm(linalg::Trans_Yes, linalg::Trans_No, k, q, n, 1.0, Ztr.data(), cols,
                     Yc.data(), q, 0.0, target.data(), q);
    }
    const Vec& rows = wide ? valid : Zva;
    const auto order = static_cast<std::int64_t>(k);
    constexpr std::size_t kMaxFactors = 16;
    std::size_t done = 0;
    for (; grid.size() <= kMaxFactors && done < grid.size(); ++done) {
        Vec factor(G), solution(wide ? Yc : target), predicted(m * q);
        for (std::size_t a = 0; a < k; ++a) factor[a * k + a] += grid[done].lambda;
        n4m_status_t st = n4m_cholesky(factor.data(), order);
        if (st == N4M_OK)
            st = n4m_cholesky_solve(factor.data(), order, solution.data(),
                                    static_cast<std::int64_t>(q));
        if (st == N4M_ERR_NUMERICAL_FAILURE) break;
        if (st != N4M_OK) return st;
        linalg::gemm(linalg::Trans_No, linalg::Trans_No, m, q, k, 1.0, rows.data(), k,
                     solution.data(), q, 0.0, predicted.data(), q);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t t = 0; t < q; ++t)
                oof[done][rows_out[i] * q + t] = predicted[i * q + t] + mean[t];
        }
    }
    if (done == grid.size()) return N4M_OK;
    Vec s(k), V(k * k), left(m * k), right(k * q);
    const n4m_status_t st = n4m_symmetric_eigh(G.data(), order, s.data(), V.data());
    if (st != N4M_OK) return st;
    linalg::gemm(linalg::Trans_No, linalg::Trans_No, m, k, k, 1.0, rows.data(), k,
                 V.data(), k, 0.0, left.data(), k);
    linalg::gemm(linalg::Trans_Yes, linalg::Trans_No, k, q, k, 1.0, V.data(), k,
                 (wide ? Yc : target).data(), q, 0.0, right.data(), q);
    for (std::size_t c = done; c < grid.size(); ++c) {
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t t = 0; t < q; ++t) {
                double acc = 0.0;
                for (std::size_t a = 0; a < k; ++a) {
                    acc += left[i * k + a] * right[a * q + t] /
                           (std::max(s[a], 0.0) + grid[c].lambda);
                }
                oof[c][rows_out[i] * q + t] = acc + mean[t];
            }
        }
    }
    return N4M_OK;
}

Index iota_index(std::size_t n) {
    Index idx(n);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    return idx;
}

double rmse(const Vec& Y, const Vec& P) {
    Vec sq(Y.size());
    for (std::size_t i = 0; i < Y.size(); ++i) {
        const double r = Y[i] - P[i];
        sq[i] = r * r;
    }
    return std::sqrt(mean_of(sq));
}

// First minimum, a NaN winning as in numpy.argmin.
std::size_t argmin(const Vec& v) {
    std::size_t best = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i])) return i;
        if (v[i] < v[best]) best = i;
    }
    return best;
}

// The superblock design of one set of rows: the selected operator outputs,
// centered and scaled (train rows fit the scaling, other rows reuse it), with
// the MKL weights folded into the block factors.
struct Design {
    Index ops;  // operator index of each block
    Scaling scaling;
    std::vector<Vec> kernels;  // explicitly requested calibration matrices
    Vec weights;  // MKL weights of every operator (empty otherwise)
    Vec scores;   // MKL alignment or active scores of every operator
};

// Block factors of the MKL weights.
Vec weight_roots(const Vec& weights) {
    Vec roots(weights.size());
    for (std::size_t b = 0; b < roots.size(); ++b) roots[b] = std::sqrt(std::max(weights[b], 0.0));
    return roots;
}

Vec kernel_response(const Vec& z, const Vec& y, std::size_t p) {
    const auto n = y.size();
    Vec w(p), result(n);
    linalg::gemv(linalg::Trans_Yes, n, p, 1.0, z.data(), y.data(), 0.0, w.data());
    linalg::gemv(linalg::Trans_No, n, p, 1.0, z.data(), w.data(), 0.0, result.data());
    return result;
}

// Minimum of |sum_i w_i u_i|^2 / 2 - linear'w over w >= 0, for the columns `ids` of u.
// The columns are solved at unit norm, so a block of small values counts as the others.
n4m_status_t nonnegative_least_squares(const std::vector<Vec>& u, const Index& ids,
                                       const Vec& linear, Vec& weights) {
    const std::size_t m = ids.size();
    Vec norms(m), gram(m * m), scaled(m);
    for (std::size_t i = 0; i < m; ++i) norms[i] = frobenius(u[ids[i]]);
    for (std::size_t i = 0; i < m; ++i) {
        scaled[i] = linear[i] / norms[i];
        for (std::size_t j = 0; j <= i; ++j) {
            const double value = inner_product_of(u[ids[i]], u[ids[j]]) / norms[i] / norms[j];
            gram[i * m + j] = gram[j * m + i] = value;
        }
    }
    const auto st = detail::solve_nonnegative_qp(std::move(gram), scaled,
                                                 detail::WeightSum::kFree, weights);
    for (std::size_t i = 0; i < m; ++i) weights[i] /= norms[i];
    return st;
}

// Greedy residual alignment followed by nonnegative least squares on [K_b y].
// Apply each kernel through its feature block, without quadratic row storage.
n4m_status_t sparse_kernel_weights(Context& ctx, const Vec& design, const Vec& y,
                                   std::size_t p, const SuperblockOptions& o, Vec& weights) {
    const std::size_t n = y.size(), count = weights.size();
    std::vector<Vec> blocks(count, Vec(n * p));
    for (std::size_t b = 0; b < count; ++b)
        for (std::size_t i = 0; i < n; ++i)
            std::copy_n(design.data() + (i * count + b) * p, p, blocks[b].data() + i * p);
    weights.assign(count, 0.0);
    std::vector<bool> used(count, false);
    std::vector<Vec> responses;
    Vec residual(y);
    Index active;
    while (active.size() < static_cast<std::size_t>(o.max_chains)) {
        double best = 0.0;
        std::size_t chosen = count;
        for (std::size_t b = 0; b < count; ++b) {
            if (used[b]) continue;
            const Vec u = kernel_response(blocks[b], residual, p);
            const double norm = frobenius(u);
            if (!(norm > 0)) continue;
            const double score = inner_product_of(u, residual) / norm;
            if (score > best) {
                best = score;
                chosen = b;
            }
        }
        if (chosen == count) break;
        used[chosen] = true;
        active.push_back(chosen);
        responses.push_back(kernel_response(blocks[chosen], y, p));
        const auto m = active.size();
        Vec linear(m), masses;
        for (std::size_t i = 0; i < m; ++i) linear[i] = inner_product_of(responses[i], y);
        const auto st = nonnegative_least_squares(responses, iota_index(m), linear, masses);
        if (st != N4M_OK) return st;
        for (std::size_t i = 0; i < m; ++i) weights[active[i]] = masses[i];
        residual = y;
        for (std::size_t i = m; i-- > 0;) {
            const double mass = weights[active[i]];
            if (mass == 0.0) {
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
                responses.erase(responses.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                for (std::size_t j = 0; j < n; ++j) residual[j] -= mass * responses[i][j];
            }
        }
    }
    if (active.empty()) {
        ctx.set_error("sparse_nnls found no active kernel");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    return N4M_OK;
}

n4m_status_t train_design(Context& ctx, const std::vector<OperatorEntry>& operators, Vec& Xr,
                          std::size_t rows, std::size_t p, const Vec& Y, std::size_t q,
                          const SuperblockOptions& o, Design& d, Vec& Z, bool final_fit = false) {
    std::vector<Vec> outputs;
    const Index every = iota_index(operators.size());
    n4m_status_t st = operator_outputs(ctx, operators, every, Xr, rows, p, outputs);
    if (st != N4M_OK) return st;
    d.ops = every;
    d.weights.clear();
    d.scores.clear();
    if (o.selection == BlockSelection::kMkl) {
        mkl_weights(outputs, rows, p, Y, q, o.mkl_top_k, o.center_x, o.center_y, d.weights,
                    d.scores);
        if (o.weight_strategy == 1) d.weights.assign(outputs.size(), 1.0);
        if (o.weight_strategy == 2) {
            if (o.weights.size() != outputs.size() ||
                std::any_of(o.weights.begin(), o.weights.end(), [](double w) { return !(w >= 0.0); })) {
                ctx.set_error("manual weights require one nonnegative value per operator");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            d.weights = o.weights;
        }
    } else if (o.selection == BlockSelection::kActive) {
        d.ops = active_screen(outputs, operators, rows, p, Y, q, o, d.scores);
        std::vector<Vec> kept;
        for (std::size_t b : d.ops) kept.push_back(std::move(outputs[b]));
        outputs = std::move(kept);
    }
    Z = superblock(outputs, rows, p);
    d.scaling = center_scale(Z, rows, d.ops.size(), p, o.center_x, o.rms_scaling);
    if (o.selection == BlockSelection::kMkl) {
        const auto count = d.ops.size();
        if (o.trace_scaling) {
            for (std::size_t b = 0; b < count; ++b) {
                double trace = 0.0;
                for (std::size_t i = 0; i < rows; ++i)
                    for (std::size_t j = 0; j < p; ++j) {
                        const double x = Z[(i * count + b) * p + j];
                        trace += x * x;
                    }
                const double diagonal = trace / static_cast<double>(rows);
                if (!std::isfinite(diagonal)) return N4M_ERR_NUMERICAL_FAILURE;
                if (!(diagonal > o.trace_threshold)) {
                    if (!o.drop_zero) {
                        ctx.set_error("a kernel has insufficient training trace");
                        return N4M_ERR_NUMERICAL_FAILURE;
                    }
                    d.weights[b] = 0.0;
                    d.scaling.factors[b] = 0.0;
                } else {
                    d.scaling.factors[b] = 1.0 / std::sqrt(diagonal);
                }
            }
            scale_blocks(Z, rows, p, d.scaling.factors);
        }
        if (o.weight_strategy == 3) {
            if (q != 1) {
                ctx.set_error("sparse_nnls requires one response");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            st = sparse_kernel_weights(ctx, Z, centered(Y, rows, q, o.center_y), p, o, d.weights);
            if (st != N4M_OK) return st;
        }
        if (o.trace_scaling || o.weight_strategy != 0) {
            const double total = n4m_pairwise_sum(d.weights.data(), count);
            if (!(total > 0) || !std::isfinite(total)) {
                ctx.set_error("kernel mixture needs positive finite total weight");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            for (double& v : d.weights) v /= total;
        }
        if (o.identity_shrinkage > 0) {
            std::size_t identity = count;
            for (std::size_t b = 0; b < count; ++b) {
                if (operators[b].kind != N4M_OP_IDENTITY) continue;
                if (identity != count) return N4M_ERR_INVALID_ARGUMENT;
                identity = b;
            }
            if (identity == count || d.scaling.factors[identity] == 0) {
                ctx.set_error("identity shrinkage requires a retained identity operator");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            for (double& value : d.weights) value *= 1.0 - o.identity_shrinkage;
            d.weights[identity] += o.identity_shrinkage;
        }
        if (final_fit && o.return_kernels) {
            Vec block(rows * p);
            for (std::size_t b = 0; b < count; ++b) {
                for (std::size_t i = 0; i < rows; ++i)
                    std::copy_n(&Z[(i * count + b) * p], p, &block[i * p]);
                d.kernels.push_back(gram(block, rows, p));
            }
        }
        scale_blocks(Z, rows, p, weight_roots(d.weights));
    }
    return N4M_OK;
}

n4m_status_t apply_design(Context& ctx, const std::vector<OperatorEntry>& operators, Vec& Xr,
                          std::size_t rows, std::size_t p, const Design& d, Vec& Z) {
    std::vector<Vec> outputs;
    const n4m_status_t st = operator_outputs(ctx, operators, d.ops, Xr, rows, p, outputs);
    if (st != N4M_OK) return st;
    Z = superblock(outputs, rows, p);
    subtract_mean(Z, rows, d.scaling.mean);
    scale_blocks(Z, rows, p, d.scaling.factors);
    if (!d.weights.empty()) scale_blocks(Z, rows, p, weight_roots(d.weights));
    return N4M_OK;
}

// Candidate heads of the grid: Ridge alphas, PLS component counts, or Ridge-PLS
// components x lambdas.
std::vector<HeadSpec> candidates(const SuperblockOptions& o) {
    std::vector<HeadSpec> out;
    const bool rpls = o.head == SuperblockHead::kRidgePls;
    if (o.head == SuperblockHead::kRidge) {
        for (double l : o.lambdas) out.push_back({o.head, true, o.center_y, 0, l});
    } else {
        for (std::int32_t c : o.components) {
            if (!rpls) {
                out.push_back({o.head, true, o.center_y, c, 0.0});
                continue;
            }
            // The reference fits Ridge-PLS on the superblock with centered X and Y.
            for (double l : o.lambdas)
                out.push_back({o.head, true, true, c, l, o.score_ridge, o.relative_alpha,
                               o.penalty_exponent});
        }
    }
    return out;
}

n4m_status_t validate_superblock(Context& ctx, const SuperblockOptions& o, std::size_t min_train,
                                 std::size_t width) {
    if (o.head == SuperblockHead::kRidge) {
        return check_lambdas(ctx, o.lambdas, true, "alphas must be finite and strictly positive");
    }
    n4m_status_t st = check_components(ctx, o.components, min_train, width);
    if (st == N4M_OK && o.head == SuperblockHead::kRidgePls) {
        st = check_lambdas(ctx, o.lambdas, false, "ridge_lambdas must be finite and non-negative");
    }
    return st;
}

std::vector<std::int64_t> to_int64(const Index& v) {
    std::vector<std::int64_t> out;
    for (std::size_t x : v) out.push_back(static_cast<std::int64_t>(x));
    return out;
}

// Predictions of the input-space predictor on X (n x p).
Vec predict_input(const Vec& X, std::size_t n, std::size_t p, const Vec& coef, const Vec& b0,
                  std::size_t q) {
    Vec out(n * q);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t t = 0; t < q; ++t) {
            double acc = 0.0;
            for (std::size_t j = 0; j < p; ++j) acc += X[i * p + j] * coef[j * q + t];
            out[i * q + t] = acc + b0[t];
        }
    }
    return out;
}

}  // namespace

n4m_status_t fit_aom_superblock(Context& ctx, const std::vector<OperatorEntry>& operators,
                                const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                                const std::vector<std::int32_t>& fold_ids,
                                const SuperblockOptions& options, MethodResult& out) {
    Vec Xd, Yd;
    n4m_status_t st = dense(ctx, X, "X", Xd);
    if (st == N4M_OK) st = dense(ctx, Y, "Y", Yd);
    if (st != N4M_OK) return st;
    if (operators.empty()) {
        ctx.set_error("operators must contain at least one strict AOM operator");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto n = static_cast<std::size_t>(X.rows);
    const auto p = static_cast<std::size_t>(X.cols);
    const auto q = static_cast<std::size_t>(Y.cols);
    std::vector<Fold> folds;
    st = make_folds(ctx, fold_ids, n, folds);
    if (st == N4M_OK) {
        st = validate_superblock(ctx, options, min_train_rows(folds), operators.size() * p);
    }
    if (st != N4M_OK) return st;

    const std::vector<HeadSpec> grid = candidates(options);
    std::vector<Vec> oof(grid.size(), Vec(n * q, 0.0));
    for (const Fold& fold : folds) {
        Vec Xtr = take_rows(Xd, p, fold.train), Xva = take_rows(Xd, p, fold.valid);
        const Vec Ytr = take_rows(Yd, q, fold.train);
        Design d;
        Vec Ztr, Zva;
        st = train_design(ctx, operators, Xtr, fold.train.size(), p, Ytr, q, options, d, Ztr);
        if (st == N4M_OK) st = apply_design(ctx, operators, Xva, fold.valid.size(), p, d, Zva);
        if (st != N4M_OK) return st;
        const std::size_t width = d.ops.size() * p;
        if (options.ridge_path) {
            st = ridge_path(grid, Ztr, Zva, width, Ytr, q, fold.valid, oof);
            if (st != N4M_OK) return st;
            continue;
        }
        std::vector<Head> heads;
        st = fit_heads(ctx, grid, options.skip_failed_components, Ztr, fold.train.size(), width,
                       Ytr, q, heads);
        if (st != N4M_OK) return st;
        for (std::size_t c = 0; c < grid.size(); ++c) {
            // Past the rank of the fold there is no such model: it cannot win.
            if (heads[c].beta.empty()) {
                for (std::size_t i : fold.valid)
                    for (std::size_t t = 0; t < q; ++t)
                        oof[c][i * q + t] = std::numeric_limits<double>::infinity();
                continue;
            }
            predict_rows(Zva, width, heads[c], q, fold.valid, oof[c]);
        }
    }
    const bool rpls = options.head == SuperblockHead::kRidgePls;
    const std::size_t score_cols = rpls ? 4 : 3;
    Vec scores(grid.size() * score_cols), rmses(grid.size());
    for (std::size_t c = 0; c < grid.size(); ++c) {
        rmses[c] = rmse(Yd, oof[c]);
        double* row = &scores[c * score_cols];
        row[0] = static_cast<double>(c);
        if (options.head == SuperblockHead::kRidge) {
            row[1] = grid[c].lambda;
        } else {
            row[1] = static_cast<double>(grid[c].components);
            if (rpls) row[2] = grid[c].lambda;
        }
        row[score_cols - 1] = rmses[c];
    }
    std::size_t best = argmin(rmses);
    if (options.one_se || options.fold_mean) {
        Vec means(grid.size()), se(grid.size());
        for (std::size_t c = 0; c < grid.size(); ++c) {
            Vec losses;
            for (const Fold& fold : folds)
                losses.push_back(rmse(take_rows(Yd, q, fold.valid), take_rows(oof[c], q, fold.valid)));
            means[c] = mean_of(losses);
            double squares = 0;
            for (double loss : losses) squares += (loss - means[c]) * (loss - means[c]);
            const auto k = static_cast<double>(losses.size());
            se[c] = std::sqrt(squares / (k * (k - 1)));
        }
        best = argmin(means);
        const double cutoff = means[best] + se[best];
        for (std::size_t c = 0; options.one_se && c < grid.size(); ++c)
            if (means[c] <= cutoff && grid[c].lambda > grid[best].lambda) best = c;
        out.set_double_matrix("mean_fold_rmse", means, static_cast<std::int64_t>(grid.size()), 1);
        out.set_double_matrix("fold_standard_error", se, static_cast<std::int64_t>(grid.size()), 1);
    }

    Design d;
    Vec Z;
    st = train_design(ctx, operators, Xd, n, p, Yd, q, options, d, Z, true);
    if (st != N4M_OK) return st;
    const std::size_t width = d.ops.size() * p;
    Head h;
    st = fit_head(ctx, grid[best], Z, n, width, Yd, q, h);
    if (st != N4M_OK) return st;

    // input_coefficients = sum_k M_k (f_k beta_k), intercept = offset - mean' (f beta).
    Vec factors(d.scaling.factors);
    if (!d.weights.empty()) {
        const Vec roots = weight_roots(d.weights);
        for (std::size_t k = 0; k < factors.size(); ++k) factors[k] *= roots[k];
    }
    Vec scaled(h.beta);
    for (std::size_t k = 0; k < factors.size(); ++k) {
        for (std::size_t j = 0; j < p; ++j) {
            for (std::size_t t = 0; t < q; ++t) scaled[(k * p + j) * q + t] *= factors[k];
        }
    }
    Vec coef(p * q, 0.0), block(p * q), part;
    for (std::size_t k = 0; k < d.ops.size(); ++k) {
        std::copy_n(scaled.data() + k * p * q, p * q, block.data());
        st = fold_aom_chain(ctx, {operators[d.ops[k]]}, static_cast<std::int64_t>(p),
                            static_cast<std::int64_t>(q), block, part);
        if (st != N4M_OK) return st;
        for (std::size_t i = 0; i < p * q; ++i) coef[i] += part[i];
    }
    Vec intercept(q);
    for (std::size_t t = 0; t < q; ++t) {
        double acc = 0.0;
        for (std::size_t j = 0; j < width; ++j) acc += d.scaling.mean[j] * scaled[j * q + t];
        intercept[t] = h.offset[t] - acc;
    }

    const auto n64 = static_cast<std::int64_t>(n);
    const auto p64 = static_cast<std::int64_t>(p);
    const auto q64 = static_cast<std::int64_t>(q);
    const auto nb64 = static_cast<std::int64_t>(d.ops.size());
    out.set_double_matrix("predictions", predict_input(Xd, n, p, coef, intercept, q), n64, q64);
    out.set_double_matrix("oof_predictions", std::move(oof[best]), n64, q64);
    out.set_double_matrix("coefficients", std::move(h.beta), static_cast<std::int64_t>(width), q64);
    out.set_double_matrix("input_coefficients", std::move(coef), p64, q64);
    out.set_double_matrix("intercept", std::move(intercept), 1, q64);
    out.set_double_matrix("candidate_scores", std::move(scores),
                          static_cast<std::int64_t>(grid.size()),
                          static_cast<std::int64_t>(score_cols));
    out.set_double_matrix("block_scales", d.scaling.factors, nb64, 1);
    out.set_double_matrix("superblock_mean", std::move(d.scaling.mean), 1,
                          static_cast<std::int64_t>(width));
    out.set_int_vector("fold_ids", fold_ids);
    out.set_scalar("selected_candidate_id", static_cast<double>(best));
    out.set_scalar("selected_cv_rmse", rmses[best]);
    out.set_scalar("n_operators", static_cast<double>(operators.size()));
    if (options.head == SuperblockHead::kRidge) {
        out.set_scalar("selected_alpha", grid[best].lambda);
    } else {
        out.set_scalar("selected_n_components", grid[best].components);
        if (rpls) out.set_scalar("selected_ridge_lambda", grid[best].lambda);
    }
    if (options.selection == BlockSelection::kMkl) {
        Index active;
        for (std::size_t b = 0; b < d.weights.size(); ++b) {
            if (d.weights[b] > 0.0) active.push_back(b);
        }
        out.set_int64_vector("selected_operator_indices", to_int64(active));
        for (std::size_t b = 0; b < d.kernels.size(); ++b)
            out.set_double_matrix("kernel_" + std::to_string(b), std::move(d.kernels[b]), n64, n64);
        out.set_double_matrix("mkl_weights", d.weights,
                              static_cast<std::int64_t>(d.weights.size()), 1);
        out.set_double_matrix("mkl_alignment_scores", d.scores,
                              static_cast<std::int64_t>(d.scores.size()), 1);
    } else if (options.selection == BlockSelection::kActive) {
        out.set_int64_vector("selected_operator_indices", to_int64(d.ops));
        out.set_double_matrix("active_scores", d.scores,
                              static_cast<std::int64_t>(d.scores.size()), 1);
    }
    return N4M_OK;
}

n4m_status_t local_ridge(Context& ctx, const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                          const n4m_matrix_view_t& target, std::int64_t neighbors, double alpha,
                          double beta, MethodResult& out) {
    if (X.rows != Y.rows || X.cols != target.cols) {
        ctx.set_error("local ridge requires aligned training rows and a common feature width");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    Vec x, y, z;
    auto st = dense(ctx, X, "X", x);
    if (st == N4M_OK) st = dense(ctx, Y, "Y", y);
    if (st == N4M_OK) st = dense(ctx, target, "X_target", z);
    if (st != N4M_OK) return st;
    const auto n = static_cast<std::size_t>(X.rows), p = static_cast<std::size_t>(X.cols);
    const auto q = static_cast<std::size_t>(Y.cols), m = static_cast<std::size_t>(target.rows);
    const auto k = static_cast<std::size_t>(std::min(neighbors, X.rows));
    const auto mu = column_means(x, n, p), offset = column_means(y, n, q);
    subtract_mean(x, n, mu);
    subtract_mean(z, m, mu);
    subtract_mean(y, n, offset);
    // Keep the calibration origin for every neighborhood. A local re-centering
    // would solve a different problem from taking a submatrix of the Gram.
    const HeadSpec spec{SuperblockHead::kRidge, false, false, 0, alpha};
    Head global;
    if (beta < 1 || k == n) {
        st = fit_head(ctx, spec, x, n, p, y, q, global);
        if (st != N4M_OK) return st;
    }
    Vec result(m * q);
    Index order = iota_index(n);
    n4m_packed_rows_t packed{};
    st = n4m_pack_rows(x.data(), X.rows, X.cols, &packed);
    if (st != N4M_OK) return st;
    const std::unique_ptr<n4m_packed_rows_t, void (*)(n4m_packed_rows_t*)> owner(
        &packed, n4m_packed_rows_free);
    const std::size_t batch = std::min<std::size_t>(N4M_PACK, m);
    Vec distances(beta > 0 && k < n ? batch * n : 0);
    // X X' once, when it takes less work than one product per neighborhood.
    Vec products;
    if (beta > 0 && k < n && p > k && n * n <= m * k * k) {
        products.resize(n * n);
        st = n4m_multiply_add(X.rows, X.rows, X.cols, 1.0, {x.data(), X.cols, 1},
                              {x.data(), 1, X.cols}, products.data(), X.rows, N4M_UPPER);
        if (st != N4M_OK) return st;
    }
    for (std::size_t i = 0; i < m; ++i) {
        Head local;
        if (beta > 0 && k < n) {
            // Squared kernel distance K(q,q) - 2 K(q,r) + K(r,r), from the differences
            // so that close rows do not cancel.
            if (i % batch == 0) {
                n4m_squared_distances(&packed, z.data() + i * p,
                                      static_cast<std::int64_t>(std::min(batch, m - i)),
                                      distances.data());
            }
            const double* distance = distances.data() + (i % batch) * n;
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k),
                              order.end(), [&](std::size_t a, std::size_t b) {
                if (distance[a] == distance[b]) return a < b;
                return distance[a] < distance[b];
            });
            const Index chosen(order.data(), order.data() + k);
            Vec block = take_rows(x, p, chosen);
            const Vec block_y = take_rows(y, q, chosen);
            SharedFit shared;
            st = N4M_ERR_NUMERICAL_FAILURE;
            if (!products.empty()) {
                shared.product.resize(k * k);
                double squares = 0.0;
                for (std::size_t a = 0; a < k; ++a) {
                    squares += products[chosen[a] * (n + 1)];
                    for (std::size_t b = a; b < k; ++b) {
                        const auto [first, last] = std::minmax(chosen[a], chosen[b]);
                        shared.product[a * k + b] = products[first * n + last];
                    }
                }
                if (alpha > 0) {
                    st = ridge_from_product(block, block_y, k, p, q, alpha, squares, true,
                                            shared.product, local.beta);
                }
            }
            if (st == N4M_ERR_NUMERICAL_FAILURE)
                st = fit_head(ctx, spec, block, k, p, block_y, q, local, nullptr, &shared);
            if (st != N4M_OK) return st;
        }
        for (std::size_t t = 0; t < q; ++t) {
            double value = offset[t];
            for (std::size_t j = 0; j < p; ++j) {
                const auto a = j * q + t;
                const double b = k == n || beta == 0 ? global.beta[a]
                               : beta == 1 ? local.beta[a]
                               : beta * local.beta[a] + (1 - beta) * global.beta[a];
                value += z[i * p + j] * b;
            }
            result[i * q + t] = value;
        }
    }
    out.set_double_matrix("predictions", std::move(result), target.rows, Y.cols);
    out.set_scalar("effective_neighbors", static_cast<double>(k));
    return N4M_OK;
}

n4m_status_t apply_aom_chain(Context& ctx, const std::vector<OperatorEntry>& chain, const Vec& A,
                         std::size_t rows, std::size_t cols, Vec& out) {
    out = A;
    for (const OperatorEntry& op : chain) {
        Vec next;
        const n4m_status_t st =
            transform_aom_strict_operator(ctx, op, view_of(out, rows, cols), next);
        if (st != N4M_OK) return st;
        out = std::move(next);
    }
    return N4M_OK;
}

namespace {

using Policy = ChainRidgePlsOptions::Policy;
using Chains = std::vector<std::vector<OperatorEntry>>;

struct Screen {
    Vec scores;
    Index ids;
    std::vector<Vec> blocks;
};

// Supplement S1.8: only the energy uses the truncated factorization. The
// transformed cross-covariance is exact even when the response is orthogonal
// to the retained singular subspace.
n4m_status_t screen_chains(Context& ctx, const Chains& chains, const Vec& x,
                           const Vec& y, std::size_t p, const ChainRidgePlsOptions& o,
                           Screen& screen) {
    const auto n = y.size(), k = std::min(n, p);
    const auto r = o.screen_rank ? std::min(k, static_cast<std::size_t>(o.screen_rank)) : k;
    const auto rows = r < k ? r : n;
    Vec summary((rows + 1) * p, 0.0);
    if (r < k) {
        Vec copy(x), u(n * k), s(k), vt(k * p);
        auto st = n4m_svd_compact(copy.data(), static_cast<std::int64_t>(n),
                                  static_cast<std::int64_t>(p), u.data(), s.data(), vt.data());
        if (st != N4M_OK) return st;
        for (std::size_t i = 0; i < r * p; ++i) summary[i] = s[i / p] * vt[i];
    } else {
        std::copy(x.begin(), x.end(), summary.begin());
    }
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < p; ++j) summary[rows * p + j] += y[i] * x[i * p + j];
    const double yy = inner_product_of(y, y);
    screen.ids = iota_index(chains.size());
    for (const auto& chain : chains) {
        Vec z;
        const auto st = apply_aom_chain(ctx, chain, summary, rows + 1, p, z);
        if (st != N4M_OK) return st;
        double energy = 0, cov = 0;
        for (std::size_t j = 0; j < rows * p; ++j) energy += z[j] * z[j];
        for (std::size_t j = rows * p; j < z.size(); ++j) cov += z[j] * z[j];
        screen.scores.push_back(energy * yy > 0.0 ? cov / (energy * yy) : 0.0);
    }
    std::stable_sort(screen.ids.begin(), screen.ids.end(), [&](std::size_t a, std::size_t b) {
        return screen.scores[a] > screen.scores[b];
    });
    if (o.policy == Policy::single) screen.ids.resize(1);
    else if (o.screen_top_k)
        screen.ids.resize(std::min(screen.ids.size(), static_cast<std::size_t>(o.screen_top_k)));
    for (auto id : screen.ids) {
        screen.blocks.emplace_back();
        const auto st = apply_aom_chain(ctx, chains[id], x, n, p, screen.blocks.back());
        if (st != N4M_OK) return st;
    }
    return N4M_OK;
}

void add_scaled(Vec& a, const Vec& b, double multiplier) {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] += multiplier * b[i];
}

n4m_status_t mixture(const std::vector<Vec>& u, const Vec& residual, const ChainRidgePlsOptions& o,
                     Vec& a) {
    a.assign(u.size(), 0.0);
    Vec energy(u.size());
    for (std::size_t b = 0; b < u.size(); ++b) energy[b] = inner_product_of(u[b], u[b]);
    if (o.policy == Policy::hard) {
        double best = 0.0;
        for (std::size_t b = 0; b < u.size(); ++b) {
            if (!(energy[b] > 0.0)) continue;
            const double cov = inner_product_of(u[b], residual);
            const double score = cov * cov / energy[b];
            if (score > best) {
                best = score;
                std::fill(a.begin(), a.end(), 0.0);
                a[b] = 1.0;
            }
        }
        return N4M_OK;
    }
    Index ids;
    for (std::size_t b = 0; b < u.size(); ++b)
        if (energy[b] > 0.0) ids.push_back(b);
    Vec linear, weights;
    for (const std::size_t b : ids) linear.push_back(inner_product_of(u[b], residual) - o.rho);
    const auto st = nonnegative_least_squares(u, ids, linear, weights);
    if (st != N4M_OK) return st;
    for (std::size_t i = 0; i < ids.size(); ++i) a[ids[i]] = weights[i];
    if (o.mixture_size > 0) {
        auto order = iota_index(a.size());
        std::stable_sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
            return a[i] * std::sqrt(energy[i]) > a[j] * std::sqrt(energy[j]);
        });
        for (auto j = static_cast<std::size_t>(o.mixture_size); j < order.size(); ++j)
            a[order[j]] = 0.0;
    }
    return N4M_OK;
}

// Accumulate each score in the transformed feature bases as well as row
// space. Applying the same projections in both spaces gives an affine map
// on new spectra, independent of the query batch.
n4m_status_t adaptive_head(Context& ctx, const Chains& chains, const Screen& screen,
                            const Vec& y, const Vec& mean, double y_mean,
                            const ChainRidgePlsOptions& o, const HeadSpec& spec, Head& head,
                            Vec& path) {
    const auto n = y.size(), p = mean.size(), m = screen.ids.size();
    Vec beta(m * p);
    if (o.policy == Policy::single) {
        Head fitted;
        Vec x(screen.blocks.front());
        const auto st = fit_head(ctx, spec, x, n, p, y, 1, fitted);
        if (st != N4M_OK) return st;
        beta = std::move(fitted.beta);
        y_mean += fitted.offset[0];
    } else {
        Vec residual(y);
        std::vector<Vec> scores, directions;
        double best_loss = std::numeric_limits<double>::infinity();
        std::int32_t stale = 0;
        for (std::int32_t h = 1; h <= spec.components; ++h) {
            std::vector<Vec> u;
            for (const auto& block : screen.blocks) {
                auto v = kernel_response(block, residual, p);
                const double before = frobenius(v);
                for (const auto& t : scores) add_scaled(v, t, -inner_product_of(t, v));
                // What the former scores explain leaves rounding only.
                if (!(frobenius(v) > 1e-12 * before)) v.assign(v.size(), 0.0);
                u.push_back(std::move(v));
            }
            Vec a;
            const auto st = mixture(u, residual, o, a);
            if (st != N4M_OK) return st;
            Vec direction(m * p), t(n);
            for (std::size_t b = 0; b < m; ++b) {
                if (a[b] == 0) continue;
                const auto& z = screen.blocks[b];
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < p; ++j)
                        direction[b * p + j] += a[b] * z[i * p + j] * residual[i];
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < p; ++j)
                        t[i] += z[i * p + j] * direction[b * p + j];
            }
            for (std::size_t j = 0; j < scores.size(); ++j) {
                const double coeff = inner_product_of(t, scores[j]);
                add_scaled(t, scores[j], -coeff);
                add_scaled(direction, directions[j], -coeff);
            }
            const double norm = frobenius(t);
            if (!(norm > 0.0)) break;
            path.insert(path.end(), a.begin(), a.end());
            for (double& value : t) value /= norm;
            for (double& value : direction) value /= norm;
            const double loading = inner_product_of(t, residual);
            add_scaled(beta, direction, loading / (1 + spec.lambda * std::pow(h, o.gamma)));
            add_scaled(residual, t, -loading);
            scores.push_back(std::move(t));
            directions.push_back(std::move(direction));
            const double loss = inner_product_of(residual, residual) / static_cast<double>(n);
            if (loss < best_loss * (1.0 - 1e-12)) {
                stale = 0;
                best_loss = loss;
            } else if (o.patience && ++stale >= o.patience) break;
        }
        if (scores.empty()) {
            ctx.set_error("adaptive chain policy found no nonzero direction");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
    }
    head.beta.assign(p, 0.0);
    for (std::size_t b = 0; b < m; ++b) {
        if (std::all_of(beta.data() + b * p, beta.data() + (b + 1) * p,
                        [](double x) { return x == 0; })) continue;
        const Vec block(beta.data() + b * p, beta.data() + (b + 1) * p);
        Vec folded;
        const auto st = fold_aom_chain(ctx, chains[screen.ids[b]], static_cast<std::int64_t>(p), 1,
                                       block, folded);
        if (st != N4M_OK) return st;
        for (std::size_t j = 0; j < p; ++j) head.beta[j] += folded[j];
    }
    head.offset.assign(1, y_mean - inner_product_of(mean, head.beta));
    return N4M_OK;
}

n4m_status_t adaptive_fit(Context& ctx, const Chains& chains, const Vec& x,
                          const Vec& y, std::size_t p, const std::vector<Fold>& folds,
                          const ChainRidgePlsOptions& o, MethodResult& out) {
    std::vector<HeadSpec> grid;
    for (auto k : o.components)
        for (auto lambda : o.lambdas)
            grid.push_back({SuperblockHead::kRidgePls, true, true, k, lambda, true, false, o.gamma});
    const auto n = y.size();
    std::vector<Vec> oof(grid.size(), Vec(n));
    for (const Fold& fold : folds) {
        const auto rows = fold.train.size();
        const Vec train = take_rows(x, p, fold.train), response = take_rows(y, 1, fold.train);
        const Vec valid = take_rows(x, p, fold.valid), mu = column_means(train, rows, p);
        const Vec yc = centered(response, rows, 1, true);
        Screen screen;
        auto st = screen_chains(ctx, chains, centered(train, rows, p, true), yc, p, o, screen);
        if (st != N4M_OK) return st;
        for (std::size_t c = 0; c < grid.size(); ++c) {
            Head head;
            Vec path;
            st = adaptive_head(ctx, chains, screen, yc, mu, mean_of(response), o, grid[c], head, path);
            if (st != N4M_OK) return st;
            predict_rows(valid, p, head, 1, fold.valid, oof[c]);
        }
    }
    Vec errors;
    for (const auto& fitted : oof) errors.push_back(rmse(y, fitted));
    const auto best = static_cast<std::size_t>(std::min_element(errors.begin(), errors.end()) - errors.begin());
    const Vec yc = centered(y, n, 1, true);
    Screen screen;
    Head head;
    Vec path;
    auto st = screen_chains(ctx, chains, centered(x, n, p, true), yc, p, o, screen);
    if (st == N4M_OK)
        st = adaptive_head(ctx, chains, screen, yc, column_means(x, n, p), mean_of(y),
                           o, grid[best], head, path);
    if (st != N4M_OK) return st;
    const auto n64 = static_cast<std::int64_t>(n);
    out.set_double_matrix("input_coefficients", head.beta, static_cast<std::int64_t>(p), 1);
    out.set_double_matrix("intercept", head.offset, 1, 1);
    out.set_double_matrix("predictions", predict_input(x, n, p, head.beta, head.offset, 1), n64, 1);
    out.set_double_matrix("oof_predictions", std::move(oof[best]), n64, 1);
    out.set_double_matrix("screen_scores", std::move(screen.scores), static_cast<std::int64_t>(chains.size()), 1);
    out.set_int64_vector("screened_chain_ids", to_int64(screen.ids));
    if (!path.empty()) {
        const auto k = static_cast<std::int64_t>(path.size() / screen.ids.size());
        out.set_double_matrix("mixture_path", std::move(path), k, static_cast<std::int64_t>(screen.ids.size()));
    }
    out.set_scalar("selected_n_components", grid[best].components);
    out.set_scalar("selected_ridge_lambda", grid[best].lambda);
    out.set_scalar("selected_cv_rmse", errors[best]);
    out.set_double_matrix("candidate_rmse", std::move(errors), static_cast<std::int64_t>(grid.size()), 1);
    return N4M_OK;
}

}  // namespace

n4m_status_t fit_aom_chain_ridge_pls(Context& ctx,
                                     const std::vector<std::vector<OperatorEntry>>& chains,
                                     const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
                                     const std::vector<std::int32_t>& fold_ids,
                                     const ChainRidgePlsOptions& options, MethodResult& out) {
    Vec Xd, Yd;
    n4m_status_t st = dense(ctx, X, "X", Xd);
    if (st == N4M_OK) st = dense(ctx, Y, "Y", Yd);
    if (st != N4M_OK) return st;
    bool chains_ok = !chains.empty();
    for (const auto& chain : chains) chains_ok = chains_ok && !chain.empty();
    if (!chains_ok) {
        ctx.set_error("chains must contain at least one non-empty strict AOM chain");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto n = static_cast<std::size_t>(X.rows);
    const auto p = static_cast<std::size_t>(X.cols);
    const auto q = static_cast<std::size_t>(Y.cols);
    std::vector<Fold> folds;
    st = make_folds(ctx, fold_ids, n, folds);
    if (st == N4M_OK) st = check_components(ctx, options.components, min_train_rows(folds), p);
    if (st == N4M_OK) {
        st = check_lambdas(ctx, options.lambdas, false,
                           "ridge_lambdas must be finite and non-negative");
    }
    if (st != N4M_OK) return st;

    if (options.policy != Policy::grid) {
        if (q != 1 || !options.center_x || !options.center_y) {
            ctx.set_error("policies single, hard and soft require a single response and centering; "
                          "use policy=grid otherwise");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = adaptive_fit(ctx, chains, Xd, Yd, p, folds, options, out);
        if (st == N4M_OK) out.set_int_vector("fold_ids", fold_ids);
        return st;
    }

    std::vector<HeadSpec> grid;
    for (std::int32_t c : options.components) {
        for (double l : options.lambdas) {
            grid.push_back({SuperblockHead::kRidgePls, options.center_x, options.center_y, c, l});
        }
    }
    const std::size_t per_chain = grid.size();
    Vec scores(chains.size() * per_chain * 5);
    std::size_t best = 0, best_chain = 0, best_head = 0;
    double best_rmse = std::numeric_limits<double>::infinity();
    Vec best_oof;
    bool found = false;
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        std::vector<Vec> oof(per_chain, Vec(n * q, 0.0));
        for (const Fold& fold : folds) {
            const std::size_t ntr = fold.train.size(), nva = fold.valid.size();
            Vec Ztr, Zva;
            st = apply_aom_chain(ctx, chains[ci], take_rows(Xd, p, fold.train), ntr, p, Ztr);
            if (st == N4M_OK) {
                st = apply_aom_chain(ctx, chains[ci], take_rows(Xd, p, fold.valid), nva, p, Zva);
            }
            if (st != N4M_OK) return st;
            const Vec Ytr = take_rows(Yd, q, fold.train);
            std::vector<Head> heads;
            st = fit_heads(ctx, grid, false, Ztr, ntr, p, Ytr, q, heads);
            if (st != N4M_OK) return st;
            for (std::size_t c = 0; c < per_chain; ++c) {
                predict_rows(Zva, p, heads[c], q, fold.valid, oof[c]);
            }
        }
        for (std::size_t c = 0; c < per_chain; ++c) {
            const std::size_t id = ci * per_chain + c;
            const double r = rmse(Yd, oof[c]);
            double* row = &scores[id * 5];
            row[0] = static_cast<double>(id);
            row[1] = static_cast<double>(ci);
            row[2] = static_cast<double>(grid[c].components);
            row[3] = grid[c].lambda;
            row[4] = r;
            if (r < best_rmse) {
                best_rmse = r;
                best = id;
                best_chain = ci;
                best_head = c;
                best_oof = oof[c];
                found = true;
            }
        }
    }
    if (!found) {
        ctx.set_error("AOM chain Ridge-PLS scoring produced no finite candidate");
        return N4M_ERR_NUMERICAL_FAILURE;
    }

    Vec Z, coef;
    st = apply_aom_chain(ctx, chains[best_chain], Xd, n, p, Z);
    Head h;
    if (st == N4M_OK) st = fit_head(ctx, grid[best_head], Z, n, p, Yd, q, h);
    if (st == N4M_OK) {
        st = fold_aom_chain(ctx, chains[best_chain], static_cast<std::int64_t>(p),
                            static_cast<std::int64_t>(q), h.beta, coef);
    }
    if (st != N4M_OK) return st;

    const auto n64 = static_cast<std::int64_t>(n);
    const auto p64 = static_cast<std::int64_t>(p);
    const auto q64 = static_cast<std::int64_t>(q);
    out.set_double_matrix("predictions", predict_input(Xd, n, p, coef, h.offset, q), n64, q64);
    out.set_double_matrix("oof_predictions", std::move(best_oof), n64, q64);
    out.set_double_matrix("coefficients", std::move(h.beta), p64, q64);
    out.set_double_matrix("input_coefficients", std::move(coef), p64, q64);
    out.set_double_matrix("intercept", std::move(h.offset), 1, q64);
    out.set_double_matrix("candidate_scores", std::move(scores),
                          static_cast<std::int64_t>(chains.size() * per_chain), 5);
    out.set_int_vector("fold_ids", fold_ids);
    out.set_scalar("selected_candidate_id", static_cast<double>(best));
    out.set_scalar("selected_chain_id", static_cast<double>(best_chain));
    out.set_scalar("selected_n_components", grid[best_head].components);
    out.set_scalar("selected_ridge_lambda", grid[best_head].lambda);
    out.set_scalar("selected_cv_rmse", best_rmse);
    out.set_scalar("n_chains", static_cast<double>(chains.size()));
    return N4M_OK;
}

}  // namespace n4m::core
