// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Selector role adapters: a fitted selector keeps the input width and the
// selected column indices; transform returns those columns in ascending input
// order (the SelectorMixin convention every binding follows). The selection
// itself is the existing native kernel's; the adapters only build its inputs.

#include <numeric>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/estimator/advanced_state.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/genomic_adapters.hpp"
#include "core/estimator/spec.hpp"
#include "core/estimator/state_io.hpp"
#include "core/mse_cv_selection.hpp"
#include "core/bve_selection.hpp"
#include "core/cars_selection.hpp"
#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/enpls_selection.hpp"
#include "core/ga_selection.hpp"
#include "core/binary_ga_selection.hpp"
#include "core/ipw_selection.hpp"
#include "core/interval_selection.hpp"
#include "core/method_result.hpp"
#include "core/pso_selection.hpp"
#include "c_api/selection_draws.hpp"
#include "core/emcuve_selection.hpp"
#include "core/irf_selection.hpp"
#include "core/iriv_selection.hpp"
#include "core/random_frog_selection.hpp"
#include "core/rep_selection.hpp"
#include "core/scars_selection.hpp"
#include "core/shaving_selection.hpp"
#include "core/spa_selection.hpp"
#include "core/stability_selection.hpp"
#include "core/vip_spa_selection.hpp"
#include "core/selection_pls.hpp"
#include "core/st_selection.hpp"
#include "core/swpa_selection.hpp"
#include "core/t2_selection.hpp"
#include "core/vissa_selection.hpp"

namespace n4m::estimator {

namespace {

constexpr std::uint32_t kTagSelection = 0x314C4553u;  // "SEL1"

struct PlanDeleter {
    void operator()(n4m_validation_plan_t* p) const noexcept { n4m_validation_plan_destroy(p); }
};
struct ConfigDeleter {
    void operator()(n4m_config_t* c) const noexcept { n4m_config_destroy(c); }
};
struct ResultDeleter {
    void operator()(n4m_method_result_t* r) const noexcept { n4m_method_result_destroy(r); }
};
using PlanPtr = std::unique_ptr<n4m_validation_plan_t, PlanDeleter>;
using ConfigPtr = std::unique_ptr<n4m_config_t, ConfigDeleter>;
using ResultPtr = std::unique_ptr<n4m_method_result_t, ResultDeleter>;

// Internal-CV plan: the caller's fold ids, or the canonical contiguous plan
// (fold size n / k, the last fold absorbs the remainder).
n4m_status_t make_plan(n4m_context_t* ctx, const FitInputs& in, std::int64_t n_folds,
                       PlanPtr& out) {
    const std::int64_t n = in.X->rows;
    std::vector<std::int64_t> fold(static_cast<std::size_t>(n));
    std::int64_t k = n_folds;
    if (in.fold_ids != nullptr) {
        k = 1 + *std::max_element(in.fold_ids, in.fold_ids + n);
        std::copy(in.fold_ids, in.fold_ids + n, fold.begin());
    } else {
        if (k == 0) k = n;  // leave-one-out (methods declaring cv >= 0)
        if (k < 2 || k > n) {
            set_error(ctx, "cv must be in [2, n_samples]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const std::int64_t size = std::max<std::int64_t>(1, n / k);
        for (std::int64_t i = 0; i < n; ++i) {
            fold[static_cast<std::size_t>(i)] = std::min(i / size, k - 1);
        }
    }
    n4m_validation_plan_t* raw = nullptr;
    n4m_status_t st = n4m_validation_plan_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    st = n4m_validation_plan_set_n_samples(raw, n);
    for (std::int64_t f = 0; st == N4M_OK && f < k; ++f) {
        std::vector<std::int64_t> train, test;
        for (std::int64_t i = 0; i < n; ++i) {
            (fold[static_cast<std::size_t>(i)] == f ? test : train).push_back(i);
        }
        if (train.empty() || test.empty()) {
            set_error(ctx, "every fold must have test rows and leave train rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = n4m_validation_plan_add_fold(raw, train.data(), static_cast<std::int64_t>(train.size()),
                                          test.data(), static_cast<std::int64_t>(test.size()));
    }
    return st;
}

void put_u64(std::vector<unsigned char>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<unsigned char>(v >> (8 * i)));
}

std::uint64_t get_u64(const unsigned char* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    return v;
}

// Selectors whose kernel returns a MethodResult with int64 "selected_indices".
// What the parameters guarantee about a fitted selection of p input columns
// (true when the selection is one the kernel can return); `name` is the
// parameter a contradiction is reported under. `size` gives the number of
// selected columns when the parameters fix or bound it.
struct SelectionRule {
    const char* name = nullptr;
    std::function<bool(const Params&, std::int64_t p, const std::vector<std::int64_t>& selected)>
        holds;
    bool allow_empty = false;
    std::function<Columns(const Params&, std::int64_t p)> size = {};
    n4m_status_t (*check_query)(n4m_context_t*, const n4m_matrix_view_t&) = nullptr;
};

// Every column of Y holds one value: there is nothing to select for.
bool constant(const n4m_matrix_view_t& Y) {
    const auto* y = static_cast<const double*>(Y.data);
    for (std::int64_t i = 1; i < Y.rows; ++i) {
        for (std::int64_t k = 0; k < Y.cols; ++k) {
            if (y[i * Y.row_stride + k * Y.col_stride] != y[k * Y.col_stride]) return false;
        }
    }
    return true;
}

class SelectorAdapter final : public Adapter {
  public:
    using FitFn = std::function<n4m_status_t(n4m_context_t*, const Params&, const FitInputs&,
                                             n4m_method_result_t**)>;
    // Column selection is exact-affine (a 0/1 matrix), never column aligned.
    explicit SelectorAdapter(FitFn fit_fn, SelectionRule rule = {})
        : fit_fn_(std::move(fit_fn)), rule_(std::move(rule)) {
        set_transform_traits(kAffine);
    }

    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_TRANSFORM | N4M_CAP_SELECTED_INDICES | N4M_CAP_SERIALIZABLE;
    }
    std::int64_t n_features_in() const noexcept override { return n_features_; }
    std::int64_t n_outputs() const noexcept override { return 0; }
    std::int64_t transform_cols() const noexcept override {
        return static_cast<std::int64_t>(selected_.size());
    }
    const std::vector<std::int64_t>* selected_indices() const noexcept override {
        return &selected_;
    }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        result_.reset();
        selected_.clear();
        scaling_.clear();
        n_features_ = 0;
        if (in.Y != nullptr && in.Y->dtype == N4M_DTYPE_F64 && constant(*in.Y)) {
            set_error(ctx, "selection requires a response with nonzero variance");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        n4m_method_result_t* raw = nullptr;
        n4m_status_t st = N4M_OK;
        try {
            st = fit_fn_(ctx, params, in, &raw);
        } catch (const core::selpls::NoValidScore& e) {
            set_error(ctx, e.what());
            return N4M_ERR_INVALID_ARGUMENT;
        }
        ResultPtr result(raw);
        if (st != N4M_OK) return st;
        const std::int64_t* idx = nullptr;
        std::int64_t k = 0;
        st = n4m_method_result_get_int64_vector(result.get(), "selected_indices", &idx, &k);
        if (st != N4M_OK || (k == 0 && !rule_.allow_empty)) {
            set_error(ctx, "selector returned no selected_indices");
            return st != N4M_OK ? st : N4M_ERR_NUMERICAL_FAILURE;
        }
        std::vector<std::int64_t> selected;
        if (k > 0) selected.assign(idx, idx + k);
        st = validate(ctx, selected, in.X->cols);
        if (st != N4M_OK) return st;
        selected_ = std::move(selected);
        n_features_ = in.X->cols;
        if (param_index(params.spec(), "scale_x") >= 0 && params.get_bool("scale_x")) {
            // The downstream model sees the same preprocessing fitted on all training rows.
            const auto& x = *in.X;
            const auto* data = static_cast<const double*>(x.data);
            auto cols = selected_;
            std::sort(cols.begin(), cols.end());
            for (const auto j : cols) {
                double mean = 0, ss = 0;
                for (std::int64_t i = 0; i < x.rows; ++i) {
                    const double v = data[i * x.row_stride + j * x.col_stride];
                    const double delta = v - mean;
                    mean += delta / static_cast<double>(i + 1);
                    ss += delta * (v - mean);
                }
                scaling_.push_back(mean);
                scaling_.push_back(ss > 0 ? std::sqrt(ss / static_cast<double>(x.rows - 1)) : 1.0);
            }
        }
        result_ = std::move(result);
        return N4M_OK;
    }

    // Selected columns in ascending input order.
    n4m_status_t transform(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                           n4m_matrix_view_t& out) const override {
        if (X.dtype != N4M_DTYPE_F64 || out.dtype != N4M_DTYPE_F64 ||
            out.cols != transform_cols()) {
            set_error(ctx, "selector transform expects F64 views of the selected width");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        if (rule_.check_query) {
            const auto st = rule_.check_query(ctx, X);
            if (st != N4M_OK) return st;
        }
        std::vector<std::int64_t> cols(selected_);
        std::sort(cols.begin(), cols.end());
        const auto* src = static_cast<const double*>(X.data);
        auto* dst = static_cast<double*>(out.data);
        for (std::int64_t i = 0; i < X.rows; ++i) {
            for (std::size_t j = 0; j < cols.size(); ++j) {
                dst[i * out.row_stride + static_cast<std::int64_t>(j) * out.col_stride] =
                    src[i * X.row_stride + cols[j] * X.col_stride];
                if (!scaling_.empty()) {
                    auto& value = dst[i * out.row_stride + static_cast<std::int64_t>(j) * out.col_stride];
                    value = (value - scaling_[2 * j]) / scaling_[2 * j + 1];
                }
            }
        }
        return N4M_OK;
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        StateBlock block;
        block.tag = kTagSelection;
        put_u64(block.bytes, static_cast<std::uint64_t>(n_features_));
        put_u64(block.bytes, selected_.size());
        for (std::int64_t v : selected_) put_u64(block.bytes, static_cast<std::uint64_t>(v));
        for (double v : scaling_) {
            std::uint64_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            put_u64(block.bytes, bits);
        }
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks[0].tag != kTagSelection || blocks[0].bytes.size() < 16) {
            set_error(ctx, "selector state must be one SEL1 block");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        const auto& b = blocks[0].bytes;
        const std::uint64_t p = get_u64(b.data());
        const std::uint64_t k = get_u64(b.data() + 8);
        const bool scale = param_index(params.spec(), "scale_x") >= 0 && params.get_bool("scale_x");
        if (p == 0 || p > (std::uint64_t{1} << 31) || (k == 0 && !rule_.allow_empty) || k > p ||
            b.size() != 16 + (scale ? 24 : 8) * k) {
            set_error(ctx, "selector state has inconsistent sizes");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        std::vector<std::int64_t> selected(static_cast<std::size_t>(k));
        for (std::size_t j = 0; j < selected.size(); ++j) {
            selected[j] = static_cast<std::int64_t>(get_u64(b.data() + 16 + 8 * j));
        }
        n4m_status_t st = validate(ctx, selected, static_cast<std::int64_t>(p));
        if (st != N4M_OK) return N4M_ERR_CORRUPT_BUFFER;
        selected_ = std::move(selected);
        scaling_.resize(scale ? 2 * selected_.size() : 0);
        for (std::size_t j = 0; j < scaling_.size(); ++j) {
            auto bits = get_u64(b.data() + 16 + 8 * (selected_.size() + j));
            std::memcpy(&scaling_[j], &bits, sizeof(bits));
            if (!std::isfinite(scaling_[j]) || (j % 2 && scaling_[j] <= 0))
                return N4M_ERR_CORRUPT_BUFFER;
        }
        n_features_ = static_cast<std::int64_t>(p);
        result_.reset();
        return N4M_OK;
    }

    // Size parameters (top_k, min_features, ...) bound or fix the number of
    // selected columns; the selection itself is data-driven.
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        if (rule_.size) {
            const Columns size = rule_.size(params, n_features_);
            const std::int64_t n = transform_cols();
            if (size.form == N4M_COLUMNS_EXACT ? n != size.count : n > size.count) {
                return contradicts(ctx, rule_.name);
            }
        }
        if (!rule_.holds || rule_.holds(params, n_features_, selected_)) return N4M_OK;
        return contradicts(ctx, rule_.name);
    }

  protected:
    n4m_status_t columns(n4m_context_t* ctx, const Params& params, std::int64_t width,
                         Columns& out) const override {
        out = rule_.size ? rule_.size(params, width) : at_most(width);
        if (out.count <= width) return N4M_OK;
        ctx->set_errorf("%s asks for %lld columns; X has %lld", rule_.name,
                        static_cast<long long>(out.count), static_cast<long long>(width));
        return N4M_ERR_INVALID_ARGUMENT;
    }

  private:
    n4m_status_t validate(n4m_context_t* ctx, const std::vector<std::int64_t>& selected,
                           std::int64_t p) const {
        if (selected.empty() && !rule_.allow_empty) {
            set_error(ctx, "selector selected no column");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<bool> seen(static_cast<std::size_t>(p), false);
        for (const std::int64_t j : selected) {
            if (j < 0 || j >= p || seen[static_cast<std::size_t>(j)]) {
                set_error(ctx, "selected indices must be unique input columns");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            seen[static_cast<std::size_t>(j)] = true;
        }
        return N4M_OK;
    }

    FitFn fit_fn_;
    SelectionRule rule_;
    std::vector<std::int64_t> selected_;
    std::vector<double> scaling_;
    std::int64_t n_features_ = 0;
    ResultPtr result_;
};

// PLS configuration shared by every selector kernel: SIMPLS, centered X and Y,
// unscaled (the n4m reference selector configuration).
n4m_status_t selector_config(const Params& p, bool store_scores, ConfigPtr& out) {
    n4m_config_t* raw = nullptr;
    n4m_status_t st = n4m_config_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    const std::int64_t k = p.get_int("n_components");
    if (k > std::numeric_limits<std::int32_t>::max()) return N4M_ERR_INVALID_ARGUMENT;
    if (st == N4M_OK) st = n4m_config_set_algorithm(raw, N4M_ALGO_PLS_REGRESSION);
    if (st == N4M_OK) st = n4m_config_set_solver(raw, N4M_SOLVER_SIMPLS);
    if (st == N4M_OK) st = n4m_config_set_deflation(raw, N4M_DEFLATION_REGRESSION);
    if (st == N4M_OK) st = n4m_config_set_n_components(raw, static_cast<std::int32_t>(k));
    if (st == N4M_OK) st = n4m_config_set_center_x(raw, 1);
    if (st == N4M_OK) st = n4m_config_set_scale_x(raw, param_index(p.spec(), "scale_x") >= 0 &&
                                                        p.get_bool("scale_x"));
    if (st == N4M_OK) st = n4m_config_set_center_y(raw, 1);
    if (st == N4M_OK) st = n4m_config_set_scale_y(raw, 0);
    if (st == N4M_OK) st = n4m_config_set_tol(raw, 1e-6);
    if (st == N4M_OK) st = n4m_config_set_max_iter(raw, 500);
    if (st == N4M_OK) st = n4m_config_set_store_scores(raw, store_scores ? 1 : 0);
    return st;
}

std::int32_t i32(std::int64_t v) {
    if (v > std::numeric_limits<std::int32_t>::max() ||
        v < std::numeric_limits<std::int32_t>::min()) {
        throw IntegerNarrowingError("integer parameter exceeds int32");
    }
    return static_cast<std::int32_t>(v);
}

std::uint64_t u64(const Params& p, const char* name) {
    return static_cast<std::uint64_t>(p.get_int(name));
}

using PlanKernel = std::function<n4m_status_t(n4m_context_t*, const n4m_config_t*,
                                              const n4m_validation_plan_t*, const Params&,
                                              const FitInputs&, n4m_method_result_t**)>;
using ConfigKernel = std::function<n4m_status_t(n4m_context_t*, const n4m_config_t*,
                                                const Params&, const FitInputs&,
                                                n4m_method_result_t**)>;

// Kernels taking (config, internal-CV plan).
std::unique_ptr<Adapter> with_plan(PlanKernel kernel, SelectionRule rule = {}) {
    return std::make_unique<SelectorAdapter>(
        [kernel](n4m_context_t* ctx, const Params& p, const FitInputs& in,
                 n4m_method_result_t** out) {
            ConfigPtr cfg;
            n4m_status_t st = selector_config(p, false, cfg);
            if (st != N4M_OK) return st;
            PlanPtr plan;
            st = make_plan(ctx, in, p.get_int("cv"), plan);
            return st != N4M_OK ? st : kernel(ctx, cfg.get(), plan.get(), p, in, out);
        },
        std::move(rule));
}

// Kernels taking a config but no plan.
std::unique_ptr<Adapter> with_config(ConfigKernel kernel, SelectionRule rule = {}) {
    return std::make_unique<SelectorAdapter>(
        [kernel](n4m_context_t* ctx, const Params& p, const FitInputs& in,
                 n4m_method_result_t** out) {
            ConfigPtr cfg;
            n4m_status_t st = selector_config(p, false, cfg);
            return st != N4M_OK ? st : kernel(ctx, cfg.get(), p, in, out);
        },
        std::move(rule));
}

// Stochastic selectors following a published implementation: the core
// kernel draws from the `draws` fit input when given, else from SplitMix64
// started at the `seed` parameter.
using DrawKernel = std::function<n4m_status_t(core::Context&, const Params&, const FitInputs&,
                                              core::DrawSource&, core::MethodResult&)>;

core::DrawSource draw_source(const Params& p, const FitInputs& in,
                             const char* seed_param = "seed") {
    if (in.draw_lengths != nullptr) {
        return core::DrawSource(in.draws, in.n_draws, in.draw_lengths, in.n_draw_calls);
    }
    return core::DrawSource(static_cast<std::uint64_t>(p.get_int(seed_param)));
}

std::unique_ptr<Adapter> with_draws(DrawKernel kernel, SelectionRule rule = {}) {
    return std::make_unique<SelectorAdapter>(
        [kernel](n4m_context_t* ctx, const Params& p, const FitInputs& in,
                 n4m_method_result_t** out) {
            auto& core_ctx = static_cast<core::Context&>(*ctx);
            core::DrawSource draws = draw_source(p, in);
            n4m_status_t st = draws.validate(core_ctx);
            if (st != N4M_OK) return st;
            auto result = std::make_unique<n4m_method_result_s>();
            st = kernel(core_ctx, p, in, draws, *result);
            if (st != N4M_OK) return st;
            *out = result.release();
            return N4M_OK;
        },
        std::move(rule));
}

core::selpls::Pretreat pretreatment(const Params& p) {
    return p.get_int("pretreatment") == 1 ? core::selpls::Pretreat::autoscaling
                                          : core::selpls::Pretreat::center;
}

std::int64_t count(const std::vector<std::int64_t>& selected) {
    return static_cast<std::int64_t>(selected.size());
}

using Selected = std::vector<std::int64_t>;

// The kernel keeps exactly top_k columns.
SelectionRule exactly_top_k() {
    return {"top_k", {}, false, [](const Params& p, std::int64_t) {
                return exactly(p.get_int("top_k"));
            }};
}

// UVE completes a short selection to min_features (negative: n_components,
// 0: no minimum), within the p columns.
SelectionRule uve_minimum() {
    return {"min_features", [](const Params& p, std::int64_t n_features, const Selected& s) {
                const std::int64_t v = p.get_int("min_features");
                if (v < 0 && p.get_int("resampling") == 1) return !s.empty();
                return count(s) >= std::min(v < 0 ? p.get_int("n_components") : v, n_features);
            }, true};
}

// Every PSO mask is repaired to at least n_components columns.
SelectionRule pso_minimum() {
    return {"n_components", [](const Params& p, std::int64_t, const Selected& s) {
                return count(s) >= p.get_int("n_components");
            }};
}

// Whole blocks [b w, min((b + 1) w, p)) of w = interval_width columns: the
// number of blocks the selection covers, or -1 when it covers part of one.
std::int64_t whole_blocks(const Params& p, std::int64_t n_features, const Selected& selected) {
    const std::int64_t w = p.get_int("interval_width");
    const std::int64_t n_blocks = n_features / w + (n_features % w != 0 ? 1 : 0);
    std::vector<std::int64_t> per_block(static_cast<std::size_t>(n_blocks), 0);
    for (std::int64_t j : selected) ++per_block[static_cast<std::size_t>(j / w)];
    std::int64_t blocks = 0;
    for (std::int64_t b = 0; b < n_blocks; ++b) {
        const std::int64_t in_block = per_block[static_cast<std::size_t>(b)];
        if (in_block != 0 && in_block != std::min(w, n_features - b * w)) return -1;
        blocks += in_block != 0 ? 1 : 0;
    }
    return blocks;
}

// biPLS keeps whole equidistant intervals (the first p mod n_intervals one
// column longer), at least min_intervals of them.
SelectionRule bipls_blocks() {
    return {"n_intervals, min_intervals",
            [](const Params& p, std::int64_t n_features, const Selected& s) {
                const std::int64_t k = p.get_int("n_intervals");
                const std::int64_t size = n_features / k;
                const std::int64_t extra = n_features % k;
                std::vector<std::int64_t> start(static_cast<std::size_t>(k + 1), 0);
                for (std::int64_t i = 0; i < k; ++i) {
                    start[static_cast<std::size_t>(i + 1)] =
                        start[static_cast<std::size_t>(i)] + size + (i < extra ? 1 : 0);
                }
                std::vector<std::int64_t> per_block(static_cast<std::size_t>(k), 0);
                for (std::int64_t j : s) {
                    const auto it = std::upper_bound(start.begin(), start.end(), j);
                    ++per_block[static_cast<std::size_t>(it - start.begin() - 1)];
                }
                std::int64_t blocks = 0;
                for (std::int64_t b = 0; b < k; ++b) {
                    const std::int64_t in_block = per_block[static_cast<std::size_t>(b)];
                    const std::int64_t length = start[static_cast<std::size_t>(b + 1)] -
                                                start[static_cast<std::size_t>(b)];
                    if (in_block != 0 && in_block != length) return false;
                    blocks += in_block != 0 ? 1 : 0;
                }
                return p.get_int("combination_method") == 1 ? blocks == 1
                                                           : blocks >= p.get_int("min_intervals");
            }};
}

// siPLS keeps exactly combination_size whole intervals.
SelectionRule sipls_blocks() {
    return {"interval_width, combination_size",
            [](const Params& p, std::int64_t n_features, const Selected& s) {
                return whole_blocks(p, n_features, s) == p.get_int("combination_size");
            },
            false,
            [](const Params& p, std::int64_t n_features) {
                // The last interval is shorter when the width does not divide the columns.
                const std::int64_t w = p.get_int("interval_width");
                const std::int64_t n = p.get_int("combination_size") * w;
                return n_features % w == 0 ? exactly(n) : at_most(std::min(n, n_features));
            }};
}

// iPLS keeps one window of interval_width consecutive columns that starts on a
// multiple of interval_step.
SelectionRule interval_window() {
    return {"interval_width, interval_step",
            [](const Params& p, std::int64_t n_features, const Selected& s) {
                const std::int64_t w = p.get_int("interval_width");
                const auto [lo, hi] = std::minmax_element(s.begin(), s.end());
                if (p.get_int("search") == 1) {
                    if (count(s) < w || *hi >= n_features) return false;
                    std::vector<bool> present(static_cast<std::size_t>(n_features), false);
                    for (auto index : s) present[static_cast<std::size_t>(index)] = true;
                    std::vector<bool> covered(present.size(), false);
                    for (auto start = *lo; start + w <= *hi + 1; ++start) {
                        if (start % p.get_int("interval_step") != 0 ||
                            !std::all_of(present.begin() + start, present.begin() + start + w,
                                         [](bool selected) { return selected; })) continue;
                        std::fill(covered.begin() + start, covered.begin() + start + w, true);
                    }
                    return covered == present;
                }
                return *hi - *lo == w - 1 && *hi < n_features &&
                       *lo % p.get_int("interval_step") == 0;
            },
            false,
            [](const Params& p, std::int64_t n_features) {
                const bool union_of_windows =
                    p.get_int("search") == 1 && p.get_int("combination_method") != 1;
                return union_of_windows ? at_most(n_features) : exactly(p.get_int("interval_width"));
            }};
}

// Variance / correlation filters: top_k >= 1 keeps min(top_k, p) columns;
// otherwise the threshold decides.
SelectionRule filter_top_k() {
    return {"top_k", {}, false, [](const Params& p, std::int64_t n_features) {
                const std::int64_t k = p.get_int("top_k");
                return k < 1 ? at_most(n_features) : exactly(std::min(k, n_features));
            }};
}

core::mse_cv::PlsOptions mse_cv_options(const Params& p, const char* folds, bool scale) {
    return {p.get_int("n_components"), p.get_int(folds), scale};
}

n4m_status_t fit_mse_chain_frog(core::Context& ctx, const Params& p, const FitInputs& in,
                               core::DrawSource& draws, core::MethodResult& out, bool interval) {
    core::mse_cv::Matrix X, Y;
    const auto st = core::mse_cv::read_data(ctx, *in.X, *in.Y, X, Y);
    if (st != N4M_OK) return st;
    const core::mse_cv::FrogOptions options{
        mse_cv_options(p, "cv", p.get_int("pretreatment") == 1), p.get_int("n_iterations"),
        p.get_int(interval ? "initial_intervals" : "initial_size"),
        p.get_int(interval ? "n_intervals_to_select" : "top_k"),
        interval ? p.get_int("window_size") : 1,
        p.get_double("variance_factor"), p.get_int("subset_expansion_factor"),
        p.get_double("acceptance_factor"), !interval && p.get_int("coefficient_order") == 1,
        interval, interval ? p.get_int("exhausted_windows") != 0 : p.get_int("cutoff_order") != 0};
    return core::mse_cv::frog(ctx, X, Y, options, draws, out);
}

// SPA family: validation_fold < 0 is leave-one-out cross-validation over
// every row; k >= 0 makes the rows whose fold id is k the validation set and
// the others the calibration set.
using SpaKernel = std::function<n4m_status_t(core::Context&, const Params&,
                                             const n4m_matrix_view_t&, const n4m_matrix_view_t&,
                                             const n4m_matrix_view_t*, const n4m_matrix_view_t*,
                                             const core::SpaParams&, core::MethodResult&)>;

using SpaProcedureKernel = n4m_status_t (*)(core::Context&, const core::mse_cv::Matrix&,
                                         const core::mse_cv::Matrix&, std::int64_t, const Params&,
                                         core::mse_cv::PlsOptions, core::MethodResult&);

std::unique_ptr<Adapter> with_spa_split(SpaKernel kernel,
                                        SpaProcedureKernel procedure_kernel = nullptr,
                                        bool vip = false) {
    return std::make_unique<SelectorAdapter>(
        [kernel, procedure_kernel](n4m_context_t* ctx, const Params& p, const FitInputs& in,
                                 n4m_method_result_t** out) {
            auto& core_ctx = static_cast<core::Context&>(*ctx);
            if (procedure_kernel != nullptr && p.get_int("procedure") == 1) {
                if (in.fold_ids != nullptr || p.get_int("validation_fold") != -1) {
                    set_error(ctx, "SPA fixed-length PLS uses its own contiguous K-fold validation");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                core::mse_cv::Matrix X, Y;
                auto st = core::mse_cv::read_data(core_ctx, *in.X, *in.Y, X, Y);
                if (st != N4M_OK) return st;
                auto result = std::make_unique<n4m_method_result_s>();
                st = procedure_kernel(core_ctx, X, Y, p.get_int("top_k"), p,
                                      mse_cv_options(p, "cv", p.get_bool("scale")), *result);
                if (st == N4M_OK) *out = result.release();
                return st;
            }
            core::SpaParams sp;
            sp.m_min = i32(p.get_int("m_min"));
            sp.m_max = i32(p.get_int("m_max"));
            sp.autoscaling = p.get_bool("autoscaling");
            sp.elimination = p.get_bool("elimination");
            const std::int64_t fold = p.get_int("validation_fold");
            auto result = std::make_unique<n4m_method_result_s>();
            n4m_status_t st = N4M_OK;
            if (fold < 0) {
                if (in.fold_ids != nullptr) {
                    set_error(ctx, "fold_ids is inactive when validation_fold < 0");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                st = kernel(core_ctx, p, *in.X, *in.Y, nullptr, nullptr, sp, *result);
            } else {
                if (in.fold_ids == nullptr) {
                    set_error(ctx, "validation_fold >= 0 needs the fold_ids input");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                const std::int64_t n = in.X->rows;
                std::vector<std::int64_t> cal, val;
                for (std::int64_t i = 0; i < n; ++i) (in.fold_ids[i] == fold ? val : cal).push_back(i);
                if (val.empty() || cal.empty()) {
                    set_error(ctx, "validation_fold must leave calibration and validation rows");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                auto rows = [](const n4m_matrix_view_t& v, const std::vector<std::int64_t>& idx) {
                    std::vector<double> data(idx.size() * static_cast<std::size_t>(v.cols));
                    for (std::size_t r = 0; r < idx.size(); ++r) {
                        for (std::int64_t c = 0; c < v.cols; ++c) {
                            const std::int64_t off = idx[r] * v.row_stride + c * v.col_stride;
                            data[r * static_cast<std::size_t>(v.cols) + static_cast<std::size_t>(c)] =
                                v.dtype == N4M_DTYPE_F64
                                    ? static_cast<const double*>(v.data)[off]
                                    : static_cast<double>(static_cast<const float*>(v.data)[off]);
                        }
                    }
                    return data;
                };
                auto view = [](std::vector<double>& data, std::size_t r, std::int64_t c) {
                    n4m_matrix_view_t v{};
                    v.data = data.data();
                    v.rows = static_cast<std::int64_t>(r);
                    v.cols = c;
                    v.row_stride = c;
                    v.col_stride = 1;
                    v.dtype = N4M_DTYPE_F64;
                    return v;
                };
                std::vector<double> xc = rows(*in.X, cal), yc = rows(*in.Y, cal);
                std::vector<double> xv = rows(*in.X, val), yv = rows(*in.Y, val);
                const n4m_matrix_view_t Xc = view(xc, cal.size(), in.X->cols);
                const n4m_matrix_view_t Yc = view(yc, cal.size(), in.Y->cols);
                const n4m_matrix_view_t Xv = view(xv, val.size(), in.X->cols);
                const n4m_matrix_view_t Yv = view(yv, val.size(), in.Y->cols);
                st = kernel(core_ctx, p, Xc, Yc, &Xv, &Yv, sp, *result);
            }
            if (st != N4M_OK) return st;
            *out = result.release();
            return N4M_OK;
        },
        SelectionRule{
            "m_min or top_k",
            [](const Params& p, std::int64_t, const Selected& selected) {
                return p.get_int("procedure") != 0 || count(selected) >= p.get_int("m_min");
            },
            false,
            [vip](const Params& p, std::int64_t n) {
                if (p.get_int("procedure") == 0) return at_most(n);
                const auto k = core::mse_cv::cardinality(p.get_int("top_k"), n);
                return vip && p.get_int("top_k") == 0 ? at_most(k) : exactly(k);
            }});
}

}  // namespace

std::unique_ptr<Adapter> make_marker_qc(const MethodSpec&) {
    SelectionRule rule;
    rule.check_query = check_doses;
    return std::make_unique<SelectorAdapter>(select_markers, rule);
}

std::unique_ptr<Adapter> make_ld_prune(const MethodSpec& spec) {
    return make_marker_qc(spec);
}

std::unique_ptr<Adapter> make_select_spa(const MethodSpec&) {
    return with_spa_split([](core::Context& ctx, const Params&, const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y, const n4m_matrix_view_t* Xv,
                             const n4m_matrix_view_t* Yv, const core::SpaParams& sp,
                             core::MethodResult& out) {
        return core::select_by_spa(ctx, X, Y, Xv, Yv, {}, sp, out);
    }, [](auto& ctx, const auto& X, const auto& Y, auto k, const Params& p, auto options, auto& out) {
        return core::mse_cv::spa(ctx, X, Y, core::mse_cv::indices(X.cols),
                                  core::mse_cv::cardinality(k, X.cols), options, out, p.get_int("null_projection") != 0);
    });
}

std::unique_ptr<Adapter> make_select_vip_spa(const MethodSpec&) {
    return with_spa_split([](core::Context& ctx, const Params& p, const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y, const n4m_matrix_view_t* Xv,
                             const n4m_matrix_view_t* Yv, const core::SpaParams& sp,
                             core::MethodResult& out) {
        return core::select_by_vip_spa(ctx, X, Y, Xv, Yv, i32(p.get_int("n_components")),
                                       p.get_double("vip_threshold"), sp, out);
    }, [](auto& ctx, const auto& X, const auto& Y, auto k, const Params& p, auto options, auto& out) {
        return core::mse_cv::vip_spa(ctx, X, Y, k, p.get_double("vip_threshold"), options, out);
    }, true);
}

std::unique_ptr<Adapter> make_select_randomization(const MethodSpec&) {
    return with_config([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_feature_selection_randomization_select(
            ctx, cfg, in.X, in.Y, i32(p.get_int("n_permutations")),
            u64(p, "randomization_seed"), p.get_double("alpha"), out);
    });
}

std::unique_ptr<Adapter> make_select_stability(const MethodSpec&) {
    return with_draws(
        [](core::Context& ctx, const Params& p, const FitInputs& in, core::DrawSource& draws,
           core::MethodResult& out) {
            core::McuveParams mp;
            mp.n_components = i32(p.get_int("n_components"));
            mp.pretreatment = pretreatment(p);
            mp.n_runs = i32(p.get_int("n_runs"));
            mp.ratio = p.get_double("ratio");
            mp.top_k = i32(p.get_int("top_k"));
            return core::select_by_mcuve(ctx, *in.X, *in.Y, mp, draws, out);
        },
        exactly_top_k());
}

// When UVE keeps fewer than min_features columns (-1 means n_components, 0
// disables), the highest real stability scores complete the selection,
// appended after the native picks (non-finite scores rank last, ties to the
// lower index) -- the n4m reference rule, now native.
std::unique_ptr<Adapter> make_select_uve(const MethodSpec&) {
    auto kernel = [](auto ctx, auto cfg, auto plan, const Params& p, const FitInputs& in,
                        n4m_method_result_t** out) {
        const bool monte_carlo = p.get_int("resampling") == 1;
        const auto seed = u64(p, "noise_seed");
        auto& core_ctx = static_cast<core::Context&>(*ctx);
        core::DrawSource draws = draw_source(p, in, "noise_seed");
        n4m_status_t st = draws.validate(core_ctx);
        if (st != N4M_OK) return st;
        const auto minimum = p.get_int("min_features");
        auto owned = std::make_unique<n4m_method_result_s>();
        st = capi::uve_select(ctx, cfg, in.X, in.Y, plan,
                              monte_carlo ? 0 : i32(p.get_int("noise_features")),
                              p.get_double("noise_scale"), seed, draws,
                              owned.get(), monte_carlo);
        if (st == N4M_OK) st = draws.finish(core_ctx);
        if (st != N4M_OK) return st;
        const auto requested = p.get_int("n_components");
        const auto components = monte_carlo ? std::min({requested, in.X->rows, in.X->cols}) : requested;
        const std::int64_t min_features = minimum < 0 ? components : minimum;
        auto& result = *owned;
        auto& selected = result.int64_arrays["selected_indices"];
        double cutoff = p.get_double("stability_threshold");
        const double percentile = p.get_double("threshold_percentile");
        if (monte_carlo && percentile >= 0.0) {
            if (cutoff >= 0.0) {
                set_error(ctx, "choose either a fixed or a percentile stability threshold");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            auto noise = result.double_arrays.at("noise_stability_scores");
            if (noise.empty()) return N4M_ERR_NUMERICAL_FAILURE;
            std::sort(noise.begin(), noise.end());
            const double index = (percentile / 100.0) * static_cast<double>(noise.size() - 1);
            const auto lo = static_cast<std::size_t>(index);
            const auto hi = static_cast<std::size_t>(std::ceil(index));
            cutoff = noise[lo] + (index - static_cast<double>(lo)) * (noise[hi] - noise[lo]);
        }
        if (monte_carlo && cutoff >= 0.0) {
            const auto& scores = result.double_arrays.at("real_stability_scores");
            selected.clear();
            for (std::size_t j = 0; j < scores.size(); ++j) {
                if (scores[j] > cutoff) selected.push_back(static_cast<std::int64_t>(j));
            }
            result.set_int64_vector("raw_selected_indices", selected);
            result.set_scalar("noise_threshold", cutoff);
            result.set_scalar("selected_count", static_cast<double>(selected.size()));
        }
        const bool replace_support = p.get_bool("small_support_fallback") &&
                                      minimum != 0 && count(selected) <= components + 1;
        if (!replace_support && count(selected) >= min_features) {
            *out = owned.release();
            return N4M_OK;
        }
        const auto scores_it = result.double_arrays.find("real_stability_scores");
        const std::int64_t n_features = in.X->cols;
        if (scores_it == result.double_arrays.end() ||
            static_cast<std::int64_t>(scores_it->second.size()) != n_features) {
            set_error(ctx, "UVE selected fewer than min_features and has no stability scores");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        const auto& scores = scores_it->second;
        std::vector<std::int64_t> order(static_cast<std::size_t>(n_features));
        for (std::int64_t j = 0; j < n_features; ++j) order[static_cast<std::size_t>(j)] = j;
        auto score = [&](std::int64_t j) {
            const double v = scores[static_cast<std::size_t>(j)];
            return std::isfinite(v) ? v : -std::numeric_limits<double>::infinity();
        };
        std::stable_sort(order.begin(), order.end(),
                         [&](std::int64_t a, std::int64_t b) { return score(a) > score(b); });
        if (replace_support) {
            selected.assign(order.begin(), order.begin() + std::min(components, n_features));
        }
        for (std::int64_t j : order) {
            if (static_cast<std::int64_t>(selected.size()) >= min_features) break;
            if (std::find(selected.begin(), selected.end(), j) == selected.end()) {
                selected.push_back(j);
            }
        }
        result.set_scalar("selected_count", static_cast<double>(selected.size()));
        *out = owned.release();
        return N4M_OK;
    };
    return std::make_unique<SelectorAdapter>(
        [kernel](n4m_context_t* ctx, const Params& p, const FitInputs& in,
                 n4m_method_result_t** out) {
            ConfigPtr cfg;
            auto status = selector_config(p, false, cfg);
            if (status != N4M_OK) return status;
            PlanPtr plan;
            if (p.get_int("resampling") == 2) {
                if (in.fold_ids || p.get_double("assessment_fraction") <= 0 ||
                    p.get_double("noise_scale") != 1e-10 || p.get_bool("small_support_fallback")) {
                    set_error(ctx, "Cai MC-UVE requires an assessment split and no noise or CV plan");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                auto draws = draw_source(p, in, "noise_seed");
                status = draws.validate(*ctx);
                if (status != N4M_OK) return status;
                core::McuveParams mp;
                mp.n_components = i32(p.get_int("n_components"));
                mp.n_runs = i32(p.get_int("n_runs"));
                mp.ratio = p.get_double("ratio");
                mp.assessment_fraction = p.get_double("assessment_fraction");
                mp.top_k = std::max(mp.n_components, i32(p.get_int("min_features")));
                auto result = std::make_unique<n4m_method_result_s>();
                status = core::select_by_mcuve(*ctx, *in.X, *in.Y, mp, draws, *result);
                if (status == N4M_OK) *out = result.release();
                return status;
            }
            if (p.get_int("resampling") == 1) {
                const auto n = in.X->rows;
                const auto calibration = static_cast<std::int64_t>(
                    std::floor(static_cast<double>(n) * p.get_double("ratio")));
                if (in.fold_ids != nullptr || p.get_int("cv") != 0 ||
                    calibration < 3 || calibration >= n || in.Y->cols != 1) {
                    set_error(ctx, "monte_carlo UVE resampling needs one response, at least three "
                                   "calibration rows and its own calibration subsets");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                status = n4m_config_set_rng_kind(cfg.get(), N4M_RNG_MT_R);
                if (status != N4M_OK) return status;
                n4m_validation_plan_t* raw = nullptr;
                status = n4m_validation_plan_create(&raw);
                if (status != N4M_OK) return status;
                plan.reset(raw);
                status = n4m_validation_plan_set_n_samples(raw, n);
                // Only the fold count and calibration size are used by MCUVE;
                // its sampled permutations supply the actual row identities.
                std::vector<std::int64_t> rows(static_cast<std::size_t>(n));
                std::iota(rows.begin(), rows.end(), 0);
                for (std::int64_t i = 0; i < p.get_int("n_runs") && status == N4M_OK; ++i) {
                    status = n4m_validation_plan_add_fold(raw, rows.data(), calibration,
                                                          rows.data() + calibration, n - calibration);
                }
            } else {
                status = make_plan(ctx, in, p.get_int("cv"), plan);
            }
            return status != N4M_OK ? status : kernel(ctx, cfg.get(), plan.get(), p, in, out);
        },
        uve_minimum());
}

std::unique_ptr<Adapter> make_select_enpls_fs(const MethodSpec&) {
    return with_draws(
        [](core::Context& ctx, const Params& p, const FitInputs& in, core::DrawSource& draws,
           core::MethodResult& out) {
            const core::EnplsParams params{p.get_int("top_k"), p.get_int("max_components"),
                p.get_int("cv_folds"), p.get_int("n_runs"), p.get_double("ratio"),
                p.get_int("resampling") == 1};
            return core::select_by_enpls(ctx, *in.X, *in.Y, params, draws, out);
        },
        exactly_top_k());
}

std::unique_ptr<Adapter> make_select_swpa_pls(const MethodSpec&) {
    return with_draws(
        [](core::Context& ctx, const Params& p, const FitInputs& in, core::DrawSource& draws,
           core::MethodResult& out) {
            // The default bound is lowered to the columns. The rows and the
            // window already lower every bound in the kernel.
            auto components = p.get_int("n_components");
            if (p.at_default(param_index(p.spec(), "n_components"))) {
                components = std::min(components, in.X->cols);
            }
            const core::SwpaParams params{components, p.get_int("n_runs"),
                p.get_int("window_size"), p.get_double("ratio"), p.get_double("alpha"),
                p.get_int("significance_test") == 1, p.get_int("permutation_rule") == 1};
            return core::select_by_swpa(ctx, *in.X, *in.Y, params, draws, out);
        },
        {nullptr, {}, true});
}

std::unique_ptr<Adapter> make_select_cars(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        const auto procedure = p.get_int("procedure");
        if (procedure == 1) {
            core::mse_cv::Matrix X, Y;
            const auto st = core::mse_cv::read_data(ctx, *in.X, *in.Y, X, Y);
            if (st != N4M_OK) return st;
            const core::mse_cv::CarsOptions options{
                mse_cv_options(p, "n_folds", p.get_int("pretreatment") == 1), core::mse_cv::cardinality(p.get_int("top_k"), X.cols),
                p.get_int("n_cars_runs"), p.get_int("n_sample_runs"),
                p.get_double("fit_samples_ratio")};
            return core::mse_cv::cars(ctx, X, Y, options, draws, out);
        }
        if (procedure == 2) {
            if (p.get_int("plot_result")) {
                ctx.set_error("carsAlgo 0.5.0 plot=FALSE: object 'p' not found");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            return core::select_by_cars_replicate_path(ctx, *in.X, *in.Y, p.get_int("n_components"),
                                           p.get_int("n_folds"), p.get_int("max_iter"),
                                           p.get_int("n_monte_carlo"), draws, out);
        }
        core::CarsParams cp;
        cp.n_components = i32(p.get_int("n_components"));
        cp.n_folds = i32(p.get_int("n_folds"));
        cp.pretreatment = pretreatment(p);
        cp.n_runs = i32(p.get_int("n_runs"));
        cp.sample_ratio = p.get_double("fit_samples_ratio");
        cp.initial_ratio = p.get_double("n_variables_ratio_start");
        cp.final_ratio = p.get_double("n_variables_ratio_end");
        cp.one_sd_rule = p.get_int("lv_rule") == 0;
        cp.order = i32(p.get_int("cv_order"));
        cp.original_coefficients = p.get_int("coefficient_units") == 1;
        cp.libpls_chain = cp.original_coefficients;  // fixed only by libpls_1_95
        return core::select_by_cars(ctx, *in.X, *in.Y, cp, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_random_frog(const MethodSpec&) {
    return with_draws(
        [](core::Context& ctx, const Params& p, const FitInputs& in, core::DrawSource& draws,
           core::MethodResult& out) {
            if (p.get_int("procedure") == 1) return fit_mse_chain_frog(ctx, p, in, draws, out, false);
            if (p.get_int("initial_size") < 2) {
                ctx.set_error("Random Frog RMSECV chain requires initial_size >= 2");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            core::RandomFrogParams rp;
            rp.n_components = i32(p.get_int("n_components"));
            rp.pretreatment = pretreatment(p);
            rp.n_iterations = i32(p.get_int("n_iterations"));
            rp.initial_size = i32(p.get_int("initial_size"));
            rp.top_k = i32(p.get_int("top_k"));
            rp.variance_factor = p.get_double("variance_factor");
            rp.subset_expansion_factor = i32(p.get_int("subset_expansion_factor"));
            rp.acceptance_factor = p.get_double("acceptance_factor");
            rp.cv = i32(p.get_int("cv"));
            return core::select_by_random_frog(ctx, *in.X, *in.Y, rp, draws, out);
        },
        exactly_top_k());
}

std::unique_ptr<Adapter> make_select_scars(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::ScarsParams sp;
        sp.n_components = i32(p.get_int("n_components"));
        sp.n_folds = i32(p.get_int("n_folds"));
        sp.pretreatment = pretreatment(p);
        sp.n_loops = i32(p.get_int("n_loops"));
        sp.n_monte_carlo = i32(p.get_int("n_monte_carlo"));
        sp.sample_ratio = p.get_double("sample_ratio");
        sp.one_sd_rule = p.get_int("lv_rule") == 0;
        sp.order = i32(p.get_int("cv_order"));
        return core::select_by_scars(ctx, *in.X, *in.Y, sp, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_ga(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        if (p.get_int("procedure") == 1) {
            const auto population = p.get_int("binary_population_size");
            const core::BinaryGaParams params{population, p.get_int("generations"),
                p.get_int("zero_to_one_ratio"), p.get_int("mutation_fitness") == 1,
                p.get_int("terminal_rule") == 1,
                // plsVarSel ga_pls returns 100 there.
                p.get_int("preset") == 1 ? 100.0 : std::numeric_limits<double>::infinity()};
            return core::select_by_binary_ga(ctx, *in.X, *in.Y, params, draws, out);
        }
        core::GaParams gp;
        gp.autoscaling = i32(p.get_int("autoscaling"));
        gp.n_deletion_groups = i32(p.get_int("n_deletion_groups"));
        gp.population_size = i32(p.get_int("population_size"));
        gp.initial_variables_mean = p.get_double("initial_variables_mean");
        gp.max_variables = i32(p.get_int("max_variables"));
        gp.mutation_probability = p.get_double("mutation_probability");
        gp.crossover_probability = p.get_double("crossover_probability");
        gp.backward_frequency = i32(p.get_int("backward_frequency"));
        gp.n_runs = i32(p.get_int("n_runs"));
        gp.max_components = i32(p.get_int("max_components"));
        gp.n_evaluations = i32(p.get_int("n_evaluations"));
        const auto status = core::select_by_ga(ctx, *in.X, *in.Y, gp, draws, out);
        if (status == N4M_OK && out.int64_arrays.at("selected_indices").empty()) {
            ctx.set_error("selector returned no selected_indices");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        return status;
    }, {"procedure", [](const Params& p, std::int64_t, const Selected& s) {
            return p.get_int("procedure") == 1 || !s.empty();
        }, true});
}

std::unique_ptr<Adapter> make_select_pso(const MethodSpec&) {
    return std::make_unique<SelectorAdapter>(
        [](n4m_context_t* ctx, const Params& p, const FitInputs& in, n4m_method_result_t** out) {
            ConfigPtr cfg;
            n4m_status_t st = selector_config(p, false, cfg);
            if (st != N4M_OK) return st;
            PlanPtr plan;
            st = make_plan(ctx, in, p.get_int("cv"), plan);
            if (st != N4M_OK) return st;
            auto& core_ctx = static_cast<core::Context&>(*ctx);
            core::DrawSource draws = draw_source(p, in);
            st = draws.validate(core_ctx);
            if (st != N4M_OK) return st;
            auto result = std::make_unique<n4m_method_result_s>();
            st = core::select_by_pso(core_ctx, *static_cast<const core::Config*>(cfg.get()), *in.X,
                                     *in.Y, *static_cast<const core::ValidationPlan*>(plan.get()),
                                     i32(p.get_int("n_swarm")), i32(p.get_int("n_iterations")),
                                     p.get_double("w"), p.get_double("c1"), p.get_double("c2"),
                                     p.get_double("v_max"), draws, *result);
            if (st != N4M_OK) return st;
            *out = result.release();
            return N4M_OK;
        },
        pso_minimum());
}

std::unique_ptr<Adapter> make_select_vissa(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        if (p.get_int("procedure") == 1) {
            core::mse_cv::Matrix X, Y;
            const auto st = core::mse_cv::read_data(ctx, *in.X, *in.Y, X, Y);
            if (st != N4M_OK) return st;
            return core::mse_cv::vissa(ctx, X, Y, mse_cv_options(p, "n_folds", p.get_int("pretreatment") == 1),
                                       core::mse_cv::cardinality(p.get_int("top_k"), X.cols),
                                       p.get_int("n_submodels"), p.get_double("ratio"),
                                       p.get_int("max_iter"), draws, out, p.get_int("cutoff_order") != 0);
        }
        core::VissaParams vp;
        vp.n_components = i32(p.get_int("n_components"));
        vp.n_folds = i32(p.get_int("n_folds"));
        vp.pretreatment = pretreatment(p);
        vp.n_submodels = i32(p.get_int("n_submodels"));
        vp.ratio = p.get_double("ratio");
        return core::select_by_vissa(ctx, *in.X, *in.Y, vp, draws, out);
    });
}

// plsVarSel shaving: the CV segments are the fold_ids input when given, else
// the random cvsegments of one drawn permutation.
std::unique_ptr<Adapter> make_select_shaving(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::ShavingParams sp;
        sp.n_components = i32(p.get_int("n_components"));
        sp.filter = i32(p.get_int("method"));
        sp.prop = p.get_double("prop");
        sp.min_left = p.get_double("min_left");
        sp.comp_type = i32(p.get_int("comp_type"));
        sp.n_segments = i32(p.get_int("n_segments"));
        return core::select_by_shaving(ctx, *in.X, *in.Y, sp, in.fold_ids, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_bve(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::VipEliminationParams vp;
        vp.n_components = i32(p.get_int("n_components"));
        vp.ratio = p.get_double("ratio");
        vp.vip_threshold = p.get_double("vip_threshold");
        return core::select_by_bve(ctx, *in.X, *in.Y, vp, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_rep(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::VipEliminationParams vp;
        vp.n_components = i32(p.get_int("n_components"));
        vp.ratio = p.get_double("ratio");
        vp.vip_threshold = p.get_double("vip_threshold");
        return core::select_by_rep(ctx, *in.X, *in.Y, vp, i32(p.get_int("n_repeats")), draws,
                                   out);
    });
}

std::unique_ptr<Adapter> make_select_ipw(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::IpwParams ip;
        ip.n_components = i32(p.get_int("n_components"));
        ip.n_iterations = i32(p.get_int("n_iterations"));
        ip.threshold = p.get_double("threshold");
        ip.scale = p.get_bool("scale");
        ip.original_importance = p.get_int("importance_units") == 1;
        return core::select_by_ipw(ctx, *in.X, *in.Y, ip, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_st(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::StParams sp;
        sp.n_components = i32(p.get_int("n_components"));
        sp.shrink = p.get_doubles("shrink");
        sp.n_segments = i32(p.get_int("n_segments"));
        return core::select_by_st(ctx, *in.X, *in.Y, sp, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_t2(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::T2Params tp;
        tp.n_components = i32(p.get_int("n_components"));
        tp.alpha = p.get_doubles("alpha_thresholds");
        tp.ratio = p.get_double("ratio");
        return core::select_by_t2(ctx, *in.X, *in.Y, tp, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_bipls(const MethodSpec&) {
    return with_plan([](auto ctx, auto cfg, auto plan, const Params& p, const FitInputs& in,
                        auto out) {
        if (p.get_int("procedure") == 1) {
            const core::StepwiseIntervalOptions options{
                0, 0, i32(p.get_int("n_intervals")), i32(p.get_int("min_intervals")),
                i32(p.get_int("max_steps")), true, p.get_bool("full_path"),
                p.get_int("component_selection") == 1, p.get_int("component_selection") == 2,
                p.get_int("scoring") == 1, p.get_int("combination_method") == 1};
            return core::select_stepwise_intervals(
                *static_cast<core::Context*>(ctx), *static_cast<const core::Config*>(cfg),
                *in.X, *in.Y, *static_cast<const core::ValidationPlan*>(plan), options, out);
        }
        return n4m_feature_selection_bipls_select_v2(ctx, cfg, in.X, in.Y, plan,
                                                     i32(p.get_int("n_intervals")),
                                                     i32(p.get_int("min_intervals")), out);
    },
                     bipls_blocks());
}

std::unique_ptr<Adapter> make_select_sipls(const MethodSpec&) {
    return with_plan([](auto ctx, auto cfg, auto plan, const Params& p, const FitInputs& in,
                        auto out) {
        return n4m_feature_selection_sipls_select(ctx, cfg, in.X, in.Y, plan,
                                                  i32(p.get_int("interval_width")),
                                                  i32(p.get_int("combination_size")), out);
    },
                     sipls_blocks());
}

// Fixed-width iPLS window scan: the kernel of the legacy Selector, on the same
// internal plan.
std::unique_ptr<Adapter> make_select_interval(const MethodSpec&) {
    return with_plan([](auto ctx, auto cfg, auto plan, const Params& p, const FitInputs& in,
                        auto out) {
        if (p.get_int("search") == 1) {
            const core::StepwiseIntervalOptions options{
                i32(p.get_int("interval_width")), i32(p.get_int("interval_step")), 0, 0,
                i32(p.get_int("max_steps")), false, p.get_bool("full_path"),
                p.get_int("component_selection") == 1, p.get_int("component_selection") == 2,
                p.get_int("scoring") == 1, p.get_int("combination_method") == 1};
            return core::select_stepwise_intervals(
                *static_cast<core::Context*>(ctx), *static_cast<const core::Config*>(cfg),
                *in.X, *in.Y, *static_cast<const core::ValidationPlan*>(plan), options, out);
        }
        return n4m_feature_selection_interval_select(ctx, cfg, in.X, in.Y, plan,
                                                     i32(p.get_int("interval_width")),
                                                     i32(p.get_int("interval_step")), out);
    },
                     interval_window());
}

std::unique_ptr<Adapter> make_select_emcuve(const MethodSpec&) {
    return with_config([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        auto& core_ctx = static_cast<core::Context&>(*ctx);
        core::DrawSource draws = draw_source(p, in, "noise_seed");
        n4m_status_t st = draws.validate(core_ctx);
        if (st != N4M_OK) return st;
        const core::EmcuveParams params{i32(p.get_int("sample_size")), i32(p.get_int("n_runs")),
            i32(p.get_int("noise_features")), p.get_double("noise_scale"), u64(p, "noise_seed"),
            i32(p.get_int("n_ensembles")), p.get_double("vote_threshold"),
            i32(p.get_int("threshold_mode"))};
        auto result = std::make_unique<n4m_method_result_s>();
        st = capi::emcuve_select(ctx, cfg, in.X, in.Y, params, draws, result.get());
        if (st == N4M_OK) st = draws.finish(core_ctx);
        if (st != N4M_OK) return st;
        *out = result.release();
        return N4M_OK;
    }, {nullptr, {}, true});
}

std::unique_ptr<Adapter> make_select_iriv(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        core::IrivParams ip;
        ip.report_infeasible = p.get_int("small_round") != 0;
        ip.max_components = i32(p.get_int("n_components"));
        ip.n_folds = i32(p.get_int("n_folds"));
        ip.pretreatment = pretreatment(p);
        ip.centered_rounds = p.get_int("round_pretreatment") == 1;
        return core::select_by_iriv(ctx, *in.X, *in.Y, ip, draws, out);
    });
}

std::unique_ptr<Adapter> make_select_irf(const MethodSpec&) {
    return with_draws([](core::Context& ctx, const Params& p, const FitInputs& in,
                         core::DrawSource& draws, core::MethodResult& out) {
        if (p.get_int("procedure") != p.get_int("interval_output")) {
            ctx.set_error("IRF requires best_prefix_union with rmsecv_chain or greedy_disjoint with mse_chain");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (p.get_int("procedure") == 1) return fit_mse_chain_frog(ctx, p, in, draws, out, true);
        core::IrfParams ip;
        ip.n_components = i32(p.get_int("n_components"));
        ip.pretreatment = pretreatment(p);
        ip.n_iterations = i32(p.get_int("n_iterations"));
        ip.window_size = i32(p.get_int("window_size"));
        ip.initial_intervals = i32(p.get_int("initial_intervals"));
        ip.variance_factor = p.get_double("variance_factor");
        ip.subset_expansion_factor = i32(p.get_int("subset_expansion_factor"));
        ip.acceptance_factor = p.get_double("acceptance_factor");
        ip.cv = i32(p.get_int("cv"));
        ip.libpls_units = p.get_int("coefficient_units") == 1;
        return core::select_by_irf(ctx, *in.X, *in.Y, ip, draws, out);
    });
}

// Weighted variable combination takes no config: n_components is explicit.
std::unique_ptr<Adapter> make_select_wvc(const MethodSpec&) {
    return std::make_unique<SelectorAdapter>(
        [](n4m_context_t* ctx, const Params& p, const FitInputs& in, n4m_method_result_t** out) {
            return n4m_feature_selection_wvc_select(ctx, in.X, in.Y, i32(p.get_int("n_components")),
                                                    i32(p.get_int("top_k")),
                                                    p.get_bool("normalize") ? 1 : 0, out);
        },
        exactly_top_k());
}

std::unique_ptr<Adapter> make_select_wvc_threshold(const MethodSpec&) {
    return std::make_unique<SelectorAdapter>(
        [](n4m_context_t* ctx, const Params& p, const FitInputs& in, n4m_method_result_t** out) {
            return n4m_feature_selection_wvc_threshold_select_v2(
                ctx, in.X, in.Y, i32(p.get_int("n_components")), p.get_bool("normalize") ? 1 : 0,
                p.get_double("threshold"), out);
        });
}

// Ranks the variables of a PLS model fitted with stored scores (VIP,
// |coefficient| or selectivity ratio).
std::unique_ptr<Adapter> make_select_variable_rank(const MethodSpec&) {
    return std::make_unique<SelectorAdapter>(
        [](n4m_context_t* ctx, const Params& p, const FitInputs& in, n4m_method_result_t** out) {
            ConfigPtr cfg;
            n4m_status_t st = selector_config(p, true, cfg);
            if (st != N4M_OK) return st;
            n4m_model_t* raw = nullptr;
            st = n4m_model_fit(ctx, cfg.get(), in.X, in.Y, &raw);
            if (st != N4M_OK) return st;
            std::unique_ptr<n4m_model_t, void (*)(n4m_model_t*)> model(raw, n4m_model_destroy);
            return n4m_feature_selection_variable_select_rank(
                ctx, model.get(), in.X, i32(p.get_int("rank_method")), i32(p.get_int("top_k")),
                out);
        },
        exactly_top_k());
}

namespace {

// Variance / correlation filters: the kernel handle's selected columns.
template <typename H>
std::unique_ptr<Adapter> column_filter(
    n4m_status_t (*create)(H**, double, std::int32_t), void (*destroy)(H*),
    n4m_status_t (*fit)(H*, n4m_matrix_view_t, const FitInputs&),
    n4m_status_t (*selected)(const H*, std::vector<std::int64_t>&)) {
    return std::make_unique<SelectorAdapter>(
        [=](n4m_context_t* ctx, const Params& p, const FitInputs& in, n4m_method_result_t** out) {
            H* raw = nullptr;
            n4m_status_t st = create(&raw, p.get_double("threshold"), i32(p.get_int("top_k")));
            if (st != N4M_OK) {
                set_error(ctx, "invalid filter parameters");
                return st;
            }
            std::unique_ptr<H, void (*)(H*)> handle(raw, destroy);
            // The correlation; scikit-learn accepts a missing value for the variance.
            if (p.requires_y()) st = check_finite(ctx, p, in);
            if (st != N4M_OK) return st;
            std::vector<double> storage;
            st = fit(handle.get(), contiguous_view(*in.X, storage), in);
            std::vector<std::int64_t> indices;
            if (st == N4M_OK) st = selected(handle.get(), indices);
            if (st != N4M_OK) return st;
            auto result = std::make_unique<n4m_method_result_s>();
            result->set_int64_vector("selected_indices", std::move(indices));
            *out = result.release();
            return N4M_OK;
        },
        filter_top_k());
}

}  // namespace

std::unique_ptr<Adapter> make_select_variance(const MethodSpec&) {
    return column_filter<n4m_filter_variance_handle_t>(
        n4m_feature_selection_variance_create, n4m_feature_selection_variance_destroy,
        [](n4m_filter_variance_handle_t* h, n4m_matrix_view_t x, const FitInputs&) {
            return n4m_feature_selection_variance_fit(h, x);
        },
        variance_filter_selected);
}

std::unique_ptr<Adapter> make_select_correlation(const MethodSpec&) {
    return column_filter<n4m_filter_correlation_handle_t>(
        n4m_feature_selection_correlation_create, n4m_feature_selection_correlation_destroy,
        [](n4m_filter_correlation_handle_t* h, n4m_matrix_view_t x, const FitInputs& in) {
            if (in.Y->cols != 1) return N4M_ERR_SHAPE_MISMATCH;
            std::vector<double> y;
            const n4m_matrix_view_t yv = contiguous_view(*in.Y, y);
            return n4m_feature_selection_correlation_fit(
                h, x, static_cast<const double*>(yv.data), yv.rows);
        },
        correlation_filter_selected);
}

}  // namespace n4m::estimator
