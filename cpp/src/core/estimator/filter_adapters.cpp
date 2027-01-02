// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Sample-filter role adapters over the outlier kernels (core/filters/*):
// fit learns the keep rule on training rows, apply_mask writes 1 (keep) or 0
// (exclude) for any rows. The Y-outlier filter reads the one-column target at
// fit and apply; the others read X and ignore Y. The composite filter fits at most one
// leverage and one quality kernel on the same rows and combines their masks
// with n4m_filter_composite_combine (the kernel of the CompositeFilter
// handle API).

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "core/estimator/fit_draws.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/filters/composite.h"
#include "core/filters/high_leverage.h"
#include "core/filters/spectral_quality.h"
#include "core/filters/x_outlier.h"
#include "core/filters/y_outlier.h"
#include "core/method_result.hpp"

namespace n4m::estimator {

namespace {

constexpr std::uint32_t kTagFilter = 0x314C4653u;  // "SFL1"

// Rows the kernel reads: X, or the one-column Y for target filters.
struct Rows {
    const double* data;
    std::int64_t rows;
    std::int64_t cols;
};

template <typename S>
struct FilterKernel {
    std::function<S*(const Params&)> create;  // nullptr on invalid parameters
    void (*destroy)(S*);
    bool reads_y;
    n4m_status_t (*fit)(S*, const Rows&, const Params&, n4m_context_t*);
    n4m_status_t (*apply)(const S*, const Rows&, std::uint8_t*);
    n4m_status_t (*save)(const S*, n4m_state_writer_t*);  // nullptr: not serializable
    n4m_status_t (*load)(S*, n4m_state_reader_t*, std::int64_t n_features);
    n4m_status_t (*fit_draws)(S*, const Rows&, n4m_draws*) = nullptr;
    n4m_status_t (*diagnostics)(const S*, const Rows&, const Params&, n4m_method_result_t&) = nullptr;
    bool (*keeps_missing)(const Params&) = never;
    int (*retains_rows)(const S*) = nullptr;
    n4m_status_t (*scores)(const S*, const double*, std::int64_t, std::int64_t, double*,
                           double*) = nullptr;
};

template <typename S>
class SampleFilterAdapter final : public Adapter {
  public:
    explicit SampleFilterAdapter(FilterKernel<S> kernel) : kernel_(std::move(kernel)) {}

    std::uint64_t capabilities() const noexcept override {
        const bool rows = state_ && kernel_.retains_rows && kernel_.retains_rows(state_.get());
        return N4M_CAP_APPLY_MASK | (kernel_.save ? N4M_CAP_SERIALIZABLE : 0) |
               (rows ? N4M_CAP_RETAINS_TRAINING_ROWS : 0);
    }
    std::int64_t n_features_in() const noexcept override { return n_features_; }
    std::int64_t n_outputs() const noexcept override { return 0; }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        reset();
        n4m_status_t st = create(ctx, params);
        if (st == N4M_OK && !kernel_.keeps_missing(params)) st = check_finite(ctx, params, in);
        std::vector<double> storage;
        Rows rows{};
        if (st == N4M_OK) st = read(ctx, *in.X, in.Y, storage, rows);
        if (st == N4M_OK && kernel_.fit_draws && in.draw_lengths != nullptr) {
            auto draws = fit_draws(in, core::DrawSource::pcg64(0));
            st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
                return kernel_.fit_draws(state_.get(), rows, source.c());
            });
        } else if (st == N4M_OK) {
            st = kernel_.fit(state_.get(), rows, params, ctx);
        }
        if (st != N4M_OK) {
            reset();
            return st;
        }
        if (kernel_.diagnostics != nullptr) {
            auto result = std::make_unique<n4m_method_result_t>();
            if (kernel_.scores && params.get_bool("diagnostics")) st = score_rows(rows, *result);
            if (st == N4M_OK) st = kernel_.diagnostics(state_.get(), rows, params, *result);
            if (st == N4M_OK) result_ = std::move(result);
            else if (st != N4M_ERR_UNSUPPORTED) {
                reset();
                return st;
            }
        }
        n_features_ = in.X->cols;
        return N4M_OK;
    }

    n4m_status_t apply_mask(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                            const n4m_matrix_view_t* Y, std::uint8_t* mask) const override {
        std::vector<double> storage;
        Rows rows{};
        const n4m_status_t st = read(ctx, X, Y, storage, rows);
        return st != N4M_OK ? st : kernel_.apply(state_.get(), rows, mask);
    }

    n4m_status_t query(n4m_context_t*, const std::string& operation, const FitInputs& in,
                       n4m_method_result_t** out) const override {
        if (!kernel_.scores || operation != "scores") return N4M_ERR_UNSUPPORTED;
        if (in.X->cols != n_features_) return N4M_ERR_SHAPE_MISMATCH;
        std::vector<double> storage;
        const auto x = contiguous_view(*in.X, storage);
        auto result = std::make_unique<n4m_method_result_t>();
        const auto st = score_rows({static_cast<const double*>(x.data), x.rows, x.cols}, *result);
        if (st == N4M_OK) *out = result.release();
        return st;
    }

    n4m_status_t save_state(n4m_context_t* ctx, std::vector<StateBlock>& out) const override {
        if (kernel_.save == nullptr) {
            set_error(ctx, "this filter's fitted state is not serializable");
            return N4M_ERR_UNSUPPORTED;
        }
        n4m_state_writer_t writer;
        n4m_state_write_i64(&writer, n_features_);
        const n4m_status_t st = kernel_.save(state_.get(), &writer);
        if (st != N4M_OK) return st;
        StateBlock block;
        block.tag = kTagFilter;
        block.bytes = std::move(writer.bytes);
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        reset();
        if (kernel_.load == nullptr || blocks.size() != 1 || blocks[0].tag != kTagFilter) {
            set_error(ctx, "sample filter state must be one SFL1 block");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n4m_state_reader_t reader(blocks[0].bytes.data(), blocks[0].bytes.size());
        std::int64_t width = 0;
        if (!n4m_state_read_i64(&reader, &width) || width <= 0 || width > (std::int64_t{1} << 31)) {
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n4m_status_t st = create(ctx, params);
        if (st == N4M_OK) st = kernel_.load(state_.get(), &reader, width);
        if (st != N4M_OK || reader.remaining() != 0) {
            reset();
            set_error(ctx, "sample filter state does not match the method");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n_features_ = width;
        return N4M_OK;
    }

    // The kernels' state loaders compare their configuration (built from the
    // parameters) with the restored state.
    n4m_status_t check_params(n4m_context_t*, const Params&) const override { return N4M_OK; }

  private:
    n4m_status_t score_rows(const Rows& r, n4m_method_result_t& result) const {
        std::vector<double> scores(static_cast<std::size_t>(r.rows));
        double cutoff;
        const auto st = kernel_.scores(state_.get(), r.data, r.rows, r.cols, scores.data(), &cutoff);
        if (st != N4M_OK) return st;
        result.set_double_matrix("scores", std::move(scores), r.rows, 1);
        result.set_scalar("threshold", cutoff);
        return N4M_OK;
    }

    n4m_status_t create(n4m_context_t* ctx, const Params& params) {
        state_.reset(kernel_.create(params));
        if (!state_) {
            set_error(ctx, "invalid filter parameters");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        return N4M_OK;
    }

    n4m_status_t read(n4m_context_t* ctx, const n4m_matrix_view_t& X, const n4m_matrix_view_t* Y,
                      std::vector<double>& storage, Rows& rows) const {
        const n4m_matrix_view_t* source = &X;
        if (kernel_.reads_y) {
            if (Y == nullptr || Y->cols != 1 || Y->rows != X.rows) {
                set_error(ctx, "this filter needs a one-column Y aligned with X");
                return Y == nullptr ? N4M_ERR_NULL_POINTER : N4M_ERR_SHAPE_MISMATCH;
            }
            source = Y;
        }
        const n4m_matrix_view_t v = contiguous_view(*source, storage);
        rows = {static_cast<const double*>(v.data), v.rows, v.cols};
        return N4M_OK;
    }

    void reset() noexcept {
        state_.reset();
        result_.reset();
        n_features_ = 0;
    }

    struct Destroy {
        void (*destroy)(S*);
        void operator()(S* s) const noexcept { destroy(s); }
    };
    FilterKernel<S> kernel_;
    std::unique_ptr<S, Destroy> state_{nullptr, Destroy{kernel_.destroy}};
    std::unique_ptr<n4m_method_result_t> result_;
    std::int64_t n_features_ = 0;
};

template <typename S>
std::unique_ptr<Adapter> sample_filter(FilterKernel<S> kernel) {
    return std::make_unique<SampleFilterAdapter<S>>(std::move(kernel));
}

// NaN marks an optional threshold as unused.
int is_set(double v) { return std::isnan(v) ? 0 : 1; }
double or_zero(double v) { return std::isnan(v) ? 0.0 : v; }

// The composite's sub-kernels: each one optional, both fitted on the same rows.
struct CompositeState {
    int mode = N4M_FILTER_COMPOSITE_ANY;
    n4m_filter_leverage_state_t* leverage = nullptr;
    n4m_filter_quality_state_t* quality = nullptr;
};

void composite_free(CompositeState* s) {
    if (s == nullptr) return;
    n4m_filter_leverage_state_free(s->leverage);
    n4m_filter_quality_state_free(s->quality);
    delete s;
}

CompositeState* composite_new(const Params& p) {
    auto* s = new CompositeState;
    s->mode = p.get_int("mode") == 0 ? N4M_FILTER_COMPOSITE_ANY : N4M_FILTER_COMPOSITE_ALL;
    bool ok = true;
    if (p.get_bool("with_leverage")) {
        const double absolute = p.get_double("leverage_absolute_threshold");
        s->leverage = n4m_filter_leverage_state_new(
            to_i32(p.get_int("leverage_method")), p.get_double("leverage_threshold_multiplier"),
            is_set(absolute), or_zero(absolute), to_i32(p.get_int("leverage_n_components")),
            p.get_bool("leverage_center") ? 1 : 0);
        ok = s->leverage != nullptr;
    }
    if (ok && p.get_bool("with_quality")) {
        const double max_value = p.get_double("quality_max_value");
        const double min_value = p.get_double("quality_min_value");
        s->quality = n4m_filter_quality_state_new(
            p.get_double("quality_max_nan_ratio"), p.get_double("quality_max_zero_ratio"),
            p.get_double("quality_min_variance"), is_set(max_value), or_zero(max_value),
            is_set(min_value), or_zero(min_value), p.get_bool("quality_check_inf") ? 1 : 0);
        ok = s->quality != nullptr;
    }
    if (!ok) {
        composite_free(s);
        return nullptr;
    }
    return s;
}

n4m_status_t composite_apply(const CompositeState* s, const Rows& r, std::uint8_t* mask) {
    const auto n = static_cast<std::size_t>(r.rows);
    std::vector<std::uint8_t> leverage(s->leverage != nullptr ? n : 0);
    std::vector<std::uint8_t> quality(s->quality != nullptr ? n : 0);
    std::vector<const std::uint8_t*> submasks;
    if (s->leverage != nullptr) {
        const n4m_status_t st = n4m_filter_leverage_state_apply(
            s->leverage, r.data, r.rows, r.cols, leverage.data(), nullptr, nullptr, nullptr);
        if (st != N4M_OK) return st;
        submasks.push_back(leverage.data());
    }
    if (s->quality != nullptr) {
        const n4m_status_t st = n4m_filter_quality_state_apply(
            s->quality, r.data, r.rows, r.cols, quality.data(), nullptr, nullptr, nullptr);
        if (st != N4M_OK) return st;
        submasks.push_back(quality.data());
    }
    return n4m_filter_composite_combine(s->mode, submasks.empty() ? nullptr : submasks.data(),
                                        static_cast<int>(submasks.size()), r.rows, mask,
                                        nullptr, nullptr, nullptr);
}

// PCA leverage has no default number of components (see high_leverage.c).
n4m_status_t fit_leverage(n4m_filter_leverage_state_t* s, const Rows& r, n4m_context_t* ctx,
                          const char* parameter) {
    const n4m_status_t st = n4m_filter_leverage_state_fit(s, r.data, r.rows, r.cols);
    if (st == N4M_ERR_INVALID_ARGUMENT) {
        ctx->set_errorf("give %s: the leverage of a PCA, or of data with at least as many columns "
                        "as rows, needs it", parameter);
    }
    return st;
}

}  // namespace

std::unique_ptr<Adapter> make_filter_composite(const MethodSpec&) {
    using S = CompositeState;
    return sample_filter<S>(
        {[](const Params& p) { return composite_new(p); }, composite_free, false,
         [](S* s, const Rows& r, const Params&, n4m_context_t* ctx) {
             return s->leverage != nullptr
                        ? fit_leverage(s->leverage, r, ctx, "leverage_n_components")
                        : N4M_OK;
         },
         composite_apply, nullptr, nullptr, nullptr, nullptr,
         [](const Params& p) { return !p.get_bool("with_leverage"); }});
}

std::unique_ptr<Adapter> make_filter_y_outlier(const MethodSpec&) {
    using S = n4m_filter_y_outlier_state_t;
    return sample_filter<S>(
        {[](const Params& p) {
             return n4m_filter_y_outlier_state_new(
                 to_i32(p.get_int("method")), p.get_double("threshold"),
                 p.get_double("lower_percentile"), p.get_double("upper_percentile"));
         },
         n4m_filter_y_outlier_state_free, true,
         [](S* s, const Rows& r, const Params& params, n4m_context_t* ctx) {
             const auto status = n4m_filter_y_outlier_fit_span(
                 s, r.data, r.rows, params.get_int("constant_span") != 0);
             if (status == N4M_ERR_NUMERICAL_FAILURE)
                 set_error(ctx, "feature-engine OutlierTrimmer: low variation (zero fitted span)");
             return status;
         },
         [](const S* s, const Rows& r, std::uint8_t* mask) {
             n4m_core_filter_stats_t stats{};
             return n4m_filter_y_outlier_state_apply(s, r.data, r.rows, mask, &stats);
         },
         n4m_filter_y_outlier_state_save,
         [](S* s, n4m_state_reader_t* r, std::int64_t) {
             return n4m_filter_y_outlier_state_load(s, r);
         }, nullptr,
         [](const S* s, const Rows&, const Params& params, n4m_method_result_t& result) {
             if (!params.get_bool("diagnostics")) return N4M_ERR_UNSUPPORTED;
             double lower, upper, center, scale;
             n4m_filter_y_outlier_summary(s, &lower, &upper, &center, &scale);
             result.set_scalar("lower_bound", lower);
             result.set_scalar("upper_bound", upper);
             result.set_scalar("center", center);
             result.set_scalar("scale", scale);
             return N4M_OK;
         }, always});
}

std::unique_ptr<Adapter> make_filter_x_outlier(const MethodSpec&) {
    using S = n4m_filter_x_outlier_state_t;
    return sample_filter<S>(
        {[](const Params& p) {
             const double threshold = p.get_double("threshold");
             const auto method = to_i32(p.get_int("method"));
             const auto neighbors = to_i32(p.get_int("lof_n_neighbors"));
             S* state = n4m_filter_x_outlier_state_new(
                 method, is_set(threshold), or_zero(threshold),
                 to_i32(p.get_int("n_components")), p.get_double("contamination"),
                 static_cast<std::uint64_t>(p.get_int("seed")), to_i32(p.get_int("n_estimators")),
                 p.get_int("max_samples"));
             if (state != nullptr && method == N4M_CORE_X_OUTLIER_LOF) {
                 const auto st = n4m_filter_x_outlier_state_set_lof(
                     state, neighbors, p.get_int("lof_neighbourhood") == 0,
                     p.get_double("lof_density_offset"));
                 if (st != N4M_OK) {
                     n4m_filter_x_outlier_state_free(state);
                     return static_cast<S*>(nullptr);
                 }
             }
             if (state != nullptr && method == N4M_CORE_X_OUTLIER_ROBUST_MAHALANOBIS) {
                 const n4m_mcd_options options{
                     to_i32(p.get_int("mcd_start")),
                     to_i32(p.get_int("mcd_h_rounding")),
                     to_i32(p.get_int("mcd_raw_ddof")),
                     to_i32(p.get_int("mcd_exact_fit_support")),
                     p.get_bool("mcd_correct_trivial_fits"),
                     to_i32(p.get_int("mcd_raw_consistency")),
                     to_i32(p.get_int("mcd_cutoff")),
                     to_i32(p.get_int("mcd_reweight_ddof")),
                     to_i32(p.get_int("mcd_reweight_consistency")),
                     static_cast<n4m_mcd_input>(p.get_int("mcd_input")),
                     p.get_int("mcd_h"), p.get_double("mcd_support_fraction"),
                     p.get_double("mcd_alpha"), p.get_int("mcd_nsamp"),
                     p.get_int("mcd_max_c_steps"), p.get_int("mcd_nmini"), p.get_int("mcd_kmini"),
                     p.get_bool("mcd_assume_centered"),
                     p.get_bool("mcd_finite_sample_correction"), to_i32(p.get_int("mcd_schedule"))};
                 n4m_filter_x_outlier_state_set_mcd(state, options);
             }
             return state;
         },
         n4m_filter_x_outlier_state_free, false,
         [](S* s, const Rows& r, const Params&, n4m_context_t*) { return n4m_filter_x_outlier_state_fit(s, r.data, r.rows, r.cols); },
         [](const S* s, const Rows& r, std::uint8_t* mask) {
             return n4m_filter_x_outlier_state_apply(s, r.data, r.rows, r.cols, mask, nullptr);
         },
         n4m_filter_x_outlier_state_save, n4m_filter_x_outlier_state_load,
         [](S* s, const Rows& r, n4m_draws* draws) {
             return n4m_filter_x_outlier_state_fit_draws(s, r.data, r.rows, r.cols, draws);
         },
         [](const S* s, const Rows& r, const Params& pms, n4m_method_result_t& result) {
             const bool diagnostics = pms.get_bool("diagnostics");
             const n4m_mcd_summary* fit = n4m_filter_x_outlier_state_mcd_summary(s);
             if (fit == nullptr) return diagnostics ? N4M_OK : N4M_ERR_UNSUPPORTED;
             std::vector<double> distances(static_cast<std::size_t>(r.rows));
             const auto st =
                 n4m_filter_x_outlier_state_distances(s, r.data, r.rows, r.cols, distances.data());
             if (st != N4M_OK) return st;
             const auto p = fit->cols;
             result.set_int64_vector("raw_support",
                                     {fit->raw_support, fit->raw_support + fit->raw_count});
             result.set_int64_vector("reweight_support",
                                     {fit->reweight_support,
                                      fit->reweight_support + fit->reweight_count});
             result.set_double_matrix("raw_location", {fit->raw_location, fit->raw_location + p},
                                      1, p);
             result.set_double_matrix("raw_scatter", {fit->raw_scatter, fit->raw_scatter + p * p},
                                      p, p);
             result.set_double_matrix("location", {fit->location, fit->location + p}, 1, p);
             result.set_double_matrix("scatter", {fit->scatter, fit->scatter + p * p}, p, p);
             result.set_double_matrix("correction_factors", {fit->factors, fit->factors + 4}, 1, 4);
             result.set_double_matrix("distances", std::move(distances), r.rows, 1);
             result.set_scalar("exact_fit", fit->exact_fit);
             return N4M_OK;
         },  // scikit-learn IsolationForest accepts a missing value
         [](const Params& p) { return p.get_int("method") == N4M_CORE_X_OUTLIER_ISOLATION_FOREST; },
         n4m_filter_x_outlier_retains_rows, n4m_filter_x_outlier_scores});
}

std::unique_ptr<Adapter> make_filter_high_leverage(const MethodSpec&) {
    using S = n4m_filter_leverage_state_t;
    return sample_filter<S>(
        {[](const Params& p) {
             const double absolute = p.get_double("absolute_threshold");
             return n4m_filter_leverage_state_new(
                 to_i32(p.get_int("method")), p.get_double("threshold_multiplier"),
                 is_set(absolute), or_zero(absolute), to_i32(p.get_int("n_components")),
                 p.get_bool("center") ? 1 : 0);
         },
         n4m_filter_leverage_state_free, false,
         [](S* s, const Rows& r, const Params&, n4m_context_t* ctx) { return fit_leverage(s, r, ctx, "n_components"); },
         [](const S* s, const Rows& r, std::uint8_t* mask) {
             return n4m_filter_leverage_state_apply(s, r.data, r.rows, r.cols, mask, nullptr,
                                                    nullptr, nullptr);
         },
         n4m_filter_leverage_state_save, n4m_filter_leverage_state_load, nullptr,
         [](const S* s, const Rows& r, const Params&, n4m_method_result_t& result) {
             std::vector<double> leverages(static_cast<std::size_t>(r.rows));
             const auto st = n4m_filter_leverage_state_leverages(
                 s, r.data, r.rows, r.cols, leverages.data());
             if (st != N4M_OK) return st;
             result.set_double_matrix("leverages", std::move(leverages), r.rows, 1);
             result.set_scalar("threshold", n4m_filter_leverage_state_threshold(s));
             return N4M_OK;
         }});
}

// Stateless: the fitted state is the input width.
std::unique_ptr<Adapter> make_filter_spectral_quality(const MethodSpec&) {
    using S = n4m_filter_quality_state_t;
    return sample_filter<S>(
        {[](const Params& p) {
             const double max_value = p.get_double("max_value");
             const double min_value = p.get_double("min_value");
             return n4m_filter_quality_state_new(
                 p.get_double("max_nan_ratio"), p.get_double("max_zero_ratio"),
                 p.get_double("min_variance"), is_set(max_value), or_zero(max_value),
                 is_set(min_value), or_zero(min_value), p.get_bool("check_inf") ? 1 : 0);
         },
         n4m_filter_quality_state_free, false,
         [](S*, const Rows&, const Params&, n4m_context_t*) { return N4M_OK; },
         [](const S* s, const Rows& r, std::uint8_t* mask) {
             return n4m_filter_quality_state_apply(s, r.data, r.rows, r.cols, mask, nullptr,
                                                   nullptr, nullptr);
         },
         [](const S*, n4m_state_writer_t*) { return N4M_OK; },
         [](S*, n4m_state_reader_t*, std::int64_t) { return N4M_OK; }, nullptr,
         [](const S* s, const Rows& r, const Params& params, n4m_method_result_t& result) {
             if (!params.get_bool("diagnostics")) return N4M_ERR_UNSUPPORTED;
             std::vector<double> checks(static_cast<std::size_t>(r.rows) * 6);
             n4m_filter_quality_checks(s, r.data, r.rows, r.cols, checks.data());
             result.set_double_matrix("checks", std::move(checks), r.rows, 6);
             result.set_string_vector("conditions", {"nan_ratio", "inf", "zero_ratio",
                                                      "variance", "min_value", "max_value"});
             return N4M_OK;
         }, always});
}

}  // namespace n4m::estimator
