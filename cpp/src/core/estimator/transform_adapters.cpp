// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Transformer role adapters over the per-method preprocessing kernels.
//
// Stateless transformers keep no fitted data: the fitted state is the input
// width (the method is rebuilt from its N4ME parameters). Contiguous-only
// kernels use a private copy for strided views; stride-aware kernels receive
// the original views.

#include <algorithm>
#include <cstring>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/estimator/axis_result.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/preprocessing/resampling/resample_transformer.h"
#include "core/preprocessing/resampling/crop.h"
#include "core/estimator/spec.hpp"
#include "core/estimator/state_io.hpp"
#include "core/preprocessing/baselines/airpls.h"
#include "core/preprocessing/baselines/rolling_ball.h"
#include "core/preprocessing/derivatives/norris_williams.h"
#include "core/preprocessing/scatter/local_snv.h"
#include "core/preprocessing/scatter/robust_snv.h"
#include "core/preprocessing/baselines/snip.h"
#include "core/preprocessing/baselines/detrend.h"
#include "core/preprocessing/scatter/snv.h"
#include "core/preprocessing/scaling/row_l2_normalize.hpp"
#include "core/preprocessing/signal_conversion/component_mixture.hpp"
#include "core/preprocessing/signal_conversion/reference_conversions.hpp"
#include "core/preprocessing/wavelets/wavelet_denoise.h"
#include "core/estimator/core_state.hpp"

namespace n4m::estimator {

namespace {

constexpr std::uint32_t kTagWidth = 0x31445457u;  // "WTD1"

bool row_major(const n4m_matrix_view_t& v) noexcept {
    return v.dtype == N4M_DTYPE_F64 && v.col_stride == 1 && v.row_stride == v.cols;
}

}  // namespace

n4m_matrix_view_t contiguous_view(const n4m_matrix_view_t& X, std::vector<double>& storage) {
    if (row_major(X)) return X;
    storage.resize(static_cast<std::size_t>(X.rows * X.cols));
    const auto* src = static_cast<const double*>(X.data);
    for (std::int64_t i = 0; i < X.rows; ++i) {
        for (std::int64_t j = 0; j < X.cols; ++j) {
            storage[static_cast<std::size_t>(i * X.cols + j)] = src[i * X.row_stride + j * X.col_stride];
        }
    }
    n4m_matrix_view_t v{};
    n4m_matrix_view_init_rowmajor(&v, storage.data(), X.rows, X.cols, N4M_DTYPE_F64);
    return v;
}

std::int32_t to_i32(std::int64_t v) {
    if (v > std::numeric_limits<std::int32_t>::max() ||
        v < std::numeric_limits<std::int32_t>::min()) {
        throw IntegerNarrowingError("integer parameter exceeds int32");
    }
    return static_cast<std::int32_t>(v);
}

// Runs a contiguous-only kernel on possibly strided views.
n4m_status_t contiguous_call(
    const n4m_matrix_view_t& X, n4m_matrix_view_t& out,
    const std::function<n4m_status_t(n4m_matrix_view_t, n4m_matrix_view_t)>& kernel) {
    if (X.dtype != N4M_DTYPE_F64 || out.dtype != N4M_DTYPE_F64) return N4M_ERR_DTYPE_MISMATCH;
    std::vector<double> x_copy, out_copy;
    const n4m_matrix_view_t x_view = contiguous_view(X, x_copy);
    n4m_matrix_view_t out_view = out;
    if (!row_major(out)) {
        out_copy.resize(static_cast<std::size_t>(out.rows * out.cols));
        n4m_matrix_view_init_rowmajor(&out_view, out_copy.data(), out.rows, out.cols,
                                      N4M_DTYPE_F64);
    }
    const n4m_status_t st = kernel(x_view, out_view);
    if (st == N4M_OK && !out_copy.empty()) {
        auto* dst = static_cast<double*>(out.data);
        for (std::int64_t i = 0; i < out.rows; ++i) {
            for (std::int64_t j = 0; j < out.cols; ++j) {
                dst[i * out.row_stride + j * out.col_stride] =
                    out_copy[static_cast<std::size_t>(i * out.cols + j)];
            }
        }
    }
    return st;
}

namespace {

std::int32_t i32(std::int64_t v) { return to_i32(v); }

// A stateless kernel: create from parameters, transform, destroy, and the
// output width for a given input width.
template <typename H>
struct Kernel {
    std::function<n4m_status_t(H**, const Params&)> create;
    n4m_status_t (*transform)(const H*, n4m_matrix_view_t, n4m_matrix_view_t);
    void (*destroy)(H*);
    std::function<n4m_status_t(const H*, std::int64_t, std::int64_t*)> output_cols;
    bool stride_aware = false;
    n4m_status_t (*validate_input)(const n4m_matrix_view_t&) = nullptr;
    bool (*is_affine)(const H*) = nullptr;
    n4m_status_t (*validate_params)(n4m_context_t*, const Params&, std::int64_t width) = nullptr;
    void (*output_positions)(const Params&, std::int64_t, std::vector<double>&) = nullptr;
    void (*publish)(const H*, n4m_method_result_s&) = nullptr;
};

template <typename H>
class StatelessTransformAdapter final : public Adapter {
  public:
    explicit StatelessTransformAdapter(Kernel<H> kernel) : kernel_(std::move(kernel)) {}

    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_TRANSFORM | N4M_CAP_SERIALIZABLE;
    }
    std::int64_t n_features_in() const noexcept override { return n_features_; }
    std::int64_t n_outputs() const noexcept override { return 0; }
    std::int64_t transform_cols() const noexcept override { return out_cols_; }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        const n4m_status_t st = validate_input(ctx, *in.X);
        return st == N4M_OK ? build(ctx, params, in.X->cols) : st;
    }

    n4m_status_t transform(n4m_context_t* ctx,
                           const n4m_matrix_view_t& X,
                           n4m_matrix_view_t& out) const override {
        if (out.cols != out_cols_) return N4M_ERR_SHAPE_MISMATCH;
        const n4m_status_t st = validate_input(ctx, X);
        if (st != N4M_OK)
            return st;
        if (kernel_.stride_aware)
            return kernel_.transform(handle_.get(), X, out);
        return contiguous_call(X, out, [this](n4m_matrix_view_t x, n4m_matrix_view_t o) {
            return kernel_.transform(handle_.get(), x, o);
        });
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        StateBlock block;
        block.tag = kTagWidth;
        block.bytes.resize(8);
        const auto width = static_cast<std::uint64_t>(n_features_);
        for (int i = 0; i < 8; ++i) block.bytes[static_cast<std::size_t>(i)] =
            static_cast<unsigned char>(width >> (8 * i));
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks[0].tag != kTagWidth || blocks[0].bytes.size() != 8) {
            set_error(ctx, "transformer state must be one WTD1 block");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        std::uint64_t width = 0;
        for (int i = 0; i < 8; ++i) {
            width |= static_cast<std::uint64_t>(blocks[0].bytes[static_cast<std::size_t>(i)])
                     << (8 * i);
        }
        if (width == 0 || width > (std::uint64_t{1} << 31)) return N4M_ERR_CORRUPT_BUFFER;
        return build(ctx, params, static_cast<std::int64_t>(width));
    }

    // The state is the input width; every parameter is replayed by build().
    n4m_status_t check_params(n4m_context_t*, const Params&) const override { return N4M_OK; }

  protected:
    n4m_status_t columns(n4m_context_t* ctx, const Params& params, std::int64_t width,
                         Columns& out) const override {
        Handle handle{nullptr, Destroy{kernel_.destroy}};
        std::int64_t cols = 0;
        const n4m_status_t st = prepare(ctx, params, width, handle, cols);
        if (st == N4M_OK) out = exactly(cols);
        return st;
    }

  private:
    struct Destroy {
        void (*destroy)(H*);
        void operator()(H* h) const noexcept { destroy(h); }
    };
    using Handle = std::unique_ptr<H, Destroy>;

      n4m_status_t validate_input(n4m_context_t* ctx, const n4m_matrix_view_t& X) const {
          if (kernel_.validate_input == nullptr)
              return N4M_OK;
          const n4m_status_t st = kernel_.validate_input(X);
          if (st != N4M_OK)
              set_error(ctx, "transformer requires finite input values");
          return st;
      }

    // The kernel of the parameters and its output width.
    n4m_status_t prepare(n4m_context_t* ctx, const Params& params, std::int64_t width,
                         Handle& handle, std::int64_t& cols) const {
        if (kernel_.validate_params != nullptr) {
            const auto st = kernel_.validate_params(ctx, params, width);
            if (st != N4M_OK) return st;
        }
        H* raw = nullptr;
        n4m_status_t st = kernel_.create(&raw, params);
        if (st != N4M_OK) {
            set_error(ctx, "invalid transformer parameters");
            return st;
        }
        handle.reset(raw);
        cols = width;
        if (kernel_.output_cols) {
            st = kernel_.output_cols(raw, width, &cols);
            if (st != N4M_OK || cols <= 0) {
                set_error(ctx, "transformer produces no output column for this input width");
                return st != N4M_OK ? st : N4M_ERR_INVALID_ARGUMENT;
            }
        }
        return N4M_OK;
    }

    n4m_status_t build(n4m_context_t* ctx, const Params& params, std::int64_t width) {
        handle_.reset();
        result_.reset();
        n_features_ = 0;
        std::int64_t cols = 0;
        const n4m_status_t st = prepare(ctx, params, width, handle_, cols);
        if (st != N4M_OK) return st;
        if (kernel_.output_positions) {
            std::vector<double> positions(static_cast<std::size_t>(cols));
            kernel_.output_positions(params, width, positions);
            result_ = std::make_unique<n4m_method_result_s>();
            set_axis_positions(*result_, std::move(positions));
        }
        if (kernel_.publish != nullptr) {
            result_ = std::make_unique<n4m_method_result_s>();
            kernel_.publish(handle_.get(), *result_);
        }
        n_features_ = width;
        out_cols_ = cols;
        if (kernel_.is_affine != nullptr) {
            const auto traits = transform_traits() & ~kAffine;
            set_transform_traits(kernel_.is_affine(handle_.get()) ? traits | kAffine : traits);
        }
        if (cols != width) set_transform_traits(transform_traits() & ~kAligned);
        return N4M_OK;
    }

    Kernel<H> kernel_;
    Handle handle_{nullptr, Destroy{kernel_.destroy}};
    std::unique_ptr<n4m_method_result_s> result_;
    std::int64_t n_features_ = 0;
    std::int64_t out_cols_ = 0;
};

template <typename H>
std::unique_ptr<Adapter> stateless(Kernel<H> kernel) {
    return std::make_unique<StatelessTransformAdapter<H>>(std::move(kernel));
}

}  // namespace

// ---- baselines --------------------------------------------------------------

std::unique_ptr<Adapter> make_tr_airpls(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_airpls_state_t>(
        {[](auto** h, const Params& p) {
             const auto iterations = i32(p.get_int("max_iter"));
             const auto order = i32(p.get_int("difference_order"));
             const auto lam = p.get_double("lam");
             const bool adaptive_endpoints = p.get_int("endpoint_mode") == 1;
             if (!(lam > 0.0) || iterations == std::numeric_limits<std::int32_t>::max())
                 return N4M_ERR_INVALID_ARGUMENT;
             *h = n4m_pp_airpls_state_new_ex(
                 lam, iterations, p.get_double("tol"), p.get_double("edge_fraction"),
                 p.get_double("edge_weight"), adaptive_endpoints, order,
                 p.get_int("residual_mode") == 1, p.get_int("solve_policy") == 1);
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const auto* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_airpls_state_apply(
                 h, static_cast<const double*>(x.data), x.rows, x.cols,
                 static_cast<double*>(out.data));
         },
         n4m_pp_airpls_state_free, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_arpls(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_arpls_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_arpls_create(h, p.get_double("lam"), i32(p.get_int("max_iter")),
                                               p.get_double("tol"));
         },
         n4m_transform_arpls_transform, n4m_transform_arpls_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_asls(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_asls_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_asls_create(h, p.get_double("lam"), p.get_double("p"),
                                              i32(p.get_int("max_iter")), p.get_double("tol"));
         },
         n4m_transform_asls_transform, n4m_transform_asls_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_beads(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_beads_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_beads_create(h, p.get_double("lam_0"), p.get_double("lam_1"),
                                               p.get_double("lam_2"), i32(p.get_int("max_iter")),
                                               p.get_double("tol"));
         },
         n4m_transform_beads_transform, n4m_transform_beads_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_detrend(const MethodSpec&) {
    struct Segments {
        std::vector<std::int64_t> cuts;
        std::int32_t order;
        n4m_pp_detrend_state_t* kernel;
        ~Segments() { n4m_pp_detrend_state_free(kernel); }
    };
    return with_traits(stateless<Segments>(
        {[](Segments** h, const Params& p) {
             const auto order = i32(p.get_int("polyorder"));
             auto state = std::make_unique<Segments>();
             state->cuts = p.get_ints("bp");
             state->order = order;
             state->kernel = n4m_pp_detrend_state_new(order);
             if (!state->kernel) return N4M_ERR_OUT_OF_MEMORY;
             *h = state.release();
             return N4M_OK;
         },
         [](const Segments* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             auto* src = static_cast<const double*>(x.data);
             auto* dst = static_cast<double*>(out.data);
             if (h->cuts.empty())
                 return n4m_pp_detrend_state_apply(h->kernel, src, x.rows, x.cols, dst);
             std::int64_t begin = 0;
             for (std::size_t part = 0; part <= h->cuts.size(); ++part) {
                 const auto end = part < h->cuts.size() ? h->cuts[part] : x.cols;
                 for (std::int64_t i = 0; i < x.rows; ++i) {
                     const auto offset = i * x.cols + begin;
                     const auto st = n4m_pp_detrend_state_apply(h->kernel, src + offset, 1,
                                                                end - begin, dst + offset);
                     if (st != N4M_OK) return st;
                 }
                 begin = end;
             }
             return N4M_OK;
         },
         [](Segments* h) { delete h; },
         [](const Segments* h, std::int64_t width, std::int64_t* out) {
             std::int64_t start = 0;
             for (const auto end : h->cuts) {
                 if (end > width || end - start <= h->order) return N4M_ERR_INVALID_ARGUMENT;
                 start = end;
             }
             if (width - start <= h->order) return N4M_ERR_INVALID_ARGUMENT;
             *out = width;
             return N4M_OK;
         }}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_imodpoly(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_imodpoly_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_imodpoly_create_v2(h, i32(p.get_int("polyorder")),
                                                     i32(p.get_int("max_iter")), p.get_double("tol"),
                                                     p.get_bool("mask_initial_peaks") ? 1 : 0,
                                                     i32(p.get_int("deviation_points")));
         },
         n4m_transform_imodpoly_transform, n4m_transform_imodpoly_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_modpoly(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_modpoly_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_modpoly_create_v2(h, i32(p.get_int("polyorder")),
                                                    i32(p.get_int("max_iter")), p.get_double("tol"),
                                                    i32(p.get_int("reference_spectrum")),
                                                    i32(p.get_int("stop_rule")));
         },
         n4m_transform_modpoly_transform, n4m_transform_modpoly_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_rolling_ball(const MethodSpec&) {
    Kernel<n4m_pp_rolling_ball_state_t> kernel{
         [](auto** h, const Params& p) {
             const auto edge_mode = i32(p.get_int("edge_mode"));
             const bool round = p.get_bool("round_background");
             if (p.get_int("radius_rule") == 1) {
                 const auto widths = p.get_ints("channel_half_widths");
                 *h = n4m_pp_rolling_ball_state_new_per_channel(
                     widths.data(), static_cast<std::int64_t>(widths.size()), round);
             } else {
                 const auto radius = i32(p.get_int("half_window"));
                 const auto smoothing = i32(p.get_int("smooth_half_window"));
                 if (edge_mode == 2) {
                     if (radius < 2 || smoothing < 2) return N4M_ERR_INVALID_ARGUMENT;
                     *h = n4m_pp_rolling_ball_state_new_staggered(radius, smoothing, round);
                 } else {
                     *h = n4m_pp_rolling_ball_state_new(radius, smoothing, edge_mode);
                     if (*h) n4m_pp_rolling_ball_state_set_round(*h, round);
                 }
             }
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const auto* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_rolling_ball_state_apply(
                 h, static_cast<const double*>(x.data), x.rows, x.cols,
                 static_cast<double*>(out.data));
         },
         n4m_pp_rolling_ball_state_free,
         [](const auto* h, std::int64_t width, std::int64_t* cols) {
             *cols = width;
             return n4m_pp_rolling_ball_check_width(h, width);
         }};
    kernel.validate_params = [](n4m_context_t* ctx, const Params& p, std::int64_t) {
        const auto edge = p.get_int("edge_mode");
        if (p.get_int("radius_rule") == 0 || edge == 0) return N4M_OK;
        const std::string message =
            std::string("preprocessing.baselines.rolling_ball: radius_rule=per_channel "
                        "is not implemented with edge_mode=") +
            (edge == 1 ? "linear_extrapolate" : "staggered_recurrence");
        set_error(ctx, message.c_str());
        return N4M_ERR_INVALID_ARGUMENT;
    };
    return with_traits(stateless(std::move(kernel)), kAligned);
}

std::unique_ptr<Adapter> make_tr_snip(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_snip_state_t>(
        {[](auto** h, const Params& p) {
             const auto radius = i32(p.get_int("smooth_half_window"));
             *h = n4m_pp_snip_state_new(i32(p.get_int("max_half_window")));
             if (!*h) return N4M_ERR_OUT_OF_MEMORY;
             n4m_pp_snip_options(*h, p.get_bool("decreasing"), radius);
             return N4M_OK;
         },
         [](const n4m_pp_snip_state_t* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_snip_state_apply(h, static_cast<const double*>(x.data), x.rows,
                                             x.cols, static_cast<double*>(out.data));
         },
         n4m_pp_snip_state_free, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_iasls(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_iasls_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_iasls_create_ex(
                 h, p.get_double("lam"), p.get_double("p"), p.get_double("lam_1"),
                 i32(p.get_int("polyorder")), i32(p.get_int("diff_order")),
                 i32(p.get_int("max_iter")), p.get_double("tol"));
         },
         n4m_transform_iasls_transform, n4m_transform_iasls_destroy, {}}), kAligned);
}

// ---- derivatives and smoothing ---------------------------------------------

std::unique_ptr<Adapter> make_tr_first_derivative(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_first_derivative_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_first_derivative_create(h, p.get_double("delta"),
                                                          i32(p.get_int("edge_order")));
         },
         n4m_transform_first_derivative_transform, n4m_transform_first_derivative_destroy, {}}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_second_derivative(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_second_derivative_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_second_derivative_create(h, p.get_double("delta"),
                                                           i32(p.get_int("edge_order")));
         },
         n4m_transform_second_derivative_transform, n4m_transform_second_derivative_destroy, {}}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_norris_williams(const MethodSpec&) {
    struct NorrisWilliams {
        n4m_pp_norris_williams_handle_t* native = nullptr;
        std::int32_t segment, gap, order;
        double delta;
        std::int64_t formulation;
        ~NorrisWilliams() {
            n4m_transform_norris_williams_destroy(native);
        }
    };
    return with_traits(stateless<NorrisWilliams>(
        {[](NorrisWilliams** h, const Params& p) {
             const auto segment = i32(p.get_int("segment"));
             const auto gap = i32(p.get_int("gap"));
             const auto order = i32(p.get_int("derivative_order"));
             const double delta = p.get_double("delta");
             const auto formulation = p.get_int("formulation");
             auto owned = std::unique_ptr<NorrisWilliams>(
                 new NorrisWilliams{nullptr, segment, gap, order, delta, formulation});
             if (formulation != 0) {
                 if ((formulation == 1 && segment < 3) || segment % 2 == 0 ||
                     (formulation != 3 && gap % 2 == 0) || order < 1 ||
                     !(std::isfinite(delta) && delta != 0.0)) {
                     return N4M_ERR_INVALID_ARGUMENT;
                 }
                 *h = owned.release();
                 return N4M_OK;
             }
             const auto status = n4m_transform_norris_williams_create(
                 &owned->native, segment, gap, order, delta);
             if (status == N4M_OK) *h = owned.release();
             return status;
         },
         [](const NorrisWilliams* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             if (h->native) return n4m_transform_norris_williams_transform(h->native, x, out);
             const auto apply = h->formulation == 3   ? n4m_pp_norris_williams_centered
                                : h->formulation == 2 ? n4m_pp_norris_williams_separated
                                                      : n4m_pp_norris_williams_fused;
             return apply(
                 h->segment, h->gap, h->order, h->delta,
                 static_cast<const double*>(x.data), x.rows, x.cols, static_cast<double*>(out.data));
         },
         [](NorrisWilliams* h) { delete h; },
         [](const NorrisWilliams* h, std::int64_t width, std::int64_t* out) {
             const auto segment = static_cast<std::int64_t>(h->segment);
             if (h->formulation == 3 && h->gap > width / 2)
                 return N4M_ERR_SHAPE_MISMATCH;
             *out = h->formulation == 2 ? width - h->order * (segment + h->gap) - segment + 1 : width;
             return *out > 0 ? N4M_OK : N4M_ERR_SHAPE_MISMATCH;
         }}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_savitzky_golay(const MethodSpec&) {
    Kernel<n4m_pp_savgol_handle_t> kernel{
        [](auto** h, const Params& p) {
            return n4m_transform_savitzky_golay_create(
                h, i32(p.get_int("window_length")), i32(p.get_int("polyorder")),
                i32(p.get_int("deriv")), p.get_double("delta"),
                static_cast<n4m_pp_savgol_mode_t>(p.get_int("mode")), p.get_double("cval"));
        },
        n4m_transform_savitzky_golay_transform, n4m_transform_savitzky_golay_destroy, {}};
    kernel.validate_params = [](n4m_context_t* ctx, const Params& p, std::int64_t width) {
        const auto window = p.get_int("window_length");
        if (window <= width) return N4M_OK;
        const std::string message = "window_length=" + std::to_string(window) + " is larger than the " +
                                    std::to_string(width) + " columns of the spectra";
        set_error(ctx, message.c_str());
        return N4M_ERR_INVALID_ARGUMENT;
    };
    return with_traits(stateless(std::move(kernel)), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_gaussian(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_gaussian_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_gaussian_create(
                 h, p.get_double("sigma"), i32(p.get_int("order")),
                 static_cast<n4m_pp_gaussian_mode_t>(p.get_int("mode")), p.get_double("cval"),
                 p.get_double("truncate"));
         },
         n4m_transform_gaussian_transform, n4m_transform_gaussian_destroy, {}}), kAffineAligned);
}

// ---- resampling ------------------------------------------------------------

std::unique_ptr<Adapter> make_tr_crop(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_crop_state_t>(
        {[](auto** h, const Params& p) {
             *h = n4m_pp_crop_state_new(p.get_int("start"), p.get_int("end"));
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const n4m_pp_crop_state_t* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_crop_apply(h, static_cast<const double*>(x.data), x.rows, x.cols,
                                      out.cols, static_cast<double*>(out.data));
         }, n4m_pp_crop_state_free,
         [](const n4m_pp_crop_state_t* h, std::int64_t in, std::int64_t* out) {
             *out = n4m_pp_crop_output_cols_helper(h, in);
             return *out > 0 ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
         }, false, nullptr, nullptr, nullptr,
         [](const Params& p, std::int64_t width, std::vector<double>& pos) {
             const double first = static_cast<double>(n4m_pp_crop_bound(p.get_int("start"), width));
             for (std::size_t j = 0; j < pos.size(); ++j) pos[j] = first + static_cast<double>(j);
         }}), kAffine);
}

std::unique_ptr<Adapter> make_tr_resample(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_resample_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_resample_transformer_create(h, p.get_int("num_samples"));
         },
         n4m_transform_resample_transformer_transform, n4m_transform_resample_transformer_destroy,
         [](const n4m_pp_resample_handle_t* h, std::int64_t in, std::int64_t* out) {
             *out = n4m_transform_resample_transformer_output_cols(h, in);
             return N4M_OK;
         }, false, nullptr, nullptr, nullptr,
         [](const Params&, std::int64_t in, std::vector<double>& pos) {
             if (in == static_cast<std::int64_t>(pos.size())) {
                 for (std::size_t j = 0; j < pos.size(); ++j) pos[j] = static_cast<double>(j);
                 return;
             }
             n4m_pp_resample_linspace01(pos.data(), static_cast<std::int64_t>(pos.size()));
             for (auto& value : pos) value *= static_cast<double>(in - 1);
         }}), kAffine);
}

// ---- scatter ----------------------------------------------------------------

std::unique_ptr<Adapter> make_tr_area_normalization(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_area_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_area_normalization_create(h, i32(p.get_int("method")));
         },
         n4m_transform_area_normalization_transform, n4m_transform_area_normalization_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_local_snv(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_lsnv_state_t>(
        {[](n4m_pp_lsnv_state_t** h, const Params& p) {
             const auto window = i32(p.get_int("window"));
             if (window < 3 || window % 2 == 0) return N4M_ERR_INVALID_ARGUMENT;
             const auto ddof = i32(p.get_int("ddof"));
             *h = n4m_pp_lsnv_state_new_ex(window, i32(p.get_int("pad_mode")),
                                           p.get_double("constant_value"),
                                           p.get_int("window_edges") == 1, ddof,
                                           p.get_int("zero_spread") == 1);
             if (*h == nullptr && (ddof < 0 || ddof >= window / 2 + 1))
                 return N4M_ERR_INVALID_ARGUMENT;
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const n4m_pp_lsnv_state_t* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_lsnv_apply(h, static_cast<const double*>(x.data), x.rows, x.cols,
                                     static_cast<double*>(out.data));
         },
         n4m_pp_lsnv_state_free, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_robust_snv(const MethodSpec&) {
    Kernel<n4m_pp_rnv_state_t> kernel{
         [](n4m_pp_rnv_state_t** h, const Params& p) {
             const bool center = p.get_bool("with_center");
             const bool scale = p.get_bool("with_scale");
             const double k = p.get_double("k");
             const auto zero_spread = p.get_int("mad_denominator") ? 2 : i32(p.get_int("zero_spread"));
             const bool nan_omit = p.get_int("nan_policy") == 1;
             const bool nonfinite_zero = p.get_int("nonfinite_output") == 1;
             if (zero_spread || nan_omit || nonfinite_zero) {
                 *h = n4m_pp_rnv_state_new_policies(center, scale, k, zero_spread, nan_omit,
                                                    nonfinite_zero);
             } else {
                 *h = n4m_pp_rnv_state_new(center, scale, k);
             }
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const n4m_pp_rnv_state_t* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_rnv_apply(h, static_cast<const double*>(x.data), x.rows, x.cols,
                                    static_cast<double*>(out.data));
         },
         n4m_pp_rnv_state_free, {}};
    kernel.validate_params = [](n4m_context_t* ctx, const Params& p, std::int64_t) {
        const bool center = p.get_bool("with_center");
        const bool scale = p.get_bool("with_scale");
        if (center && scale) return N4M_OK;
        const char* policy = nullptr;
        if (p.get_int("mad_denominator")) policy = "mad_denominator=literal";
        else if (p.get_int("zero_spread") == 1) policy = "zero_spread=zero";
        else if (p.get_int("nan_policy") == 1) policy = "nan_policy=omit";
        else if (p.get_int("nonfinite_output") == 1) policy = "nonfinite_output=zero";
        if (policy == nullptr) return N4M_OK;
        const std::string message = std::string("preprocessing.scatter.robust_snv: ") + policy +
            " is not implemented with " + (center ? "with_scale=false" : "with_center=false");
        set_error(ctx, message.c_str());
        return N4M_ERR_INVALID_ARGUMENT;
    };
    return with_traits(stateless(std::move(kernel)), kAligned);
}

std::unique_ptr<Adapter> make_tr_snv(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_snv_state_t>(
        {[](auto** h, const Params& p) {
             const auto ddof = i32(p.get_int("ddof"));
             if (ddof < 0) return N4M_ERR_INVALID_ARGUMENT;
             *h = n4m_pp_snv_state_new_with_policy(
                 p.get_bool("with_mean"), p.get_bool("with_std"), ddof,
                 p.get_int("zero_spread") == 1);
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const auto* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_snv_apply(h, static_cast<const double*>(x.data), x.rows, x.cols,
                                     static_cast<double*>(out.data));
         },
         n4m_pp_snv_state_free, {}}), kAligned);
}

// ---- row scaling -----------------------------------------------------------

std::unique_ptr<Adapter> make_tr_row_l2_normalize(const MethodSpec&) {
    // No learned statistics or method-specific public handle. Reuse WTD1 width state.
    struct RowL2Kernel {};
    return with_traits(stateless<RowL2Kernel>(
        {[](RowL2Kernel** h, const Params&) {
             *h = new RowL2Kernel{};
             return N4M_OK;
         },
         [](const RowL2Kernel*, n4m_matrix_view_t X, n4m_matrix_view_t out) {
             return n4m::core::row_l2_normalize(X, out);
         },
         [](RowL2Kernel* h) {
             delete h;
         },
         {},
         true,
         n4m::core::row_l2_validate_input}), kAligned);
}

// ---- signal conversion -----------------------------------------------------

std::unique_ptr<Adapter> make_tr_fraction_to_percent(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_frac_to_pct_handle_t>(
        {[](auto** h, const Params&) { return n4m_transform_fraction_to_percent_create(h); },
         n4m_transform_fraction_to_percent_transform, n4m_transform_fraction_to_percent_destroy,
         {}}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_percent_to_fraction(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_pct_to_frac_handle_t>(
        {[](auto** h, const Params&) { return n4m_transform_percent_to_fraction_create(h); },
         n4m_transform_percent_to_fraction_transform, n4m_transform_percent_to_fraction_destroy,
         {}}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_from_absorbance(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_from_absorbance_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_from_absorbance_create(h, p.get_bool("is_percent") ? 1 : 0);
         },
         n4m_transform_from_absorbance_transform, n4m_transform_from_absorbance_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_kubelka_munk(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_kubelka_munk_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_kubelka_munk_create(h, p.get_bool("is_percent") ? 1 : 0,
                                                      p.get_double("epsilon"));
         },
         n4m_transform_kubelka_munk_transform, n4m_transform_kubelka_munk_destroy, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_to_absorbance(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_to_absorbance_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_to_absorbance_create(h, p.get_bool("is_percent") ? 1 : 0,
                                                       p.get_double("epsilon"),
                                                       p.get_bool("clip_negative") ? 1 : 0);
         },
         n4m_transform_to_absorbance_transform, n4m_transform_to_absorbance_destroy, {}}), kAligned);
}

// Raw spectrum to reflectance: the white and dark references are parameters,
// so a fitted state is the input width alone and N4ME replays the references.
std::unique_ptr<Adapter> make_tr_reflectance_from_references(const MethodSpec&) {
    struct References {
        std::vector<double> white, dark;
        double scale;
        bool clip;
    };
    return with_traits(stateless<References>(
        {[](References** h, const Params& p) {
             auto refs = std::make_unique<References>(
                 References{p.get_doubles("white_reference"), p.get_doubles("dark_reference"),
                            p.get_bool("as_percent") ? 100.0 : 1.0,
                            p.get_int("clip") == 1});
             if (refs->white.empty() ||
                 (!refs->dark.empty() && refs->dark.size() != refs->white.size())) {
                 return N4M_ERR_INVALID_ARGUMENT;
             }
             *h = refs.release();
             return N4M_OK;
         },
         [](const References* h, n4m_matrix_view_t X, n4m_matrix_view_t out) {
             return n4m::core::reflectance_from_references(
                 X, h->white.data(), h->dark.empty() ? nullptr : h->dark.data(), h->scale, out,
                 h->clip);
         },
         [](References* h) { delete h; },
         [](const References* h, std::int64_t width, std::int64_t* cols) {
             *cols = width;
             return static_cast<std::size_t>(width) == h->white.size() ? N4M_OK
                                                                        : N4M_ERR_SHAPE_MISMATCH;
         },
         true, nullptr, [](const References* h) { return !h->clip; }}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_from_kubelka_munk(const MethodSpec&) {
    struct Scale {
        double factor;
    };
    return with_traits(stateless<Scale>(
        {[](Scale** h, const Params& p) {
             *h = new Scale{p.get_bool("is_percent") ? 100.0 : 1.0};
             return N4M_OK;
         },
         [](const Scale* h, n4m_matrix_view_t X, n4m_matrix_view_t out) {
             return n4m::core::from_kubelka_munk(X, h->factor, out);
         },
         [](Scale* h) { delete h; },
         {},
         true}), kAligned);
}

// Concentrations to the absorbance of the mixture. The band table is a parameter,
// so a fitted state is the number of components and N4ME replays the bands.
std::unique_ptr<Adapter> make_tr_component_mixture(const MethodSpec&) {
    struct Mixture {
        std::vector<double> axis, spectra;
    };
    static const auto table = [](const Params& p) {
        return n4m::core::BandTable{
            p.get_doubles("wavelengths"),     p.get_doubles("band_centers"),
            p.get_doubles("band_sigmas"),     p.get_doubles("band_amplitudes"),
            p.get_doubles("band_gammas"),     p.get_ints("band_components"),
            p.get_int("band_scale") == 1};
    };
    Kernel<Mixture> kernel{
        [](Mixture** h, const Params& p) {
            auto bands = table(p);
            const auto last = std::max_element(bands.component.begin(), bands.component.end());
            const std::int64_t components = last == bands.component.end() ? 1 : *last + 1;
            auto spectra = n4m::core::component_spectra(bands, components);
            *h = new Mixture{std::move(bands.axis), std::move(spectra)};
            return N4M_OK;
        },
        [](const Mixture* h, n4m_matrix_view_t X, n4m_matrix_view_t out) {
            return n4m::core::mix_components(X, h->spectra, out);
        },
        [](Mixture* h) { delete h; },
        [](const Mixture* h, std::int64_t, std::int64_t* cols) {
            *cols = static_cast<std::int64_t>(h->axis.size());
            return N4M_OK;
        },
        true};
    kernel.validate_params = [](n4m_context_t* ctx, const Params& p, std::int64_t width) {
        const char* error = n4m::core::band_table_error(table(p), width);
        if (error == nullptr) return N4M_OK;
        set_error(ctx, error);
        return N4M_ERR_INVALID_ARGUMENT;
    };
    kernel.publish = [](const Mixture* h, n4m_method_result_s& result) {
        const auto cols = static_cast<std::int64_t>(h->axis.size());
        set_output_axis(result, h->axis.data(), cols);
        result.set_double_matrix("component_spectra", h->spectra,
                                 static_cast<std::int64_t>(h->spectra.size()) / cols, cols);
    };
    return with_traits(stateless(std::move(kernel)), kAffine);
}

// ---- wavelets ---------------------------------------------------------------

std::unique_ptr<Adapter> make_tr_haar(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_haar_handle_t>(
        {[](auto** h, const Params&) { return n4m_transform_haar_create(h); },
         n4m_transform_haar_transform, n4m_transform_haar_destroy,
         [](const n4m_pp_haar_handle_t*, std::int64_t in, std::int64_t* out) {
             return n4m_transform_haar_output_cols(in, out);
         }}), kAffine);
}

std::unique_ptr<Adapter> make_tr_wavelet(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_wavelet_handle_t>(
        {[](auto** h, const Params& p) {
             return n4m_transform_wavelet_create(
                 h, static_cast<n4m_pp_wavelet_family_t>(p.get_int("family")),
                 static_cast<n4m_pp_wavelet_boundary_t>(p.get_int("mode")));
         },
         n4m_transform_wavelet_transform, n4m_transform_wavelet_destroy,
         n4m_transform_wavelet_output_cols}), kAffine);
}

std::unique_ptr<Adapter> make_tr_wavelet_denoise(const MethodSpec&) {
    return with_traits(stateless<n4m_pp_wavelet_denoise_state_t>(
        {[](n4m_pp_wavelet_denoise_state_t** h, const Params& p) {
             const auto family = static_cast<n4m_wavelet_family_t>(p.get_int("family"));
             const auto threshold = static_cast<n4m_pp_wavelet_threshold_mode_t>(
                 p.get_int("threshold_mode"));
             const auto level = i32(p.get_int("level"));
             *h = n4m_pp_wavelet_denoise_state_new_ex(
                 family, level, threshold, static_cast<n4m_wavelet_mode_t>(p.get_int("mode")),
                 static_cast<n4m_pp_wavelet_noise_estimator_t>(p.get_int("noise_estimator")),
                 p.get_double("mad_divisor"), p.get_bool("exclude_zero_details"),
                 p.get_int("empty_median") == 1);
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         [](const n4m_pp_wavelet_denoise_state_t* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_wavelet_denoise_state_apply(
                 h, static_cast<const double*>(x.data), x.rows, x.cols, static_cast<double*>(out.data));
         },
         n4m_pp_wavelet_denoise_state_free, {}}), kAligned);
}

std::unique_ptr<Adapter> make_tr_wavelet_features(const MethodSpec&) {
    return stateless<n4m_pp_wavelet_features_handle_t>(
        {[](auto** h, const Params& p) {
             const auto status = n4m_transform_wavelet_features_create_ex(
                 h, static_cast<n4m_pp_wavelet_family_t>(p.get_int("family")),
                 static_cast<n4m_pp_wavelet_boundary_t>(p.get_int("mode")),
                 i32(p.get_int("max_level")),
                 static_cast<n4m_pp_wavelet_features_entropy_t>(p.get_int("entropy")));
             if (status == N4M_OK) wavelet_features_configure(*h, i32(p.get_int("n_coeffs_per_level")));
             return status;
         },
         n4m_transform_wavelet_features_transform, n4m_transform_wavelet_features_destroy,
         n4m_transform_wavelet_features_output_cols});
}

}  // namespace n4m::estimator
