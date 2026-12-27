// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Fitted transformer adapters over the advanced kernels of c_api_advanced.cpp:
// alignment, paired source -> target standardization, slope / bias
// correction, piecewise / localized / weighted scatter corrections and the
// interval generator. Their fitted state is written and restored by the
// kernel-side save / load functions (advanced_state.hpp).

#include <vector>

#include "core/estimator/advanced_state.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"

namespace n4m::estimator {

namespace {

template <typename H>
n4m_status_t fit_x(n4m_status_t (*fit)(H*, n4m_matrix_view_t), H* h, const FitInputs& in) {
    std::vector<double> storage;
    return fit(h, contiguous_view(*in.X, storage));
}

// Paired fit on the source rows (X) and the target-domain rows.
template <typename H>
n4m_status_t fit_pair(n4m_status_t (*fit)(H*, n4m_matrix_view_t, n4m_matrix_view_t), H* h,
                      const FitInputs& in) {
    std::vector<double> source, target;
    return fit(h, contiguous_view(*in.X, source), contiguous_view(*in.X_target, target));
}

// Alignment kernels share one create signature: an optional reference
// (empty = column mean of the fit X), the interval size and the maximum shift.
// A method without the interval / shift parameter passes 0.
bool has_reference(const Params& p) { return !p.get_doubles("reference").empty(); }

template <typename H>
using AlignCreate = n4m_status_t (*)(H**, const double*, int64_t, int32_t, int32_t);

template <typename H>
std::unique_ptr<Adapter> align(AlignCreate<H> create, const char* interval_param,
                               const char* shift_param,
                               n4m_status_t (*fit)(H*, n4m_matrix_view_t),
                               n4m_status_t (*transform)(const H*, n4m_matrix_view_t,
                                                         n4m_matrix_view_t),
                               void (*destroy)(H*),
                               n4m_status_t (*save)(const H*, n4m_state_writer_t*),
                               n4m_status_t (*load)(H*, n4m_state_reader_t*, int64_t),
                               void (*configure)(H*, const Params&) = nullptr) {
    // Column-aligned in every mode (global or interval shift, DTW, COW): the
    // output has the input width and output column j holds the sample aligned
    // onto reference position j, which is the position of input column j.
    return with_traits(fitted<H>(
        {[=](H** h, const Params& p) {
             const std::vector<double> reference = p.get_doubles("reference");
             const std::int64_t size = interval_param ? p.get_int(interval_param) : 0;
             const std::int64_t shift = shift_param ? p.get_int(shift_param) : 0;
             const auto status = create(h, reference.data(), static_cast<int64_t>(reference.size()),
                                        to_i32(size), to_i32(shift));
             if (status == N4M_OK && configure) configure(*h, p);
             return status;
         },
         [fit](n4m_context_t*, H* h, const FitInputs& in) { return fit_x(fit, h, in); },
         transform, destroy, {}, save, load, false, has_reference}), kAligned);
}

// Piecewise / localized MSC: window, optional reference, eps.
// One slope / bias pair per X column, each fitted against the single y
// column: for one column this is the SlopeBiasCorrection of transferred
// predictions (x = source predictions, y = reference values).
struct SlopeBiasColumns {
    SlopeBiasColumns() = default;
    SlopeBiasColumns(const SlopeBiasColumns&) = delete;
    SlopeBiasColumns& operator=(const SlopeBiasColumns&) = delete;
    ~SlopeBiasColumns() {
        for (n4m_pp_slope_bias_handle_t* h : columns) n4m_domain_adaptation_slope_bias_destroy(h);
    }
    n4m_status_t resize(std::int64_t n) {
        while (static_cast<std::int64_t>(columns.size()) < n) {
            n4m_pp_slope_bias_handle_t* h = nullptr;
            const n4m_status_t st = n4m_domain_adaptation_slope_bias_create(&h);
            if (st != N4M_OK) return st;
            columns.push_back(h);
        }
        return N4M_OK;
    }
    std::vector<n4m_pp_slope_bias_handle_t*> columns;
};

void destroy_slope_bias(SlopeBiasColumns* s) { delete s; }

// Column j of a row-major contiguous view.
std::vector<double> column(n4m_matrix_view_t x, std::int64_t j) {
    std::vector<double> out(static_cast<std::size_t>(x.rows));
    const auto* data = static_cast<const double*>(x.data);
    for (std::int64_t i = 0; i < x.rows; ++i) out[static_cast<std::size_t>(i)] = data[i * x.cols + j];
    return out;
}

template <typename H>
std::unique_ptr<Adapter> msc(n4m_status_t (*create)(H**, const double*, int64_t, int32_t, double),
                             n4m_status_t (*fit)(H*, n4m_matrix_view_t),
                             n4m_status_t (*transform)(const H*, n4m_matrix_view_t,
                                                       n4m_matrix_view_t),
                             void (*destroy)(H*),
                             n4m_status_t (*save)(const H*, n4m_state_writer_t*),
                             n4m_status_t (*load)(H*, n4m_state_reader_t*, int64_t),
                             n4m_status_t (*configure)(H*, const Params&)) {
    return fitted<H>(
        {[create, configure, destroy](H** h, const Params& p) {
             const std::vector<double> reference = p.get_doubles("reference");
             const auto status = create(h, reference.data(), static_cast<int64_t>(reference.size()),
                                        to_i32(p.get_int("window_size")), p.get_double("eps"));
             if (status != N4M_OK) return status;
             const auto configured = configure(*h, p);
             if (configured != N4M_OK) {
                 destroy(*h);
                 *h = nullptr;
             }
             return configured;
         },
         [fit](n4m_context_t*, H* h, const FitInputs& in) { return fit_x(fit, h, in); },
         transform, destroy, {}, save, load, false, has_reference});
}

}  // namespace

std::unique_ptr<Adapter> make_tr_xcorr_align(const MethodSpec&) {
    return align<n4m_pp_xcorr_align_handle_t>(
        n4m_transform_xcorr_align_create, nullptr, "max_shift",
        n4m_transform_xcorr_align_fit, n4m_transform_xcorr_align_transform,
        n4m_transform_xcorr_align_destroy, xcorr_align_state_save, xcorr_align_state_load);
}

std::unique_ptr<Adapter> make_tr_icoshift_align(const MethodSpec&) {
    return align<n4m_pp_icoshift_align_handle_t>(
        n4m_transform_icoshift_align_create, "interval_size", "max_shift",
        n4m_transform_icoshift_align_fit, n4m_transform_icoshift_align_transform,
        n4m_transform_icoshift_align_destroy, icoshift_align_state_save,
        icoshift_align_state_load,
        [](auto* h, const Params& p) {
            icoshift_align_configure(h, p.get_int("tail_mode") == 1, p.get_int("lag_bounds") == 1,
                                     p.get_int("correlation_peak") == 1);
        });
}

std::unique_ptr<Adapter> make_tr_dtw_align(const MethodSpec&) {
    return align<n4m_pp_dtw_align_handle_t>(
        n4m_transform_dtw_align_create, nullptr, nullptr, n4m_transform_dtw_align_fit,
        n4m_transform_dtw_align_transform, n4m_transform_dtw_align_destroy,
        dtw_align_state_save, dtw_align_state_load);
}

std::unique_ptr<Adapter> make_tr_cow_align(const MethodSpec&) {
    return align<n4m_pp_cow_align_handle_t>(
        n4m_transform_cow_align_create, "interval_size", "max_shift",
        n4m_transform_cow_align_fit, n4m_transform_cow_align_transform,
        n4m_transform_cow_align_destroy, cow_align_state_save, cow_align_state_load);
}

std::unique_ptr<Adapter> make_tr_direct_standardization(const MethodSpec&) {
    using H = n4m_pp_direct_standardization_handle_t;
    return with_traits(fitted<H>(
        {[](H** h, const Params& p) {
             return n4m_domain_adaptation_direct_standardization_create(
                 h, p.get_bool("fit_intercept") ? 1 : 0, p.get_double("ridge"));
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_pair(n4m_domain_adaptation_direct_standardization_fit, h, in);
         },
         n4m_domain_adaptation_direct_standardization_transform,
         n4m_domain_adaptation_direct_standardization_destroy,
         {},
         direct_standardization_state_save,
         direct_standardization_state_load}), kAffine);
}

std::unique_ptr<Adapter> make_tr_robust_direct_standardization(const MethodSpec&) {
    using H = n4m_pp_robust_direct_standardization_handle_t;
    return with_traits(fitted<H>(
        {[](H** h, const Params& p) {
             return n4m_domain_adaptation_robust_direct_standardization_create(
                 h, p.get_bool("fit_intercept") ? 1 : 0, p.get_double("ridge"),
                 p.get_double("trim_quantile"), to_i32(p.get_int("max_iter")));
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_pair(n4m_domain_adaptation_robust_direct_standardization_fit, h, in);
         },
         n4m_domain_adaptation_robust_direct_standardization_transform,
         n4m_domain_adaptation_robust_direct_standardization_destroy,
         {},
         robust_direct_standardization_state_save,
         robust_direct_standardization_state_load}), kAffine);
}

std::unique_ptr<Adapter> make_tr_piecewise_direct_standardization(const MethodSpec&) {
    using H = n4m_pp_piecewise_direct_standardization_handle_t;
    return with_traits(fitted<H>(
        {[](H** h, const Params& p) {
             return n4m_domain_adaptation_piecewise_direct_standardization_create(
                 h, to_i32(p.get_int("window_size")), p.get_bool("fit_intercept") ? 1 : 0,
                 p.get_double("ridge"));
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_pair(n4m_domain_adaptation_piecewise_direct_standardization_fit, h, in);
         },
         n4m_domain_adaptation_piecewise_direct_standardization_transform,
         n4m_domain_adaptation_piecewise_direct_standardization_destroy,
         {},
         piecewise_direct_standardization_state_save,
         piecewise_direct_standardization_state_load}), kAffine);
}

std::unique_ptr<Adapter> make_tr_saps(const MethodSpec&) {
    using H = n4m_pp_saps_handle_t;
    return fitted<H>(
        {[](H** h, const Params& p) {
             return n4m_transform_saps_create(h, to_i32(p.get_int("n_components")),
                                              p.get_double("score_weight"),
                                              p.get_bool("fit_intercept") ? 1 : 0,
                                              p.get_double("ridge"));
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_pair(n4m_transform_saps_fit, h, in);
         },
         n4m_transform_saps_transform,
         n4m_transform_saps_destroy,
         {},
         saps_state_save,
         saps_state_load});
}

std::unique_ptr<Adapter> make_tr_local_centering(const MethodSpec&) {
    using H = n4m_pp_local_centering_handle_t;
    return fitted<H>({[](H** h, const Params&) { return n4m_transform_local_centering_create(h); },
                      [](n4m_context_t*, H* h, const FitInputs& in) {
                          return fit_pair(n4m_transform_local_centering_fit, h, in);
                      },
                      n4m_transform_local_centering_transform,
                      n4m_transform_local_centering_destroy,
                      {},
                      local_centering_state_save,
                      local_centering_state_load});
}

std::unique_ptr<Adapter> make_tr_piecewise_msc(const MethodSpec&) {
    return with_traits(msc<n4m_pp_piecewise_msc_handle_t>(
        n4m_transform_piecewise_msc_create, n4m_transform_piecewise_msc_fit,
        n4m_transform_piecewise_msc_transform, n4m_transform_piecewise_msc_destroy,
        piecewise_msc_state_save, piecewise_msc_state_load,
        [](auto* h, const Params& p) {
            configure_segments(h, to_i32(p.get_int("segments")));
            return N4M_OK;
        }), kAligned);
}

std::unique_ptr<Adapter> make_tr_localized_msc(const MethodSpec&) {
    return with_traits(msc<n4m_pp_localized_msc_handle_t>(
        n4m_transform_localized_msc_create, n4m_transform_localized_msc_fit,
        n4m_transform_localized_msc_transform, n4m_transform_localized_msc_destroy,
        localized_msc_state_save, localized_msc_state_load,
        [](auto* h, const Params& p) {
            if (p.get_int("slope_guard") == 1) configure_slope_guard(h);
            return N4M_OK;
        }), kAligned);
}

std::unique_ptr<Adapter> make_tr_piecewise_snv(const MethodSpec&) {
    using H = n4m_pp_piecewise_snv_handle_t;
    return with_traits(fitted<H>(
        {[](H** h, const Params& p) {
             const auto segments = to_i32(p.get_int("segments"));
             const auto status = n4m_transform_piecewise_snv_create(
                 h, to_i32(p.get_int("window_size")), to_i32(p.get_int("ddof")), p.get_double("eps"));
             if (status == N4M_OK) configure_segments(*h, segments);
             return status;
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_x(n4m_transform_piecewise_snv_fit, h, in);
         },
         n4m_transform_piecewise_snv_transform,
         n4m_transform_piecewise_snv_destroy,
         {},
         piecewise_snv_state_save,
         piecewise_snv_state_load, false, always}), kAligned);
}

std::unique_ptr<Adapter> make_tr_weighted_snv(const MethodSpec&) {
    using H = n4m_pp_weighted_snv_handle_t;
    return with_traits(fitted<H>(
        {[](H** h, const Params& p) {
             const std::vector<double> weights = p.get_doubles("weights");
             return n4m_transform_weighted_snv_create(h, weights.data(),
                                                      static_cast<int64_t>(weights.size()),
                                                      to_i32(p.get_int("ddof")),
                                                      p.get_double("eps"));
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_x(n4m_transform_weighted_snv_fit, h, in);
         },
         n4m_transform_weighted_snv_transform,
         n4m_transform_weighted_snv_destroy,
         {},
         weighted_snv_state_save,
         weighted_snv_state_load, false, always}), kAligned);
}

std::unique_ptr<Adapter> make_tr_correlation_weighted_snv(const MethodSpec&) {
    using H = n4m_pp_vsn_handle_t;
    return with_traits(fitted<H>(
        {[](H** h, const Params& p) { return n4m_transform_vsn_create(h, p.get_double("eps")); },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_x(n4m_transform_vsn_fit, h, in);
         },
         n4m_transform_vsn_transform,
         n4m_transform_vsn_destroy,
         {},
         vsn_state_save,
         vsn_state_load}), kAligned);
}

std::unique_ptr<Adapter> make_tr_slope_bias(const MethodSpec&) {
    using H = SlopeBiasColumns;
    return with_traits(fitted<H>(
        {[](H** h, const Params&) {
             *h = new H();
             return N4M_OK;
         },
         [](n4m_context_t* ctx, H* h, const FitInputs& in) {
             if (in.Y->cols != 1) {
                 set_error(ctx, "slope / bias correction needs a univariate y");
                 return N4M_ERR_SHAPE_MISMATCH;
             }
             std::vector<double> x_storage, y_storage;
             const n4m_matrix_view_t x = contiguous_view(*in.X, x_storage);
             const n4m_matrix_view_t y = contiguous_view(*in.Y, y_storage);
             n4m_status_t st = h->resize(x.cols);
             for (std::int64_t j = 0; st == N4M_OK && j < x.cols; ++j) {
                 const std::vector<double> source = column(x, j);
                 st = n4m_domain_adaptation_slope_bias_fit(
                     h->columns[static_cast<std::size_t>(j)], source.data(),
                     static_cast<const double*>(y.data), x.rows);
             }
             return st;
         },
         [](const H* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             std::vector<double> corrected(static_cast<std::size_t>(x.rows));
             auto* dst = static_cast<double*>(out.data);
             for (std::int64_t j = 0; j < x.cols; ++j) {
                 const std::vector<double> source = column(x, j);
                 const n4m_status_t st = n4m_domain_adaptation_slope_bias_transform(
                     h->columns[static_cast<std::size_t>(j)], source.data(), x.rows,
                     corrected.data());
                 if (st != N4M_OK) return st;
                 for (std::int64_t i = 0; i < x.rows; ++i) {
                     dst[i * x.cols + j] = corrected[static_cast<std::size_t>(i)];
                 }
             }
             return N4M_OK;
         },
         destroy_slope_bias,
         {},
         [](const H* h, n4m_state_writer_t* w) {
             for (const n4m_pp_slope_bias_handle_t* c : h->columns) {
                 const n4m_status_t st = slope_bias_state_save(c, w);
                 if (st != N4M_OK) return st;
             }
             return N4M_OK;
         },
         [](H* h, n4m_state_reader_t* r, std::int64_t n_features) {
             n4m_status_t st = h->resize(n_features);
             for (n4m_pp_slope_bias_handle_t* c : h->columns) {
                 if (st == N4M_OK) st = slope_bias_state_load(c, r, 1);
             }
             return st;
         }}), kAffineAligned);
}

std::unique_ptr<Adapter> make_tr_interval_generator(const MethodSpec&) {
    using H = n4m_interval_generator_handle_t;
    FittedKernel<H> kernel{
        [](H** h, const Params& p) {
             return n4m_feature_selection_interval_generator_create(
                 h, to_i32(p.get_int("interval_size")), to_i32(p.get_int("step")));
         },
         [](n4m_context_t*, H* h, const FitInputs& in) {
             return fit_x(n4m_feature_selection_interval_generator_fit, h, in);
         },
         n4m_feature_selection_interval_generator_transform,
         n4m_feature_selection_interval_generator_destroy,
         [](const H* h, std::int64_t, std::int64_t* out) {
             return n4m_feature_selection_interval_generator_output_cols(h, out);
         },
         interval_generator_state_save,
         interval_generator_state_load, false, always};
    // The bands follow from the input width alone.
    kernel.columns = [](H* h, const Params&, std::int64_t width, Columns& out) {
        n4m_status_t st = interval_generator_state_load(h, nullptr, width);
        std::int64_t cols = 0;
        if (st == N4M_OK) st = n4m_feature_selection_interval_generator_output_cols(h, &cols);
        out = exactly(cols);
        return st;
    };
    return fitted(std::move(kernel));
}

}  // namespace n4m::estimator
