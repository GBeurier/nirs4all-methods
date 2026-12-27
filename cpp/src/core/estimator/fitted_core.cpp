// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Transformer role adapters whose fitted state lives in the core kernels
// (cpp/src/core/preprocessing/**): OSC, EPO, flexible and wavelet PCA/SVD, the
// discretizers, baseline centring, log transform, derivative, resampler and
// the fitted Normalize / SimpleScale. The kernel state is serialized by the
// kernels' own <kernel>_state_save / _state_load, reached from the public
// handles through core_state.hpp. RangeDiscretizer and FCK static learn
// nothing: their state is the input width alone.

#include <algorithm>
#include <limits>
#include <cmath>

#include "core/common/svd.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <vector>

#include "core/common/column_stats.hpp"
#include "core/estimator/axis_result.hpp"
#include "core/estimator/core_state.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/common/fck_kernel.h"
#include "core/common/padding.h"
#include "core/preprocessing/specialized/fck_static.h"
#include "core/preprocessing/scaling/normalize.h"
#include "core/preprocessing/scaling/simple_scale.h"

namespace n4m::estimator {

namespace {

struct StandardScaleState {
    bool with_mean, with_std;
    std::int64_t ddof;
    std::vector<double> mean, scale;
};

StandardScaleState* standard_scale_create(const Params& params) {
    return new (std::nothrow) StandardScaleState{
        params.get_bool("with_mean"), params.get_bool("with_std"), params.get_int("ddof"), {}, {}};
}

n4m_status_t standard_scale_fit(StandardScaleState* state, const double* values,
                               std::int64_t rows, std::int64_t cols) {
    if (rows <= 0 || cols <= 0 || state->ddof < 0 || state->ddof >= rows) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> centered(values, values + rows * cols);
    for (double value : centered) {
        if (!std::isfinite(value)) return N4M_ERR_INVALID_ARGUMENT;
    }
    // Translation before the shared arithmetic preserves exact
    // constants and avoids summing a large common offset repeatedly.
    std::vector<double> anchor(centered.begin(), centered.begin() + static_cast<std::ptrdiff_t>(cols));
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < cols; ++col) {
            centered[static_cast<std::size_t>(row * cols + col)] -= anchor[static_cast<std::size_t>(col)];
        }
    }
    n4m::core::detail::column_means(centered, static_cast<std::size_t>(rows),
                                   static_cast<std::size_t>(cols), state->mean);
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < cols; ++col) {
            centered[static_cast<std::size_t>(row * cols + col)] -=
                state->mean[static_cast<std::size_t>(col)];
        }
    }
    for (std::size_t col = 0; col < state->mean.size(); ++col) {
        state->mean[col] += anchor[col];
        if (!std::isfinite(state->mean[col])) return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m::core::detail::column_scales(centered, static_cast<std::size_t>(rows),
                                    static_cast<std::size_t>(cols), state->mean, state->scale,
                                    static_cast<std::size_t>(state->ddof));
    return N4M_OK;
}

n4m_status_t standard_scale_apply(const StandardScaleState* state, const double* values,
                                 std::int64_t rows, std::int64_t cols, double* out) {
    if (static_cast<std::size_t>(cols) != state->mean.size()) return N4M_ERR_SHAPE_MISMATCH;
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < cols; ++col) {
            const auto c = static_cast<std::size_t>(col);
            const double value = values[row * cols + col];
            if (!std::isfinite(value)) return N4M_ERR_INVALID_ARGUMENT;
            out[row * cols + col] =
                (value - (state->with_mean ? state->mean[c] : 0.0)) /
                (state->with_std ? state->scale[c] : 1.0);
        }
    }
    return N4M_OK;
}

n4m_status_t standard_scale_invert(const StandardScaleState* state, const double* values,
                                  std::int64_t rows, std::int64_t cols, double* out) {
    if (static_cast<std::size_t>(cols) != state->mean.size()) return N4M_ERR_SHAPE_MISMATCH;
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < cols; ++col) {
            const auto c = static_cast<std::size_t>(col);
            out[row * cols + col] = values[row * cols + col] * (state->with_std ? state->scale[c] : 1.0) +
                                    (state->with_mean ? state->mean[c] : 0.0);
        }
    }
    return N4M_OK;
}

n4m_status_t standard_scale_save(const StandardScaleState* state, n4m_state_writer_t* out) {
    n4m_state_write_i64(out, state->with_mean ? 1 : 0);
    n4m_state_write_i64(out, state->with_std ? 1 : 0);
    n4m_state_write_f64_array(out, state->mean.data(), static_cast<std::int64_t>(state->mean.size()));
    n4m_state_write_f64_array(out, state->scale.data(), static_cast<std::int64_t>(state->scale.size()));
    return N4M_OK;
}

n4m_status_t standard_scale_load(StandardScaleState* state, n4m_state_reader_t* in,
                                std::int64_t width) {
    std::int64_t mean_flag = 0, std_flag = 0;
    if (!n4m_state_read_i64(in, &mean_flag) || !n4m_state_read_i64(in, &std_flag) ||
        mean_flag != static_cast<std::int64_t>(state->with_mean) ||
        std_flag != static_cast<std::int64_t>(state->with_std) ||
        width <= 0 || static_cast<std::uint64_t>(width) > in->remaining() / 16) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    state->mean.resize(static_cast<std::size_t>(width));
    state->scale.resize(static_cast<std::size_t>(width));
    if (!n4m_state_read_f64_array(in, state->mean.data(), width) ||
        !n4m_state_read_f64_array(in, state->scale.data(), width)) return N4M_ERR_CORRUPT_BUFFER;
    for (std::size_t col = 0; col < state->mean.size(); ++col) {
        if (!std::isfinite(state->mean[col]) || !std::isfinite(state->scale[col]) || state->scale[col] <= 0) {
            return N4M_ERR_CORRUPT_BUFFER;
        }
    }
    return N4M_OK;
}

// Fit on a contiguous copy of X.
template <typename H>
std::function<n4m_status_t(n4m_context_t*, H*, const FitInputs&)> fit_on_x(
    n4m_status_t (*fit)(H*, n4m_matrix_view_t)) {
    return [fit](n4m_context_t*, H* h, const FitInputs& in) {
        std::vector<double> storage;
        return fit(h, contiguous_view(*in.X, storage));
    };
}

// Serialization through the public handle (core_state.hpp).
template <typename H>
FittedKernel<H> with_core_state(FittedKernel<H> kernel) {
    kernel.save = [](const H* h, n4m_state_writer_t* w) { return kernel_save(h, w); };
    kernel.load = [](H* h, n4m_state_reader_t* r, std::int64_t n) { return kernel_load(h, r, n); };
    return kernel;
}

// Kernels that learn nothing beyond the input width.
template <typename H>
FittedKernel<H> width_only(FittedKernel<H> kernel) {
    kernel.fit = [](n4m_context_t*, H*, const FitInputs&) { return N4M_OK; };
    kernel.keeps_missing = always;
    kernel.save = [](const H*, n4m_state_writer_t*) { return N4M_OK; };
    kernel.load = [](H*, n4m_state_reader_t*, std::int64_t) { return N4M_OK; };
    return kernel;
}

// Declares the output width of a kernel that is not fitted.
template <typename H, typename Fn>
FittedKernel<H> with_columns(FittedKernel<H> kernel, Fn columns) {
    kernel.columns = std::move(columns);
    return kernel;
}

// A projection on `n_components`: a count, or a share of the variance below 1.
// The number of fitted rows can lower the count.
template <typename H>
n4m_status_t requested_components(H*, const Params& p, std::int64_t width, Columns& out) {
    const double request = p.get_double("n_components");
    const bool fewer = request >= 1.0 && request < static_cast<double>(width);
    out = at_most(fewer ? static_cast<std::int64_t>(request) : width);
    return N4M_OK;
}

// The wavelet coefficients bound a share of the variance, not the columns.
template <typename H>
n4m_status_t requested_wavelet_components(H*, const Params& p, std::int64_t, Columns& out) {
    const double request = p.get_double("n_components");
    if (request >= 1.0 && request <= 2147483647.0 && !p.get_bool("per_level")) {
        out = at_most(static_cast<std::int64_t>(request));
    }
    return N4M_OK;
}

// Runs an integer-coding kernel (int32 output) into the role's F64 output,
// which contiguous_call hands over row-major.
n4m_status_t int32_codes(n4m_matrix_view_t out,
                         const std::function<n4m_status_t(n4m_matrix_view_t)>& kernel) {
    std::vector<std::int32_t> codes(static_cast<std::size_t>(out.rows * out.cols));
    n4m_matrix_view_t view{};
    n4m_matrix_view_init_rowmajor(&view, codes.data(), out.rows, out.cols, N4M_DTYPE_I32);
    const n4m_status_t st = kernel(view);
    if (st != N4M_OK) return st;
    auto* dst = static_cast<double*>(out.data);
    for (std::size_t i = 0; i < codes.size(); ++i) dst[i] = static_cast<double>(codes[i]);
    return N4M_OK;
}

// Kernel state owned directly (no public handle): the fitted Normalize and
// SimpleScale variants.
template <typename S>
FittedKernel<S> owned_state(S* (*make)(const Params&), void (*destroy)(S*),
                            n4m_status_t (*fit)(S*, const double*, std::int64_t, std::int64_t),
                            n4m_status_t (*apply)(const S*, const double*, std::int64_t,
                                                  std::int64_t, double*),
                            n4m_status_t (*invert)(const S*, const double*, std::int64_t,
                                                   std::int64_t, double*),
                            n4m_status_t (*save)(const S*, n4m_state_writer_t*),
                            n4m_status_t (*load)(S*, n4m_state_reader_t*, std::int64_t),
                            bool (*keeps_missing)(const Params&) = never) {
    return {[make](S** s, const Params& p) {
                *s = make(p);
                return *s != nullptr ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
            },
            [fit](n4m_context_t*, S* s, const FitInputs& in) {
                std::vector<double> storage;
                const n4m_matrix_view_t x = contiguous_view(*in.X, storage);
                return fit(s, static_cast<const double*>(x.data), x.rows, x.cols);
            },
            [apply](const S* s, n4m_matrix_view_t x, n4m_matrix_view_t out) {
                return apply(s, static_cast<const double*>(x.data), x.rows, x.cols,
                             static_cast<double*>(out.data));
            },
            destroy,
            {},
            save,
            load,
            false,
            keeps_missing,
            nullptr,
            [invert](const S* s, n4m_matrix_view_t x, n4m_matrix_view_t out) {
                return invert(s, static_cast<const double*>(x.data), x.rows, x.cols,
                              static_cast<double*>(out.data));
            }};
}

}  // namespace

std::unique_ptr<Adapter> make_tr_standard_scale(const MethodSpec&) {
    return with_traits(fitted(owned_state<StandardScaleState>(
        standard_scale_create, [](StandardScaleState* state) { delete state; },
        standard_scale_fit, standard_scale_apply, standard_scale_invert, standard_scale_save,
        standard_scale_load)), kColumnScaler);
}

// ---- orthogonalization -----------------------------------------------------

std::unique_ptr<Adapter> make_tr_osc(const MethodSpec&) {
    return with_traits(fitted(with_core_state<n4m_pp_osc_handle_t>(
        {[](n4m_pp_osc_handle_t** h, const Params& p) {
             return n4m_transform_osc_create(h, to_i32(p.get_int("n_components")),
                                             p.get_bool("scale") ? 1 : 0);
         },
         [](n4m_context_t* ctx, n4m_pp_osc_handle_t* h, const FitInputs& in) {
             if (in.Y->cols != 1) {
                 set_error(ctx, "OSC needs a univariate y");
                 return N4M_ERR_SHAPE_MISMATCH;
             }
             std::vector<double> x_storage, y_storage;
             const n4m_matrix_view_t y = contiguous_view(*in.Y, y_storage);
             return n4m_transform_osc_fit(h, contiguous_view(*in.X, x_storage),
                                          static_cast<const double*>(y.data), y.rows);
         },
         n4m_transform_osc_transform, n4m_transform_osc_destroy, {}, {}, {}})), kAffineAligned);
}

// EPO (Roger et al. 2003): the transform removes the n_components leading
// principal directions of a difference matrix D from every row and needs no
// external parameter for new rows. `differences` chooses D:
//   - "groups" (Roger's paired design): the `groups` fit input holds one
//     sample code per row (the same sample under several external
//     conditions); D = each row minus its group mean.
//   - "regression" (default): one measured value d per row, the
//     external_parameter fit input when given (ABI 2.28), else y; D is the
//     regression row of X on d, so n_components must be 1. A supplied
//     external_parameter at transform time leaves the projection unchanged.
// The parameters reach the fit through the create step (one adapter per
// estimator; create always precedes fit and load).
// Joint external design D. The row space of D^+ X equals that of
// diag(1/s) U^T X because the retained right singular vectors of D
// are orthonormal. Fit EPO on that compact difference matrix.
static n4m_status_t fit_epo_design(n4m_pp_epo_handle_t* h, n4m_matrix_view_t x,
                                    n4m_matrix_view_t d, bool center) {
    const auto n = static_cast<std::size_t>(x.rows);
    const auto p = static_cast<std::size_t>(x.cols);
    const auto q = static_cast<std::size_t>(d.cols);
    const auto r = std::min(n, q);
    if (n < 2 || d.rows != x.rows || r == 0) return N4M_ERR_SHAPE_MISMATCH;
    const auto* xp = static_cast<const double*>(x.data);
    const auto* dp = static_cast<const double*>(d.data);
    std::vector<double> design(dp, dp + n * q), mu(p, 0.0);
    if (center) {
        for (std::size_t j = 0; j < q; ++j) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) sum += dp[i * q + j];
            for (std::size_t i = 0; i < n; ++i) design[i * q + j] -= sum / static_cast<double>(n);
        }
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < p; ++j) mu[j] += xp[i * p + j];
        for (double& value : mu) value /= static_cast<double>(n);
    }
    const auto rank = [](const std::vector<double>& s, std::size_t size) {
        const double cutoff = 16.0 * static_cast<double>(size)
            * std::numeric_limits<double>::epsilon() * s.front();
        return static_cast<std::size_t>(std::count_if(s.begin(), s.end(),
            [cutoff](double v) { return v > cutoff; }));
    };
    std::vector<double> u(n * r), s(r), vt(r * q);
    auto st = n4m_svd_compact(design.data(), x.rows, d.cols, u.data(), s.data(), vt.data());
    if (st != N4M_OK) return st;
    const auto k = rank(s, std::max(n, q));
    if (!k) return N4M_ERR_NUMERICAL_FAILURE;
    std::vector<double> b(k * p, 0.0);
    for (std::size_t a = 0; a < k; ++a) {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < p; ++j)
                b[a * p + j] += u[i * r + a] * (xp[i * p + j] - mu[j]);
        for (std::size_t j = 0; j < p; ++j) b[a * p + j] /= s[a];
    }
    const auto l = std::min(k, p);
    u.resize(k * l);
    s.resize(l);
    vt.resize(l * p);
    st = n4m_svd_compact(b.data(), static_cast<std::int64_t>(k), x.cols, u.data(), s.data(), vt.data());
    if (st != N4M_OK) return st;
    const auto directions = rank(s, std::max(k, p));
    if (!directions) return N4M_ERR_NUMERICAL_FAILURE;
    n4m_matrix_view_t difference{};
    n4m_matrix_view_init_rowmajor(&difference, vt.data(), static_cast<std::int64_t>(directions), x.cols, N4M_DTYPE_F64);
    return n4m_domain_adaptation_epo_fit_differences(h, x, difference, to_i32(static_cast<std::int64_t>(directions)));
}

std::unique_ptr<Adapter> make_tr_epo(const MethodSpec&) {
    struct EpoConfig {
        std::int64_t differences = 0;  // regression, groups, design
        bool center = true;
        std::int64_t n_components = 1;
    };
    auto config = std::make_shared<EpoConfig>();
    return with_traits(
        fitted<n4m_pp_epo_handle_t>(with_core_state<n4m_pp_epo_handle_t>(
                   {[config](n4m_pp_epo_handle_t** h, const Params& p) {
                        config->differences = p.get_int("differences");
                        config->center = p.get_bool("scale");
                        config->n_components = p.get_int("n_components");
                        return n4m_domain_adaptation_epo_create(h, p.get_bool("scale") ? 1 : 0);
                    },
                    [config](n4m_context_t* ctx, n4m_pp_epo_handle_t* h, const FitInputs& in) {
                        std::vector<double> x_storage, y_storage;
                        const n4m_matrix_view_t x = contiguous_view(*in.X, x_storage);
                        if (config->differences == 2) {
                            if (!in.Y || in.external_parameter || config->n_components != 1) {
                                set_error(ctx, "EPO design requires y and determines rank automatically");
                                return N4M_ERR_INVALID_ARGUMENT;
                            }
                            return fit_epo_design(h, x, contiguous_view(*in.Y, y_storage), config->center);
                        }
                        if (config->differences == 1) {
                            if (in.groups == nullptr) {
                                set_error_named(ctx, "differences=groups needs the fit input",
                                                "groups");
                                return N4M_ERR_INVALID_ARGUMENT;
                            }
                            const n4m_status_t st = n4m_domain_adaptation_epo_fit_groups(
                                h, x, in.groups, in.n_groups,
                                to_i32(config->n_components));
                            if (st == N4M_ERR_INVALID_ARGUMENT) {
                                set_error(ctx, "EPO n_components must lie in [1, min(rows - "
                                               "n_groups, n_features)]");
                            } else if (st == N4M_ERR_NUMERICAL_FAILURE) {
                                set_error(ctx, "the EPO difference matrix has fewer resolved "
                                               "directions than n_components");
                            }
                            return st;
                        }
                        if (config->n_components != 1) {
                            set_error(ctx, "differences=regression removes one direction: "
                                           "n_components must be 1");
                            return N4M_ERR_INVALID_ARGUMENT;
                        }
                        if (in.external_parameter != nullptr) {
                            return n4m_domain_adaptation_epo_fit(h, x, in.external_parameter,
                                                                 in.n_external_parameter);
                        }
                        if (in.Y->cols != 1) {
                            set_error(ctx, "EPO needs a univariate external parameter d (y)");
                            return N4M_ERR_SHAPE_MISMATCH;
                        }
                        const n4m_matrix_view_t d = contiguous_view(*in.Y, y_storage);
                        return n4m_domain_adaptation_epo_fit(
                            h, x, static_cast<const double*>(d.data), d.rows);
                    },
                    n4m_domain_adaptation_epo_transform, n4m_domain_adaptation_epo_destroy, {}, {},
                    {}}),
               {},
               [](const n4m_pp_epo_handle_t* h, n4m_matrix_view_t x, const FitInputs& in,
                  n4m_matrix_view_t out) {
                   return n4m_domain_adaptation_epo_transform_with_d(
                       h, x, in.external_parameter, in.n_external_parameter, out);
               }),
        kAffineAligned);
}

// ---- projections -----------------------------------------------------------

// Spectral encoders (LVSE, GCU; preprocessing.feature_selection.spectral_encoding):
// the n4m_decomposition_spectral_* handle fitted on X, its component scores as
// the output columns.
std::unique_ptr<Adapter> make_tr_spectral_encoding(const MethodSpec&) {
    return with_traits(fitted(with_columns(with_core_state<n4m_spectral_encoder_t>(
        {[](n4m_spectral_encoder_t** h, const Params& p) {
             return n4m_decomposition_spectral_create(
                 to_i32(p.get_int("kind")), to_i32(p.get_int("width")), to_i32(p.get_int("rank")),
                 p.get_double("overlap"), p.get_bool("standardize") ? 1 : 0,
                 p.get_bool("snv") ? 1 : 0, to_i32(p.get_int("max_iter")), p.get_double("tol"), h);
         },
         fit_on_x(n4m_decomposition_spectral_fit), n4m_decomposition_spectral_transform,
         n4m_decomposition_spectral_destroy,
         [](const n4m_spectral_encoder_t* h, std::int64_t, std::int64_t* out) {
             return n4m_decomposition_spectral_output_cols(h, out);
         },
         {}, {}}), [](n4m_spectral_encoder_t* h, const Params&, std::int64_t width, Columns& out) {
             const std::int64_t most = kernel_max_output_cols(h, width);
             if (most == 0) return N4M_ERR_INVALID_ARGUMENT;
             out = at_most(most);
             return N4M_OK;
         })), 0);
}

std::unique_ptr<Adapter> make_tr_flexible_pca(const MethodSpec&) {
    return with_traits(fitted(with_columns(with_core_state<n4m_pp_flex_pca_handle_t>(
        {[](n4m_pp_flex_pca_handle_t** h, const Params& p) {
             const auto st = n4m_decomposition_flexible_pca_create(h, p.get_double("n_components"));
             if (st == N4M_OK) flexible_pca_configure(*h, p.get_bool("whiten"),
                                                     p.get_int("svd_solver") == 1);
             return st;
         },
         fit_on_x(n4m_decomposition_flexible_pca_fit), n4m_decomposition_flexible_pca_transform,
         n4m_decomposition_flexible_pca_destroy,
         [](const n4m_pp_flex_pca_handle_t* h, std::int64_t, std::int64_t* out) {
             return n4m_decomposition_flexible_pca_output_cols(h, out);
         },
         {}, {}}), requested_components<n4m_pp_flex_pca_handle_t>)), kAffine);
}

std::unique_ptr<Adapter> make_tr_flexible_svd(const MethodSpec&) {
    return with_traits(fitted(with_columns(with_core_state<n4m_pp_flex_svd_handle_t>(
        {[](n4m_pp_flex_svd_handle_t** h, const Params& p) {
             const auto status =
                 n4m_decomposition_flexible_svd_create(h, p.get_double("n_components"));
             if (status == N4M_OK)
                 flexible_svd_configure(*h, p.get_int("sign_orientation") == 1,
                     to_i32(p.get_int("algorithm")), p.get_int("n_iter"),
                     static_cast<std::uint64_t>(p.get_int("random_state")));
             return status;
         },
         fit_on_x(n4m_decomposition_flexible_svd_fit), n4m_decomposition_flexible_svd_transform,
         n4m_decomposition_flexible_svd_destroy,
         [](const n4m_pp_flex_svd_handle_t* h, std::int64_t, std::int64_t* out) {
             return n4m_decomposition_flexible_svd_output_cols(h, out);
         },
         {}, {}}), requested_components<n4m_pp_flex_svd_handle_t>)), kAffine);
}

std::unique_ptr<Adapter> make_tr_wavelet_pca(const MethodSpec&) {
    return with_traits(fitted(with_columns(with_core_state<n4m_pp_wavelet_pca_handle_t>(
        {[](n4m_pp_wavelet_pca_handle_t** h, const Params& p) {
             const auto status = n4m_transform_wavelet_pca_create(
                 h, static_cast<n4m_pp_wavelet_family_t>(p.get_int("family")),
                 static_cast<n4m_pp_wavelet_boundary_t>(p.get_int("mode")),
                 to_i32(p.get_int("max_level")), p.get_double("n_components"));
             if (status == N4M_OK) wavelet_pca_configure(*h, p.get_bool("per_level"), p.get_bool("whiten"));
             return status;
         },
         fit_on_x(n4m_transform_wavelet_pca_fit), n4m_transform_wavelet_pca_transform,
         n4m_transform_wavelet_pca_destroy,
         [](const n4m_pp_wavelet_pca_handle_t* h, std::int64_t, std::int64_t* out) {
             return n4m_transform_wavelet_pca_output_cols(h, out);
         },
         {}, {}}), requested_wavelet_components<n4m_pp_wavelet_pca_handle_t>)), kAffine);
}

std::unique_ptr<Adapter> make_tr_wavelet_svd(const MethodSpec&) {
    return with_traits(fitted(with_columns(with_core_state<n4m_pp_wavelet_svd_handle_t>(
        {[](n4m_pp_wavelet_svd_handle_t** h, const Params& p) {
             const auto status = n4m_transform_wavelet_svd_create(
                 h, static_cast<n4m_pp_wavelet_family_t>(p.get_int("family")),
                 static_cast<n4m_pp_wavelet_boundary_t>(p.get_int("mode")),
                 to_i32(p.get_int("max_level")), p.get_double("n_components"));
             if (status == N4M_OK) wavelet_svd_configure(*h, p.get_bool("per_level"));
             return status;
         },
         fit_on_x(n4m_transform_wavelet_svd_fit), n4m_transform_wavelet_svd_transform,
         n4m_transform_wavelet_svd_destroy,
         [](const n4m_pp_wavelet_svd_handle_t* h, std::int64_t, std::int64_t* out) {
             return n4m_transform_wavelet_svd_output_cols(h, out);
         },
         {}, {}}), requested_wavelet_components<n4m_pp_wavelet_svd_handle_t>)), kAffine);
}

// ---- discretizers and resampling ------------------------------------------

std::unique_ptr<Adapter> make_tr_kbins_discretizer(const MethodSpec&) {
    using H = n4m_pp_kbins_disc_handle_t;
    auto onehot = std::make_shared<bool>(false);
    FittedResult<H> representatives = [](const H* h, const Params& params) -> n4m_method_result_t* {
        if (!params.get_bool("return_centers")) return nullptr;
        std::vector<std::int64_t> offsets{0};
        std::vector<double> centers, limits;
        std::int32_t count = 0;
        for (std::int64_t j = 0; ; ++j) {
            const auto* edges = kbins_edges(h, j, &count);
            if (!edges) break;
            if (count == 1) centers.push_back(edges[0]);
            limits.push_back(edges[0]);  // twice for a constant feature: its bin has two limits
            limits.insert(limits.end(), count == 1 ? edges : edges + 1, edges + count);
            for (std::int32_t i = 1; i < count; ++i)
                centers.push_back(0.5 * edges[i - 1] + 0.5 * edges[i]);
            offsets.push_back(static_cast<std::int64_t>(centers.size()));
        }
        auto result = std::make_unique<n4m_method_result_s>();
        result->set_double_matrix("bin_centers", std::move(centers), offsets.back(), 1);
        const auto n_limits = static_cast<std::int64_t>(limits.size());
        result->set_double_matrix("bin_edges", std::move(limits), n_limits, 1);
        result->set_int64_vector("bin_offsets", std::move(offsets));
        return result.release();
    };
    return fitted<H>(with_columns(with_core_state<H>(
        {[onehot](H** h, const Params& p) {
             *onehot = p.get_int("encode") == 1;
             return n4m_transform_kbins_discretizer_create(h, to_i32(p.get_int("n_bins")),
                                                           to_i32(p.get_int("strategy")));
         },
         fit_on_x(n4m_transform_kbins_discretizer_fit),
         [onehot](const H* h, n4m_matrix_view_t X, n4m_matrix_view_t out) {
             if (!*onehot) {
                 return int32_codes(out, [&](n4m_matrix_view_t codes) {
                     return n4m_transform_kbins_discretizer_transform(h, X, codes);
                 });
             }
             std::vector<std::int32_t> codes(static_cast<std::size_t>(X.rows * X.cols));
             n4m_matrix_view_t view{};
             n4m_matrix_view_init_rowmajor(&view, codes.data(), X.rows, X.cols, N4M_DTYPE_I32);
             const auto st = n4m_transform_kbins_discretizer_transform(h, X, view);
             if (st != N4M_OK) return st;
             auto* values = static_cast<double*>(out.data);
             std::fill_n(values, out.rows * out.cols, 0.0);
             std::int64_t offset = 0;
             for (std::int64_t j = 0; j < X.cols; ++j) {
                 for (std::int64_t i = 0; i < X.rows; ++i)
                     values[i * out.cols + offset + codes[static_cast<std::size_t>(i * X.cols + j)]] = 1.0;
                 std::int32_t count = 0;
                 kbins_edges(h, j, &count);
                 offset += std::max(1, count - 1);
             }
             return N4M_OK;
         },
         n4m_transform_kbins_discretizer_destroy,
         [onehot](const H* h, std::int64_t cols, std::int64_t* out) {
             *out = cols;
             if (*onehot) {
                 *out = 0;
                 for (std::int64_t j = 0; j < cols; ++j) {
                     std::int32_t count = 0;
                     if (!kbins_edges(h, j, &count)) return N4M_ERR_SHAPE_MISMATCH;
                     *out += std::max(1, count - 1);
                 }
             }
             return N4M_OK;
         }, {}, {}}), [onehot](H*, const Params& p, std::int64_t width, Columns& out) {
             out = *onehot ? at_most(width * p.get_int("n_bins")) : exactly(width);
             return N4M_OK;
         }), std::move(representatives));
}

std::unique_ptr<Adapter> make_tr_range_discretizer(const MethodSpec&) {
    return fitted(width_only<n4m_pp_range_disc_handle_t>(
        {[](n4m_pp_range_disc_handle_t** h, const Params& p) {
             const std::vector<double> edges = p.get_doubles("edges");
             return n4m_transform_range_discretizer_create(
                 h, edges.data(), static_cast<std::int64_t>(edges.size()));
         },
         {},
         [](const n4m_pp_range_disc_handle_t* h, n4m_matrix_view_t X, n4m_matrix_view_t out) {
             const auto* x = static_cast<const double*>(X.data);  // a missing value has no bin
             if (std::any_of(x, x + X.rows * X.cols, [](double v) { return std::isnan(v); })) {
                 return N4M_ERR_INVALID_ARGUMENT;
             }
             return int32_codes(out, [&](n4m_matrix_view_t codes) {
                 return n4m_transform_range_discretizer_transform(h, X, codes);
             });
         },
         n4m_transform_range_discretizer_destroy, {}, {}, {}}));
}

// The target grid is `target_wavelengths`, or tgt_min + tgt_step * i for
// i < tgt_n; neither selects the identity grid (the post-crop source axis).
// The fit result publishes that grid as `axis`, in the unit of the fit axis,
// and the source axis the state keeps as `fit_axis` / `fit_axis_columns`.
// With a declared `axis_unit` it also publishes that label as
// `fit_axis_unit` and `axis_unit`: the grid is in the unit of the fit axis.
std::unique_ptr<Adapter> make_tr_resampler(const MethodSpec&) {
    using H = n4m_pp_resampler_handle_t;
    FittedResult<H> coordinates = [](const H* h, const Params& params) -> n4m_method_result_t* {
        const double *output = nullptr, *source = nullptr;
        const std::int64_t* columns = nullptr;
        std::int64_t n_output = 0, n_source = 0;
        if (kernel_axes(h, &output, &n_output, &source, &columns, &n_source) != N4M_OK)
            return nullptr;
        auto* result = new n4m_method_result_s();
        set_output_axis(*result, output, n_output);
        set_fit_axis(*result, source, columns, n_source);
        if (const char* unit = declared_axis_unit(params)) {
            result->set_string_vector(kResultFitAxisUnit, {unit});
            result->set_string_vector(kResultAxisUnit, {unit});
        }
        return result;
    };
    return with_traits(fitted<H>(with_columns(with_core_state<H>(
        {[](n4m_pp_resampler_handle_t** h, const Params& p) {
             std::vector<double> target = p.get_doubles("target_wavelengths");
             const std::int64_t tgt_n = p.get_int("tgt_n");
             if (tgt_n > 0) {
                 if (!target.empty()) return N4M_ERR_INVALID_ARGUMENT;
                 const double tgt_min = p.get_double("tgt_min");
                 const double tgt_step = p.get_double("tgt_step");
                 for (std::int64_t i = 0; i < tgt_n; ++i) {
                     target.push_back(tgt_min + tgt_step * static_cast<double>(i));
                 }
             }
             return n4m_transform_resampler_create(
                 h, target.empty() ? nullptr : target.data(),
                 target.empty() ? -1 : static_cast<std::int64_t>(target.size()),
                 to_i32(p.get_int("method")), p.get_double("crop_min"), p.get_double("crop_max"),
                 p.get_bool("use_crop") ? 1 : 0, p.get_double("fill_value"),
                 p.get_bool("bounds_error") ? 1 : 0, p.get_bool("extrapolate") ? 1 : 0);
         },
         [](n4m_context_t* ctx, n4m_pp_resampler_handle_t* h, const FitInputs& in) {
             const n4m_status_t st = n4m_transform_resampler_fit(h, in.axis, in.n_axis);
             if (st == N4M_ERR_INVALID_ARGUMENT) {
                 set_error(ctx, "axis must be strictly increasing or strictly decreasing, and keep "
                                "at least 2 values inside the crop (3 for quadratic, 4 for cubic; "
                                "1 without a target grid)");
             }
             return st;
         },
         n4m_transform_resampler_transform, n4m_transform_resampler_destroy,
         [](const n4m_pp_resampler_handle_t* h, std::int64_t, std::int64_t* out) {
             *out = n4m_transform_resampler_output_cols(h);
             return N4M_OK;
         },
         {}, {}, false, always}), [](H*, const Params& p, std::int64_t width, Columns& out) {
             const std::int64_t grid = p.get_int("tgt_n") > 0
                 ? p.get_int("tgt_n")
                 : static_cast<std::int64_t>(p.get_doubles("target_wavelengths").size());
             // The axis decides how many columns a crop keeps.
             out = grid > 0 ? exactly(grid) : p.get_bool("use_crop") ? at_most(width) : exactly(width);
             return N4M_OK;
         }), std::move(coordinates)), kAffine);
}

// ---- scaling and derivative -----------------------------------------------

std::unique_ptr<Adapter> make_tr_baseline(const MethodSpec&) {
    return with_traits(fitted(with_core_state<n4m_pp_baseline_handle_t>(
        {[](n4m_pp_baseline_handle_t** h, const Params&) {
             return n4m_transform_baseline_center_create(h);
         },
         fit_on_x(n4m_transform_baseline_center_fit), n4m_transform_baseline_center_transform,
         n4m_transform_baseline_center_destroy, {}, {}, {}, false, never, nullptr,
         n4m_transform_baseline_center_inverse_transform})), kColumnScaler);
}

std::unique_ptr<Adapter> make_tr_log_transform(const MethodSpec&) {
    return with_traits(fitted(with_core_state<n4m_pp_log_handle_t>(
        {[](n4m_pp_log_handle_t** h, const Params& p) {
             return n4m_transform_log_transform_create(h, p.get_double("base"),
                                                       p.get_double("offset"),
                                                       p.get_bool("auto_offset") ? 1 : 0,
                                                       p.get_double("min_value"));
         },
         fit_on_x(n4m_transform_log_transform_fit), n4m_transform_log_transform_transform,
         n4m_transform_log_transform_destroy, {}, {}, {}, false, always})), kAligned);
}

std::unique_ptr<Adapter> make_tr_derivate(const MethodSpec&) {
    using H = n4m_pp_derivate_handle_t;
    FittedResult<H> coordinates = [](const H* h, const Params& params) {
        const double offset = static_cast<double>(params.get_int("order")) / 2.0;
        std::vector<double> positions(static_cast<std::size_t>(kernel_fitted_output_cols(h)));
        for (std::size_t j = 0; j < positions.size(); ++j) {
            positions[j] = static_cast<double>(j) + offset;
        }
        auto result = std::make_unique<n4m_method_result_s>();
        set_axis_positions(*result, std::move(positions));
        return result.release();
    };
    return with_traits(fitted<H>(with_columns(with_core_state<H>(
        {[](n4m_pp_derivate_handle_t** h, const Params& p) {
             return n4m_transform_derivative_create(h, to_i32(p.get_int("order")),
                                                    p.get_double("delta"));
         },
         fit_on_x(n4m_transform_derivative_fit), n4m_transform_derivative_transform,
         n4m_transform_derivative_destroy,
         [](const n4m_pp_derivate_handle_t* h, std::int64_t in, std::int64_t* out) {
             *out = kernel_output_cols(h, in);
             return N4M_OK;
         },
         {}, {}, false, always}), [](H* h, const Params&, std::int64_t width, Columns& out) {
             out = exactly(kernel_output_cols(h, width));
             return N4M_OK;
         }), std::move(coordinates)), kAffine);
}

// Column statistics learned at fit and applied to new rows (the public
// n4m_transform_normalize / simple_scale recompute them per batch).
std::unique_ptr<Adapter> make_tr_normalize(const MethodSpec&) {
    return with_traits(fitted(owned_state<n4m_pp_normalize_state_t>(
        [](const Params& p) {
            return n4m_pp_normalize_state_new(p.get_double("feature_min"),
                                              p.get_double("feature_max"));
        },
        n4m_pp_normalize_state_free, n4m_pp_normalize_state_fit, n4m_pp_normalize_apply,
        n4m_pp_normalize_invert, n4m_pp_normalize_state_save, n4m_pp_normalize_state_load,
        [](const Params& p) {  // the column range, as scikit-learn MinMaxScaler
            return p.get_double("feature_min") != -1.0 || p.get_double("feature_max") != 1.0;
        })), kColumnScaler);
}

std::unique_ptr<Adapter> make_tr_simple_scale(const MethodSpec&) {
    return with_traits(fitted(owned_state<n4m_pp_simple_scale_fit_state_t>(
        [](const Params&) { return n4m_pp_simple_scale_fit_state_new(); },
        n4m_pp_simple_scale_fit_state_free, n4m_pp_simple_scale_fit_state_fit,
        n4m_pp_simple_scale_fit_state_apply, n4m_pp_simple_scale_fit_state_invert,
        n4m_pp_simple_scale_fit_state_save, n4m_pp_simple_scale_fit_state_load, always)),
        kColumnScaler);
}

// ---- specialized -----------------------------------------------------------

namespace {

std::vector<std::int32_t> fck_sizes(const Params& p) {
    std::vector<std::int32_t> sizes{to_i32(p.get_int("kernel_size"))};
    for (auto k : p.get_ints("additional_kernel_sizes")) sizes.push_back(to_i32(k));
    return sizes;
}

const char* fck_refusal(const Params& p) {
    const auto sizes = fck_sizes(p);
    const bool centred = p.get_int("kernel") == N4M_FCK_GAUSSIAN;
    for (auto k : sizes) {
        if (k < 3) return "kernel_size and additional_kernel_sizes must be at least 3";
        if (centred && k % 2 == 0) return "kernel_size and additional_kernel_sizes must be odd with kernel='gaussian'";
    }
    const auto orders = p.get_doubles("alphas");
    const auto scales = p.get_doubles("sigmas");
    if (orders.empty() || scales.empty()) return "alphas and sigmas need at least one value";
    for (double scale : scales) if (!(scale > 0.0)) return "sigmas must be positive";
    if (!(p.get_double("sigma") > 0.0)) return "sigma must be positive";
    if (centred) return nullptr;
    std::vector<double> weights(static_cast<std::size_t>(*std::max_element(sizes.begin(), sizes.end())));
    for (double order : orders) {
        for (double scale : scales) {
            if (n4m_grunwald_letnikov_weights(order, scale, to_i32(static_cast<std::int64_t>(weights.size())),
                                              weights.data()) != 0) {
                return "a Grünwald-Letnikov weight is too large for a 64-bit number: "
                       "take a smaller order in alphas or a larger step in sigmas";
            }
        }
    }
    return nullptr;
}

}  // namespace

std::unique_ptr<Adapter> make_tr_fck_static(const MethodSpec&) {
    using H = n4m_pp_fck_static_state_t;
    auto kernel = width_only<H>(
        {[](H** h, const Params& p) {
             const auto orders = p.get_doubles("alphas");
             const auto scales = p.get_doubles("sigmas");
             const auto sigma = p.get_double("sigma");
             const auto sizes = fck_sizes(p);
             constexpr n4m_pad_mode_t modes[] = {N4M_PAD_NEAREST, N4M_PAD_REFLECT,
                 N4M_PAD_MIRROR, N4M_PAD_CONSTANT, N4M_PAD_WRAP};
             *h = n4m_pp_fck_static_bank(sizes.data(), to_i32(static_cast<std::int64_t>(sizes.size())), orders.data(),
                 to_i32(static_cast<std::int64_t>(orders.size())), scales.data(), to_i32(static_cast<std::int64_t>(scales.size())), sigma,
                 modes[p.get_int("mode")], static_cast<n4m_fck_family_t>(p.get_int("kernel")));
             return *h ? N4M_OK : N4M_ERR_OUT_OF_MEMORY;
         },
         {},
         [](const H* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
             return n4m_pp_fck_static_state_apply(h, static_cast<const double*>(x.data),
                 x.rows, x.cols, static_cast<double*>(out.data)) == 0 ? N4M_OK : N4M_ERR_INVALID_ARGUMENT;
         },
         n4m_pp_fck_static_state_free,
         [](const H* h, std::int64_t in, std::int64_t* out) {
             *out = n4m_pp_fck_static_state_n_kernels(h) * in;
             return N4M_OK;
         },
         {}, {}});
    kernel.refusal = fck_refusal;
    kernel.columns = [](H* h, const Params&, std::int64_t width, Columns& out) {
        out = exactly(n4m_pp_fck_static_state_n_kernels(h) * width);
        return N4M_OK;
    };
    return with_traits(fitted(std::move(kernel)), kAffine);
}

}  // namespace n4m::estimator
