// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Procedure runners (n4m_procedure_run): one-shot methods without reusable
// state. Splitters go through n4m_splitter_run fold by fold, the ABI 2.11
// augmentations through n4m_augmentation_run, the mixups through their
// kernels (one draw mixes X and y), and every other procedure through its own
// C function; the runners only map named parameters and normalized inputs
// onto those calls and pack a MethodResult. Augmenters whose kernels hold
// band positions or detector ranges take the axis in nanometres.

#include "core/augmentation/splines/spline_smoothing.h"
#include "core/utilities/q_residuals.h"
#include "core/dynamic_pls.hpp"
#include "core/aom_superblock.hpp"
#include "core/preprocessing/resampling/axis_unit_conversion.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/aom_calibration.hpp"
#include "core/augmentation/spectral/band_perturb.h"
#include "core/augmentation/noise/spike_noise.h"
#include "core/augmentation/noise/hetero_noise.h"
#include "core/augmentation/drift/path_length.h"
#include "core/augmentation/drift/linear_drift.h"
#include "core/augmentation/drift/poly_drift.h"
#include "core/augmentation/wavelength/local_warp.h"
#include "core/augmentation/wavelength/wavelength_shift.h"
#include "core/augmentation/wavelength/wavelength_stretch.h"
#include "core/augmentation/scattering/batch_effect.h"
#include "core/augmentation/scattering/scatter_sim_msc.h"
#include "core/augmentation/mixup/local_mixup.h"
#include "core/augmentation/mixup/mixup.h"
#include "core/augmentation/noise/multiplicative_noise.h"
#include "core/augmentation/noise/detector_noise.hpp"
#include "core/augmentation/noise/gaussian_noise.h"
#include "core/augmentation/random/random_x_op.h"
#include "core/classification_metrics.hpp"
#include "core/common/average_ranks.hpp"
#include "core/common/rng_pcg64.h"
#include "core/estimator/fit_draws.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/pls_diagnostics.hpp"
#include "core/pls_monitoring.hpp"
#include "core/utilities/nirs_metrics.h"
#include "core/splitters/kbins_stratified.h"
#include "core/splitters/split_splitter.h"
#include "core/splitters/kennard_stone.h"
#include "core/splitters/kmeans.h"
#include "core/splitters/spxy.h"
#include "core/splitters/spxy_g_fold.h"
#include "core/splitters/spxy_fold.h"
#include "core/splitters/binned_strat_group_kfold.h"
#include "core/common/pca_helper.h"
#include "core/utilities/transfer_choice.hpp"
#include "core/utilities/transfer_metrics.h"

namespace n4m::estimator {

namespace {

struct ConfigDeleter {
    void operator()(n4m_config_t* c) const noexcept { n4m_config_destroy(c); }
};
struct ModelDeleter {
    void operator()(n4m_model_t* m) const noexcept { n4m_model_destroy(m); }
};
struct RngDeleter {
    void operator()(n4m_rng_pcg64_state_t* r) const noexcept { n4m_rng_pcg64_destroy(r); }
};
struct SplitGuard {
    n4m_split_result_t result{};
    ~SplitGuard() { n4m_split_result_destroy(&result); }
};
using ConfigPtr = std::unique_ptr<n4m_config_t, ConfigDeleter>;
using ModelPtr = std::unique_ptr<n4m_model_t, ModelDeleter>;
using ResultPtr = std::unique_ptr<n4m_method_result_s>;

// The contiguous row-major F64 layout most C kernels require.
n4m_status_t row_major_f64(n4m_context_t* ctx, const n4m_matrix_view_t& v, const char* name,
                           std::vector<double>& storage, n4m_matrix_view_t& out) {
    if (v.dtype != N4M_DTYPE_F64) {
        set_error_named(ctx, "input must be F64", name);
        return N4M_ERR_DTYPE_MISMATCH;
    }
    out = contiguous_view(v, storage);
    return N4M_OK;
}

n4m_status_t failed(n4m_context_t* ctx, const Params& params, n4m_status_t st) {
    set_error_named(ctx, "procedure failed", params.spec().method_id);
    return st;
}

n4m_status_t finish(ResultPtr result, n4m_method_result_t** out) {
    *out = result.release();
    return N4M_OK;
}

template <typename Entry, std::size_t N>
const Entry& entry_for(const Entry (&table)[N], const Params& params) {
    for (const Entry& e : table) {
        if (std::strcmp(e.method_id, params.spec().method_id) == 0) return e;
    }
    throw std::logic_error("procedure runner has no entry for this method");
}

// Parameter value, or 0 when the method does not declare it.
std::int64_t int_or_zero(const Params& params, const char* name) {
    return param_index(params.spec(), name) >= 0 ? params.get_int(name) : 0;
}

n4m_status_t make_config(const Params& params, ConfigPtr& out) {
    n4m_config_t* raw = nullptr;
    const n4m_status_t st = n4m_config_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    return apply_config_params(params, raw);
}

// ---- Splitters ---------------------------------------------------------

struct SplitterEntry {
    const char* method_id;
    std::int32_t kind;
    bool uses_x;  // Y-only splitters split the rows of X without reading it
    bool folds;   // n_splits folds, otherwise one train/test split
};

constexpr SplitterEntry kSplitters[] = {
    {"splitters.kennard_stone", N4M_SPLITTER_KENNARD_STONE, true, false},
    {"splitters.spxy", N4M_SPLITTER_SPXY, true, false},
    {"splitters.spxy_fold", N4M_SPLITTER_SPXY_FOLD, true, true},
    {"splitters.spxy_g_fold", N4M_SPLITTER_SPXY_GROUP_FOLD, true, true},
    {"splitters.kmeans", N4M_SPLITTER_KMEANS, true, false},
    {"splitters.kbins_stratified", N4M_SPLITTER_KBINS_STRATIFIED, false, false},
    {"splitters.binned_strat_group_kfold", N4M_SPLITTER_BINNED_STRAT_GROUP_FOLD, false, true},
    {"splitters.systematic_circular", N4M_SPLITTER_SYSTEMATIC_CIRCULAR, false, false},
    {"splitters.split_splitter", N4M_SPLITTER_DATA_TWINNING, true, false},
};

// ---- Augmenters over n4m_augmentation_run --------------------------------

struct AugmentationEntry {
    const char* method_id;
    std::int32_t kind;
    const char* params[8];  // positional order of the dispatcher, then nullptr
};

constexpr AugmentationEntry kAugmentations[] = {
    {"augmentation.noise.multiplicative_noise", N4M_AUG_MULTIPLICATIVE_NOISE, {"sigma_gain"}},
    {"augmentation.noise.spike_noise", N4M_AUG_SPIKE_NOISE,
     {"n_spikes_min", "n_spikes_max", "amplitude_min", "amplitude_max"}},
    {"augmentation.noise.hetero_noise", N4M_AUG_HETERO_NOISE, {"noise_base", "noise_signal_dep"}},
    {"augmentation.drift.linear_drift", N4M_AUG_LINEAR_DRIFT,
     {"offset_min", "offset_max", "slope_min", "slope_max"}},
    {"augmentation.drift.path_length", N4M_AUG_PATH_LENGTH, {"path_length_std", "min_path_length"}},
    {"augmentation.spectral.band_perturb", N4M_AUG_BAND_PERTURB,
     {"n_bands", "bw_lo", "bw_hi", "gain_lo", "gain_hi", "offset_lo", "offset_hi"}},
    {"augmentation.spectral.band_mask", N4M_AUG_BAND_MASK,
     {"n_bands_lo", "n_bands_hi", "bw_lo", "bw_hi", "mode"}},
    {"augmentation.spectral.channel_dropout", N4M_AUG_CHANNEL_DROPOUT, {"dropout_prob", "mode"}},
    {"augmentation.spectral.gauss_jitter", N4M_AUG_GAUSS_JITTER,
     {"sigma_lo", "sigma_hi", "kernel_width"}},
    {"augmentation.spectral.unsharp_mask", N4M_AUG_UNSHARP_MASK,
     {"amount_lo", "amount_hi", "sigma", "kernel_width"}},
    {"augmentation.spectral.local_clip", N4M_AUG_LOCAL_CLIP, {"n_regions", "width_lo", "width_hi"}},
    {"augmentation.random.rotate_translate", N4M_AUG_ROTATE_TRANSLATE, {"p_range", "y_factor"}},
    {"augmentation.random.random_x_op", N4M_AUG_RANDOM_X_OP,
     {"op_kind", "operator_range_min", "operator_range_max"}},
    {"augmentation.scattering.scatter_sim_msc", N4M_AUG_SCATTER_SIM_MSC,
     {"a_low", "a_high", "b_low", "b_high"}},
    {"augmentation.scattering.dead_band", N4M_AUG_DEAD_BAND,
     {"n_bands", "width_low", "width_high", "noise_std", "probability", "variation_scope"}},
    {"augmentation.scattering.batch_effect", N4M_AUG_BATCH_EFFECT,
     {"offset_std", "slope_std", "gain_std", "variation_scope"}},
    {"augmentation.splines.spline_smoothing", N4M_AUG_SPLINE_SMOOTHING, {}},
    {"augmentation.splines.spline_x_perturbations", N4M_AUG_SPLINE_X_PERTURB,
     {"spline_degree", "perturbation_density", "perturbation_range_min",
      "perturbation_range_max"}},
    {"augmentation.splines.spline_y_perturbations", N4M_AUG_SPLINE_Y_PERTURB,
     {"spline_points", "perturbation_intensity"}},
    {"augmentation.splines.spline_x_simplification", N4M_AUG_SPLINE_X_SIMPLIFY,
     {"spline_points", "uniform"}},
    {"augmentation.splines.spline_curve_simplification", N4M_AUG_SPLINE_CURVE_SIMPLIFY,
     {"spline_points", "uniform"}},
};

// ---- Augmenters drawing through the draw facade ---------------------------
//
// These kernels take an n4m_draws (core/common/draws.h): the `draws` fit input
// when given, else numpy.random.default_rng(seed), the stream the
// n4m_augmentation_run path draws from (bit-identical outputs). To route
// another augmenter here, split its kernel into an n4m_aug_<name>_run(draws,
// ...) function, add a row, and declare `inputs: draws: optional` in its
// catalog estimator block.

using DrawAugmentKernel = n4m_status_t (*)(const Params&, n4m_draws*, const double*,
                                           std::int64_t, std::int64_t, double*);

struct DrawAugmenterEntry {
    const char* method_id;
    DrawAugmentKernel kernel;
};

constexpr DrawAugmenterEntry kDrawAugmenters[] = {
    {"augmentation.noise.gaussian_noise",
     [](const Params& p, n4m_draws* d, const double* X, std::int64_t rows, std::int64_t cols,
        double* out) {
         return n4m_aug_gaussian_noise_run(d, p.get_double("sigma"),
                   to_i32(p.get_int("variation_scope")), p.get_double("smoothing_kernel_width"), X, rows, cols, out);
     }},
    {"augmentation.noise.multiplicative_noise",
     [](const Params& p, n4m_draws* d, const double* X, std::int64_t rows, std::int64_t cols,
        double* out) {
         return n4m_aug_multiplicative_noise_run(d, p.get_double("sigma_gain"),
                   to_i32(p.get_int("variation_scope")), p.get_bool("per_wavelength"), X, rows, cols,
                                                 out);
     }},
};

const DrawAugmenterEntry* draw_augmenter(const Params& params) {
    for (const DrawAugmenterEntry& e : kDrawAugmenters) {
        if (std::strcmp(e.method_id, params.spec().method_id) == 0) return &e;
    }
    return nullptr;
}

// A named parameter as the dispatcher's positional double.
double positional(const Params& params, const char* name) {
    const std::int32_t i = param_index(params.spec(), name);
    if (i < 0) throw std::logic_error("augmentation parameter missing from the manifest");
    return params.spec().params[i].type == N4M_METHOD_PARAM_DOUBLE
               ? params.get_double(name)
               : static_cast<double>(params.get_int(name));
}

std::uint64_t seed_of(const Params& params) {
    return static_cast<std::uint64_t>(params.get_int("seed"));
}

using AugmentKernel = std::function<n4m_status_t(n4m_matrix_view_t, n4m_matrix_view_t)>;

// Runs an X -> X kernel on a row-major copy of the training rows and returns
// the augmented rows as "X".
n4m_status_t augment(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                     n4m_method_result_t** out, const AugmentKernel& kernel) {
    std::vector<double> x_rows;
    n4m_matrix_view_t X{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", x_rows, X);
    if (st != N4M_OK) return st;
    std::vector<double> values(static_cast<std::size_t>(X.rows * X.cols));
    n4m_matrix_view_t augmented{};
    st = n4m_matrix_view_init_rowmajor(&augmented, values.data(), X.rows, X.cols, N4M_DTYPE_F64);
    if (st == N4M_OK) st = kernel(X, augmented);
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("X", std::move(values), X.rows, X.cols);
    return finish(std::move(result), out);
}

// Seeded create / apply / destroy of one augmentation handle; the handle is
// destroyed before the RNG stream it borrows.
template <typename H, typename Create, typename Apply>
n4m_status_t seeded_apply(const Params& params, Create create, Apply apply, void (*destroy)(H*),
                          n4m_matrix_view_t X, n4m_matrix_view_t out) {
    n4m_rng_pcg64_state_t* raw_rng = nullptr;
    n4m_status_t st = n4m_rng_pcg64_create(seed_of(params), &raw_rng);
    if (st != N4M_OK) return st;
    const std::unique_ptr<n4m_rng_pcg64_state_t, RngDeleter> rng(raw_rng);
    H* raw = nullptr;
    st = create(&raw, rng.get());
    if (st != N4M_OK) return st;
    const std::unique_ptr<H, void (*)(H*)> handle(raw, destroy);
    return apply(handle.get(), X, out);
}

// The drift and wavelength augmenters draw their parameters from an interval
// (uniform) or, with distribution = normal, from a mean and a standard deviation.
bool normal_law(const Params& params) {
    return int_or_zero(params, "distribution") == 1;
}

// Seeded create / apply / free of one kernel state.
template <typename S, typename Create, typename Apply>
n4m_status_t seeded_state(const Params& params, Create create, Apply apply, void (*free_state)(S*)) {
    n4m_rng_pcg64 rng{};
    n4m_pcg64_engine_seed(&rng, seed_of(params));
    const std::unique_ptr<S, void (*)(S*)> state(create(&rng), free_state);
    return state ? apply(state.get()) : N4M_ERR_INVALID_ARGUMENT;
}

// The axis of the augmenters with nanometre constants: wavelengths in nm,
// finite and strictly increasing.
n4m_status_t nanometre_axis(n4m_context_t* ctx, const FitInputs& in) {
    for (std::int64_t j = 0; j < in.n_axis; ++j) {
        if (!std::isfinite(in.axis[j]) || (j > 0 && !(in.axis[j] > in.axis[j - 1]))) {
            set_error(ctx, "axis must hold finite, strictly increasing wavelengths in nm");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    return N4M_OK;
}

// The axis of the drifts, the batch effect, the shifts and the warps, which read
// it in any unit: finite, strictly increasing or strictly decreasing.
n4m_status_t ordered_axis(n4m_context_t* ctx, const FitInputs& in) {
    bool up = true, down = true;
    for (std::int64_t j = 0; j < in.n_axis; ++j) {
        up = up && std::isfinite(in.axis[j]) && (j == 0 || in.axis[j] > in.axis[j - 1]);
        down = down && std::isfinite(in.axis[j]) && (j == 0 || in.axis[j] < in.axis[j - 1]);
    }
    if (up || down) return N4M_OK;
    set_error(ctx, "axis must be finite and strictly increasing or strictly decreasing");
    return N4M_ERR_INVALID_ARGUMENT;
}

// The axis as the (1 x n) view the edge-artifact apply functions take.
n4m_status_t axis_view(const FitInputs& in, n4m_matrix_view_t& axis) {
    return n4m_matrix_view_init_rowmajor(&axis, const_cast<double*>(in.axis), 1, in.n_axis,
                                         N4M_DTYPE_F64);
}

using MixKernel = std::function<n4m_status_t(n4m_rng_pcg64*, const n4m_matrix_view_t&,
                                             const n4m_matrix_view_t&, double*, double*,
                                             std::int64_t*, double*)>;

// Runs a target-mixing kernel on row-major copies of the training rows and
// targets; returns the mixed rows as "X" and the mixed targets as "Y", both in
// the row order of the input.
n4m_status_t augment_with_targets(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                  n4m_method_result_t** out, const MixKernel& kernel) {
    std::vector<double> x_rows, y_rows;
    n4m_matrix_view_t X{}, Y{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", x_rows, X);
    if (st == N4M_OK) st = row_major_f64(ctx, *in.Y, "y", y_rows, Y);
    if (st != N4M_OK) return st;
    std::vector<double> x_mixed(static_cast<std::size_t>(X.rows * X.cols));
    std::vector<double> y_mixed(static_cast<std::size_t>(Y.rows * Y.cols));
    const bool lineage = params.get_bool("return_lineage");
    const auto lineage_rows = lineage ? static_cast<std::size_t>(X.rows) : 0;
    std::vector<std::int64_t> partners(lineage_rows);
    std::vector<double> weights(lineage_rows);
    n4m_rng_pcg64 rng{};
    n4m_pcg64_engine_seed(&rng, seed_of(params));
    st = kernel(&rng, X, Y, x_mixed.data(), y_mixed.data(),
                lineage ? partners.data() : nullptr, lineage ? weights.data() : nullptr);
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("X", std::move(x_mixed), X.rows, X.cols);
    result->set_double_matrix("Y", std::move(y_mixed), Y.rows, Y.cols);
    if (lineage) {
        result->set_int64_vector("partner_indices", std::move(partners));
        result->set_double_matrix("primary_weights", std::move(weights), X.rows, 1);
    }
    return finish(std::move(result), out);
}

const double* f64(const n4m_matrix_view_t& v) { return static_cast<const double*>(v.data); }

}  // namespace

n4m_status_t run_splitter(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                          n4m_method_result_t** out) {
    const SplitterEntry& e = entry_for(kSplitters, params);
    n4m_splitter_spec_t spec{};
    spec.kind = e.kind;
    spec.n_splits = to_i32(int_or_zero(params, "n_splits"));
    spec.y_metric = to_i32(int_or_zero(params, "y_metric"));
    spec.aggregation = to_i32(int_or_zero(params, "aggregation"));
    spec.n_bins = to_i32(int_or_zero(params, "n_bins"));
    spec.strategy = to_i32(int_or_zero(params, "strategy"));
    spec.shuffle = to_i32(int_or_zero(params, "shuffle"));
    spec.max_iter = to_i32(int_or_zero(params, "max_iter"));
    spec.test_size = param_index(params.spec(), "test_size") >= 0 ? params.get_double("test_size")
                                                                   : 0.0;
    spec.seed = static_cast<std::uint64_t>(int_or_zero(params, "seed"));

    std::vector<double> x_rows, y_rows;
    n4m_matrix_view_t X{}, Y{};
    n4m_status_t st = e.uses_x ? row_major_f64(ctx, *in.X, "X", x_rows, X) : N4M_OK;
    if (st == N4M_OK && in.Y != nullptr) st = row_major_f64(ctx, *in.Y, "y", y_rows, Y);
    if (st == N4M_OK && e.uses_x) st = check_finite(ctx, in.X, "X");
    const bool x_only = param_index(params.spec(), "y_metric") >= 0 && spec.y_metric == 0;
    if (st == N4M_OK && !x_only) st = check_finite(ctx, in.Y, "y");
    if (st != N4M_OK) return st;

    const bool counted_ks = e.kind == N4M_SPLITTER_KENNARD_STONE &&
                            params.raw(param_index(params.spec(), "n_train")).set;
    if (counted_ks && params.raw(param_index(params.spec(), "test_size")).set) {
        set_error(ctx, "n_train and explicit test_size are mutually exclusive");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    const double requested = param_index(params.spec(), "pca_components") < 0
                                 ? 0.0
                                 : e.kind == N4M_SPLITTER_KMEANS
                                       ? static_cast<double>(params.get_int("pca_components"))
                                       : params.get_double("pca_components");
    auto metric = to_i32(int_or_zero(params, "metric"));
    const bool whiten = metric == 5;
    if (metric == 3 && requested > 0) {
        set_error(ctx, "The correlation of principal component scores depends on their arbitrary signs. "
                       "Use pca_components=0 or another metric");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> scores;
    if (requested > 0 || whiten) {
        const auto limit = std::min(X.cols, X.rows - 1);
        if (limit < 1 || requested > static_cast<double>(limit) ||
            (requested >= 1 && requested != std::floor(requested))) {
            set_error(ctx, "pca_components must be a variance fraction or an available integer rank");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto k = requested < 1 ? limit : static_cast<std::int64_t>(requested);
        scores.resize(static_cast<std::size_t>(X.rows * k));
        n4m_pca_fit_t fit{};
        st = n4m_pca_fit(f64(X), X.rows, X.cols, k, 1, &fit);
        if (st == N4M_OK) st = n4m_pca_transform(&fit, f64(X), X.rows, scores.data());
        auto rank = k;
        if (st == N4M_OK && requested < 1) {
            // Discard the numerical null space before accumulating the target variance.
            const double tol = fit.explained_var[0] * std::numeric_limits<double>::epsilon() *
                               static_cast<double>(std::max(X.rows, X.cols));
            while (rank && fit.explained_var[rank - 1] <= tol) --rank;
            double total = 0;
            for (std::int64_t j = 0; j < rank; ++j) total += fit.explained_var[j];
            if (requested > 0) {
                double sum = 0;
                for (std::int64_t j = 0; j < rank; ++j) {
                    sum += fit.explained_var[j];
                    if (sum >= requested * total) {
                        rank = j + 1;
                        break;
                    }
                }
            }
        }
        if (st == N4M_OK && whiten) {
            const double tol = fit.explained_var[0] * std::numeric_limits<double>::epsilon() *
                               static_cast<double>(std::max(X.rows, X.cols));
            while (rank && fit.explained_var[rank - 1] <= tol) --rank;
            metric = 0;
            // The scaled scores of n - 1 components place every row at the same distance.
            if (rank > 1 && rank >= X.rows - 1) {
                n4m_pca_fit_free(&fit);
                set_error(ctx, "All Mahalanobis distances are equal with n - 1 components. "
                               "Keep fewer with pca_components");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        if (st == N4M_OK && (rank != k || whiten)) {
            for (std::int64_t i = 0; i < X.rows; ++i) {
                for (std::int64_t j = 0; j < rank; ++j) {
                    scores[static_cast<std::size_t>(i * rank + j)] =
                        scores[static_cast<std::size_t>(i * k + j)] /
                        (whiten ? std::sqrt(fit.explained_var[j]) : 1.0);
                }
            }
        }
        n4m_pca_fit_free(&fit);
        if (st != N4M_OK) return failed(ctx, params, st);
        if (!rank) {
            set_error(ctx, "no nonzero principal variance for distance calculation");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = n4m_matrix_view_init_rowmajor(&X, scores.data(), X.rows, rank, N4M_DTYPE_F64);
        if (st != N4M_OK) return st;
    }

    const bool holdout = e.kind == N4M_SPLITTER_SPXY_GROUP_FOLD && spec.test_size > 0;
    const std::int32_t n_folds = e.folds && !holdout ? spec.n_splits : 1;
    std::vector<std::int32_t> assignments;
    if (e.kind == N4M_SPLITTER_SPXY_FOLD || e.kind == N4M_SPLITTER_SPXY_GROUP_FOLD) {
        if (spec.y_metric && (!in.Y || Y.rows != X.rows)) return N4M_ERR_SHAPE_MISMATCH;
        assignments.resize(static_cast<std::size_t>(X.rows));
        if (e.kind == N4M_SPLITTER_SPXY_GROUP_FOLD) {
            if (in.n_groups != X.rows) return N4M_ERR_SHAPE_MISMATCH;
            const n4m_split_spxy_g_fold_state_t state{
                holdout ? 2 : spec.n_splits, spec.y_metric, spec.aggregation, spec.test_size, metric};
            st = n4m_split_spxy_g_fold_assign(&state, f64(X), X.rows, X.cols, f64(Y), Y.cols,
                                               in.groups, assignments.data());
        } else {
            const n4m_split_spxy_fold_state_t state{spec.n_splits, spec.y_metric, metric};
            st = n4m_split_spxy_fold_assign(&state, f64(X), X.rows, X.cols, f64(Y), Y.cols,
                                            assignments.data());
        }
    } else if (e.kind == N4M_SPLITTER_BINNED_STRAT_GROUP_FOLD) {
        if (Y.cols != 1 || in.n_groups != Y.rows) return N4M_ERR_SHAPE_MISMATCH;
        if (spec.n_bins < 2) return N4M_ERR_INVALID_ARGUMENT;
        assignments.resize(static_cast<std::size_t>(Y.rows));
        const n4m_split_bsgk_state_t state{spec.n_splits, spec.n_bins, spec.strategy,
                                          spec.shuffle, spec.seed};
        st = n4m_split_bsgk_assign(&state, f64(Y), Y.rows, in.groups, assignments.data());
    }
    if (st != N4M_OK) return failed(ctx, params, st);
    std::vector<std::int64_t> train, test, train_offsets{0}, test_offsets{0};
    for (std::int32_t fold = 0; fold < n_folds; ++fold) {
        SplitGuard split;
        if (counted_ks) {
            st = n4m_split_ks_apply_count(static_cast<const double*>(X.data), X.rows, X.cols,
                                          params.get_int("n_train"), metric, &split.result);
        } else if (!assignments.empty()) {
            st = n4m_split_spxy_fold_extract(assignments.data(),
                    static_cast<std::int64_t>(assignments.size()), fold, &split.result);
        } else if (e.kind == N4M_SPLITTER_KMEANS) {
            const n4m_split_kmeans_state_t state{spec.test_size, spec.seed, spec.max_iter, metric};
            st = n4m_split_kmeans_apply(&state, f64(X), X.rows, X.cols, &split.result);
        } else if (e.kind == N4M_SPLITTER_KENNARD_STONE) {
            const n4m_split_ks_state_t state{spec.test_size, metric};
            st = n4m_split_ks_apply(&state, f64(X), X.rows, X.cols, &split.result);
        } else if (e.kind == N4M_SPLITTER_SPXY) {
            if (Y.rows != X.rows) return N4M_ERR_SHAPE_MISMATCH;
            const n4m_split_spxy_state_t state{spec.test_size, metric};
            st = n4m_split_spxy_apply(&state, f64(X), X.rows, X.cols, f64(Y), Y.cols, &split.result);
        } else if (e.kind == N4M_SPLITTER_KBINS_STRATIFIED && !in.draw_lengths) {
            if (Y.cols != 1 || spec.n_bins < 2) return N4M_ERR_INVALID_ARGUMENT;
            const n4m_split_kbins_state_t state{spec.test_size, spec.seed, spec.n_bins, spec.strategy};
            st = n4m_split_kbins_apply(&state, f64(Y), Y.rows, &split.result);
        } else if (in.draw_lengths != nullptr) {
            auto draws = fit_draws(in, core::DrawSource(spec.seed));
            st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
                if (e.kind == N4M_SPLITTER_KBINS_STRATIFIED) {
                    if (Y.cols != 1) return N4M_ERR_SHAPE_MISMATCH;
                    const n4m_split_kbins_state_t state{
                        spec.test_size, spec.seed, spec.n_bins, spec.strategy};
                    return n4m_split_kbins_run(&state, f64(Y), Y.rows, source.c(), &split.result);
                }
                const n4m_split_splt_state_t state{spec.test_size, spec.seed};
                return n4m_split_splt_run(&state, f64(X), X.rows, X.cols, source.c(),
                                          &split.result);
            });
            if (st != N4M_OK) return st;
        } else {
            st = n4m_splitter_run(&spec, e.uses_x ? &X : nullptr, in.Y != nullptr ? &Y : nullptr,
                                  in.groups, in.n_groups, fold, &split.result);
        }
        if (st != N4M_OK) return failed(ctx, params, st);
        const n4m_split_result_t& r = split.result;
        train.insert(train.end(), r.train_idx, r.train_idx + r.n_train);
        test.insert(test.end(), r.test_idx, r.test_idx + r.n_test);
        train_offsets.push_back(static_cast<std::int64_t>(train.size()));
        test_offsets.push_back(static_cast<std::int64_t>(test.size()));
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_int64_vector(kFoldTrain, std::move(train));
    result->set_int64_vector(kFoldTest, std::move(test));
    result->set_int64_vector(kFoldTrainOffsets, std::move(train_offsets));
    result->set_int64_vector(kFoldTestOffsets, std::move(test_offsets));
    return finish(std::move(result), out);
}

n4m_status_t run_augmentation_dispatch(n4m_context_t* ctx, const Params& params,
                                       const FitInputs& in, n4m_method_result_t** out) {
    if (const DrawAugmenterEntry* d = draw_augmenter(params)) {
        std::vector<double> x_rows;
        n4m_matrix_view_t X{};
        n4m_status_t st = row_major_f64(ctx, *in.X, "X", x_rows, X);
        if (st != N4M_OK) return st;
        std::vector<double> values(static_cast<std::size_t>(X.rows * X.cols));
        core::DrawSource draws = fit_draws(in, core::DrawSource::pcg64(seed_of(params)));
        st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
            return d->kernel(params, source.c(), f64(X), X.rows, X.cols, values.data());
        });
        if (st != N4M_OK) return st;
        auto result = std::make_unique<n4m_method_result_s>();
        result->set_double_matrix("X", std::move(values), X.rows, X.cols);
        return finish(std::move(result), out);
    }
    const AugmentationEntry& e = entry_for(kAugmentations, params);
    if (in.axis && (in.n_axis != in.X->cols || ordered_axis(ctx, in) != N4M_OK))
        return N4M_ERR_INVALID_ARGUMENT;
    if (e.kind == N4M_AUG_SPLINE_SMOOTHING && params.get_int("knot_workspace")) {
        return augment(ctx, params, in, out, [](n4m_matrix_view_t x, n4m_matrix_view_t o) {
            return n4m_aug_spline_smooth_fit(f64(x), x.rows, x.cols, static_cast<double*>(o.data), 1);
        });
    }
    if (e.kind == N4M_AUG_RANDOM_X_OP && params.get_int("arithmetic") == 1) {
        return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
            return seeded_apply<n4m_aug_random_x_op_handle_t>(
                params,
                [&](n4m_aug_random_x_op_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                    const auto status = n4m_augmentation_random_x_op_create(
                        h, rng, to_i32(params.get_int("op_kind")),
                        params.get_double("operator_range_min"),
                        params.get_double("operator_range_max"));
                    if (status == N4M_OK) random_x_op_configure_float32(*h);
                    return status;
                },
                n4m_augmentation_random_x_op_apply, n4m_augmentation_random_x_op_destroy, X, o);
        });
    }
    std::vector<double> values;
    for (const char* name : e.params) {
        if (name == nullptr) break;
        values.push_back(positional(params, name));
    }
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        if (e.kind == N4M_AUG_SCATTER_SIM_MSC) {
            const auto reference = params.get_doubles("reference");
            if (!reference.empty()) {
                if (static_cast<std::int64_t>(reference.size()) != X.cols)
                    return N4M_ERR_SHAPE_MISMATCH;
                n4m_rng_pcg64 rng{};
                n4m_pcg64_engine_seed(&rng, seed_of(params));
                auto* state = n4m_aug_scatter_sim_state_new(values[0], values[1], values[2], values[3]);
                if (!state) return N4M_ERR_INVALID_ARGUMENT;
                const auto status = n4m_aug_scatter_sim_apply_reference(state, &rng, f64(X),
                    X.rows, X.cols, reference.data(), static_cast<double*>(o.data));
                n4m_aug_scatter_sim_state_free(state);
                return status;
            }
        }
        if (!in.axis && !normal_law(params) && (e.kind == N4M_AUG_BATCH_EFFECT ||
                         int_or_zero(params, "variation_scope") == 0 ||
                         e.kind == N4M_AUG_DEAD_BAND)) {
            return n4m_augmentation_run(e.kind, values.data(),
                static_cast<std::int32_t>(values.size()), seed_of(params), X, o);
        }
        n4m_rng_pcg64 rng{};
        n4m_pcg64_engine_seed(&rng, seed_of(params));
        auto* output = static_cast<double*>(o.data);
        if (e.kind == N4M_AUG_BAND_PERTURB && params.get_int("variation_scope")) {
            auto* state = n4m_aug_band_perturb_state_new(&rng, to_i32(params.get_int("n_bands")), to_i32(params.get_int("bw_lo")), to_i32(params.get_int("bw_hi")), values[3], values[4], values[5], values[6]);
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            const auto status = n4m_aug_band_perturb_state_apply(state, 1, f64(X), X.rows, X.cols, output);
            n4m_aug_band_perturb_state_free(state);
            return status;
        }
        if (e.kind == N4M_AUG_SPIKE_NOISE && params.get_int("variation_scope")) {
            auto* state = n4m_aug_spike_noise_state_new(&rng, to_i32(params.get_int("n_spikes_min")), to_i32(params.get_int("n_spikes_max")), values[2], values[3]);
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            const auto status = n4m_aug_spike_noise_state_apply(state, 1, f64(X), X.rows, X.cols, output);
            n4m_aug_spike_noise_state_free(state);
            return status;
        }
        if (e.kind == N4M_AUG_HETERO_NOISE && params.get_int("variation_scope")) {
            auto* state = n4m_aug_hetero_noise_state_new(&rng, values[0], values[1]);
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            const auto status = n4m_aug_hetero_noise_state_apply(state, 1, f64(X), X.rows, X.cols, output);
            n4m_aug_hetero_noise_state_free(state);
            return status;
        }
        if (e.kind == N4M_AUG_PATH_LENGTH && params.get_int("variation_scope")) {
            auto* state = n4m_aug_path_length_state_new(&rng, values[0], values[1]);
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            const auto status = n4m_aug_path_length_state_apply(state, 1, f64(X), X.rows, X.cols, output);
            n4m_aug_path_length_state_free(state);
            return status;
        }
        if (e.kind == N4M_AUG_LINEAR_DRIFT && (in.axis || normal_law(params))) {
            if (normal_law(params))
                values = {params.get_double("offset_mean"), params.get_double("offset_std"),
                          params.get_double("slope_mean"), params.get_double("slope_std")};
            auto* state = n4m_aug_linear_drift_state_new(&rng, values[0], values[1], values[2], values[3], normal_law(params));
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            const auto status = n4m_aug_linear_drift_state_apply(state, in.axis, f64(X), X.rows, X.cols, output);
            n4m_aug_linear_drift_state_free(state);
            return status;
        }
        if (e.kind == N4M_AUG_BATCH_EFFECT && in.axis) {
            auto* state = n4m_aug_batch_effect_state_new(values[0], values[1], values[2], to_i32(params.get_int("variation_scope")));
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            const auto status = n4m_aug_batch_effect_apply_impl(state, &rng, f64(X), X.rows, X.cols, in.axis, output);
            n4m_aug_batch_effect_state_free(state);
            return status;
        }
        return n4m_augmentation_run(e.kind, values.data(), static_cast<std::int32_t>(values.size()),
                                    seed_of(params), X, o);
    });
}

n4m_status_t run_aug_detector_noise(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                    n4m_method_result_t** out) {
    const core::DetectorNoise detector{params.get_int("signal") == 0,
                                       params.get_double("reference_electrons"),
                                       params.get_double("dark_electrons"),
                                       params.get_bool("shot_noise"),
                                       params.get_double("read_noise"),
                                       params.get_double("flicker_noise"),
                                       params.get_double("flicker_exponent"),
                                       params.get_double("full_well"),
                                       params.get_int("adc_bits")};
    std::vector<double> x_rows;
    n4m_matrix_view_t X{};
    const n4m_status_t st = row_major_f64(ctx, *in.X, "X", x_rows, X);
    if (st != N4M_OK) return st;
    std::vector<double> values(static_cast<std::size_t>(X.rows * X.cols));
    n4m_rng_pcg64 rng{};
    n4m_pcg64_engine_seed(&rng, seed_of(params));
    if (const char* error =
            core::detector_noise(detector, &rng, f64(X), X.rows, X.cols, values.data())) {
        set_error(ctx, error);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("X", std::move(values), X.rows, X.cols);
    return finish(std::move(result), out);
}

n4m_status_t run_aug_poly_drift(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                n4m_method_result_t** out) {
    const bool normal = normal_law(params);
    std::vector<double> lo = params.get_doubles(normal ? "coeff_mean" : "coeff_min");
    const std::vector<double> hi = params.get_doubles(normal ? "coeff_std" : "coeff_max");
    if (normal && lo.empty()) lo.assign(hi.size(), 0.0);
    if (lo.empty() || lo.size() != hi.size()) {
        set_error(ctx, normal ? "coeff_std must be non-empty, and coeff_mean empty or of equal length"
                              : "coeff_min and coeff_max must be non-empty and of equal length");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::int32_t degree = to_i32(static_cast<std::int64_t>(lo.size()) - 1);
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        if (in.axis && (in.n_axis != X.cols || ordered_axis(ctx, in) != N4M_OK))
            return N4M_ERR_INVALID_ARGUMENT;
        return seeded_state<n4m_aug_poly_drift_state_t>(
            params,
            [&](n4m_rng_pcg64* rng) {
                return n4m_aug_poly_drift_state_new(rng, degree, lo.data(), hi.data(), normal);
            },
            [&](n4m_aug_poly_drift_state_t* state) {
                return n4m_aug_poly_drift_state_apply(state, in.axis, f64(X), X.rows, X.cols,
                                                      static_cast<double*>(o.data));
            },
            n4m_aug_poly_drift_state_free);
    });
}

n4m_status_t run_aug_wavelength_shift(n4m_context_t* ctx, const Params& params,
                                      const FitInputs& in, n4m_method_result_t** out) {
    if (ordered_axis(ctx, in) != N4M_OK) return N4M_ERR_INVALID_ARGUMENT;
    const bool normal = normal_law(params);
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_state<n4m_aug_wavelength_shift_state_t>(
            params,
            [&](n4m_rng_pcg64* rng) {
                return n4m_aug_wavelength_shift_state_new(
                    rng, params.get_double(normal ? "shift_mean" : "shift_lo"),
                    params.get_double(normal ? "shift_std" : "shift_hi"), in.axis, in.n_axis,
                    normal);
            },
            [&](n4m_aug_wavelength_shift_state_t* state) {
                return n4m_aug_wavelength_shift_state_apply(state, f64(X), X.rows, X.cols,
                                                            static_cast<double*>(o.data));
            },
            n4m_aug_wavelength_shift_state_free);
    });
}

n4m_status_t run_aug_wavelength_stretch(n4m_context_t* ctx, const Params& params,
                                        const FitInputs& in, n4m_method_result_t** out) {
    if (ordered_axis(ctx, in) != N4M_OK) return N4M_ERR_INVALID_ARGUMENT;
    const bool normal = normal_law(params);
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_state<n4m_aug_wavelength_stretch_state_t>(
            params,
            [&](n4m_rng_pcg64* rng) {
                return n4m_aug_wavelength_stretch_state_new(
                    rng, params.get_double(normal ? "stretch_mean" : "stretch_lo"),
                    params.get_double(normal ? "stretch_std" : "stretch_hi"), in.axis, in.n_axis,
                    normal);
            },
            [&](n4m_aug_wavelength_stretch_state_t* state) {
                return n4m_aug_wavelength_stretch_state_apply(state, f64(X), X.rows, X.cols,
                                                              static_cast<double*>(o.data));
            },
            n4m_aug_wavelength_stretch_state_free);
    });
}

n4m_status_t run_aug_local_warp(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                n4m_method_result_t** out) {
    if (ordered_axis(ctx, in) != N4M_OK) return N4M_ERR_INVALID_ARGUMENT;
    const bool normal = normal_law(params);
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_state<n4m_aug_local_warp_state_t>(
            params,
            [&](n4m_rng_pcg64* rng) {
                return n4m_aug_local_warp_state_new(
                    rng, to_i32(params.get_int("n_control_points")),
                    params.get_double(normal ? "shift_std" : "max_shift"), in.axis, in.n_axis,
                    normal);
            },
            [&](n4m_aug_local_warp_state_t* state) {
                return n4m_aug_local_warp_state_apply(state, f64(X), X.rows, X.cols,
                                                      static_cast<double*>(o.data));
            },
            n4m_aug_local_warp_state_free);
    });
}

n4m_status_t run_aug_magnitude_warp(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                    n4m_method_result_t** out) {
    if (ordered_axis(ctx, in) != N4M_OK) return N4M_ERR_INVALID_ARGUMENT;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_magnitude_warp_handle_t>(
            params,
            [&](n4m_aug_magnitude_warp_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_magnitude_warp_create(
                    h, rng, to_i32(params.get_int("n_control_points")),
                    params.get_double("gain_lo"), params.get_double("gain_hi"), in.axis,
                    in.n_axis);
            },
            n4m_augmentation_magnitude_warp_apply, n4m_augmentation_magnitude_warp_destroy, X, o);
    });
}

n4m_status_t run_aug_emsc_distort(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                  n4m_method_result_t** out) {
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_emsc_distort_handle_t>(
            params,
            [&](n4m_aug_emsc_distort_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_emsc_distort_create(
                    h, rng, params.get_double("mult_low"), params.get_double("mult_high"),
                    params.get_double("add_low"), params.get_double("add_high"),
                    to_i32(params.get_int("polynomial_order")),
                    params.get_double("polynomial_strength"), params.get_double("correlation"),
                    in.axis, in.n_axis);
            },
            n4m_augmentation_emsc_distort_apply, n4m_augmentation_emsc_distort_destroy, X, o);
    });
}

n4m_status_t run_aug_edge_curvature(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                    n4m_method_result_t** out) {
    n4m_matrix_view_t axis{};
    const n4m_status_t st = axis_view(in, axis);
    if (st != N4M_OK) return st;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_edge_curve_handle_t>(
            params,
            [&](n4m_aug_edge_curve_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_edge_curvature_create(
                    h, rng, params.get_double("curvature_strength"),
                    to_i32(params.get_int("curvature_type")), params.get_double("asymmetry"),
                    params.get_double("edge_focus"));
            },
            [&](const n4m_aug_edge_curve_handle_t* h, n4m_matrix_view_t x, n4m_matrix_view_t y) {
                return n4m_augmentation_edge_curvature_apply(h, x, axis, y);
            },
            n4m_augmentation_edge_curvature_destroy, X, o);
    });
}

n4m_status_t run_aug_instrument_broaden(n4m_context_t* ctx, const Params& params,
                                        const FitInputs& in, n4m_method_result_t** out) {
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_instrument_broaden_handle_t>(
            params,
            [&](n4m_aug_instrument_broaden_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_instrument_broaden_create(
                    h, rng, params.get_double("fwhm"), params.get_bool("use_fwhm_range") ? 1 : 0,
                    params.get_double("fwhm_low"), params.get_double("fwhm_high"),
                    to_i32(params.get_int("variation_scope")), in.axis, in.n_axis);
            },
            n4m_augmentation_instrument_broaden_apply, n4m_augmentation_instrument_broaden_destroy,
            X, o);
    });
}

n4m_status_t run_aug_truncated_peak(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                    n4m_method_result_t** out) {
    n4m_matrix_view_t axis{};
    const n4m_status_t st = axis_view(in, axis);
    if (st != N4M_OK) return st;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_truncated_peak_handle_t>(
            params,
            [&](n4m_aug_truncated_peak_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_truncated_peak_create(
                    h, rng, params.get_double("peak_probability"),
                    params.get_double("amplitude_min"), params.get_double("amplitude_max"),
                    params.get_double("width_min"), params.get_double("width_max"),
                    params.get_bool("left_edge") ? 1 : 0, params.get_bool("right_edge") ? 1 : 0);
            },
            [&](const n4m_aug_truncated_peak_handle_t* h, n4m_matrix_view_t x,
                n4m_matrix_view_t y) { return n4m_augmentation_truncated_peak_apply(h, x, axis, y); },
            n4m_augmentation_truncated_peak_destroy, X, o);
    });
}

n4m_status_t run_aug_mixup(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                           n4m_method_result_t** out) {
    return augment_with_targets(
        ctx, params, in, out,
        [&](n4m_rng_pcg64* rng, const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
            double* x_mixed, double* y_mixed, std::int64_t* partner, double* weight) {
            core::DrawSource draws = fit_draws(in, core::DrawSource::pcg64(seed_of(params)));
            if (!draws.external()) n4m_draws_init_pcg64_borrowed(draws.c(), rng);
            return with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
                return n4m_aug_mixup_run(source.c(), rng, params.get_double("alpha"),
                                         params.get_bool("per_batch"), f64(X), X.rows, X.cols,
                                         f64(Y), Y.cols, x_mixed, y_mixed, partner, weight);
            });
        });
}

n4m_status_t run_aug_local_mixup(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                 n4m_method_result_t** out) {
    const n4m_status_t st = check_finite(ctx, in.X, "X");  // the distances between rows
    if (st != N4M_OK) return st;
    return augment_with_targets(
        ctx, params, in, out,
        [&](n4m_rng_pcg64* rng, const n4m_matrix_view_t& X, const n4m_matrix_view_t& Y,
            double* x_mixed, double* y_mixed, std::int64_t* partner, double* weight) {
            const std::unique_ptr<n4m_aug_local_mixup_state_t,
                                  void (*)(n4m_aug_local_mixup_state_t*)>
                state(n4m_aug_local_mixup_state_new(params.get_double("alpha"),
                                                    to_i32(params.get_int("k_neighbors"))),
                      n4m_aug_local_mixup_state_free);
            if (!state) return N4M_ERR_INVALID_ARGUMENT;
            return n4m_aug_local_mixup_apply_impl(state.get(), rng, f64(X), X.rows, X.cols,
                                                  f64(Y), Y.cols, x_mixed, y_mixed, partner, weight);
        });
}

n4m_status_t run_aug_temperature(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                 n4m_method_result_t** out) {
    const n4m_status_t st = nanometre_axis(ctx, in);
    if (st != N4M_OK) return st;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_temperature_handle_t>(
            params,
            [&](n4m_aug_temperature_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_temperature_create(
                    h, rng, params.get_double("temperature_delta"),
                    params.get_bool("use_temp_range") ? 1 : 0, params.get_double("temp_low"),
                    params.get_double("temp_high"), params.get_bool("enable_shift") ? 1 : 0,
                    params.get_bool("enable_intensity") ? 1 : 0,
                    params.get_bool("enable_broadening") ? 1 : 0,
                    params.get_bool("region_specific") ? 1 : 0, in.axis, in.n_axis);
            },
            n4m_augmentation_temperature_apply, n4m_augmentation_temperature_destroy, X, o);
    });
}

n4m_status_t run_aug_moisture(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                              n4m_method_result_t** out) {
    const n4m_status_t st = nanometre_axis(ctx, in);
    if (st != N4M_OK) return st;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_moisture_handle_t>(
            params,
            [&](n4m_aug_moisture_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_moisture_create(
                    h, rng, params.get_double("water_activity_delta"),
                    params.get_bool("use_aw_range") ? 1 : 0, params.get_double("aw_low"),
                    params.get_double("aw_high"), params.get_double("reference_water_activity"),
                    params.get_double("free_water_fraction"),
                    params.get_double("bound_water_shift"), params.get_double("moisture_content"),
                    params.get_bool("enable_shift") ? 1 : 0,
                    params.get_bool("enable_intensity") ? 1 : 0, in.axis, in.n_axis);
            },
            n4m_augmentation_moisture_apply, n4m_augmentation_moisture_destroy, X, o);
    });
}

n4m_status_t run_aug_particle_size(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                   n4m_method_result_t** out) {
    const n4m_status_t st = nanometre_axis(ctx, in);
    if (st != N4M_OK) return st;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_particle_size_handle_t>(
            params,
            [&](n4m_aug_particle_size_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_particle_size_create(
                    h, rng, params.get_double("mean_size_um"),
                    params.get_double("size_variation_um"),
                    params.get_bool("use_size_range") ? 1 : 0,
                    params.get_double("size_range_low_um"),
                    params.get_double("size_range_high_um"),
                    params.get_double("reference_size_um"),
                    params.get_double("wavelength_exponent"),
                    params.get_double("size_effect_strength"),
                    params.get_bool("include_path_length") ? 1 : 0,
                    params.get_double("path_length_sensitivity"), in.axis, in.n_axis);
            },
            n4m_augmentation_particle_size_apply, n4m_augmentation_particle_size_destroy, X, o);
    });
}

n4m_status_t run_aug_detector_rolloff(n4m_context_t* ctx, const Params& params,
                                      const FitInputs& in, n4m_method_result_t** out) {
    n4m_matrix_view_t axis{};
    n4m_status_t st = nanometre_axis(ctx, in);
    if (st == N4M_OK) st = axis_view(in, axis);
    if (st != N4M_OK) return st;
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_detector_rolloff_handle_t>(
            params,
            [&](n4m_aug_detector_rolloff_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_detector_rolloff_create(
                    h, rng, to_i32(params.get_int("detector_model")),
                    params.get_double("effect_strength"), params.get_double("noise_amplification"),
                    params.get_bool("include_baseline_distortion") ? 1 : 0);
            },
            [&](const n4m_aug_detector_rolloff_handle_t* h, n4m_matrix_view_t x,
                n4m_matrix_view_t y) { return n4m_augmentation_detector_rolloff_apply(h, x, axis, y); },
            n4m_augmentation_detector_rolloff_destroy, X, o);
    });
}

n4m_status_t run_aug_stray_light(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                 n4m_method_result_t** out) {
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_stray_light_handle_t>(
            params,
            [&](n4m_aug_stray_light_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_stray_light_create(
                    h, rng, params.get_double("stray_light_fraction"),
                    params.get_double("edge_enhancement"), params.get_double("edge_width"),
                    params.get_bool("include_peak_truncation") ? 1 : 0);
            },
            [](const n4m_aug_stray_light_handle_t* h, n4m_matrix_view_t x,
               n4m_matrix_view_t y_out) {
                // The released entry point takes a wavelength view it only
                // checks for width; the profile uses the channel count.
                std::vector<double> channels(static_cast<std::size_t>(x.cols));
                for (std::size_t j = 0; j < channels.size(); ++j) channels[j] = static_cast<double>(j);
                n4m_matrix_view_t wl{};
                const n4m_status_t st = n4m_matrix_view_init_rowmajor(
                    &wl, channels.data(), 1, x.cols, N4M_DTYPE_F64);
                return st != N4M_OK ? st : n4m_augmentation_stray_light_apply(h, x, wl, y_out);
            },
            n4m_augmentation_stray_light_destroy, X, o);
    });
}

n4m_status_t run_aug_edge_artifacts(n4m_context_t* ctx, const Params& params,
                                    const FitInputs& in, n4m_method_result_t** out) {
    n4m_matrix_view_t axis{};
    n4m_status_t st = nanometre_axis(ctx, in);
    if (st == N4M_OK) st = axis_view(in, axis);
    if (st != N4M_OK) return st;
    const std::int32_t flags =
        (params.get_bool("detector_roll_off") ? N4M_AUG_EDGE_ARTIFACTS_DETECTOR_ROLL_OFF : 0) |
        (params.get_bool("stray_light") ? N4M_AUG_EDGE_ARTIFACTS_STRAY_LIGHT : 0) |
        (params.get_bool("edge_curvature") ? N4M_AUG_EDGE_ARTIFACTS_EDGE_CURVATURE : 0) |
        (params.get_bool("truncated_peaks") ? N4M_AUG_EDGE_ARTIFACTS_TRUNCATED_PEAKS : 0);
    return augment(ctx, params, in, out, [&](n4m_matrix_view_t X, n4m_matrix_view_t o) {
        return seeded_apply<n4m_aug_edge_artifacts_handle_t>(
            params,
            [&](n4m_aug_edge_artifacts_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_edge_artifacts_create(
                    h, rng, flags, params.get_double("overall_strength"),
                    to_i32(params.get_int("detector_model")));
            },
            [&](const n4m_aug_edge_artifacts_handle_t* h, n4m_matrix_view_t x,
                n4m_matrix_view_t y) { return n4m_augmentation_edge_artifacts_apply(h, x, axis, y); },
            n4m_augmentation_edge_artifacts_destroy, X, o);
    });
}

// ---- Generic procedures -------------------------------------------------

// Probabilities are checked once by Params::set_doubles using catalog bounds.
// X may contain missing/nonfinite values; only finite observations contribute.
n4m_status_t run_finite_column_quantiles(n4m_context_t* ctx, const Params& params,
                                        const FitInputs& in, n4m_method_result_t** out) {
    const auto probabilities = params.get_doubles("probabilities");
    if (probabilities.empty()) {
        set_error(ctx, "probabilities must be non-empty");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto& X = *in.X;
    if (X.dtype != N4M_DTYPE_F64) {
        set_error(ctx, "X must be F64");
        return N4M_ERR_DTYPE_MISMATCH;
    }
    const auto cols = static_cast<std::size_t>(X.cols);
    std::vector<double> quantiles;
    if (probabilities.size() > quantiles.max_size() / cols) {
        set_error(ctx, "quantile output shape exceeds addressable storage");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    quantiles.assign(probabilities.size() * cols, std::numeric_limits<double>::quiet_NaN());
    std::vector<std::int64_t> counts(cols, 0);
    std::vector<double> finite;
    finite.reserve(static_cast<std::size_t>(X.rows));
    // For a few ordered quantiles, partition only the remaining upper tail.
    const bool select = probabilities.size() <= 4 && X.rows >= 64 &&
                        std::is_sorted(probabilities.begin(), probabilities.end());
    const auto* data = static_cast<const double*>(X.data);
    for (std::int64_t col = 0; col < X.cols; ++col) {
        finite.clear();
        for (std::int64_t row = 0; row < X.rows; ++row) {
            const double value = data[row * X.row_stride + col * X.col_stride];
            if (std::isfinite(value)) finite.push_back(value);
        }
        counts[static_cast<std::size_t>(col)] = static_cast<std::int64_t>(finite.size());
        if (finite.empty()) continue;
        if (!select) std::sort(finite.begin(), finite.end());
        auto first = finite.begin();
        for (std::size_t q = 0; q < probabilities.size(); ++q) {
            const double h = static_cast<double>(finite.size() - 1) * probabilities[q];
            const auto lo = static_cast<std::size_t>(std::floor(h));
            const double fraction = h - static_cast<double>(lo);
            if (select) {
                const auto pivot = finite.begin() + static_cast<std::ptrdiff_t>(lo);
                std::nth_element(first, pivot, finite.end());
                first = pivot;  // repeated probabilities may need the same rank
            }
            double value = finite[lo];
            if (fraction != 0.0 && lo + 1 < finite.size()) {
                const double next = select ? *std::min_element(first + 1, finite.end())
                                           : finite[lo + 1];
                value += fraction * (next - value);
            }
            quantiles[q * cols + static_cast<std::size_t>(col)] = value;
        }
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("quantiles", std::move(quantiles),
                              static_cast<std::int64_t>(probabilities.size()), X.cols);
    result->set_int64_vector("finite_counts", std::move(counts));
    return finish(std::move(result), out);
}

n4m_status_t run_approximate_press(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                   n4m_method_result_t** out) {
    ConfigPtr cfg;
    const n4m_status_t st = make_config(params, cfg);
    if (st != N4M_OK) return st;
    return n4m_metrics_approximate_press_compute(ctx, cfg.get(), in.X, in.Y,
                                                 to_i32(params.get_int("max_components")), out);
}

// X is the (max_components x n_folds) matrix of fold RMSE values.
n4m_status_t run_one_se_rule(n4m_context_t* ctx, const Params&, const FitInputs& in,
                             n4m_method_result_t** out) {
    std::vector<double> rows;
    n4m_matrix_view_t X{};
    const n4m_status_t st = row_major_f64(ctx, *in.X, "X", rows, X);
    if (st != N4M_OK) return st;
    return n4m_metrics_one_se_rule_compute(ctx, static_cast<const double*>(X.data),
                                           to_i32(X.rows), to_i32(X.cols), out);
}

namespace {
// PLS model with its training scores, which the monitoring thresholds use.
n4m_status_t fit_pls(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                     ModelPtr& model) {
    ConfigPtr cfg;
    n4m_status_t st = make_config(params, cfg);
    if (st == N4M_OK) st = n4m_config_set_store_scores(cfg.get(), 1);
    if (st != N4M_OK) return st;
    n4m_model_t* raw = nullptr;
    st = n4m_model_fit(ctx, cfg.get(), in.X, in.Y, &raw);
    model.reset(raw);
    return st;
}
}  // namespace

// T², Q and DModX of the training rows under the PLS model fitted on them.
n4m_status_t run_pls_diagnostics(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                 n4m_method_result_t** out) {
    ModelPtr model;
    const n4m_status_t st = fit_pls(ctx, params, in, model);
    if (st != N4M_OK) return st;
    return core::pls_diagnostics_result(
        ctx, model.get(), in.X_target ? in.X_target : in.X, in.X,
        static_cast<core::PlsScoreScale>(params.get_int("score_scale")),
        static_cast<core::PlsResidualScale>(params.get_int("residual_scale")), out);
}

// Thresholds from the training rows (phase 1); the target-domain rows are
// the monitored samples (phase 2).
n4m_status_t run_pls_monitoring(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                n4m_method_result_t** out) {
    ModelPtr model;
    const n4m_status_t st = fit_pls(ctx, params, in, model);
    if (st != N4M_OK) return st;
    return core::pls_monitoring_result(
        ctx, model.get(), in.X, in.X_target, params.get_double("alpha"),
        static_cast<core::PlsScoreScale>(params.get_int("score_scale")),
        static_cast<core::PlsLimitType>(params.get_int("limit_type")), out);
}

// X holds the predictions and y the reference values, one column each.
n4m_status_t run_regression_metrics(n4m_context_t* ctx, const Params& params,
                                    const FitInputs& in, n4m_method_result_t** out) {
    if (in.X->cols != 1 || in.Y->cols != 1) {
        set_error(ctx, "regression metrics take one prediction column (X) and one target (y)");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> pred_rows, true_rows;
    n4m_matrix_view_t pred{}, truth{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", pred_rows, pred);
    if (st == N4M_OK) st = row_major_f64(ctx, *in.Y, "y", true_rows, truth);
    if (st != N4M_OK) return st;
    using Metric = n4m_status_t (*)(const double*, const double*, std::int64_t, double*);
    struct Named {
        const char* name;
        Metric fn;
    };
    const Named metrics[] = {{"rmse", n4m_metrics_regression_metrics_rmse},
                             {"mae", n4m_metrics_regression_metrics_mae},
                             {"bias", n4m_metrics_regression_metrics_bias},
                             {"sep", n4m_metrics_regression_metrics_sep},
                             {"rpd", n4m_metrics_regression_metrics_rpd},
                             {"rpiq", n4m_metrics_regression_metrics_rpiq},
                             {"r2", n4m_metrics_regression_metrics_r2},
                             {"nrmse", n4m_metrics_regression_metrics_nrmse}};
    auto result = std::make_unique<n4m_method_result_s>();
    for (const Named& m : metrics) {
        double value = 0.0;
        st = m.fn(static_cast<const double*>(truth.data), static_cast<const double*>(pred.data),
                  pred.rows, &value);
        if (st != N4M_OK) return failed(ctx, params, st);
        result->set_scalar(m.name, value);
    }
    // 0 = standard, 1 = extended, 2 = descriptive. Each includes the previous outputs.
    const std::int64_t conventions = params.get_int("conventions");
    if (conventions >= 1) {
        const auto* y = static_cast<const double*>(truth.data);
        const auto* p = static_cast<const double*>(pred.data);
        const auto sums = n4m_regression_sums_impl(y, p, pred.rows);
        const double sample_sd = n4m_metric_sd_from_ss(sums.target_ss, pred.rows, 1);
        const double population_sd = n4m_metric_sd_from_ss(sums.target_ss, pred.rows, 0);
        result->set_scalar("sd", sample_sd);
        result->set_scalar("sd_population", population_sd);
        const double population_sep = n4m_metric_sd_from_ss(sums.residual_ss, pred.rows, 0);
        result->set_scalar("sep_population", population_sep);
        result->set_scalar("rpd_sep_population", n4m_metric_sd_ratio(sums.target_ss, 1, sums.residual_ss, 0, pred.rows));
        result->set_scalar("rpd_rmse", n4m_metric_sd_ratio(sums.target_ss, 1, sums.sse, 0, pred.rows));
        result->set_scalar("rpd_rmse_population", n4m_metric_sd_ratio(sums.target_ss, 0, sums.sse, 0, pred.rows));
        result->set_scalar("rpd_population", sums.residual_ss.value == 0.0
                               ? std::numeric_limits<double>::infinity()
                               : n4m_metric_sd_ratio(sums.target_ss, 0, sums.residual_ss, 0, pred.rows));
        const double rpiq = sums.target_ss.value == 0.0 && sums.sse.value == 0.0
            ? std::numeric_limits<double>::quiet_NaN()
            : result->scalars.at("rpiq");
        result->set_scalar("rpiq_rmse", rpiq);
        const double pearson = n4m_metric_correlation_impl(y, p, pred.rows);
        result->set_scalar("r2_correlation", pearson * pearson);
        if (conventions == 2) {
            n4m_descriptive_metrics d{};
            st = n4m_metric_descriptive_impl(y, p, pred.rows, sums, result->scalars.at("mae"), &d);
            if (st != N4M_OK) return failed(ctx, params, st);
            result->set_scalar("mse", d.mse);
            result->set_scalar("max_error", d.max_error);
            result->set_scalar("median_ae", d.median_ae);
            result->set_scalar("mape", d.mape);
            result->set_scalar("explained_variance", d.explained_variance);
            result->set_scalar("consistency", d.consistency);
            result->set_scalar("nmse", d.nmse);
            result->set_scalar("nmae", d.nmae);
            result->set_scalar("nrmse_range", d.nrmse_range);
            result->set_scalar("pearson_r", pearson);
            const auto true_ranks = core::average_ranks(y, static_cast<std::size_t>(pred.rows));
            const auto pred_ranks = core::average_ranks(p, static_cast<std::size_t>(pred.rows));
            result->set_scalar("spearman_r", n4m_metric_correlation_impl(
                true_ranks.data(), pred_ranks.data(), pred.rows));
        }
    }
    return finish(std::move(result), out);
}

// y holds one column of observed class codes. X holds one column of predicted codes, one column
// of binary scores, or class probabilities, as declared by prediction_kind.
n4m_status_t run_classification_metrics(n4m_context_t* ctx, const Params& params,
                                        const FitInputs& in, n4m_method_result_t** out) {
    auto result = std::make_unique<n4m_method_result_s>();
    // 0 = labels, 1 = binary_scores, 2 = probabilities.
    const std::int64_t prediction_kind = params.get_int("prediction_kind");
    if (prediction_kind == 1) {
        double roc_auc = 0.0;
        const n4m_status_t st = core::compute_binary_score_auc(*ctx, *in.Y, *in.X, roc_auc);
        if (st != N4M_OK) return st;
        result->set_scalar("roc_auc", roc_auc);
        return finish(std::move(result), out);
    }
    if (prediction_kind == 2) {
        core::ProbabilityClassificationMetrics p;
        const n4m_status_t st =
            core::compute_probability_classification_metrics(*ctx, *in.Y, *in.X, p);
        if (st != N4M_OK) return st;
        result->set_scalar("roc_auc", p.roc_auc);
        result->set_scalar("log_loss", p.log_loss);
        return finish(std::move(result), out);
    }
    core::LabelClassificationMetrics m;
    const n4m_status_t st = core::compute_label_classification_metrics(*ctx, *in.Y, *in.X, m);
    if (st != N4M_OK) return st;
    result->set_scalar("accuracy", m.accuracy);
    result->set_scalar("balanced_accuracy", m.balanced_accuracy);
    result->set_scalar("precision_weighted", m.precision_weighted);
    result->set_scalar("recall_weighted", m.recall_weighted);
    result->set_scalar("f1_weighted", m.f1_weighted);
    result->set_scalar("jaccard_weighted", m.jaccard_weighted);
    result->set_scalar("precision_macro", m.precision_macro);
    result->set_scalar("recall_macro", m.recall_macro);
    result->set_scalar("f1_macro", m.f1_macro);
    result->set_scalar("precision_micro", m.precision_micro);
    result->set_scalar("recall_micro", m.recall_micro);
    result->set_scalar("f1_micro", m.f1_micro);
    result->set_scalar("hamming_loss", m.hamming_loss);
    result->set_scalar("matthews_corrcoef", m.matthews_corrcoef);
    result->set_scalar("cohen_kappa", m.cohen_kappa);
    result->set_scalar("specificity_binary", m.specificity_binary);
    result->set_scalar("specificity_macro", m.specificity_macro);
    return finish(std::move(result), out);
}

n4m_status_t run_hotelling_t2(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                              n4m_method_result_t** out) {
    std::vector<double> rows;
    n4m_matrix_view_t X{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", rows, X);
    if (st != N4M_OK) return st;
    std::vector<double> values(static_cast<std::size_t>(X.rows));
    double ucl = 0.0;
    int32_t rank_used = 0;
    st = n4m_outlier_detection_hotelling_t2_resolved(
        X, to_i32(params.get_int("n_components")), params.get_double("alpha"), values.data(),
        X.rows, &ucl, &rank_used);
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("t2", std::move(values), 1, X.rows);
    result->set_scalar("ucl", ucl);
    // Resolved directions actually used (< n_components when X is rank deficient).
    result->set_scalar("n_components_used", static_cast<double>(rank_used));
    return finish(std::move(result), out);
}

n4m_status_t run_q_residuals(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             n4m_method_result_t** out) {
    std::vector<double> rows;
    n4m_matrix_view_t X{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", rows, X);
    if (st != N4M_OK) return st;
    std::vector<double> values(static_cast<std::size_t>(X.rows));
    double ucl = 0.0;
    st = n4m_util_q_residuals_impl(static_cast<const double*>(X.data), X.rows, X.cols,
         to_i32(params.get_int("n_components")), params.get_double("alpha"), values.data(),
            &ucl, params.get_int("power_limit") == 1);
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("q", std::move(values), 1, X.rows);
    result->set_scalar("ucl", ucl);
    return finish(std::move(result), out);
}


// Explicit packed-series projection. Absence is never inferred from numeric zeros.
n4m_status_t run_ragged_summary(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                n4m_method_result_t** out) {
    std::vector<double> storage;
    n4m_matrix_view_t X{};
    const auto st = row_major_f64(ctx, *in.X, "X", storage, X);
    if (st != N4M_OK) return st;
    const auto offsets = params.get_ints("offsets");
    auto presence = params.get_ints("presence");
    const auto times = params.get_doubles("time_coordinates");
    auto invalid = [&](const char* message) {
        set_error_named(ctx, message, "utilities.ragged_summary");
        return N4M_ERR_INVALID_ARGUMENT;
    };
    if (offsets.size() < 2 || offsets.front() != 0 || offsets.back() != X.rows)
        return invalid("offsets must start at zero and cover all packed rows");
    const std::size_t samples = offsets.size() - 1;
    if (presence.empty()) presence.assign(samples, 1);
    if (presence.size() != samples || (!times.empty() && times.size() != static_cast<std::size_t>(X.rows)))
        return invalid("presence/time coordinate dimensions disagree with packed rows");
    auto statistics = params.get_ints("statistics");
    if (statistics.empty()) statistics = {0, 1, 2, 3};
    bool seen[4]{};
    for (auto index : statistics) {
        if (index < 0 || index >= 4 || seen[index]) return invalid("invalid or duplicate statistic");
        seen[index] = true;
    }
    const auto bounds = params.get_doubles("channel_bounds");
    if (!bounds.empty() && bounds.size() != static_cast<std::size_t>(2 * X.cols))
        return invalid("expected one pair of bounds per channel");
    for (std::size_t j = 0; j < bounds.size(); j += 2)
        if (!(bounds[j] <= bounds[j + 1])) return invalid("channel bounds are reversed");
    const auto minimum = params.get_int("min_observations");
    const bool length = params.get_bool("include_length");
    const bool duration = params.get_bool("include_duration");
    const bool indicator = params.get_bool("include_presence");
    const auto channels = static_cast<std::size_t>(X.cols) * statistics.size();
    const std::size_t width = channels + length + duration + indicator;
    std::vector<double> features(samples * width, 0.0);
    for (std::size_t sample = 0; sample < samples; ++sample) {
        const auto start = offsets[sample], end = offsets[sample + 1];
        if (start < 0 || end < start || end > X.rows || (presence[sample] != 0 && presence[sample] != 1))
            return invalid("invalid offsets or presence values");
        if ((end == start) != (presence[sample] == 0))
            return invalid("empty sequences require explicit absence and absent sequences must be empty");
        if (!presence[sample]) {
            if (params.get_int("missing_policy") == 0) return invalid("absent modality requires explicit zero_with_indicator policy");
            continue;
        }
        if (!times.empty()) {
            for (auto row = start; row < end; ++row)
                if (!std::isfinite(times[static_cast<std::size_t>(row)]) || (row > start && times[static_cast<std::size_t>(row)] <= times[static_cast<std::size_t>(row - 1)]))
                    return invalid("time coordinates must be finite and strictly increasing within each sequence");
        }
        const auto count = end - start;
        if (count < minimum) return invalid("sequence shorter than min_observations");
        auto* output = features.data() + sample * width;
        for (std::int64_t col = 0; col < X.cols; ++col) {
            const auto* column = static_cast<const double*>(X.data) + col * X.col_stride;
            double lo = 0.0, hi = 0.0;
            for (auto row = start; row < end; ++row) {
                const double value = column[row * X.row_stride];
                if (!std::isfinite(value)) return invalid("present packed observations must be finite");
                if (row == start) lo = hi = value;
                else { lo = std::min(lo, value); hi = std::max(hi, value); }
            }
            const auto lower = static_cast<std::size_t>(2 * col);
            if (!bounds.empty() && (lo < bounds[lower] || hi > bounds[lower + 1]))
                return invalid("observation outside channel_bounds");
            // Welford updates in double on the channel prescaled by the exact
            // power of two 2^-e bounding max |x|: deltas stay below 2 in
            // magnitude, so no intermediate overflows for any finite input,
            // whatever the width of long double.
            int e = 0;
            std::frexp(std::max(std::abs(lo), std::abs(hi)), &e);
            double mean = 0.0, m2 = 0.0;
            for (auto row = start; row < end; ++row) {
                const double value = std::ldexp(column[row * X.row_stride], -e);
                const double delta = value - mean;
                mean += delta / static_cast<double>(row - start + 1);
                m2 += delta * (value - mean);
            }
            const double values[] = {std::ldexp(mean, e),
                std::ldexp(std::sqrt(std::max(0.0, m2 / static_cast<double>(count))), e), lo, hi};
            auto* channel = output + static_cast<std::size_t>(col) * statistics.size();
            for (auto index : statistics) *channel++ = values[index];
        }
        auto* tail = output + channels;
        if (length) *tail++ = static_cast<double>(count);
        if (duration) *tail++ = times.empty() ? static_cast<double>(count - 1)
            : times[static_cast<std::size_t>(end - 1)] - times[static_cast<std::size_t>(start)];
        if (indicator) *tail = 1.0;
        for (std::size_t col = 0; col < width; ++col)
            if (!std::isfinite(output[col])) return invalid("ragged summary output exceeds finite F64 range");
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("features", features, static_cast<std::int64_t>(samples), static_cast<std::int64_t>(width));
    result->set_int64_vector("presence", presence);
    return finish(std::move(result), out);
}

n4m_status_t run_moments(n4m_context_t* ctx, const Params&, const FitInputs& in,
                         n4m_method_result_t** out) {
    return n4m_lowlevel_moments_compute(ctx, in.X, in.Y, out);
}

// The detector can return its rationale alongside the numeric decision.
n4m_status_t run_signal_type(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             n4m_method_result_t** out) {
    std::vector<double> rows;
    n4m_matrix_view_t X{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", rows, X);
    if (st != N4M_OK) return st;
    n4m_signal_type_t type = N4M_SIGNAL_UNKNOWN;
    double confidence = 0.0;
    char reason[256] = {0};
    const double* axis = in.axis;
    const auto unit = static_cast<std::int32_t>(params.get_int("wavelength_unit"));
    std::vector<double> nm;
    if (axis && unit != core::kAxisNm) {
        core::AxisUnitPlan plan;
        st = core::plan_axis_unit_conversion(axis, in.n_axis, unit, core::kAxisNm, false, plan);
        if (st != N4M_OK) return failed(ctx, params, st);
        nm.resize(plan.axis.size());
        for (std::size_t j = 0; j < nm.size(); ++j)
            nm[static_cast<std::size_t>(plan.order[j])] = plan.axis[j];
        axis = nm.data();
    }
    st = n4m_transform_signal_type_detector(X, axis, in.n_axis,
                                            params.get_double("confidence_threshold"), &type,
                                            &confidence, reason);
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("signal_type", static_cast<double>(type));
    result->set_scalar("confidence", confidence);
    if (params.get_bool("include_reason")) result->set_string_vector("reason", {reason});
    return finish(std::move(result), out);
}

// Explicit fold ids replace the contiguous `cv` plan.
n4m_status_t run_sweep(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                       n4m_method_result_t** out) {
    ConfigPtr cfg;
    n4m_status_t st = make_config(params, cfg);
    if (st != N4M_OK) return st;
    st = n4m_config_set_aom_score_only(cfg.get(), params.get_bool("score_only"));
    if (st != N4M_OK) return st;
    const std::vector<double> lambdas = params.get_doubles("ridge_lambdas");
    std::vector<std::int32_t> components;
    for (std::int64_t k : params.get_ints("pls_components")) components.push_back(to_i32(k));
    std::vector<std::int32_t> folds;
    for (std::int64_t i = 0; i < in.n_fold_ids; ++i) folds.push_back(to_i32(in.fold_ids[i]));
    const std::int32_t cv = folds.empty() ? to_i32(params.get_int("cv")) : 0;
    const std::int32_t heads = to_i32(params.get_int("heads") + 1);  // ridge=1, pls=2, both=3
    return n4m_model_selection_sweep_run(
        ctx, cfg.get(), in.X, in.Y, cv, folds.empty() ? nullptr : folds.data(), in.n_fold_ids,
        lambdas.empty() ? nullptr : lambdas.data(), static_cast<std::int64_t>(lambdas.size()),
        components.empty() ? nullptr : components.data(),
        static_cast<std::int64_t>(components.size()), heads, out);
}

n4m_status_t run_linear_ridge_grid(n4m_context_t* ctx, const Params& params,
                                   const FitInputs& in, n4m_method_result_t** out) {
    double scale = 0;
    const auto st = core::raw_ridge_alpha_scale(*in.X, scale);
    if (st != N4M_OK) return failed(ctx, params, st);
    constexpr std::int64_t count = 50;
    std::vector<double> alphas(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i) {
        const double exponent = -6.0 + static_cast<double>(i) * (12.0 / (count - 1));
        const double value = scale * std::pow(10.0, exponent);
        if (!std::isfinite(value)) return failed(ctx, params, N4M_ERR_NUMERICAL_FAILURE);
        alphas[static_cast<std::size_t>(i)] = value;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("scale", scale);
    result->set_double_matrix("alphas", std::move(alphas), 1, count);
    return finish(std::move(result), out);
}

// Affine stack compression: X holds the base coefficients (features x base
// outputs); the base intercepts, the meta weights (base outputs x targets,
// row-major) and the meta intercept (one per target) are parameters.
n4m_status_t run_linear_stack_compress(n4m_context_t* ctx, const Params& params,
                                       const FitInputs& in, n4m_method_result_t** out) {
    std::vector<double> base_intercepts = params.get_doubles("base_intercepts");
    std::vector<double> meta_weights = params.get_doubles("meta_weights");
    std::vector<double> meta_intercept = params.get_doubles("meta_intercept");
    const std::int64_t m = in.X->cols;
    const auto q = static_cast<std::int64_t>(meta_intercept.size());
    if (static_cast<std::int64_t>(base_intercepts.size()) != m || q == 0 ||
        static_cast<std::int64_t>(meta_weights.size()) != m * q) {
        set_error(ctx, "base_intercepts needs one value per X column and meta_weights X.cols x "
                       "len(meta_intercept) values");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    std::vector<double> coefficients(static_cast<std::size_t>(in.X->rows * q));
    std::vector<double> intercept(static_cast<std::size_t>(q));
    n4m_matrix_view_t bias{}, weights{}, meta{}, coef{}, icpt{};
    n4m_status_t st = n4m_matrix_view_init_rowmajor(&bias, base_intercepts.data(), 1, m,
                                                    N4M_DTYPE_F64);
    if (st == N4M_OK) {
        st = n4m_matrix_view_init_rowmajor(&weights, meta_weights.data(), m, q, N4M_DTYPE_F64);
    }
    if (st == N4M_OK) {
        st = n4m_matrix_view_init_rowmajor(&meta, meta_intercept.data(), 1, q, N4M_DTYPE_F64);
    }
    if (st == N4M_OK) {
        st = n4m_matrix_view_init_rowmajor(&coef, coefficients.data(), in.X->rows, q,
                                           N4M_DTYPE_F64);
    }
    if (st == N4M_OK) {
        st = n4m_matrix_view_init_rowmajor(&icpt, intercept.data(), 1, q, N4M_DTYPE_F64);
    }
    // One row-major copy: the result does not depend on the input layout.
    std::vector<double> storage;
    const n4m_matrix_view_t base = contiguous_view(*in.X, storage);
    if (st == N4M_OK) {
        st = n4m_ensemble_linear_stack_compress(&base, &bias, &weights, &meta, &coef, &icpt);
    }
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("coefficients", std::move(coefficients), in.X->rows, q);
    result->set_double_matrix("intercept", std::move(intercept), 1, q);
    return finish(std::move(result), out);
}

n4m_status_t run_local_ridge(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                              n4m_method_result_t** out) {
    auto result = std::make_unique<n4m_method_result_s>();
    const auto st = core::local_ridge(*ctx, *in.X, *in.Y, *in.X_target, params.get_int("k"),
                                      params.get_double("alpha"), params.get_double("local_weight_beta"),
                                      *result);
    if (st != N4M_OK) return st;
    return finish(std::move(result), out);
}

n4m_status_t run_dynamic_pls(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             n4m_method_result_t** out) {
    auto result = std::make_unique<n4m_method_result_s>();
    const auto st = core::dynamic_pls(*ctx, *in.X, *in.Y, *in.X_target,
                                      params.get_int("n_components"), params.get_int("lags"),
                                      params.get_bool("scale"), params.get_double("tol"),
                                      params.get_int("max_iter"), *result);
    if (st != N4M_OK) return st;
    return finish(std::move(result), out);
}

n4m_status_t run_transfer_metrics(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                  n4m_method_result_t** out) {
    std::vector<double> source_rows, target_rows;
    n4m_matrix_view_t source{}, target{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", source_rows, source);
    if (st == N4M_OK) st = row_major_f64(ctx, *in.X_target, "target_domain", target_rows, target);
    if (st != N4M_OK) return st;
    const bool trust = params.get_bool("compute_trust");
    n4m_transfer_metrics_result_t m{};
    st = n4m_transfer_metrics_compute_impl(
        f64(source), source.rows, source.cols, f64(target), target.rows, target.cols,
        to_i32(params.get_int("n_components")), to_i32(params.get_int("k_neighbors")),
        seed_of(params), params.get_bool("paired"), trust, &m);
    if (st != N4M_OK) return failed(ctx, params, st);
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("centroid_distance", m.centroid_distance);
    result->set_scalar("cka_similarity", m.cka_similarity);
    result->set_scalar("covariance_similarity", m.covariance_similarity);
    result->set_scalar("grassmann_distance", m.grassmann_distance);
    result->set_scalar("rv_coefficient", m.rv_coefficient);
    result->set_scalar("procrustes_disparity", m.procrustes_disparity);
    if (trust) result->set_scalar("trustworthiness", m.trustworthiness);
    result->set_scalar("spread_distance", m.spread_distance);
    result->set_scalar("evr_source", m.evr_source);
    result->set_scalar("evr_target", m.evr_target);
    return finish(std::move(result), out);
}

namespace {

// Fits one default candidate on the source rows and applies it to both sides.
n4m_status_t apply_candidate(n4m_context_t* ctx, const core::TransferCandidate& candidate,
                             std::vector<double>& source, std::vector<double>& target,
                             std::int64_t& cols) {
    n4m_params_t* raw_params = nullptr;
    n4m_status_t st = n4m_params_create(ctx, method_index(candidate.method_id), &raw_params);
    if (st != N4M_OK) return st;
    const std::unique_ptr<n4m_params_t, void (*)(n4m_params_t*)> params(raw_params,
                                                                        n4m_params_destroy);
    for (const core::TransferSetting& s : candidate.settings) {
        const std::int32_t at = param_index(params->params.spec(), s.name);
        const bool real = params->params.spec().params[at].type == N4M_METHOD_PARAM_DOUBLE;
        st = s.choice ? n4m_params_set_enum(params.get(), s.name, s.choice)
             : real   ? n4m_params_set_double(params.get(), s.name, static_cast<double>(s.number))
                      : n4m_params_set_int(params.get(), s.name, s.number);
        if (st != N4M_OK) return st;
    }
    n4m_estimator_t* raw_step = nullptr;
    st = n4m_estimator_create(ctx, candidate.method_id, params.get(), &raw_step);
    if (st != N4M_OK) return st;
    const std::unique_ptr<n4m_estimator_t, void (*)(n4m_estimator_t*)> step(raw_step,
                                                                            n4m_estimator_destroy);
    const auto view = [](std::vector<double>& values, std::int64_t width) {
        n4m_matrix_view_t v{};
        n4m_matrix_view_init_rowmajor(&v, values.data(),
                                      static_cast<std::int64_t>(values.size()) / width, width,
                                      N4M_DTYPE_F64);
        return v;
    };
    n4m_matrix_view_t fitted = view(source, cols);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &fitted;
    std::int64_t width = 0;
    st = n4m_estimator_fit(ctx, step.get(), &inputs);
    if (st == N4M_OK) st = n4m_estimator_transform_cols(step.get(), &width);
    for (std::vector<double>* side : {&source, &target}) {
        if (st != N4M_OK) return st;
        const n4m_matrix_view_t from = view(*side, cols);
        std::vector<double> values(static_cast<std::size_t>(from.rows * width));
        n4m_matrix_view_t to = view(values, width);
        st = n4m_estimator_transform(ctx, step.get(), &from, &to);
        *side = std::move(values);
    }
    cols = width;
    return st;
}

}  // namespace

// The search of n4m_transfer_choice_t on the default candidates. A candidate
// that fails alone is in "left_out", with its reason.
n4m_status_t run_transfer_choice(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                 n4m_method_result_t** out) {
    std::vector<double> source_rows, target_rows;
    n4m_matrix_view_t source{}, target{};
    n4m_status_t st = row_major_f64(ctx, *in.X, "X", source_rows, source);
    if (st == N4M_OK) st = row_major_f64(ctx, *in.X_target, "target_domain", target_rows, target);
    if (st != N4M_OK) return st;
    const n4m_transfer_choice_options_v1_t options{sizeof(options),
                                                   params.get_int("n_components"),
                                                   params.get_int("depth"),
                                                   params.get_int("keep"),
                                                   seed_of(params),
                                                   params.get_double("centroid_weight"),
                                                   params.get_double("covariance_weight"),
                                                   params.get_double("spread_weight"),
                                                   params.get_double("evr_weight")};
    const auto& candidates = core::default_transfer_candidates();
    std::vector<core::Chain> alone;
    for (std::size_t c = 0; c < candidates.size(); ++c)
        alone.push_back({static_cast<std::int64_t>(c)});
    core::TransferChoice search;
    st = search.start(ctx, source, target, std::move(alone), options);
    if (st != N4M_OK) return st;
    std::vector<std::int64_t> left_out;
    std::vector<std::string> reasons;
    while (const core::Chain* chain = search.next()) {
        const std::int64_t first = chain->front();
        const bool is_candidate = search.round() == 1;
        std::vector<double> own_source(f64(source), f64(source) + source.rows * source.cols);
        std::vector<double> own_target(f64(target), f64(target) + target.rows * target.cols);
        std::int64_t cols = source.cols;
        st = N4M_OK;
        for (std::size_t i = 0; st == N4M_OK && i < chain->size(); ++i)
            st = apply_candidate(ctx, candidates[static_cast<std::size_t>((*chain)[i])],
                                 own_source, own_target, cols);
        if (st == N4M_ERR_OUT_OF_MEMORY) return st;
        if (st != N4M_OK) {
            search.leave_out();
        } else {
            n4m_matrix_view_t s{}, t{};
            n4m_matrix_view_init_rowmajor(&s, own_source.data(), source.rows, cols, N4M_DTYPE_F64);
            n4m_matrix_view_init_rowmajor(&t, own_target.data(), target.rows, cols, N4M_DTYPE_F64);
            st = search.submit(ctx, s, t);
            if (st != N4M_OK && st != N4M_ERR_NUMERICAL_FAILURE) return st;
        }
        if (st != N4M_OK && is_candidate) {
            left_out.push_back(first);
            reasons.push_back(n4m_context_last_error(ctx));
        }
    }
    ctx->clear_error();
    st = search.result(ctx, out);
    if (st != N4M_OK) return st;
    (*out)->set_string_vector("candidates", core::default_transfer_candidate_texts());
    (*out)->set_int64_vector("left_out", std::move(left_out));
    (*out)->set_string_vector("left_out_reasons", std::move(reasons));
    return N4M_OK;
}

}  // namespace n4m::estimator
