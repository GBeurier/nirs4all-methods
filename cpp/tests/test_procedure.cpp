// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Manifest-driven conformance suite for procedures (n4m_procedure_run).
// Every procedure in the compiled manifest runs with its default parameters
// (and a non-default seed), is deterministic, gives the same result on a
// column-major X, refuses missing or unused inputs and unknown or foreign
// parameters, and reproduces its direct C entry point bitwise: splitters
// n4m_splitter_run, the ABI 2.11 augmentations n4m_augmentation_run, the
// other procedures their own C functions or an analytical oracle for
// procedures without a separate C entry point. Target-mixing augmenters also
// return "Y", mixed with the same draw as "X"; augmenters with nanometre
// constants refuse an axis that is not finite and strictly increasing.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/method_result.hpp"
#include "n4m/component_analysis.h"
#include "n4m/n4m.h"
#include "n4m/ranking.h"

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) throw std::runtime_error(std::string(#expr) + " @" + current_); \
    } while (0)

namespace {

std::string current_;

constexpr int64_t kRows = 36;
constexpr int64_t kCols = 24;
constexpr int64_t kTargetRows = 20;
constexpr int64_t kComponents = 6;  // one-SE rule input: components x folds
constexpr int64_t kFolds = 4;

n4m_matrix_view_t view(const double* data, int64_t rows, int64_t cols) {
    n4m_matrix_view_t v{};
    CHECK(n4m_matrix_view_init_rowmajor(&v, const_cast<double*>(data), rows, cols,
                                        N4M_DTYPE_F64) == N4M_OK);
    return v;
}

struct ResultPtr {
    n4m_method_result_t* p = nullptr;
    ResultPtr() = default;
    ResultPtr(const ResultPtr&) = delete;
    ResultPtr& operator=(const ResultPtr&) = delete;
    ~ResultPtr() { n4m_method_result_destroy(p); }
};

// Smooth positive spectra, a linear response, groups of two rows, a
// shifted target domain, fold ids, and the special matrices of the
// regression-metric and one-SE procedures.
struct Data {
    std::vector<double> x, y, x_target, axis, predictions, fold_rmse;
    std::vector<int64_t> groups, fold_ids;
    Data() {
        auto spectrum = [](int64_t i, int64_t j) {
            const double t = static_cast<double>(j) / kCols;
            const double a = 1.0 + 0.3 * std::sin(0.37 * static_cast<double>(i) + 0.11);
            const double b = 0.5 + 0.2 * std::cos(0.23 * static_cast<double>(i * i % 17));
            return 0.2 + a * std::exp(-8.0 * (t - 0.3) * (t - 0.3)) +
                   b * std::exp(-10.0 * (t - 0.7) * (t - 0.7)) +
                   0.01 * std::sin(static_cast<double>(i) * 1.7 + static_cast<double>(j));
        };
        for (int64_t i = 0; i < kRows; ++i) {
            double response = 0.0;
            for (int64_t j = 0; j < kCols; ++j) {
                x.push_back(spectrum(i, j));
                response += (j % 3 == 0 ? 1.5 : -0.4) * x.back();
            }
            y.push_back(response + 0.01 * std::sin(3.1 * static_cast<double>(i)));
            predictions.push_back(y.back() + 0.05 * std::cos(1.3 * static_cast<double>(i)));
            groups.push_back(i / 2);
            fold_ids.push_back(i % 4);
        }
        for (int64_t i = 0; i < kTargetRows; ++i) {
            for (int64_t j = 0; j < kCols; ++j) x_target.push_back(spectrum(i + 101, j) * 1.1);
        }
        // A NIR axis in nm, 1000-2380: covers the water and C-H bands and the
        // detector roll-off ranges of the augmenters with nanometre constants.
        for (int64_t j = 0; j < kCols; ++j) axis.push_back(1000.0 + 60.0 * static_cast<double>(j));
        for (int64_t k = 0; k < kComponents; ++k) {
            for (int64_t f = 0; f < kFolds; ++f) {
                fold_rmse.push_back(1.0 / static_cast<double>(k + 1) + 0.05 * static_cast<double>(k) +
                                    0.01 * static_cast<double>(f));
            }
        }
    }
};

struct Inputs {
    Data data;
    const std::vector<double> losses{1.0, 3.0, 0.0, 1.5};
    const std::vector<double> baselines{2.0, 2.0, 1.0, 3.0};
    const std::vector<double> paired_losses{2, 1, .02, 2, 3, .04, 1, 4, .07, 3, 1.5, .03};
    const std::vector<int64_t> pair_presence{1, 1, 0, 1};
    const std::vector<double> rank_presence{1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1,
                                            1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1};
    n4m_matrix_view_t X{}, Y{}, Xt{}, P{}, R{}, L{}, B{}, G{}, M{};

    Inputs() {
        X = view(data.x.data(), kRows, kCols);
        Y = view(data.y.data(), kRows, 1);
        Xt = view(data.x_target.data(), kTargetRows, kCols);
        P = view(data.predictions.data(), kRows, 1);
        R = view(data.fold_rmse.data(), kComponents, kFolds);
        L = view(losses.data(), losses.size(), 1);
        B = view(baselines.data(), baselines.size(), 1);
        G = view(paired_losses.data(), pair_presence.size(), 3);
        M = view(rank_presence.data(), kComponents, kFolds);
    }
    // The X a procedure reads: predictions for the regression metrics, the
    // fold RMSE matrix for the one-SE rule, spectra otherwise.
    const n4m_matrix_view_t* x_for(const char* method_id) const {
        if (std::strcmp(method_id, "diagnostics.regression_metrics") == 0) return &P;
        if (std::strcmp(method_id, "diagnostics.model_selection") == 0 ||
            std::strcmp(method_id, "model_selection.ranking") == 0)
            return &R;
        if (std::strcmp(method_id, "model_selection.relative_gain") == 0) return &G;
        if (std::strcmp(method_id, "model_selection.normalize_loss") == 0) return &L;
        if (std::strcmp(method_id, "utilities.concentration_sampler") == 0) return &B;
        return &X;
    }
    // Every input the method declares (required or optional).
    n4m_fit_inputs_v1_t for_method(const n4m_method_info_v1_t& info) const {
        n4m_fit_inputs_v1_t in{};
        in.struct_size = sizeof(in);
        in.X = x_for(info.method_id);
        auto wants = [&](n4m_fit_input_t k) { return info.inputs[k] != N4M_INPUT_NONE; };
        if (wants(N4M_FIT_INPUT_Y)) in.Y = in.X == &L ? &B : &Y;
        if (wants(N4M_FIT_INPUT_LABELS)) {
            in.labels = pair_presence.data();
            in.n_labels = static_cast<int64_t>(pair_presence.size());
        }
        if (wants(N4M_FIT_INPUT_GROUPS)) {
            in.groups = data.groups.data();
            in.n_groups = kRows;
        }
        if (wants(N4M_FIT_INPUT_AXIS)) {
            in.axis = data.axis.data();
            in.n_axis = kCols;
        }
        if (wants(N4M_FIT_INPUT_TARGET_DOMAIN)) in.X_target = in.X == &R ? &M : &Xt;
        if (wants(N4M_FIT_INPUT_FOLD_IDS)) {
            in.fold_ids = data.fold_ids.data();
            in.n_fold_ids = kRows;
        }
        // The optional `draws` input replaces a seeded stream; this sweep
        // checks the seeded path against the direct calls (draw replay is
        // covered by test_internal_draws.cpp and the binding tests).
        for (int k = 0; k < N4M_FIT_INPUT_COUNT; ++k) {
            const bool supplied = k == N4M_FIT_INPUT_Y || k == N4M_FIT_INPUT_GROUPS ||
                                  k == N4M_FIT_INPUT_AXIS || k == N4M_FIT_INPUT_TARGET_DOMAIN ||
                                  k == N4M_FIT_INPUT_FOLD_IDS || k == N4M_FIT_INPUT_LABELS ||
                                  (k == N4M_FIT_INPUT_DRAWS &&
                                   info.inputs[k] == N4M_INPUT_OPTIONAL);
            if (info.inputs[k] != N4M_INPUT_NONE && !supplied) {
                throw std::runtime_error("no test input for a declared input @" + current_);
            }
        }
        return in;
    }
};

// ---- Resolved parameter values ------------------------------------------

bool has_param(const n4m_params_t* p, const char* name) {
    int64_t n = 0;
    return n4m_params_get_int(p, name, nullptr, 0, &n) == N4M_OK ||
           n4m_params_get_double(p, name, nullptr, 0, &n) == N4M_OK;
}

std::vector<int64_t> ints(const n4m_params_t* p, const char* name) {
    int64_t n = 0;
    CHECK(n4m_params_get_int(p, name, nullptr, 0, &n) == N4M_OK);
    std::vector<int64_t> v(static_cast<size_t>(n));
    CHECK(n4m_params_get_int(p, name, v.data(), n, &n) == N4M_OK);
    return v;
}

std::vector<double> doubles(const n4m_params_t* p, const char* name) {
    int64_t n = 0;
    CHECK(n4m_params_get_double(p, name, nullptr, 0, &n) == N4M_OK);
    std::vector<double> v(static_cast<size_t>(n));
    CHECK(n4m_params_get_double(p, name, v.data(), n, &n) == N4M_OK);
    return v;
}

int64_t pint(const n4m_params_t* p, const char* name) { return ints(p, name).at(0); }
int32_t pi32(const n4m_params_t* p, const char* name) {
    return static_cast<int32_t>(pint(p, name));
}
double pdbl(const n4m_params_t* p, const char* name) { return doubles(p, name).at(0); }
// The dispatcher's positional double of a named parameter.
double positional(const n4m_params_t* p, const char* name) {
    int64_t n = 0;
    if (n4m_params_get_double(p, name, nullptr, 0, &n) == N4M_OK) return pdbl(p, name);
    return static_cast<double>(pint(p, name));
}

// ---- Bitwise comparisons -------------------------------------------------

bool same_bits(const double* a, const double* b, size_t n) {
    return n == 0 || std::memcmp(a, b, n * sizeof(double)) == 0;
}

// Every named output of two results, bitwise.
bool same_result(const n4m_method_result_t* a, const n4m_method_result_t* b) {
    if (a->double_arrays.size() != b->double_arrays.size() ||
        a->int_arrays != b->int_arrays || a->int64_arrays != b->int64_arrays ||
        a->double_shapes != b->double_shapes || a->scalars.size() != b->scalars.size()) {
        return false;
    }
    for (const auto& [name, values] : a->double_arrays) {
        const auto it = b->double_arrays.find(name);
        if (it == b->double_arrays.end() || it->second.size() != values.size() ||
            !same_bits(values.data(), it->second.data(), values.size())) {
            return false;
        }
    }
    for (const auto& [name, value] : a->scalars) {
        const auto it = b->scalars.find(name);
        if (it == b->scalars.end() || !same_bits(&value, &it->second, 1)) return false;
    }
    return true;
}

bool scalar_is(const n4m_method_result_t* r, const char* name, double expected) {
    double v = 0.0;
    return n4m_method_result_get_scalar(r, name, &v) == N4M_OK && same_bits(&v, &expected, 1);
}

// ---- Splitters -----------------------------------------------------------

struct SplitterCase {
    const char* method_id;
    int32_t kind;
    bool uses_x;
};

constexpr SplitterCase kSplitters[] = {
    {"splitters.kennard_stone", N4M_SPLITTER_KENNARD_STONE, true},
    {"splitters.spxy", N4M_SPLITTER_SPXY, true},
    {"splitters.spxy_fold", N4M_SPLITTER_SPXY_FOLD, true},
    {"splitters.spxy_g_fold", N4M_SPLITTER_SPXY_GROUP_FOLD, true},
    {"splitters.kmeans", N4M_SPLITTER_KMEANS, true},
    {"splitters.kbins_stratified", N4M_SPLITTER_KBINS_STRATIFIED, false},
    {"splitters.binned_strat_group_kfold", N4M_SPLITTER_BINNED_STRAT_GROUP_FOLD, false},
    {"splitters.systematic_circular", N4M_SPLITTER_SYSTEMATIC_CIRCULAR, false},
    {"splitters.split_splitter", N4M_SPLITTER_DATA_TWINNING, true},
};

void check_splitter(const n4m_params_t* params, const n4m_fit_inputs_v1_t& in,
                    const n4m_method_result_t* result) {
    const SplitterCase* c = nullptr;
    for (const auto& s : kSplitters) {
        if (current_ == s.method_id) c = &s;
    }
    CHECK(c != nullptr);
    n4m_splitter_spec_t spec{};
    spec.kind = c->kind;
    auto opt = [&](const char* name) { return has_param(params, name) ? pi32(params, name) : 0; };
    spec.n_splits = opt("n_splits");
    spec.y_metric = opt("y_metric");
    spec.aggregation = opt("aggregation");
    spec.n_bins = opt("n_bins");
    spec.strategy = opt("strategy");
    spec.shuffle = opt("shuffle");
    spec.max_iter = opt("max_iter");
    spec.test_size = has_param(params, "test_size") ? pdbl(params, "test_size") : 0.0;
    spec.seed = has_param(params, "seed") ? static_cast<uint64_t>(pint(params, "seed")) : 0;

    int32_t n_folds = 0;
    CHECK(n4m_method_result_get_n_folds(result, &n_folds) == N4M_OK);
    CHECK(n_folds == (spec.n_splits > 0 ? spec.n_splits : 1));
    const int64_t* none = nullptr;
    int64_t n0 = 0;
    CHECK(n4m_method_result_get_fold(result, n_folds, &none, &n0, &none, &n0) ==
          N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_method_result_get_fold(result, -1, &none, &n0, &none, &n0) ==
          N4M_ERR_INVALID_ARGUMENT);
    for (int32_t fold = 0; fold < n_folds; ++fold) {
        const int64_t *train = nullptr, *test = nullptr;
        int64_t n_train = 0, n_test = 0;
        CHECK(n4m_method_result_get_fold(result, fold, &train, &n_train, &test, &n_test) ==
              N4M_OK);
        CHECK(n_train > 0 && n_test > 0);
        std::set<int64_t> seen;
        for (int64_t i = 0; i < n_train; ++i) CHECK(train[i] >= 0 && train[i] < kRows);
        for (int64_t i = 0; i < n_test; ++i) CHECK(test[i] >= 0 && test[i] < kRows);
        seen.insert(train, train + n_train);
        CHECK(static_cast<int64_t>(seen.size()) == n_train);
        seen.insert(test, test + n_test);
        CHECK(static_cast<int64_t>(seen.size()) == n_train + n_test);  // disjoint

        n4m_split_result_t direct{};
        CHECK(n4m_splitter_run(&spec, c->uses_x ? in.X : nullptr, in.Y, in.groups, in.n_groups,
                               fold, &direct) == N4M_OK);
        const bool same = direct.n_train == n_train && direct.n_test == n_test &&
                          std::memcmp(direct.train_idx, train,
                                      static_cast<size_t>(n_train) * sizeof(int64_t)) == 0 &&
                          std::memcmp(direct.test_idx, test,
                                      static_cast<size_t>(n_test) * sizeof(int64_t)) == 0;
        n4m_split_result_destroy(&direct);
        CHECK(same);
    }
}

// ---- Augmenters ------------------------------------------------------------

struct DispatchCase {
    const char* method_id;
    int32_t kind;
    std::vector<const char*> params;
};

const std::vector<DispatchCase>& dispatch_cases() {
    static const std::vector<DispatchCase> cases = {
        {"augmentation.noise.gaussian_noise", N4M_AUG_GAUSSIAN_NOISE, {"sigma"}},
        {"augmentation.noise.multiplicative_noise", N4M_AUG_MULTIPLICATIVE_NOISE, {"sigma_gain"}},
        {"augmentation.noise.spike_noise", N4M_AUG_SPIKE_NOISE,
         {"n_spikes_min", "n_spikes_max", "amplitude_min", "amplitude_max"}},
        {"augmentation.noise.hetero_noise", N4M_AUG_HETERO_NOISE,
         {"noise_base", "noise_signal_dep"}},
        {"augmentation.drift.linear_drift", N4M_AUG_LINEAR_DRIFT,
         {"offset_min", "offset_max", "slope_min", "slope_max"}},
        {"augmentation.drift.path_length", N4M_AUG_PATH_LENGTH,
         {"path_length_std", "min_path_length"}},
        {"augmentation.spectral.band_perturb", N4M_AUG_BAND_PERTURB,
         {"n_bands", "bw_lo", "bw_hi", "gain_lo", "gain_hi", "offset_lo", "offset_hi"}},
        {"augmentation.spectral.band_mask", N4M_AUG_BAND_MASK,
         {"n_bands_lo", "n_bands_hi", "bw_lo", "bw_hi", "mode"}},
        {"augmentation.spectral.channel_dropout", N4M_AUG_CHANNEL_DROPOUT,
         {"dropout_prob", "mode"}},
        {"augmentation.spectral.gauss_jitter", N4M_AUG_GAUSS_JITTER,
         {"sigma_lo", "sigma_hi", "kernel_width"}},
        {"augmentation.spectral.unsharp_mask", N4M_AUG_UNSHARP_MASK,
         {"amount_lo", "amount_hi", "sigma", "kernel_width"}},
        {"augmentation.spectral.local_clip", N4M_AUG_LOCAL_CLIP,
         {"n_regions", "width_lo", "width_hi"}},
        {"augmentation.random.rotate_translate", N4M_AUG_ROTATE_TRANSLATE,
         {"p_range", "y_factor"}},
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
    return cases;
}

// Seeded create / apply / destroy through the per-method C functions.
template <typename H>
void direct_apply(const n4m_params_t* params,
                  const std::function<n4m_status_t(H**, n4m_rng_pcg64_state_t*)>& create,
                  const std::function<n4m_status_t(const H*, n4m_matrix_view_t,
                                                   n4m_matrix_view_t)>& apply,
                  void (*destroy)(H*), n4m_matrix_view_t X, n4m_matrix_view_t out) {
    n4m_rng_pcg64_state_t* rng = nullptr;
    CHECK(n4m_rng_pcg64_create(static_cast<uint64_t>(pint(params, "seed")), &rng) == N4M_OK);
    H* h = nullptr;
    const n4m_status_t created = create(&h, rng);
    const n4m_status_t applied = created == N4M_OK ? apply(h, X, out) : created;
    destroy(h);
    n4m_rng_pcg64_destroy(rng);
    CHECK(applied == N4M_OK);
}

// The augmented rows the direct C entry point produces.
std::vector<double> direct_augmentation(const n4m_params_t* params,
                                        const n4m_fit_inputs_v1_t& in) {
    std::vector<double> out(static_cast<size_t>(kRows * kCols));
    const n4m_matrix_view_t O = view(out.data(), kRows, kCols);
    const n4m_matrix_view_t X = *in.X;
    for (const auto& c : dispatch_cases()) {
        if (current_ != c.method_id) continue;
        std::vector<double> values;
        for (const char* name : c.params) values.push_back(positional(params, name));
        CHECK(n4m_augmentation_run(c.kind, values.data(), static_cast<int32_t>(values.size()),
                                   static_cast<uint64_t>(pint(params, "seed")), X, O) == N4M_OK);
        return out;
    }
    const double* axis = in.axis;
    const int64_t n_axis = in.n_axis;
    if (current_ == "augmentation.drift.poly_drift") {
        const auto lo = doubles(params, "coeff_min");
        const auto hi = doubles(params, "coeff_max");
        direct_apply<n4m_aug_poly_drift_handle_t>(
            params,
            [&](n4m_aug_poly_drift_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_poly_drift_create(
                    h, rng, static_cast<int32_t>(lo.size()) - 1, lo.data(), hi.data());
            },
            n4m_augmentation_poly_drift_apply, n4m_augmentation_poly_drift_destroy, X, O);
    } else if (current_ == "augmentation.wavelength.wavelength_shift") {
        direct_apply<n4m_aug_wavelength_shift_handle_t>(
            params,
            [&](n4m_aug_wavelength_shift_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_wavelength_shift_create(
                    h, rng, pdbl(params, "shift_lo"), pdbl(params, "shift_hi"), axis, n_axis);
            },
            n4m_augmentation_wavelength_shift_apply, n4m_augmentation_wavelength_shift_destroy, X,
            O);
    } else if (current_ == "augmentation.wavelength.wavelength_stretch") {
        direct_apply<n4m_aug_wavelength_stretch_handle_t>(
            params,
            [&](n4m_aug_wavelength_stretch_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_wavelength_stretch_create(
                    h, rng, pdbl(params, "stretch_lo"), pdbl(params, "stretch_hi"), axis, n_axis);
            },
            n4m_augmentation_wavelength_stretch_apply,
            n4m_augmentation_wavelength_stretch_destroy, X, O);
    } else if (current_ == "augmentation.wavelength.local_warp") {
        direct_apply<n4m_aug_local_warp_handle_t>(
            params,
            [&](n4m_aug_local_warp_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_local_warp_create(h, rng, pi32(params, "n_control_points"),
                                                          pdbl(params, "max_shift"), axis, n_axis);
            },
            n4m_augmentation_local_warp_apply, n4m_augmentation_local_warp_destroy, X, O);
    } else if (current_ == "augmentation.spectral.magnitude_warp") {
        direct_apply<n4m_aug_magnitude_warp_handle_t>(
            params,
            [&](n4m_aug_magnitude_warp_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_magnitude_warp_create(
                    h, rng, pi32(params, "n_control_points"), pdbl(params, "gain_lo"),
                    pdbl(params, "gain_hi"), axis, n_axis);
            },
            n4m_augmentation_magnitude_warp_apply, n4m_augmentation_magnitude_warp_destroy, X, O);
    } else if (current_ == "augmentation.scattering.emsc_distort") {
        direct_apply<n4m_aug_emsc_distort_handle_t>(
            params,
            [&](n4m_aug_emsc_distort_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_emsc_distort_create(
                    h, rng, pdbl(params, "mult_low"), pdbl(params, "mult_high"),
                    pdbl(params, "add_low"), pdbl(params, "add_high"),
                    pi32(params, "polynomial_order"), pdbl(params, "polynomial_strength"),
                    pdbl(params, "correlation"), axis, n_axis);
            },
            n4m_augmentation_emsc_distort_apply, n4m_augmentation_emsc_distort_destroy, X, O);
    } else if (current_ == "augmentation.edge_artifacts.edge_curvature") {
        const n4m_matrix_view_t wl = view(axis, 1, n_axis);
        direct_apply<n4m_aug_edge_curve_handle_t>(
            params,
            [&](n4m_aug_edge_curve_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_edge_curvature_create(
                    h, rng, pdbl(params, "curvature_strength"), pi32(params, "curvature_type"),
                    pdbl(params, "asymmetry"), pdbl(params, "edge_focus"));
            },
            [&](const n4m_aug_edge_curve_handle_t* h, n4m_matrix_view_t x, n4m_matrix_view_t o) {
                return n4m_augmentation_edge_curvature_apply(h, x, wl, o);
            },
            n4m_augmentation_edge_curvature_destroy, X, O);
    } else if (current_ == "augmentation.scattering.instrument_broaden") {
        direct_apply<n4m_aug_instrument_broaden_handle_t>(
            params,
            [&](n4m_aug_instrument_broaden_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_instrument_broaden_create(
                    h, rng, pdbl(params, "fwhm"), pi32(params, "use_fwhm_range"),
                    pdbl(params, "fwhm_low"), pdbl(params, "fwhm_high"),
                    pi32(params, "variation_scope"), axis, n_axis);
            },
            n4m_augmentation_instrument_broaden_apply,
            n4m_augmentation_instrument_broaden_destroy, X, O);
    } else if (current_ == "augmentation.edge_artifacts.truncated_peak") {
        const n4m_matrix_view_t wl = view(axis, 1, n_axis);
        direct_apply<n4m_aug_truncated_peak_handle_t>(
            params,
            [&](n4m_aug_truncated_peak_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_truncated_peak_create(
                    h, rng, pdbl(params, "peak_probability"), pdbl(params, "amplitude_min"),
                    pdbl(params, "amplitude_max"), pdbl(params, "width_min"),
                    pdbl(params, "width_max"), pi32(params, "left_edge"),
                    pi32(params, "right_edge"));
            },
            [&](const n4m_aug_truncated_peak_handle_t* h, n4m_matrix_view_t x, n4m_matrix_view_t o) {
                return n4m_augmentation_truncated_peak_apply(h, x, wl, o);
            },
            n4m_augmentation_truncated_peak_destroy, X, O);
    } else if (current_ == "augmentation.mixup.mixup") {
        direct_apply<n4m_aug_mixup_handle_t>(
            params,
            [&](n4m_aug_mixup_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_mixup_create(h, rng, pdbl(params, "alpha"));
            },
            n4m_augmentation_mixup_apply, n4m_augmentation_mixup_destroy, X, O);
    } else if (current_ == "augmentation.mixup.local_mixup") {
        direct_apply<n4m_aug_local_mixup_handle_t>(
            params,
            [&](n4m_aug_local_mixup_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_local_mixup_create(h, rng, pdbl(params, "alpha"),
                                                           pi32(params, "k_neighbors"));
            },
            n4m_augmentation_local_mixup_apply, n4m_augmentation_local_mixup_destroy, X, O);
    } else if (current_ == "augmentation.environmental.temperature") {
        direct_apply<n4m_aug_temperature_handle_t>(
            params,
            [&](n4m_aug_temperature_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_temperature_create(
                    h, rng, pdbl(params, "temperature_delta"), pi32(params, "use_temp_range"),
                    pdbl(params, "temp_low"), pdbl(params, "temp_high"),
                    pi32(params, "enable_shift"), pi32(params, "enable_intensity"),
                    pi32(params, "enable_broadening"), pi32(params, "region_specific"), axis,
                    n_axis);
            },
            n4m_augmentation_temperature_apply, n4m_augmentation_temperature_destroy, X, O);
    } else if (current_ == "augmentation.environmental.moisture") {
        direct_apply<n4m_aug_moisture_handle_t>(
            params,
            [&](n4m_aug_moisture_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_moisture_create(
                    h, rng, pdbl(params, "water_activity_delta"), pi32(params, "use_aw_range"),
                    pdbl(params, "aw_low"), pdbl(params, "aw_high"),
                    pdbl(params, "reference_water_activity"), pdbl(params, "free_water_fraction"),
                    pdbl(params, "bound_water_shift"), pdbl(params, "moisture_content"),
                    pi32(params, "enable_shift"), pi32(params, "enable_intensity"), axis, n_axis);
            },
            n4m_augmentation_moisture_apply, n4m_augmentation_moisture_destroy, X, O);
    } else if (current_ == "augmentation.scattering.particle_size") {
        direct_apply<n4m_aug_particle_size_handle_t>(
            params,
            [&](n4m_aug_particle_size_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_particle_size_create(
                    h, rng, pdbl(params, "mean_size_um"), pdbl(params, "size_variation_um"),
                    pi32(params, "use_size_range"), pdbl(params, "size_range_low_um"),
                    pdbl(params, "size_range_high_um"), pdbl(params, "reference_size_um"),
                    pdbl(params, "wavelength_exponent"), pdbl(params, "size_effect_strength"),
                    pi32(params, "include_path_length"), pdbl(params, "path_length_sensitivity"),
                    axis, n_axis);
            },
            n4m_augmentation_particle_size_apply, n4m_augmentation_particle_size_destroy, X, O);
    } else if (current_ == "augmentation.edge_artifacts.detector_rolloff") {
        const n4m_matrix_view_t wl = view(axis, 1, n_axis);
        direct_apply<n4m_aug_detector_rolloff_handle_t>(
            params,
            [&](n4m_aug_detector_rolloff_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_detector_rolloff_create(
                    h, rng, pi32(params, "detector_model"), pdbl(params, "effect_strength"),
                    pdbl(params, "noise_amplification"),
                    pi32(params, "include_baseline_distortion"));
            },
            [&](const n4m_aug_detector_rolloff_handle_t* h, n4m_matrix_view_t x,
                n4m_matrix_view_t o) { return n4m_augmentation_detector_rolloff_apply(h, x, wl, o); },
            n4m_augmentation_detector_rolloff_destroy, X, O);
    } else if (current_ == "augmentation.edge_artifacts.stray_light") {
        // No axis input: the released entry point still takes one, as the runner does.
        std::vector<double> channels(static_cast<std::size_t>(X.cols));
        for (std::size_t j = 0; j < channels.size(); ++j) channels[j] = static_cast<double>(j);
        const n4m_matrix_view_t wl = view(channels.data(), 1, X.cols);
        direct_apply<n4m_aug_stray_light_handle_t>(
            params,
            [&](n4m_aug_stray_light_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_stray_light_create(
                    h, rng, pdbl(params, "stray_light_fraction"), pdbl(params, "edge_enhancement"),
                    pdbl(params, "edge_width"), pi32(params, "include_peak_truncation"));
            },
            [&](const n4m_aug_stray_light_handle_t* h, n4m_matrix_view_t x, n4m_matrix_view_t o) {
                return n4m_augmentation_stray_light_apply(h, x, wl, o);
            },
            n4m_augmentation_stray_light_destroy, X, O);
    } else if (current_ == "augmentation.edge_artifacts.edge_artifacts") {
        const n4m_matrix_view_t wl = view(axis, 1, n_axis);
        const int32_t flags = (pint(params, "detector_roll_off") != 0 ? 0x1 : 0) |
                              (pint(params, "stray_light") != 0 ? 0x2 : 0) |
                              (pint(params, "edge_curvature") != 0 ? 0x4 : 0) |
                              (pint(params, "truncated_peaks") != 0 ? 0x8 : 0);
        direct_apply<n4m_aug_edge_artifacts_handle_t>(
            params,
            [&](n4m_aug_edge_artifacts_handle_t** h, n4m_rng_pcg64_state_t* rng) {
                return n4m_augmentation_edge_artifacts_create(
                    h, rng, flags, pdbl(params, "overall_strength"), pi32(params, "detector_model"));
            },
            [&](const n4m_aug_edge_artifacts_handle_t* h, n4m_matrix_view_t x, n4m_matrix_view_t o) {
                return n4m_augmentation_edge_artifacts_apply(h, x, wl, o);
            },
            n4m_augmentation_edge_artifacts_destroy, X, O);
    } else {
        throw std::runtime_error("no direct entry point for augmenter @" + current_);
    }
    return out;
}

// "X": the augmented rows, equal to the direct entry point's; "Y" exactly
// when the method mixes targets (y given), with the rows of "X".
void check_augmenter(const n4m_params_t* params, const n4m_fit_inputs_v1_t& in,
                     const n4m_method_result_t* result) {
    const double* data = nullptr;
    int64_t rows = 0, cols = 0;
    CHECK(n4m_method_result_get_double_matrix(result, "X", &data, &rows, &cols) == N4M_OK);
    CHECK(rows == kRows && cols == kCols);
    for (int64_t i = 0; i < rows * cols; ++i) CHECK(std::isfinite(data[i]));
    if (current_ == "augmentation.noise.detector_noise") {
        // No released entry point. EMVA 1288: the variance of n electrons is n + read^2.
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = 0; j < cols; ++j) {
                const double x = static_cast<const double*>(
                    in.X->data)[i * in.X->row_stride + j * in.X->col_stride];
                const double n = pdbl(params, "reference_electrons") * std::pow(10.0, -x);
                const double read = pdbl(params, "read_noise");
                CHECK(data[i * cols + j] != x);
                CHECK(std::fabs(data[i * cols + j] - x) < 6.0 * std::sqrt(n + read * read) / n / 2.3);
            }
        }
        return;
    }
    int32_t n_folds = 0;
    CHECK(n4m_method_result_get_n_folds(result, &n_folds) == N4M_ERR_INVALID_ARGUMENT);
    // The positional dispatcher uses channel indices. Compare that call
    // on the axis-free pass. Irregular grids have independent equation tests.
    if (!in.axis || (current_ != "augmentation.drift.linear_drift" &&
                     current_ != "augmentation.drift.poly_drift" &&
                     current_ != "augmentation.scattering.batch_effect")) {
        const std::vector<double> direct = direct_augmentation(params, in);
        CHECK(same_bits(direct.data(), data, direct.size()));
    }
    int32_t entries = 0;
    CHECK(n4m_method_result_entry_count(result, &entries) == N4M_OK);
    const double* y = nullptr;
    const n4m_status_t has_y = n4m_method_result_get_double_matrix(result, "Y", &y, &rows, &cols);
    if (in.Y == nullptr) {
        CHECK(entries == 1 && has_y != N4M_OK);
        return;
    }
    CHECK(entries == 2 && has_y == N4M_OK && rows == kRows && cols == in.Y->cols);
    for (int64_t i = 0; i < rows * cols; ++i) CHECK(std::isfinite(y[i]));
}

// Target mixing uses the draw that mixes X: with y := X, "Y" equals "X"
// bitwise, row for row.
void check_target_mixing(n4m_context_t* ctx, int32_t index, const n4m_params_t* params,
                         const n4m_fit_inputs_v1_t& in) {
    n4m_fit_inputs_v1_t paired = in;
    paired.Y = in.X;
    ResultPtr r;
    CHECK(n4m_procedure_run(ctx, index, params, &paired, &r.p) == N4M_OK);
    const double *x = nullptr, *y = nullptr;
    int64_t xr = 0, xc = 0, yr = 0, yc = 0;
    CHECK(n4m_method_result_get_double_matrix(r.p, "X", &x, &xr, &xc) == N4M_OK);
    CHECK(n4m_method_result_get_double_matrix(r.p, "Y", &y, &yr, &yc) == N4M_OK);
    CHECK(xr == yr && xc == yc && same_bits(x, y, static_cast<size_t>(xr * xc)));
    // Mixed targets are convex combinations of two input targets.
    const n4m_matrix_view_t& Y = *in.Y;
    ResultPtr own;
    CHECK(n4m_procedure_run(ctx, index, params, &in, &own.p) == N4M_OK);
    CHECK(n4m_method_result_get_double_matrix(own.p, "Y", &y, &yr, &yc) == N4M_OK);
    const auto* targets = static_cast<const double*>(Y.data);
    const auto [lo, hi] = std::minmax_element(targets, targets + Y.rows * Y.cols);
    for (int64_t i = 0; i < yr * yc; ++i) CHECK(y[i] >= *lo - 1e-12 && y[i] <= *hi + 1e-12);
}

// Augmenters whose kernels hold nanometre constants: the axis must be a
// finite, strictly increasing wavelength grid.
const std::set<std::string> kNanometreAugmenters = {
    "augmentation.environmental.temperature", "augmentation.environmental.moisture",
    "augmentation.scattering.particle_size", "augmentation.edge_artifacts.detector_rolloff",
    "augmentation.edge_artifacts.edge_artifacts"};

// Statistics, clustering and assignment roles whose operands are p-values,
// label vectors, coordinates or cost matrices rather than the standard
// spectra: n4m_statistics_procedure_tests qualifies them with inputs of their
// own shapes, so this sweep only counts them.
const std::set<std::string> kStatisticsRoles = {
    "diagnostics.adjusted_rand_index", "diagnostics.bh_adjust", "diagnostics.classification_metrics",
    "diagnostics.cluster_jaccard_matrix", "diagnostics.correlation_test",
    "diagnostics.energy_distance", "diagnostics.factor_association_exact",
    "diagnostics.group_means", "diagnostics.hdbscan", "diagnostics.holm_adjust",
    "diagnostics.model_comparison", "diagnostics.linear_sum_assignment",
    "diagnostics.paired_bootstrap", "diagnostics.pca_monitor",
    "diagnostics.permanova",
    "diagnostics.preflight_pca", "diagnostics.preflight_repeatability", "diagnostics.preflight_snv",
    "diagnostics.preflight_noise_proxy", "diagnostics.preflight_factor_association",
    "diagnostics.permdisp", "diagnostics.regression_scores", "diagnostics.variance_components"};

void check_nanometre_axis(n4m_context_t* ctx, int32_t index, const n4m_params_t* params,
                          const n4m_fit_inputs_v1_t& in) {
    std::vector<double> decreasing(in.axis, in.axis + in.n_axis);
    std::reverse(decreasing.begin(), decreasing.end());
    std::vector<double> repeated(in.axis, in.axis + in.n_axis);
    repeated.at(5) = repeated.at(4);
    std::vector<double> not_finite(in.axis, in.axis + in.n_axis);
    not_finite.at(3) = std::nan("");
    for (const auto* axis : {&decreasing, &repeated, &not_finite}) {
        n4m_fit_inputs_v1_t bad = in;
        bad.axis = axis->data();
        ResultPtr r;
        CHECK(n4m_procedure_run(ctx, index, params, &bad, &r.p) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::strstr(n4m_context_last_error(ctx), "nm") != nullptr);
        CHECK(r.p == nullptr);
    }
}

// ---- Generic procedures ----------------------------------------------------

using Direct = std::function<void(n4m_context_t*, const n4m_params_t*,
                                  const n4m_fit_inputs_v1_t&, const n4m_method_result_t*)>;

n4m_config_t* pls_config(const n4m_params_t* p) {
    n4m_config_t* cfg = nullptr;
    CHECK(n4m_config_create(&cfg) == N4M_OK);
    if (has_param(p, "n_components")) {
        CHECK(n4m_config_set_n_components(cfg, pi32(p, "n_components")) == N4M_OK);
    }
    CHECK(n4m_config_set_center_x(cfg, pi32(p, "center_x")) == N4M_OK);
    CHECK(n4m_config_set_scale_x(cfg, pi32(p, "scale_x")) == N4M_OK);
    CHECK(n4m_config_set_center_y(cfg, pi32(p, "center_y")) == N4M_OK);
    CHECK(n4m_config_set_scale_y(cfg, pi32(p, "scale_y")) == N4M_OK);
    return cfg;
}

// Runs a direct entry point returning a MethodResult and compares every
// named output with the procedure's.
void same_as(const n4m_method_result_t* procedure,
             const std::function<n4m_status_t(n4m_method_result_t**)>& direct) {
    ResultPtr expected;
    CHECK(direct(&expected.p) == N4M_OK);
    CHECK(same_result(expected.p, procedure));
}

void outlier_statistic(const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
                       const n4m_method_result_t* r, const char* name,
                       n4m_status_t (*fn)(n4m_matrix_view_t, int32_t, double, double*, int64_t,
                                          double*)) {
    std::vector<double> values(kRows);
    double ucl = 0.0;
    CHECK(fn(*in.X, pi32(p, "n_components"), pdbl(p, "alpha"), values.data(), kRows, &ucl) ==
          N4M_OK);
    const double* data = nullptr;
    int64_t rows = 0, cols = 0;
    CHECK(n4m_method_result_get_double_matrix(r, name, &data, &rows, &cols) == N4M_OK);
    CHECK(rows == 1 && cols == kRows && same_bits(values.data(), data, values.size()));
    CHECK(scalar_is(r, "ucl", ucl));
}

const std::map<std::string, Direct>& generic_checks() {
    static const std::map<std::string, Direct> checks = {
        {"diagnostics.paired_distances",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             CHECK(scalar_is(r, "mean", 0) && scalar_is(r, "missing_count", 0));
             CHECK(r->double_arrays.at("distances").size() == static_cast<size_t>(in.X->rows));
         }},
        {"diagnostics.repetition_spread",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto* x = static_cast<const double*>(in.X->data);
             const auto& d = r->double_arrays.at("distances");
             for (size_t i = 0; i < d.size(); i += 2) {
                 double norm = 0;
                 for (size_t j = 0; j < kCols; ++j)
                     norm = std::hypot(norm, x[i * kCols + j] - x[(i + 1) * kCols + j]);
                 CHECK(std::abs(d[i] - norm / 2) < 1e-13);
                 CHECK(std::abs(d[i + 1] - norm / 2) < 1e-13);
             }
         }},
        {"model_selection.ranking",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto* mask = static_cast<const double*>(in.X_target->data);
             std::vector<uint8_t> present(mask, mask + in.X->rows * in.X->cols);
             n4m_ranking_options_v1_t options{};
             CHECK(n4m_ranking_options_init_v1(&options) == N4M_OK);
             std::vector<double> candidates(in.X->cols * 10), summary(9);
             CHECK(n4m_ranking_compute_v1(in.X, present.data(), &options, candidates.data(),
                                          candidates.size(), summary.data(), summary.size()) == N4M_OK);
             n4m_method_result_s expected;
             expected.set_double_matrix("candidates", std::move(candidates), in.X->cols, 10);
             expected.set_double_matrix("summary", std::move(summary), 1, 9);
             CHECK(same_result(&expected, r));
         }},
        {"model_selection.relative_gain",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto* values = static_cast<const double*>(in.X->data);
             std::vector<double> baseline(in.X->rows), candidate(in.X->rows), variance(in.X->rows);
             for (int64_t row = 0; row < in.X->rows; ++row) {
                 baseline[row] = values[row * 3];
                 candidate[row] = values[row * 3 + 1];
                 variance[row] = values[row * 3 + 2];
             }
             std::vector<uint8_t> present(in.labels, in.labels + in.n_labels);
             double values_out[8]{};
             CHECK(n4m_ranking_relative_gain_v1(baseline.data(), candidate.data(), present.data(),
                                                variance.data(), in.X->rows, values_out, 8) == N4M_OK);
             const char* names[] = {"n", "mean_gain", "sample_sd", "pooled_gain",
                                    "standard_error", "tau_squared", "q", "i_squared"};
             CHECK(r->scalars.size() == 8);
             for (size_t i = 0; i < 8; ++i) CHECK(scalar_is(r, names[i], values_out[i]));
         }},
        {"model_selection.normalize_loss",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             std::vector<double> ratios(in.X->rows);
             CHECK(n4m_component_normalize_loss_v1(static_cast<const double*>(in.X->data),
                                                  static_cast<const double*>(in.Y->data),
                                                  in.X->rows, ratios.data()) == N4M_OK);
             n4m_method_result_s expected;
             expected.set_double_matrix("loss_ratios", std::move(ratios), in.X->rows, 1);
             CHECK(same_result(&expected, r));
         }},
        {"diagnostics.approximate_press",
         [](n4m_context_t* ctx, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_config_t* cfg = nullptr;
             CHECK(n4m_config_create(&cfg) == N4M_OK);
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_metrics_approximate_press_compute(ctx, cfg, in.X, in.Y,
                                                              pi32(p, "max_components"), out);
             });
             n4m_config_destroy(cfg);
         }},
        {"diagnostics.model_selection",
         [](n4m_context_t* ctx, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_metrics_one_se_rule_compute(
                     ctx, static_cast<const double*>(in.X->data), static_cast<int32_t>(kComponents),
                     static_cast<int32_t>(kFolds), out);
             });
         }},
        {"diagnostics.pls_diagnostics",
         [](n4m_context_t* ctx, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_config_t* cfg = pls_config(p);
             CHECK(n4m_config_set_store_scores(cfg, 1) == N4M_OK);
             n4m_model_t* model = nullptr;
             CHECK(n4m_model_fit(ctx, cfg, in.X, in.Y, &model) == N4M_OK);
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_metrics_pls_diagnostics_compute(
                     ctx, model, in.X_target ? in.X_target : in.X, in.X, out);
             });
             n4m_model_destroy(model);
             n4m_config_destroy(cfg);
         }},
        {"diagnostics.pls_monitoring",
         [](n4m_context_t* ctx, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_config_t* cfg = pls_config(p);
             CHECK(n4m_config_set_store_scores(cfg, 1) == N4M_OK);
             n4m_model_t* model = nullptr;
             CHECK(n4m_model_fit(ctx, cfg, in.X, in.Y, &model) == N4M_OK);
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_metrics_pls_monitoring_run(ctx, model, in.X, in.X_target,
                                                       pdbl(p, "alpha"), out);
             });
             n4m_model_destroy(model);
             n4m_config_destroy(cfg);
         }},
        {"diagnostics.regression_metrics",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             using Metric = n4m_status_t (*)(const double*, const double*, int64_t, double*);
             const std::pair<const char*, Metric> metrics[] = {
                 {"rmse", n4m_metrics_regression_metrics_rmse},
                 {"mae", n4m_metrics_regression_metrics_mae},
                 {"bias", n4m_metrics_regression_metrics_bias},
                 {"sep", n4m_metrics_regression_metrics_sep},
                 {"rpd", n4m_metrics_regression_metrics_rpd},
                 {"rpiq", n4m_metrics_regression_metrics_rpiq},
                 {"r2", n4m_metrics_regression_metrics_r2},
                 {"nrmse", n4m_metrics_regression_metrics_nrmse}};
             CHECK(r->scalars.size() == 8);
             for (const auto& [name, fn] : metrics) {
                 double v = 0.0;
                 CHECK(fn(static_cast<const double*>(in.Y->data),
                          static_cast<const double*>(in.X->data), kRows, &v) == N4M_OK);
                 CHECK(scalar_is(r, name, v));
             }
         }},
        {"aom_pop.linear_stack_compress",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             auto bias = doubles(p, "base_intercepts");
             auto weights = doubles(p, "meta_weights");
             auto meta = doubles(p, "meta_intercept");
             std::vector<double> coef(static_cast<size_t>(in.X->rows)), intercept(1);
             const n4m_matrix_view_t B = view(bias.data(), 1, kCols);
             const n4m_matrix_view_t W = view(weights.data(), kCols, 1);
             const n4m_matrix_view_t M = view(meta.data(), 1, 1);
             n4m_matrix_view_t C = view(coef.data(), in.X->rows, 1);
             n4m_matrix_view_t I = view(intercept.data(), 1, 1);
             CHECK(n4m_ensemble_linear_stack_compress(in.X, &B, &W, &M, &C, &I) == N4M_OK);
             const double* data = nullptr;
             int64_t rows = 0, cols = 0;
             CHECK(n4m_method_result_get_double_matrix(r, "coefficients", &data, &rows, &cols) ==
                   N4M_OK);
             CHECK(rows == in.X->rows && cols == 1 && same_bits(coef.data(), data, coef.size()));
             CHECK(n4m_method_result_get_double_matrix(r, "intercept", &data, &rows, &cols) ==
                   N4M_OK);
             CHECK(rows == 1 && cols == 1 && same_bits(intercept.data(), data, 1));
         }},
        {"diagnostics.spectral_reference_qc",
         [](n4m_context_t*,
            const n4m_params_t*,
            const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto& ref = r->double_arrays.at("reference");
             for (int64_t j = 0; j < in.X->cols; ++j) {
                 double expected = 0;
                 for (int64_t i = 0; i < in.X->rows; ++i)
                     expected += static_cast<const double*>(
                                     in.X->data)[i * in.X->row_stride + j * in.X->col_stride]
                                 / static_cast<double>(in.X->rows);
                 CHECK(std::abs(ref[static_cast<size_t>(j)] - expected) < 1e-12);
             }
             CHECK(scalar_is(r, "rms_n", static_cast<double>(in.X->rows)));
         }},
        {"diagnostics.spectral_events_qc",
         [](n4m_context_t*,
            const n4m_params_t*,
            const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             CHECK(scalar_is(
                 r, "global_jump_eligible", static_cast<double>(in.X->rows * (in.X->cols - 1))));
             CHECK(r->int_arrays.at("declared_clip_fraction_status")[0] == 5);
             CHECK(r->scalars.count("global_declared_clip_fraction") == 0);
         }},
        {"diagnostics.spectral_population_events_qc",
         [](n4m_context_t*,
            const n4m_params_t*,
            const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             // Every complete pair/triple is evaluated across the kRows >= 5 spectra.
             CHECK(scalar_is(
                 r, "global_jump_eligible", static_cast<double>(in.X->rows * (in.X->cols - 1))));
             CHECK(scalar_is(
                 r, "global_spike_eligible", static_cast<double>(in.X->rows * (in.X->cols - 2))));
             const auto& evaluated = r->int_arrays.at("spike_band_evaluated");
             CHECK(evaluated.size() == static_cast<size_t>(in.X->cols));
             CHECK(evaluated.front() == 0 && evaluated.back() == 0 && evaluated[1] == in.X->rows);
         }},
        {"diagnostics.spectral_noise_proxy",
         [](n4m_context_t*,
            const n4m_params_t*,
            const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             double expected = 0;
             for (int64_t i = 0; i < in.X->rows; ++i)
                 for (int64_t j = 0; j < in.X->cols; ++j)
                     expected += std::abs(static_cast<const double*>(
                                     in.X->data)[i * in.X->row_stride + j * in.X->col_stride])
                                 / static_cast<double>(in.X->rows * in.X->cols);
             CHECK(std::abs(r->scalars.at("global_signal_mean_abs") - expected) < 1e-12);
             CHECK(r->int_arrays.at("global_noise_sigma_status")[0] == 0);
         }},
        {"diagnostics.local_density",
         [](n4m_context_t*,
            const n4m_params_t*,
            const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             CHECK(scalar_is(r, "reference_rows", static_cast<double>(in.X->rows)));
             CHECK(r->int_arrays.at("lof_status").size() == static_cast<size_t>(in.X->rows));
             for (double value : r->double_arrays.at("lof_values"))
                 CHECK(std::isfinite(value) && value > 0);
         }},
        {"diagnostics.pca_reference_qc",
         [](n4m_context_t*,
            const n4m_params_t*,
            const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto& mean = r->double_arrays.at("reference_mean");
             for (int64_t j = 0; j < in.X_target->cols; ++j) {
                 double expected = 0;
                 for (int64_t i = 0; i < in.X_target->rows; ++i)
                     expected +=
                         static_cast<const double*>(
                             in.X_target
                                 ->data)[i * in.X_target->row_stride + j * in.X_target->col_stride]
                         / static_cast<double>(in.X_target->rows);
                 CHECK(std::abs(mean[static_cast<size_t>(j)] - expected) < 1e-12);
             }
             CHECK(r->int_arrays.at("exact_full_moments_status")[0] == 6);
             CHECK(scalar_is(r, "solver_code", 1));
         }},
        {"utilities.finite_column_quantiles",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto& q = r->double_arrays.at("quantiles");
             const auto& counts = r->int64_arrays.at("finite_counts");
             CHECK(r->double_shapes.at("quantiles") == std::make_pair(int64_t{2}, in.X->cols));
             CHECK(counts.size() == static_cast<size_t>(in.X->cols));
             for (int64_t j = 0; j < in.X->cols; ++j) {
                 double lo = INFINITY, hi = -INFINITY;
                 for (int64_t i = 0; i < in.X->rows; ++i) {
                     const double value = static_cast<const double*>(in.X->data)[
                         i * in.X->row_stride + j * in.X->col_stride];
                     lo = std::min(lo, value);
                     hi = std::max(hi, value);
                 }
                 CHECK(q[static_cast<size_t>(j)] == lo);
                 CHECK(q[static_cast<size_t>(in.X->cols + j)] == hi);
                 CHECK(counts[static_cast<size_t>(j)] == in.X->rows);
             }
         }},
        {"utilities.concentration_sampler",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto& c = r->double_arrays.at("concentrations");
             const auto k = static_cast<size_t>(in.X->rows);
             CHECK(r->double_shapes.at("concentrations") ==
                   std::make_pair(pint(p, "n_samples"), in.X->rows));
             for (size_t i = 0; i < c.size(); i += k) {
                 double sum = 0.0;
                 for (size_t j = 0; j < k; ++j) {
                     CHECK(c[i + j] > 0.0);
                     sum += c[i + j];
                 }
                 CHECK(std::fabs(sum - 1.0) < 1e-15 * 4);
             }
         }},
        {"utilities.target_sampler",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto w = doubles(p, "coefficients");
             const auto& y = r->double_arrays.at("y");
             CHECK(y == r->double_arrays.at("y_noise_free") && y.size() == size_t(in.X->rows));
             for (int64_t i = 0; i < in.X->rows; ++i) {
                 double expected = 0.0;
                 for (int64_t j = 0; j < in.X->cols; ++j)
                     expected += w[static_cast<size_t>(j)] *
                                 static_cast<const double*>(
                                     in.X->data)[i * in.X->row_stride + j * in.X->col_stride];
                 CHECK(y[static_cast<size_t>(i)] == expected);
             }
         }},
        {"utilities.ragged_summary",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             // One packed point per sample: mean/min/max are X, std/duration
             // are zero, length/presence are one. This also exercises the
             // generic suite's determinism, column strides and input guards.
             const double* data = nullptr;
             int64_t rows = 0, cols = 0;
             CHECK(n4m_method_result_get_double_matrix(r, "features", &data, &rows, &cols) == N4M_OK);
             CHECK(rows == in.X->rows && cols == 4 * in.X->cols + 3);
             for (int64_t i = 0; i < rows; ++i) {
                 for (int64_t j = 0; j < in.X->cols; ++j) {
                     const double value = static_cast<const double*>(in.X->data)[
                         i * in.X->row_stride + j * in.X->col_stride];
                     CHECK(data[i * cols + 4 * j] == value);
                     CHECK(data[i * cols + 4 * j + 1] == 0.0);
                     CHECK(data[i * cols + 4 * j + 2] == value);
                     CHECK(data[i * cols + 4 * j + 3] == value);
                 }
                 CHECK(data[i * cols + 4 * in.X->cols] == 1.0);
                 CHECK(data[i * cols + 4 * in.X->cols + 1] == 0.0);
                 CHECK(data[i * cols + 4 * in.X->cols + 2] == 1.0);
             }
         }},
        {"utilities.hotelling_t2",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             outlier_statistic(p, in, r, "t2", n4m_outlier_detection_hotelling_t2);
             std::vector<double> values(kRows);
             double ucl = 0.0;
             int32_t rank = -1;
             CHECK(n4m_outlier_detection_hotelling_t2_resolved(
                       *in.X, pi32(p, "n_components"), pdbl(p, "alpha"), values.data(), kRows,
                       &ucl, &rank) == N4M_OK);
             CHECK(scalar_is(r, "n_components_used", static_cast<double>(rank)));
         }},
        {"utilities.q_residuals",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             outlier_statistic(p, in, r, "q", n4m_outlier_detection_q_residuals);
         }},
        {"utilities.moments",
         [](n4m_context_t* ctx, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_lowlevel_moments_compute(ctx, in.X, in.Y, out);
             });
         }},
        {"utilities.signal_type_detector",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_signal_type_t type = N4M_SIGNAL_UNKNOWN;
             double confidence = 0.0;
             char reason[256] = {0};
             CHECK(n4m_transform_signal_type_detector(*in.X, in.axis, in.n_axis,
                                                      pdbl(p, "confidence_threshold"), &type,
                                                      &confidence, reason) == N4M_OK);
             CHECK(scalar_is(r, "signal_type", static_cast<double>(type)));
             CHECK(scalar_is(r, "confidence", confidence));
         }},
        {"utilities.sweep",
         [](n4m_context_t* ctx, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_config_t* cfg = pls_config(p);
             const int32_t score_only = pi32(p, "score_only");
             CHECK(n4m_config_set_aom_score_only(cfg, score_only) == N4M_OK);
             CHECK(scalar_is(r, "score_only", static_cast<double>(score_only)));
             const auto lambdas = doubles(p, "ridge_lambdas");
             std::vector<int32_t> components, folds;
             for (int64_t k : ints(p, "pls_components")) components.push_back(static_cast<int32_t>(k));
             for (int64_t i = 0; i < in.n_fold_ids; ++i) {
                 folds.push_back(static_cast<int32_t>(in.fold_ids[i]));
             }
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_model_selection_sweep_run(
                     ctx, cfg, in.X, in.Y, folds.empty() ? pi32(p, "cv") : 0,
                     folds.empty() ? nullptr : folds.data(), in.n_fold_ids, lambdas.data(),
                     static_cast<int64_t>(lambdas.size()), components.data(),
                     static_cast<int64_t>(components.size()), pi32(p, "heads") + 1, out);
             });
             n4m_config_destroy(cfg);
         }},
        {"aom_pop.aom_chain_scores",
         [](n4m_context_t* ctx, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(
                 pls_config(p), n4m_config_destroy);
             CHECK(n4m_config_set_aom_score_only(config.get(), 1) == N4M_OK);
             const auto narrow = [p](const char* key) {
                 const auto values = ints(p, key);
                 return std::vector<int32_t>(values.begin(), values.end());
             };
             const auto chains = narrow("chain_offsets");
             const auto operators = narrow("op_kinds");
             const auto offsets = narrow("param_offsets");
             const auto values = doubles(p, "chain_params");
             const auto lambdas = doubles(p, "ridge_lambdas");
             const auto components = narrow("pls_components");
             const std::vector<int32_t> folds(in.fold_ids, in.fold_ids + in.n_fold_ids);
             same_as(r, [&](n4m_method_result_t** out) {
                 return n4m_model_selection_aom_chain_sweep_run(
                     ctx, config.get(), in.X, in.Y, 0, folds.data(), in.n_fold_ids,
                     chains.data(), chains.size(), operators.data(), operators.size(),
                     offsets.data(), offsets.size(), values.data(), values.size(),
                     lambdas.data(), lambdas.size(), components.data(), components.size(),
                     pi32(p, "heads") + 1, out);
             });
             CHECK(scalar_is(r, "score_only", 1.0));
         }},
        {"aom_pop.linear_ridge_grid",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const auto& x = *in.X;
             const auto* data = static_cast<const double*>(x.data);
             long double trace = 0;
             for (int64_t col = 0; col < x.cols; ++col) {
                 long double mean = 0;
                 for (int64_t row = 0; row < x.rows; ++row) {
                     mean += data[row * x.row_stride + col * x.col_stride];
                 }
                 mean /= x.rows;
                 for (int64_t row = 0; row < x.rows; ++row) {
                     const auto centered = data[row * x.row_stride + col * x.col_stride] - mean;
                     trace += centered * centered;
                 }
             }
             const auto expected = std::max(trace / x.rows, 1e-12L);
             double scale = 0;
             CHECK(n4m_method_result_get_scalar(r, "scale", &scale) == N4M_OK);
             CHECK(std::abs(scale - expected) <= expected * 1e-13);
             const double* alphas = nullptr;
             int64_t rows = 0, cols = 0;
             CHECK(n4m_method_result_get_double_matrix(r, "alphas", &alphas, &rows, &cols) == N4M_OK);
             CHECK(rows == 1 && cols == 50);
             CHECK(std::abs(alphas[0] - expected * 1e-6) <= expected * 1e-19);
             CHECK(std::abs(alphas[49] - expected * 1e6) <= expected * 1e-7);
             for (int64_t i = 1; i < cols; ++i) CHECK(alphas[i - 1] < alphas[i]);
         }},
        {"models.local.local_ridge",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const double* pred = nullptr;
             int64_t n = 0, q = 0;
             CHECK(n4m_method_result_get_double_matrix(r, "predictions", &pred, &n, &q) == N4M_OK);
             CHECK(n == in.X_target->rows && q == in.Y->cols);
             for (int64_t i = 0; i < n * q; ++i) CHECK(std::isfinite(pred[i]));
         }},
        {"models.pls.dynamic_pls",
         [](n4m_context_t*, const n4m_params_t*, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             const double *pred = nullptr, *coef = nullptr, *offset = nullptr;
             int64_t n = 0, q = 0, a = 0, b = 0;
             CHECK(n4m_method_result_get_double_matrix(r, "predictions", &pred, &n, &q) == N4M_OK);
             CHECK(n == in.X_target->rows - 1 && q == in.Y->cols);
             CHECK(n4m_method_result_get_double_matrix(r, "coefficients", &coef, &a, &b) == N4M_OK);
             CHECK(a == 2 * in.X->cols && b == q);
             CHECK(n4m_method_result_get_double_matrix(r, "intercept", &offset, &a, &b) == N4M_OK);
             const auto* z = static_cast<const double*>(in.X_target->data);
             for (int64_t i = 0; i < n; ++i) {
                 double value = offset[0];
                 for (int64_t lag = 0; lag <= 1; ++lag)
                     for (int64_t j = 0; j < in.X->cols; ++j)
                         value += z[(i + 1 - lag) * in.X_target->row_stride + j * in.X_target->col_stride]
                                  * coef[(lag * in.X->cols + j) * q];
                 CHECK(std::abs(value - pred[i * q]) < 1e-12);
             }
         }},
        {"utilities.transfer_metrics",
         [](n4m_context_t*, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_transfer_metrics_v2_t m{};
             CHECK(n4m_domain_adaptation_transfer_metrics_compute_v2(
                       *in.X, *in.X_target, pi32(p, "n_components"), pi32(p, "k_neighbors"),
                       static_cast<uint64_t>(pint(p, "seed")), 0, &m) == N4M_OK);
             CHECK(r->scalars.size() == 10);
             CHECK(scalar_is(r, "covariance_similarity", m.covariance_similarity));
             CHECK(scalar_is(r, "centroid_distance", m.centroid_distance));
             CHECK(scalar_is(r, "cka_similarity", m.cka_similarity));
             CHECK(scalar_is(r, "grassmann_distance", m.grassmann_distance));
             CHECK(scalar_is(r, "rv_coefficient", m.rv_coefficient));
             CHECK(scalar_is(r, "procrustes_disparity", m.procrustes_disparity));
             CHECK(scalar_is(r, "trustworthiness", m.trustworthiness));
             CHECK(scalar_is(r, "spread_distance", m.spread_distance));
             CHECK(scalar_is(r, "evr_source", m.evr_source));
             CHECK(scalar_is(r, "evr_target", m.evr_target));
         }},
        // The nine measures of the chain without a step, and the session with
        // no candidate give the same bits.
        {"utilities.transfer_choice",
         [](n4m_context_t* ctx, const n4m_params_t* p, const n4m_fit_inputs_v1_t& in,
            const n4m_method_result_t* r) {
             n4m_transfer_choice_options_v1_t options{};
             CHECK(n4m_transfer_choice_options_init_v1(&options) == N4M_OK);
             CHECK(options.n_components == pint(p, "n_components"));
             options.seed = static_cast<uint64_t>(pint(p, "seed"));
             n4m_transfer_choice_t* choice = nullptr;
             ResultPtr raw;
             CHECK(n4m_transfer_choice_create_v1(ctx, in.X, in.X_target, nullptr, nullptr, 0,
                                                 &options, &choice) == N4M_OK);
             CHECK(n4m_transfer_choice_result_v1(ctx, choice, &raw.p) == N4M_OK);
             n4m_transfer_choice_destroy(choice);
             const double *own = nullptr, *all = nullptr;
             int64_t rows = 0, cols = 0;
             CHECK(n4m_method_result_get_double_matrix(r, "raw_measures", &all, &rows, &cols) ==
                   N4M_OK);
             CHECK(n4m_method_result_get_double_matrix(raw.p, "measures", &own, &rows, &cols) ==
                   N4M_OK);
             CHECK(rows == 1 && cols == 9 && same_bits(own, all, 9));
         }},
    };
    return checks;
}

// ---- Conformance -----------------------------------------------------------

// Parameters without a default, sized for the test X; false when none.
bool fill_required(int32_t index, n4m_params_t* params) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    if (std::strcmp(info.method_id, "aom_pop.aom_chain_scores") == 0) {
        const int64_t chains[] = {0, 1, 2};
        const int64_t kinds[] = {N4M_OP_IDENTITY, N4M_OP_FINITE_DIFFERENCE};
        const int64_t offsets[] = {0, 0, 1};
        const double order[] = {1.0};
        CHECK(n4m_params_set_int_array(params, "chain_offsets", chains, 3) == N4M_OK);
        CHECK(n4m_params_set_int_array(params, "op_kinds", kinds, 2) == N4M_OK);
        CHECK(n4m_params_set_int_array(params, "param_offsets", offsets, 3) == N4M_OK);
        CHECK(n4m_params_set_double_array(params, "chain_params", order, 1) == N4M_OK);
        return true;
    }
    bool any = false;
    for (int32_t k = 0; k < info.n_params; ++k) {
        n4m_param_info_v1_t pi{};
        pi.struct_size = sizeof(pi);
        CHECK(n4m_method_param_info_v1(index, k, &pi) == N4M_OK);
        if (pi.has_default) continue;
        any = true;
        if (std::strcmp(info.method_id, "utilities.finite_column_quantiles") == 0) {
            const double probabilities[] = {0.0, 1.0};
            CHECK(n4m_params_set_double_array(params, pi.name, probabilities, 2) == N4M_OK);
            continue;
        }
        if (std::strcmp(info.method_id, "utilities.ragged_summary") == 0 &&
            std::strcmp(pi.name, "offsets") == 0) {
            std::vector<int64_t> offsets;
            for (int64_t i = 0; i <= kRows; ++i) offsets.push_back(i);
            CHECK(n4m_params_set_int_array(params, pi.name, offsets.data(),
                                          static_cast<int64_t>(offsets.size())) == N4M_OK);
            continue;
        }
        if (std::strcmp(pi.name, "n_samples") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 25) == N4M_OK);
            continue;
        }
        // Linear stack compression of the X columns (base outputs) into one target.
        std::vector<double> v;
        if (std::strcmp(pi.name, "base_intercepts") == 0 ||
            std::strcmp(pi.name, "coefficients") == 0 ||
            std::strcmp(pi.name, "meta_weights") == 0) {
            for (int64_t j = 0; j < kCols; ++j) v.push_back(0.1 * static_cast<double>(j) - 1.0);
        } else if (std::strcmp(pi.name, "meta_intercept") == 0) {
            v.push_back(0.5);
        } else {
            throw std::runtime_error(std::string("no test value for required parameter ") +
                                     pi.name + " @" + current_);
        }
        CHECK(n4m_params_set_double_array(params, pi.name, v.data(),
                                          static_cast<int64_t>(v.size())) == N4M_OK);
    }
    return any;
}

n4m_status_t run(n4m_context_t* ctx, int32_t index, const n4m_params_t* params,
                 const n4m_fit_inputs_v1_t& in, ResultPtr& out) {
    return n4m_procedure_run(ctx, index, params, &in, &out.p);
}

struct Counts {
    int splitters = 0, augmenters = 0, generic = 0, target_mixing = 0, nanometre = 0,
        statistics = 0;
};

void conformance(n4m_context_t* ctx, const Inputs& inputs, int32_t index, int32_t estimator_index,
                 Counts& counts) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    current_ = info.method_id;
    if (info.kind != N4M_METHOD_PROCEDURE) return;
    if (kStatisticsRoles.count(current_) != 0) {
        ++counts.statistics;
        return;
    }

    const uint32_t role = info.roles;
    CHECK(role == N4M_ROLE_SPLITTER || role == N4M_ROLE_AUGMENTER || role == N4M_ROLE_GENERIC);
    CHECK(info.capabilities == 0 && std::strcmp(info.state_format, "") == 0);
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, info.method_id, nullptr, &est) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(est == nullptr);

    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    struct ParamsGuard {
        n4m_params_t* p;
        ~ParamsGuard() { n4m_params_destroy(p); }
    } guard{params};
    if (current_ == "utilities.genomic.pedigree" || current_ == "utilities.genomic.single_step") {
        const bool pedigree = current_ == "utilities.genomic.pedigree";
        double values[] = {1, 0.5, 0.5, 1}, marker = 1.2;
        int64_t ids[] = {0, 1}, parents[] = {2, 0};
        const char* names[] = {"a", "b", "0"};
        n4m_matrix_view_t A{}, G{}, id{}, parent{};
        CHECK(n4m_matrix_view_init_rowmajor(&A, values, 2, 2, N4M_DTYPE_F64) == N4M_OK);
        CHECK(n4m_matrix_view_init_rowmajor(&G, &marker, 1, 1, N4M_DTYPE_F64) == N4M_OK);
        CHECK(n4m_matrix_view_init_rowmajor(&id, ids, 2, 1, N4M_DTYPE_I64) == N4M_OK);
        CHECK(n4m_matrix_view_init_rowmajor(&parent, parents, 2, 1, N4M_DTYPE_I64) == N4M_OK);
        const uint32_t size = sizeof(n4m_named_input_v1_t);
        // b is a selfed offspring of a.
        n4m_named_input_v1_t rows[] = {
            {size, N4M_NAMED_FACTOR, "id", &id, names, 3, nullptr, 0},
            {size, N4M_NAMED_FACTOR, "mother", &parent, names, 3, nullptr, 0},
            {size, N4M_NAMED_FACTOR, "father", &parent, names, 3, nullptr, 0}};
        n4m_named_input_v1_t kernels[] = {{size, N4M_NAMED_KERNEL, "A", &A, names, 2, nullptr, 0},
                                          {size, N4M_NAMED_KERNEL, "G", &G, names, 1, nullptr, 0}};
        // One genotyped individual has no contrast to align.
        if (!pedigree) CHECK(n4m_params_set_bool(params, "align", 0) == N4M_OK);
        n4m_fit_inputs_v1_t named{};
        named.struct_size = sizeof(named);
        ResultPtr out, replay;
        CHECK(run(ctx, index, params, named, out) == N4M_ERR_INVALID_ARGUMENT);
        named.named = pedigree ? rows : kernels;
        named.n_named = pedigree ? 3 : 2;
        CHECK(run(ctx, index, params, named, out) == N4M_OK);
        CHECK(run(ctx, index, params, named, replay) == N4M_OK);
        CHECK(same_result(out.p, replay.p));
        const double* matrix = nullptr;
        int64_t n = 0, p = 0;
        CHECK(n4m_method_result_get_double_matrix(out.p, "relationship", &matrix, &n, &p) == N4M_OK);
        CHECK(n == 2 && p == 2);
        // G* = 0.95 * 1.2 + 0.05, and b follows a with regression 0.5.
        const double first = pedigree ? 1 : 1.19;
        const double cross = pedigree ? 1 : 0.5 * first, last = pedigree ? 1.5 : 0.75 + 0.25 * first;
        CHECK(std::fabs(matrix[0] - first) < 1e-12 && std::fabs(matrix[1] - cross) < 1e-12);
        CHECK(std::fabs(matrix[3] - last) < 1e-12);
        ++counts.generic;
        return;
    }
    if (current_.find(".genomic.") != std::string::npos) {
        bool panel = current_ == "diagnostics.genomic.panel_stability";
        bool rank = current_ == "utilities.genomic.candidate_rank";
        double values[] = {1, 0, 0, 1};
        int64_t code[] = {0, 1}, same[] = {0, 0};
        const char* first[] = {"a", "b"};
        const char* second[] = {"c", "d"};
        n4m_matrix_view_t x{}, f{}, g{};
        CHECK(n4m_matrix_view_init_rowmajor(&x, values, 2, rank ? 1 : 2, N4M_DTYPE_F64) == N4M_OK);
        CHECK(n4m_matrix_view_init_rowmajor(&f, code, 2, 1, N4M_DTYPE_I64) == N4M_OK);
        CHECK(n4m_matrix_view_init_rowmajor(&g, same, 2, 1, N4M_DTYPE_I64) == N4M_OK);
        n4m_named_input_v1_t fields[] = {
            {sizeof(n4m_named_input_v1_t),
             N4M_NAMED_FACTOR,
             panel  ? "chromosome"
             : rank ? "id"
                    : "mother",
             &f,
             first,
             2,
             nullptr,
             0},
            {sizeof(n4m_named_input_v1_t), N4M_NAMED_FACTOR, "father", &g, second, 2, nullptr, 0}};
        n4m_fit_inputs_v1_t named{};
        named.struct_size = sizeof(named);
        named.X = &x;
        ResultPtr out, replay;
        CHECK(run(ctx, index, params, named, out) == N4M_ERR_INVALID_ARGUMENT);
        named.named = fields;
        named.n_named = rank || panel ? 1 : 2;
        CHECK(run(ctx, index, params, named, out) == N4M_OK);
        CHECK(run(ctx, index, nullptr, named, replay) == N4M_OK);
        CHECK(same_result(out.p, replay.p));
        ++counts.generic;
        return;
    }
    // Seeds are parameters: a non-default one must reach the kernel.
    if (role == N4M_ROLE_AUGMENTER) CHECK(has_param(params, "seed"));
    if (has_param(params, "seed")) CHECK(n4m_params_set_int(params, "seed", 7) == N4M_OK);
    // Exercise the random temperature and water-activity ranges.
    if (current_ == "augmentation.environmental.temperature") {
        CHECK(n4m_params_set_bool(params, "use_temp_range", 1) == N4M_OK);
    }
    if (current_ == "utilities.transfer_metrics") {
        CHECK(n4m_params_set_int(params, "k_neighbors", 3) == N4M_OK);
    }
    if (current_ == "augmentation.environmental.moisture") {
        CHECK(n4m_params_set_bool(params, "use_aw_range", 1) == N4M_OK);
    }
    CHECK(n4m_params_set_int(params, "no_such_param", 1) == N4M_ERR_INVALID_ARGUMENT);
    const bool requires_params = fill_required(index, params);
    CHECK(n4m_params_validate(ctx, params) == N4M_OK);

    n4m_fit_inputs_v1_t in = inputs.for_method(info);
    if (current_ == "diagnostics.spectral_reference_qc" || current_ == "diagnostics.local_density")
        in.X_target = nullptr;
    if (current_ == "diagnostics.paired_distances" || current_ == "diagnostics.repetition_spread") {
        in.X_target = nullptr;
        in.Y = current_ == "diagnostics.paired_distances" ? in.X : nullptr;
    }
    ResultPtr refused;
    // Missing required and unused inputs are refused with a named message.
    for (int k = 0; k < N4M_FIT_INPUT_COUNT; ++k) {
        if (info.inputs[k] != N4M_INPUT_REQUIRED) continue;
        n4m_fit_inputs_v1_t missing = in;
        if (k == N4M_FIT_INPUT_Y) missing.Y = nullptr;
        if (k == N4M_FIT_INPUT_GROUPS) missing.groups = nullptr;
        if (k == N4M_FIT_INPUT_TARGET_DOMAIN) missing.X_target = nullptr;
        if (k == N4M_FIT_INPUT_AXIS) missing.axis = nullptr;
        if (k == N4M_FIT_INPUT_FOLD_IDS) missing.fold_ids = nullptr;
        CHECK(run(ctx, index, params, missing, refused) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::strstr(n4m_context_last_error(ctx), "missing required") != nullptr);
    }
    if (info.inputs[N4M_FIT_INPUT_GROUPS] == N4M_INPUT_NONE) {
        n4m_fit_inputs_v1_t extra = in;
        extra.groups = inputs.data.groups.data();
        extra.n_groups = kRows;
        CHECK(run(ctx, index, params, extra, refused) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::strstr(n4m_context_last_error(ctx), "groups") != nullptr);
    }
    if (info.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_NONE) {
        n4m_fit_inputs_v1_t extra = in;
        extra.Y = &inputs.Y;
        CHECK(run(ctx, index, params, extra, refused) == N4M_ERR_INVALID_ARGUMENT);
    }
    // Parameters belong to one method; estimators are not procedures.
    n4m_params_t* foreign = nullptr;
    CHECK(n4m_params_create(ctx, estimator_index, &foreign) == N4M_OK);
    CHECK(run(ctx, index, foreign, in, refused) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(run(ctx, estimator_index, foreign, in, refused) == N4M_ERR_INVALID_ARGUMENT);
    n4m_params_destroy(foreign);
    CHECK(refused.p == nullptr);

    // Defaults (NULL params) and explicit params both run, unless a
    // parameter has no default; same seed, same output; a column-major X
    // gives the same output.
    ResultPtr defaults, first, second, strided;
    if (requires_params) {
        CHECK(run(ctx, index, nullptr, in, defaults) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::strstr(n4m_context_last_error(ctx), "missing required parameter") != nullptr);
    } else if (current_ == "utilities.transfer_metrics") {
        CHECK(run(ctx, index, nullptr, in, defaults) == N4M_ERR_INVALID_ARGUMENT);
    } else {
        CHECK(run(ctx, index, nullptr, in, defaults) == N4M_OK);
    }
    const std::vector<double> x_before(static_cast<const double*>(in.X->data),
                                       static_cast<const double*>(in.X->data) +
                                           in.X->rows * in.X->cols);
    CHECK(run(ctx, index, params, in, first) == N4M_OK);
    CHECK(run(ctx, index, params, in, second) == N4M_OK);
    CHECK(same_result(first.p, second.p));
    CHECK(same_bits(x_before.data(), static_cast<const double*>(in.X->data), x_before.size()));
    std::vector<double> x_cm(x_before.size());
    for (int64_t i = 0; i < in.X->rows; ++i) {
        for (int64_t j = 0; j < in.X->cols; ++j) {
            x_cm[static_cast<size_t>(j * in.X->rows + i)] =
                x_before[static_cast<size_t>(i * in.X->cols + j)];
        }
    }
    n4m_matrix_view_t Xc{};
    CHECK(n4m_matrix_view_init_colmajor(&Xc, x_cm.data(), in.X->rows, in.X->cols,
                                        N4M_DTYPE_F64) == N4M_OK);
    n4m_fit_inputs_v1_t column_major = in;
    column_major.X = &Xc;
    CHECK(run(ctx, index, params, column_major, strided) == N4M_OK);
    CHECK(same_result(first.p, strided.p));

    auto check_role = [&](const n4m_fit_inputs_v1_t& inputs_used, const n4m_method_result_t* r) {
        if (role == N4M_ROLE_SPLITTER) {
            check_splitter(params, inputs_used, r);
        } else if (role == N4M_ROLE_AUGMENTER) {
            check_augmenter(params, inputs_used, r);
        } else {
            const auto it = generic_checks().find(info.method_id);
            if (it == generic_checks().end()) {
                throw std::runtime_error("no direct entry point for generic procedure @" +
                                         current_);
            }
            it->second(ctx, params, inputs_used, r);
        }
    };
    check_role(in, first.p);
    if (role == N4M_ROLE_AUGMENTER && info.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_REQUIRED) {
        check_target_mixing(ctx, index, params, in);
        ++counts.target_mixing;
    }
    if (kNanometreAugmenters.count(current_) != 0) {
        check_nanometre_axis(ctx, index, params, in);
        ++counts.nanometre;
    }
    // Optional inputs may be left out.
    if (info.inputs[N4M_FIT_INPUT_AXIS] == N4M_INPUT_OPTIONAL) {
        n4m_fit_inputs_v1_t without = in;
        without.axis = nullptr;
        without.n_axis = 0;
        ResultPtr r;
        CHECK(run(ctx, index, params, without, r) == N4M_OK);
        check_role(without, r.p);
    }
    if (info.inputs[N4M_FIT_INPUT_FOLD_IDS] == N4M_INPUT_OPTIONAL) {
        n4m_fit_inputs_v1_t without = in;
        without.fold_ids = nullptr;
        without.n_fold_ids = 0;
        ResultPtr r;
        CHECK(run(ctx, index, params, without, r) == N4M_OK);
        check_role(without, r.p);
    }
    if (current_ == "utilities.sweep") {
        CHECK(n4m_params_set_bool(params, "score_only", 1) == N4M_OK);
        ResultPtr scores;
        CHECK(run(ctx, index, params, in, scores) == N4M_OK);
        check_role(in, scores.p);
        const double* values = nullptr;
        int64_t rows = -1, cols = -1;
        for (const char* field : {"coefficients", "oof_predictions", "predictions"}) {
            CHECK(n4m_method_result_get_double_matrix(scores.p, field, &values, &rows, &cols) == N4M_OK);
            CHECK(rows == 0 && cols == 0);
        }
    }
    ++(role == N4M_ROLE_SPLITTER    ? counts.splitters
       : role == N4M_ROLE_AUGMENTER ? counts.augmenters
                                    : counts.generic);
}

void test_entry_points(n4m_context_t* ctx) {
    current_ = "entry points";
    ResultPtr out;
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    CHECK(n4m_procedure_run(ctx, -1, nullptr, &in, &out.p) == N4M_ERR_INVALID_ARGUMENT);
    int32_t index = -1;
    CHECK(n4m_method_find("splitters.kennard_stone", &index) == N4M_OK);
    CHECK(n4m_procedure_run(ctx, index, nullptr, nullptr, &out.p) == N4M_ERR_NULL_POINTER);
    CHECK(n4m_procedure_run(ctx, index, nullptr, &in, &out.p) == N4M_ERR_NULL_POINTER);
    CHECK(std::strstr(n4m_context_last_error(ctx), "'X'") != nullptr);
    CHECK(n4m_procedure_run(ctx, index, nullptr, &in, nullptr) == N4M_ERR_NULL_POINTER);
    CHECK(out.p == nullptr);
}

// 1.3.8: one sequence [1e308, -1e308]. The Welford deltas (2e308) overflowed
// in double where long double is double (MSVC, Apple arm64) and the call was
// refused; mean 0, population std 1e308, min -1e308 and max 1e308 are finite.
void test_ragged_summary_extremes(n4m_context_t* ctx) {
    current_ = "ragged summary extremes";
    int32_t index = -1;
    CHECK(n4m_method_find("utilities.ragged_summary", &index) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    const int64_t offsets[2] = {0, 2};
    CHECK(n4m_params_set_int_array(params, "offsets", offsets, 2) == N4M_OK);
    const double x[2] = {1e308, -1e308};
    const n4m_matrix_view_t X = view(x, 2, 1);
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &X;
    ResultPtr out;
    const n4m_status_t st = n4m_procedure_run(ctx, index, params, &in, &out.p);
    n4m_params_destroy(params);
    CHECK(st == N4M_OK);
    const double* f = nullptr;
    int64_t rows = 0, cols = 0;
    CHECK(n4m_method_result_get_double_matrix(out.p, "features", &f, &rows, &cols) == N4M_OK);
    CHECK(rows == 1 && cols == 7);
    CHECK(f[0] == 0.0 && std::abs(f[1] - 1e308) <= 2e-15 * 1e308 && f[2] == -1e308 &&
          f[3] == 1e308);
}

// Rows 0, 1, 2, 9 with y = x have the mean 3, so one row r and a penalty of 1
// predict 3 + (q - 3)(r - 3)^2 / ((r - 3)^2 + 1).
void test_local_ridge_neighbours(n4m_context_t* ctx) {
    current_ = "local ridge neighbours";
    int32_t index = -1;
    CHECK(n4m_method_find("models.local.local_ridge", &index) == N4M_OK);
    const double x[4] = {0, 1, 2, 9}, same[4] = {5, 5, 5, 5};
    // The second query lies halfway between the first two rows.
    const double query[2] = {4, 0.5};
    const n4m_matrix_view_t X = view(x, 4, 1), Same = view(same, 4, 1), Z = view(query, 2, 1);
    auto predict = [&](const n4m_matrix_view_t& train, int64_t k) {
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        CHECK(n4m_params_set_int(params, "k", k) == N4M_OK);
        n4m_fit_inputs_v1_t in{};
        in.struct_size = sizeof(in);
        in.X = &train;
        in.Y = &X;
        in.X_target = &Z;
        ResultPtr out;
        const n4m_status_t st = n4m_procedure_run(ctx, index, params, &in, &out.p);
        n4m_params_destroy(params);
        CHECK(st == N4M_OK);
        const double* values = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(out.p, "predictions", &values, &rows, &cols) ==
              N4M_OK);
        CHECK(rows == 2 && cols == 1);
        return std::vector<double>(values, values + 2);
    };
    const auto near = predict(X, 1);
    CHECK(std::abs(near[0] - 3.5) < 1e-14);   // row 2; the inner product would take row 9
    CHECK(std::abs(near[1] - 0.75) < 1e-14);  // rows 0 and 1 are equally near: row 0
    // Equal rows carry no information: the mean response.
    CHECK(predict(Same, 2) == std::vector<double>({3, 3}));
}

// ---- diagnostics.spectral_population_events_qc --------------------------------

// Deterministic normal draws (portable: no std::normal_distribution).
struct Gauss {
    uint64_t state;
    double uniform() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<double>(state >> 11) + 0.5) / 9007199254740992.0;
    }
    double normal() {
        const double u = uniform(), v = uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

// 40 smooth spectra: four Gaussian absorption bands whose intensities vary
// between samples, a varying baseline offset/slope and small white noise.
std::vector<double> smooth_spectra(int64_t n, int64_t p) {
    Gauss g{20261118};
    const double centers[] = {0.15, 0.4, 0.6, 0.85}, widths[] = {0.02, 0.04, 0.03, 0.05},
                 heights[] = {0.8, 0.5, 1.0, 0.3};
    std::vector<double> x(static_cast<size_t>(n * p));
    for (int64_t i = 0; i < n; ++i) {
        double amp[4];
        for (double& a : amp)
            a = 0.5 + g.uniform();
        const double offset = 0.2 * g.uniform(), slope = 0.1 * g.uniform();
        for (int64_t j = 0; j < p; ++j) {
            const double t = static_cast<double>(j) / static_cast<double>(p - 1);
            double v = offset + slope * t + 1e-4 * g.normal();
            for (int b = 0; b < 4; ++b) {
                const double z = (t - centers[b]) / widths[b];
                v += amp[b] * heights[b] * std::exp(-0.5 * z * z);
            }
            x[static_cast<size_t>(i * p + j)] = v;
        }
    }
    return x;
}

struct Events {
    n4m_status_t status = N4M_OK;
    ResultPtr r;
    double scalar(const char* name) const {
        return r.p->scalars.at(name);
    }
    const std::vector<int32_t>& ints(const char* name) const {
        return r.p->int_arrays.at(name);
    }
    // Per-row count; -1 when the row has no computed value.
    double row(const char* signal, int64_t i) const {
        const auto& rows = r.p->int_arrays.at(std::string(signal) + "_rows");
        const auto& values = r.p->double_arrays.at(std::string(signal) + "_values");
        for (size_t k = 0; k < rows.size(); ++k)
            if (rows[k] == i)
                return values[k];
        return -1;
    }
};

void run_events(n4m_context_t* ctx,
                const char* method,
                const std::vector<double>& x,
                int64_t n,
                int64_t p,
                Events& out,
                const std::vector<int64_t>& mask = {},
                const std::vector<double>& axis = {},
                double threshold = 8.0) {
    int32_t index = -1;
    CHECK(n4m_method_find(method, &index) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    if (!mask.empty())
        CHECK(n4m_params_set_int_array(
                  params, "valid_mask", mask.data(), static_cast<int64_t>(mask.size()))
              == N4M_OK);
    if (!axis.empty()) {
        CHECK(n4m_params_set_enum(params, "axis_basis", "physical") == N4M_OK);
        CHECK(n4m_params_set_double_array(
                  params, "axis_values", axis.data(), static_cast<int64_t>(axis.size()))
              == N4M_OK);
    }
    CHECK(n4m_params_set_double(params, "outlier_threshold", threshold) == N4M_OK);
    const n4m_matrix_view_t X = view(x.data(), n, p);
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &X;
    out.status = n4m_procedure_run(ctx, index, params, &in, &out.r.p);
    n4m_params_destroy(params);
}

constexpr const char* kPopulation = "diagnostics.spectral_population_events_qc";

void test_population_events(n4m_context_t* ctx) {
    current_ = "population events: smooth spectra";
    const int64_t n = 40, p = 200;
    const auto smooth = smooth_spectra(n, p);
    Events local, population;
    run_events(ctx, "diagnostics.spectral_events_qc", smooth, n, p, local);
    run_events(ctx, kPopulation, smooth, n, p, population);
    CHECK(local.status == N4M_OK && population.status == N4M_OK);
    int64_t flagged = 0;
    for (int64_t i = 0; i < n; ++i)
        flagged += local.row("spike_count", i) > 0 || local.row("jump_count", i) > 0;
    std::printf("n4m_procedure_tests: smooth 40x200 events (row-local vs population): "
                "spikes %.0f vs %.0f, jumps %.0f vs %.0f, row-local flagged rows %lld/%lld\n",
                local.scalar("global_spike_count"),
                population.scalar("global_spike_count"),
                local.scalar("global_jump_count"),
                population.scalar("global_jump_count"),
                static_cast<long long>(flagged),
                static_cast<long long>(n));
    // Row-local scale flags genuine absorption bands in (nearly) every spectrum.
    CHECK(flagged >= n * 3 / 4);
    CHECK(local.scalar("global_spike_count") > 4 * n);
    CHECK(local.scalar("global_jump_count") > n);
    // Bands shared by the population are not events.
    CHECK(population.scalar("global_spike_count") == 0);
    CHECK(population.scalar("global_jump_count") == 0);
    CHECK(population.scalar("global_spike_eligible") == static_cast<double>(n * (p - 2)));
    CHECK(population.ints("spike_count_status") == std::vector<int32_t>(n, 0));

    current_ = "population events: injected spike and step";
    auto x = smooth;
    const int64_t spike_row = 7, spike_band = 100, step_row = 23, step_band = 50;
    x[static_cast<size_t>(spike_row * p + spike_band)] += 0.05;
    for (int64_t j = step_band; j < p; ++j)
        x[static_cast<size_t>(step_row * p + j)] += 0.05;
    Events injected;
    run_events(ctx, kPopulation, x, n, p, injected);
    CHECK(injected.status == N4M_OK);
    const auto& spikes = injected.ints("spike_band_counts");
    const auto& jumps = injected.ints("jump_band_counts");
    CHECK(spikes[spike_band] == 1);
    // A single-band spike perturbs the three second differences centred on it.
    for (int64_t j = 0; j < p; ++j)
        if (std::abs(j - spike_band) > 1 && j != step_band && j != step_band - 1)
            CHECK(spikes[static_cast<size_t>(j)] == 0);
    CHECK(injected.row("spike_count", spike_row) >= 1);
    CHECK(jumps[step_band] == 1);
    CHECK(injected.row("jump_count", step_row) == 1);
    for (int64_t i = 0; i < n; ++i)
        if (i != spike_row && i != step_row) {
            CHECK(injected.row("spike_count", i) == 0);
            CHECK(injected.row("jump_count", i) == 0);
        }
    for (int64_t j = 0; j < p; ++j) {
        if (j != step_band && std::abs(j - spike_band) > 1)
            CHECK(jumps[static_cast<size_t>(j)] == 0);
        CHECK(injected.ints("jump_band_evaluated")[static_cast<size_t>(j)] == (j >= 1 ? n : 0));
    }
    CHECK(std::abs(injected.row("jump_fraction", step_row) - 1.0 / static_cast<double>(p - 1))
          < 1e-15);

    current_ = "population events: fewer than min_spectra";
    Events few;
    run_events(
        ctx, kPopulation, std::vector<double>(smooth.begin(), smooth.begin() + 4 * p), 4, p, few);
    CHECK(few.status == N4M_OK);
    CHECK(few.ints("spike_count_status") == std::vector<int32_t>(4, 1));
    CHECK(few.ints("jump_fraction_status") == std::vector<int32_t>(4, 1));
    CHECK(few.ints("global_spike_count_status")[0] == 1);
    CHECK(few.r.p->scalars.count("global_spike_count") == 0);
    CHECK(few.ints("spike_band_evaluated") == std::vector<int32_t>(p, 0));

    current_ = "population events: masked bands are never bridged";
    auto masked_x = smooth;
    std::vector<int64_t> mask(static_cast<size_t>(n * p), 1);
    masked_x[static_cast<size_t>(3 * p + 100)] = 1e3;  // invalid cell: never read
    mask[static_cast<size_t>(3 * p + 100)] = 0;
    Events masked;
    run_events(ctx, kPopulation, masked_x, n, p, masked, mask);
    CHECK(masked.status == N4M_OK);
    CHECK(masked.ints("jump_eligible_counts")[3] == p - 1 - 2);
    CHECK(masked.ints("spike_eligible_counts")[3] == p - 2 - 3);
    CHECK(masked.ints("spike_band_evaluated")[100] == n - 1);
    CHECK(masked.ints("jump_band_evaluated")[101] == n - 1);
    CHECK(masked.scalar("global_spike_count") == 0 && masked.scalar("global_jump_count") == 0);

    current_ = "population events: zero spread and exact agreement";
    std::vector<double> ramps(static_cast<size_t>(n * p));
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < p; ++j)
            ramps[static_cast<size_t>(i * p + j)] = static_cast<double>(j);
    Events flat;
    run_events(ctx, kPopulation, ramps, n, p, flat);
    CHECK(flat.status == N4M_OK);
    CHECK(flat.scalar("spike_scale_floor") == 0 && flat.scalar("jump_scale_floor") == 0);
    CHECK(flat.ints("spike_count_status") == std::vector<int32_t>(n, 0));
    CHECK(flat.scalar("global_jump_fraction") == 0);
    CHECK(flat.scalar("global_jump_eligible") == n * (p - 1));
    CHECK(flat.ints("jump_band_evaluated")[1] == n);

    current_ = "population events: irregular physical axis";
    std::vector<double> axis(static_cast<size_t>(p)), linear(static_cast<size_t>(n * p));
    for (int64_t j = 0; j < p; ++j)
        axis[static_cast<size_t>(j)] =
            350.0 * std::pow(2500.0 / 350.0, static_cast<double>(j) / (p - 1));
    Gauss g{7};
    for (int64_t i = 0; i < n; ++i) {
        const double a = 1e-3 * (1 + g.uniform()), b = g.uniform();
        for (int64_t j = 0; j < p; ++j)
            linear[static_cast<size_t>(i * p + j)] = a * axis[static_cast<size_t>(j)] + b;
    }
    Events physical;
    auto bumped = linear;
    bumped[static_cast<size_t>(11 * p + 150)] += 5.0;
    // Small white noise makes the physical second-derivative population scale defined.
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < p; ++j)
            bumped[static_cast<size_t>(i * p + j)] += 1e-4 * g.normal();
    run_events(ctx, kPopulation, bumped, n, p, physical, {}, axis);
    CHECK(physical.status == N4M_OK);
    CHECK(physical.ints("spike_band_counts")[150] == 1);
    CHECK(physical.row("spike_count", 11) >= 1);
    for (int64_t i = 0; i < n; ++i)
        if (i != 11)
            CHECK(physical.row("spike_count", i) == 0);

    current_ = "population events: invalid parameters";
    Events refused;
    run_events(ctx, kPopulation, smooth, n, p, refused, {}, {}, 0.0);
    CHECK(refused.status == N4M_ERR_INVALID_ARGUMENT && refused.r.p == nullptr);
    run_events(ctx, kPopulation, smooth, n, p, refused, {}, std::vector<double>(p - 1, 1.0));
    CHECK(refused.status == N4M_ERR_INVALID_ARGUMENT);
    auto reversed = axis;
    std::swap(reversed[10], reversed[11]);
    run_events(ctx, kPopulation, smooth, n, p, refused, {}, reversed);
    CHECK(refused.status == N4M_ERR_INVALID_ARGUMENT);
    run_events(ctx, kPopulation, smooth, n, p, refused, std::vector<int64_t>(5, 1));
    CHECK(refused.status == N4M_ERR_INVALID_ARGUMENT);
    int32_t index_id = -1;
    CHECK(n4m_method_find(kPopulation, &index_id) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index_id, &params) == N4M_OK);
    CHECK(n4m_params_set_int(params, "min_spectra", 2) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params, "min_spectra", 3) == N4M_OK);
    n4m_params_destroy(params);
}

}  // namespace

int main() {
    n4m_context_t* ctx = nullptr;
    if (n4m_context_create(&ctx) != N4M_OK) return 1;
    int failures = 0;
    auto guarded = [&](auto&& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL %s (%s)\n", e.what(), n4m_context_last_error(ctx));
            ++failures;
        }
    };
    const Inputs inputs;
    guarded([&] { test_entry_points(ctx); });
    guarded([&] { test_ragged_summary_extremes(ctx); });
    guarded([&] { test_local_ridge_neighbours(ctx); });
    guarded([&] { test_population_events(ctx); });
    int32_t estimator_index = -1;
    n4m_method_find("models.pls.pls_regression", &estimator_index);
    int32_t count = 0;
    n4m_method_count(&count);
    Counts counts;
    for (int32_t i = 0; i < count; ++i) {
        guarded([&] { conformance(ctx, inputs, i, estimator_index, counts); });
    }
    n4m_context_destroy(ctx);
    if (counts.target_mixing != 2 ||
        counts.nanometre != static_cast<int>(kNanometreAugmenters.size())) {
        std::fprintf(stderr, "FAIL target-mixing or nanometre augmenters missing from the manifest\n");
        ++failures;
    }
    if (counts.statistics != static_cast<int>(kStatisticsRoles.size())) {
        std::fprintf(stderr, "FAIL statistics roles missing from the manifest\n");
        ++failures;
    }
    std::printf("n4m_procedure_tests: %d splitters, %d augmenters (%d target-mixing, %d in nm), "
                "%d generic, %d statistics (own suite), %d failures\n",
                counts.splitters, counts.augmenters, counts.target_mixing, counts.nanometre,
                counts.generic, counts.statistics, failures);
    return failures == 0 ? 0 : 1;
}
