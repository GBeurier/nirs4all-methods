// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Estimator adapters whose fitted state is one N4MM model:
//   - PLS/PCR fitted through n4m_model_fit (predict + latent transform);
//   - methods whose MethodResult is an affine predictor, promoted with
//     n4m_model_from_method_result (predict only).
// The adapters call the public kernels; they add no numerics.

#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "c_api/ensemble_draws.hpp"
#include "core/componentwise_boosting.hpp"
#include "core/estimator/components_result.hpp"
#include "core/estimator/fit_draws.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/spec.hpp"
#include "core/estimator/state_io.hpp"
#include "core/extra_pls.hpp"
#include "core/mb_pls.hpp"
#include "core/model.hpp"

namespace n4m::estimator {

n4m_status_t apply_config_params(const Params& params, n4m_config_t* cfg) {
    const MethodSpec& spec = params.spec();
    auto has = [&](const char* name) { return param_index(spec, name) >= 0; };
    n4m_status_t st = N4M_OK;
    if (has("n_components")) {
        const std::int64_t n = params.get_int("n_components");
        if (n > std::numeric_limits<std::int32_t>::max()) return N4M_ERR_INVALID_ARGUMENT;
        st = n4m_config_set_n_components(cfg, static_cast<std::int32_t>(n));
        if (st != N4M_OK) return st;
    }
    struct Flag {
        const char* name;
        n4m_status_t (*setter)(n4m_config_t*, std::int32_t);
    };
    const Flag flags[] = {{"center_x", n4m_config_set_center_x},
                          {"scale_x", n4m_config_set_scale_x},
                          {"center_y", n4m_config_set_center_y},
                          {"scale_y", n4m_config_set_scale_y}};
    for (const Flag& f : flags) {
        if (!has(f.name)) continue;
        st = f.setter(cfg, params.get_bool(f.name) ? 1 : 0);
        if (st != N4M_OK) return st;
    }
    return N4M_OK;
}

namespace {

constexpr std::uint32_t kTagN4MM = 0x4D4D344Eu;  // "N4MM"

struct ConfigDeleter {
    void operator()(n4m_config_t* c) const noexcept { n4m_config_destroy(c); }
};
struct ModelDeleter {
    void operator()(n4m_model_t* m) const noexcept { n4m_model_destroy(m); }
};
struct ResultDeleter {
    void operator()(n4m_method_result_t* r) const noexcept { n4m_method_result_destroy(r); }
};
using ConfigPtr = std::unique_ptr<n4m_config_t, ConfigDeleter>;
using ModelPtr = std::unique_ptr<n4m_model_t, ModelDeleter>;
using ResultPtr = std::unique_ptr<n4m_method_result_t, ResultDeleter>;

// Builds a config from the parameters the method declares; undeclared
// settings keep the n4m_config defaults.
n4m_status_t make_config(const Params& params, ConfigPtr& out) {
    n4m_config_t* raw = nullptr;
    const n4m_status_t st = n4m_config_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    return apply_config_params(params, raw);
}

n4m_status_t export_model(const n4m_model_t* model, std::vector<StateBlock>& out) {
    std::size_t size = 0;
    n4m_status_t st = n4m_model_export_size(model, &size);
    if (st != N4M_OK) return st;
    StateBlock block;
    block.tag = kTagN4MM;
    block.bytes.resize(size);
    std::size_t written = 0;
    st = n4m_model_export_to_buffer(model, block.bytes.data(), size, &written);
    if (st != N4M_OK) return st;
    block.bytes.resize(written);
    out.push_back(std::move(block));
    return N4M_OK;
}

// Common state and operations for adapters backed by one N4MM model.
class ModelAdapter : public Adapter {
  public:
    explicit ModelAdapter(std::uint64_t caps) : caps_(caps) {}

    std::uint64_t capabilities() const noexcept override { return caps_; }
    std::int64_t n_features_in() const noexcept override { return dim(n4m_model_get_n_features); }
    std::int64_t n_outputs() const noexcept override {
        return (caps_ & N4M_CAP_PREDICT) != 0 ? dim(n4m_model_get_n_targets) : 0;
    }
    std::int64_t transform_cols() const noexcept override {
        return (caps_ & N4M_CAP_TRANSFORM) != 0 ? dim(n4m_model_get_n_components) : 0;
    }

    n4m_status_t predict(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                         n4m_matrix_view_t& out) const override {
        return n4m_model_predict(ctx, model_.get(), &X, &out);
    }
    n4m_status_t transform(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                           n4m_matrix_view_t& out) const override {
        if ((caps_ & N4M_CAP_TRANSFORM) == 0) return N4M_ERR_UNSUPPORTED;
        return n4m_model_transform(ctx, model_.get(), &X, &out);
    }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }
    const n4m_model_t* linear_model() const noexcept override { return model_.get(); }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        return export_model(model_.get(), out);
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params&,
                            const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks[0].tag != kTagN4MM) {
            set_error(ctx, "estimator state must be exactly one N4MM block");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        const auto& bytes = blocks[0].bytes;
        n4m_serialized_model_info_v1_t info{};
        n4m_status_t st = n4m_serialization_inspect_model_v1(bytes.data(), bytes.size(), &info);
        if (st != N4M_OK) return st;
        const bool wants_transform = (caps_ & N4M_CAP_TRANSFORM) != 0;
        const bool has_transform =
            (info.capabilities & N4M_SERIALIZED_MODEL_CAPABILITY_TRANSFORM) != 0;
        if ((info.capabilities & N4M_SERIALIZED_MODEL_CAPABILITY_PREDICT) == 0 ||
            wants_transform != has_transform) {
            set_error(ctx, "N4MM block does not match the method's capabilities");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n4m_model_t* model = nullptr;
        st = n4m_model_import_from_buffer(ctx, bytes.data(), bytes.size(), &model);
        if (st != N4M_OK) return st;
        model_.reset(model);
        result_.reset();
        return N4M_OK;
    }

    // A latent (PLS/PCR) model records its fit configuration; the affine
    // predictors keep coefficients only, so their parameters are provenance,
    // except the N-PLS unfolding of X into mode_j x mode_k columns.
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        if ((caps_ & N4M_CAP_TRANSFORM) == 0) {
            if (param_index(params.spec(), "mode_j") >= 0) {
                const std::int64_t j = params.get_int("mode_j");
                if (n_features_in() % j != 0 || n_features_in() / j != params.get_int("mode_k")) {
                    return contradicts(ctx, "mode_j x mode_k");
                }
            }
            return N4M_OK;
        }
        const core::Model& m = *model_;
        n4m_status_t st = check_int(ctx, params, "n_components", m.n_components);
        // Canonical PLS exposes only [nipals, svd], unlike the full ABI solver enum.
        const auto solver = m.algorithm == N4M_ALGO_PLS_CANONICAL && m.solver == N4M_SOLVER_SVD
                                ? 1 : m.solver;
        if (st == N4M_OK) st = check_int(ctx, params, "solver", solver);
        if (st == N4M_OK) st = check_int(ctx, params, "center_x", m.center_x);
        if (st == N4M_OK) st = check_int(ctx, params, "scale_x", m.scale_x);
        if (st == N4M_OK) st = check_int(ctx, params, "center_y", m.center_y);
        if (st == N4M_OK) st = check_int(ctx, params, "scale_y", m.scale_y);
        // Recursive PLS keeps the model of its last window.
        if (st == N4M_OK) st = check_int(ctx, params, "window_size", m.n_samples);
        return st;
    }

  protected:
    // The model keeps the requested scores, also when the data hold fewer.
    n4m_status_t columns(n4m_context_t*, const Params& params, std::int64_t,
                         Columns& out) const override {
        if ((caps_ & N4M_CAP_TRANSFORM) != 0) out = exactly(params.get_int("n_components"));
        return N4M_OK;
    }
    void reset() noexcept {
        model_.reset();
        result_.reset();
    }
    ModelPtr model_;
    ResultPtr result_;

  private:
    std::int64_t dim(n4m_status_t (*getter)(const n4m_model_t*, std::int32_t*)) const noexcept {
        std::int32_t v = 0;
        return model_ != nullptr && getter(model_.get(), &v) == N4M_OK ? v : 0;
    }
    std::uint64_t caps_;
};

// PLS / PCR / OPLS through n4m_model_fit. With a required algorithm, a
// restored N4MM must hold that algorithm (the N4MM reader already ties its
// solver and deflation to the algorithm).
class ModelFitAdapter final : public ModelAdapter {
  public:
    using Configure = std::function<n4m_status_t(const Params&, n4m_config_t*)>;
    explicit ModelFitAdapter(Configure configure,
                             std::optional<n4m_algorithm_t> required_algorithm = std::nullopt)
        : ModelAdapter(N4M_CAP_TRANSFORM | N4M_CAP_SERIALIZABLE |
                       (required_algorithm == N4M_ALGO_PLS_SVD
                            ? 0 : N4M_CAP_PREDICT | N4M_CAP_AFFINE)),
          configure_(std::move(configure)),
          required_algorithm_(required_algorithm) {
        set_transform_traits(kAffine);  // latent scores ((x - mean) / scale) R
        bound_components();
    }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params,
                     const FitInputs& in) override {
        reset();
        ConfigPtr cfg;
        n4m_status_t st = make_config(params, cfg);
        if (st == N4M_OK) st = configure_(params, cfg.get());
        if (st != N4M_OK) return st;
        n4m_model_t* model = nullptr;
        st = n4m_model_fit(ctx, cfg.get(), in.X, in.Y, &model);
        if (st != N4M_OK) return st;
        model_.reset(model);
        result_.reset(components_result(*model_).release());
        return N4M_OK;
    }

    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        if (required_algorithm_ && model_->algorithm != *required_algorithm_) {
            set_error_named(ctx, "N4MM state contradicts the method", "algorithm");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return ModelAdapter::check_params(ctx, params);
    }

  private:
    Configure configure_;
    std::optional<n4m_algorithm_t> required_algorithm_;
};

// MethodResult kernels promoted to a predict-only affine N4MM model.
class AffineResultAdapter : public ModelAdapter {
  public:
    using FitFn = std::function<n4m_status_t(n4m_context_t*, const n4m_config_t*,
                                             const Params&, const FitInputs&,
                                             n4m_method_result_t**)>;
    using Configure = std::function<n4m_status_t(const Params&, n4m_config_t*)>;
    AffineResultAdapter(FitFn fit_fn, Configure configure)
        : ModelAdapter(N4M_CAP_PREDICT | N4M_CAP_AFFINE | N4M_CAP_SERIALIZABLE),
          fit_fn_(std::move(fit_fn)),
          configure_(std::move(configure)) {}

    n4m_status_t fit(n4m_context_t* ctx, const Params& params,
                     const FitInputs& in) override {
        reset();
        ConfigPtr cfg;
        n4m_status_t st = make_config(params, cfg);
        if (st == N4M_OK && configure_) st = configure_(params, cfg.get());
        if (st != N4M_OK) return st;
        n4m_method_result_t* raw = nullptr;
        st = fit_fn_(ctx, cfg.get(), params, in, &raw);
        ResultPtr result(raw);
        if (st != N4M_OK) return st;
        n4m_model_t* model = nullptr;
        st = n4m_model_from_method_result(ctx, result.get(), &model);
        if (st != N4M_OK) return st;
        model_.reset(model);
        result_ = std::move(result);
        return N4M_OK;
    }

  private:
    FitFn fit_fn_;
    Configure configure_;
};

// An independently centered batch does not have a row-wise affine map.
class MbAdapter final : public AffineResultAdapter {
  public:
    using AffineResultAdapter::AffineResultAdapter;

    n4m_status_t fit(n4m_context_t* ctx, const Params& p, const FitInputs& in) override {
        query_ = p.get_int("query_scope") ? (param_index(p.spec(), "solver") >= 0 ? 1 : 2) : 0;
        return AffineResultAdapter::fit(ctx, p, in);
    }
    n4m_status_t load_state(n4m_context_t* ctx, const Params& p,
                            const std::vector<StateBlock>& blocks) override {
        query_ = p.get_int("query_scope") ? (param_index(p.spec(), "solver") >= 0 ? 1 : 2) : 0;
        return ModelAdapter::load_state(ctx, p, blocks);
    }
    std::uint64_t capabilities() const noexcept override {
        return query_ ? N4M_CAP_PREDICT | N4M_CAP_SERIALIZABLE : ModelAdapter::capabilities();
    }
    const n4m_model_t* linear_model() const noexcept override {
        return query_ ? nullptr : model_.get();
    }
    n4m_status_t predict(n4m_context_t* ctx, const n4m_matrix_view_t& x,
                         n4m_matrix_view_t& out) const override {
        if (!query_) return ModelAdapter::predict(ctx, x, out);
        return core::predict_mb_query(ctx, model_.get(), x, query_ == 2, out);
    }

  private:
    std::int64_t query_ = 0;
};

// The input-space predictor of a kernel result as a linear N4MM model; the
// training row count of "predictions" is kept as provenance.
n4m_status_t import_input_affine(n4m_context_t* ctx, const n4m_method_result_t* result,
                                 const char* intercept_key, ModelPtr& out) {
    const double* coef = nullptr;
    const double* intercept = nullptr;
    const double* predictions = nullptr;
    std::int64_t p = 0, q = 0, rows = 0, cols = 0, n = 0, pred_cols = 0;
    if (n4m_method_result_get_double_matrix(result, "input_coefficients", &coef, &p, &q) !=
            N4M_OK ||
        n4m_method_result_get_double_matrix(result, intercept_key, &intercept, &rows, &cols) !=
            N4M_OK ||
        p <= 0 || q <= 0 || p > std::numeric_limits<std::int32_t>::max() ||
        q > std::numeric_limits<std::int32_t>::max() || rows * cols != q) {
        set_error(ctx, "kernel result lacks an input-space affine predictor");
        return N4M_ERR_INTERNAL;
    }
    if (n4m_method_result_get_double_matrix(result, "predictions", &predictions, &n,
                                            &pred_cols) != N4M_OK) {
        n = 0;
    }
    n4m_linear_predictor_spec_t spec{};
    spec.source_training_samples = n;
    spec.n_features = static_cast<std::int32_t>(p);
    spec.n_targets = static_cast<std::int32_t>(q);
    spec.coefficients = coef;
    spec.intercept = intercept;
    n4m_model_t* model = nullptr;
    const n4m_status_t st = n4m_model_import_linear_predictor(ctx, &spec, &model);
    out.reset(model);
    return st;
}

class InputAffineAdapter final : public ModelAdapter {
  public:
    InputAffineAdapter(InputAffineFit fit_fn, const char* intercept_key)
        : ModelAdapter(N4M_CAP_PREDICT | N4M_CAP_AFFINE | N4M_CAP_SERIALIZABLE),
          fit_fn_(fit_fn),
          intercept_key_(intercept_key) {}

    n4m_status_t fit(n4m_context_t* ctx, const Params& params,
                     const FitInputs& in) override {
        reset();
        ConfigPtr cfg;
        n4m_status_t st = make_config(params, cfg);
        if (st != N4M_OK) return st;
        n4m_method_result_t* raw = nullptr;
        st = fit_fn_(ctx, cfg.get(), params, in, &raw);
        ResultPtr result(raw);
        if (st == N4M_OK) st = import_input_affine(ctx, result.get(), intercept_key_, model_);
        if (st == N4M_OK) result_ = std::move(result);
        return st;
    }

  private:
    InputAffineFit fit_fn_;
    const char* intercept_key_;
};

// Recursive (moving-window) PLS: the model that predicts the next sample, a
// SIMPLS fit on the last `window_size` rows (n4m_estimators_recursive_pls_run
// predicts row i from the window of rows i - window_size .. i - 1).
class RecursivePlsAdapter final : public ModelAdapter {
  public:
    RecursivePlsAdapter()
        : ModelAdapter(N4M_CAP_PREDICT | N4M_CAP_TRANSFORM | N4M_CAP_AFFINE |
                       N4M_CAP_SERIALIZABLE) {
        set_transform_traits(kAffine);
        bound_components();
    }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        reset();
        const std::int64_t window = params.get_int("window_size");
        if (window > in.X->rows || params.get_int("n_components") >= window) {
            set_error(ctx, "recursive PLS needs n_components < window_size <= n_samples");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        ConfigPtr cfg;
        n4m_status_t st = make_config(params, cfg);
        if (st == N4M_OK) st = n4m_config_set_solver(cfg.get(), N4M_SOLVER_SIMPLS);
        if (st != N4M_OK) return st;
        n4m_matrix_view_t X = *in.X, Y = *in.Y;
        const std::int64_t first = in.X->rows - window;
        X.data = static_cast<double*>(X.data) + static_cast<std::ptrdiff_t>(first * X.row_stride);
        Y.data = static_cast<double*>(Y.data) + static_cast<std::ptrdiff_t>(first * Y.row_stride);
        X.rows = window;
        Y.rows = window;
        n4m_model_t* model = nullptr;
        st = n4m_model_fit(ctx, cfg.get(), &X, &Y, &model);
        if (st != N4M_OK) return st;
        model_.reset(model);
        result_.reset(components_result(*model_).release());
        return N4M_OK;
    }
};

std::int32_t narrow(std::int64_t v) {
    if (v > std::numeric_limits<std::int32_t>::max() ||
        v < std::numeric_limits<std::int32_t>::min()) {
        throw IntegerNarrowingError("integer parameter exceeds int32");
    }
    return static_cast<std::int32_t>(v);
}

std::unique_ptr<Adapter> affine(AffineResultAdapter::FitFn fn,
                                AffineResultAdapter::Configure configure = {}) {
    return std::make_unique<AffineResultAdapter>(std::move(fn), std::move(configure));
}

}  // namespace

std::unique_ptr<Adapter> input_affine(InputAffineFit fit, const char* intercept_key) {
    return std::make_unique<InputAffineAdapter>(fit, intercept_key);
}

static n4m_status_t configure_nipals(n4m_config_t* cfg, const Params& p) {
    if (p.get_int("solver") != N4M_SOLVER_NIPALS) return N4M_OK;
    const auto status = n4m_config_set_max_iter(cfg, narrow(p.get_int("max_iter")));
    if (status != N4M_OK) return status;
    return n4m_config_set_tol(cfg, p.get_double("tol"));
}

std::unique_ptr<Adapter> make_pls_regression(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>([](const Params& p, n4m_config_t* cfg) {
        n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION);
        if (st != N4M_OK) return st;
        st = configure_nipals(cfg, p);
        if (st != N4M_OK) return st;
        cfg->sparse_alpha = p.get_double("sparse_alpha");
        cfg->improved_kernel = narrow(p.get_int("kernel_variant"));
        return n4m_config_set_solver(cfg, static_cast<n4m_solver_t>(p.get_int("solver")));
    });
}

std::unique_ptr<Adapter> make_pls_canonical(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>(
        [](const Params& p, n4m_config_t* cfg) {
            n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_CANONICAL);
            if (st == N4M_OK) st = n4m_config_set_deflation(cfg, N4M_DEFLATION_CANONICAL);
            if (st == N4M_OK) st = configure_nipals(cfg, p);
            if (st != N4M_OK) return st;
            cfg->canonical_y_loadings = p.get_int("prediction") == 1;
            return n4m_config_set_solver(cfg, p.get_int("solver") == 0 ? N4M_SOLVER_NIPALS
                                                                       : N4M_SOLVER_SVD);
        },
        N4M_ALGO_PLS_CANONICAL);
}

std::unique_ptr<Adapter> make_pls_svd(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>(
        [](const Params&, n4m_config_t* cfg) {
            n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_SVD);
            if (st == N4M_OK) st = n4m_config_set_deflation(cfg, N4M_DEFLATION_CANONICAL);
            if (st == N4M_OK) st = n4m_config_set_solver(cfg, N4M_SOLVER_SVD);
            return st;
        },
        N4M_ALGO_PLS_SVD);
}

// Same model as n4m_estimators_pls_fit: SIMPLS with centered and scaled X/Y.
std::unique_ptr<Adapter> make_pls_fit_simple(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>([](const Params&, n4m_config_t* cfg) {
        n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION);
        return st != N4M_OK ? st : n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS);
    });
}

// OPLS with the kernel's only route, NIPALS with orthogonal deflation; the
// other settings keep the n4m_config defaults (as the R `opls_nipals` gateway
// does). n_components combines predictive and orthogonal ranks.
std::unique_ptr<Adapter> make_opls(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>(
        [](const Params& p, n4m_config_t* cfg) {
            cfg->opls_predictive = narrow(p.get_int("pls_components"));
            n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_OPLS);
            if (st == N4M_OK) st = n4m_config_set_solver(cfg, N4M_SOLVER_NIPALS);
            if (st == N4M_OK) st = n4m_config_set_deflation(cfg, N4M_DEFLATION_ORTHOGONAL);
            return st;
        },
        N4M_ALGO_OPLS);
}

// Same configuration as n4m_estimators_pcr_fit: PCR + SVD.
std::unique_ptr<Adapter> make_pcr(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>([](const Params&, n4m_config_t* cfg) {
        n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_PCR);
        return st != N4M_OK ? st : n4m_config_set_solver(cfg, N4M_SOLVER_SVD);
    });
}

std::unique_ptr<Adapter> make_affine_cppls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_estimators_cppls_fit(ctx, cfg, in.X, in.Y, p.get_double("gamma"), out);
    }, [](const Params& p, n4m_config_t* cfg) {
        cfg->cppls_responses_as_given = p.get_int("canonical_responses") == 1;
        return N4M_OK;
    });
}

std::unique_ptr<Adapter> make_affine_robust_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        // 0 is the published constant of each weighting: Fair (PRM), Huber, Tukey.
        constexpr double kPublished[] = {4.0, 1.345, 4.685};
        const double given = p.get_double("huber_k");
        const double k =
            given > 0.0 ? given : kPublished[static_cast<std::size_t>(p.get_int("weighting"))];
        return n4m_estimators_robust_pls_fit(ctx, cfg, in.X, in.Y, k,
                                             narrow(p.get_int("max_irls_iter")), out);
    }, [](const Params& p, n4m_config_t* cfg) {
        const auto weighting = p.get_int("weighting");
        cfg->robust_pls_legacy = weighting != 0;
        cfg->tukey_bisquare = weighting == 2;
        cfg->prm_column_median = p.get_int("centring") == 1;
        cfg->prm_recycled_medians = p.get_int("score_centring") == 1;
        cfg->weight_tol = p.get_double("tol");
        return N4M_OK;
    });
}

std::unique_ptr<Adapter> make_affine_ridge_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_estimators_ridge_pls_fit(ctx, cfg, in.X, in.Y, p.get_double("ridge_lambda"),
                                            out);
    });
}

// Stone-Brooks continuum regression with continuum parameter alpha.
std::unique_ptr<Adapter> make_affine_continuum_regression(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return core::continuum_regression_result(
            ctx, cfg, in.X, in.Y, p.get_double("alpha"),
            static_cast<core::ContinuumRootStop>(p.get_int("root_stop")), out);
    }, [](const Params& p, n4m_config_t* cfg) {
        cfg->normalize_nonzero_direction = p.get_int("direction_stop") != 0;
        cfg->continuum_newton_root = p.get_int("root_choice") != 0;
        return N4M_OK;
    });
}

std::unique_ptr<Adapter> make_affine_ridge(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        const double lambda = p.get_double("alpha");
        return n4m_estimators_ridge_fit(ctx, cfg, in.X, in.Y, &lambda, 1, out);
    });
}

std::unique_ptr<Adapter> make_affine_sparse_simpls(const MethodSpec&) {
    return with_bounded_components(affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in,
                                             auto out) {
        return n4m_estimators_sparse_simpls_fit(ctx, cfg, in.X, in.Y,
                                                p.get_double("sparsity_lambda"), out);
    }));
}

std::unique_ptr<Adapter> make_affine_fused_sparse_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_estimators_fused_sparse_pls_fit(ctx, cfg, in.X, in.Y,
                                                   p.get_double("l1_lambda"),
                                                   p.get_double("fusion_lambda"), out);
    });
}

// gPLS of Liquet et al. (2016), as sgPLS::gPLS.
std::unique_ptr<Adapter> make_affine_group_sparse_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        std::vector<std::int32_t> groups(static_cast<std::size_t>(in.n_feature_groups));
        for (std::size_t i = 0; i < groups.size(); ++i) groups[i] = narrow(in.feature_groups[i]);
        std::vector<std::int32_t> keep;
        for (std::int64_t k : p.get_ints("keep_groups")) keep.push_back(narrow(k));
        return n4m_estimators_group_sparse_pls_fit_v2(
            ctx, cfg, in.X, in.Y, groups.data(), in.n_feature_groups, keep.data(),
            static_cast<std::int64_t>(keep.size()), narrow(p.get_int("mode")),
            p.get_bool("scale") ? 1 : 0, narrow(p.get_int("max_iter")), p.get_double("tol"),
            out);
    });
}

// Unit weights when the caller gives none, as the n4m reference does.
std::unique_ptr<Adapter> make_affine_weighted_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& params, const FitInputs& in, auto out) {
        std::vector<double> ones;
        const double* w = in.sample_weight;
        std::int64_t n = in.n_sample_weight;
        if (w == nullptr) {
            ones.assign(static_cast<std::size_t>(in.X->rows), 1.0);
            w = ones.data();
            n = in.X->rows;
        }
        return core::weighted_pls_result(ctx, cfg, in.X, in.Y, w, n, params.get_int("ddof"),
                                         params.get_int("uncentered_scale") == 1, out);
    });
}

std::unique_ptr<Adapter> make_affine_o2pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_estimators_o2pls_fit(ctx, cfg, in.X, in.Y, narrow(p.get_int("n_predictive")),
                                        narrow(p.get_int("n_x_orthogonal")),
                                        narrow(p.get_int("n_y_orthogonal")), out);
    }, [](const Params&, n4m_config_t* cfg) {
        return n4m_config_set_solver(cfg, N4M_SOLVER_SVD);
    });
}

std::unique_ptr<Adapter> make_affine_mir_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params&, const FitInputs& in, auto out) {
        return n4m_estimators_mir_pls_fit(ctx, cfg, in.X, in.Y, out);
    });
}

// Westerhuis MB-PLS as `multiblock::mbpls`: PLS on the centred blocks, each
// divided by sqrt(block width), with all responses. The original estimator
// ID is the unscaled profile (`scale = FALSE`, NIPALS PLS2); the
// standardized profile also standardizes columns and selects SIMPLS.
std::unique_ptr<Adapter> make_affine_mb_pls(const MethodSpec& spec) {
    const bool standardized =
        std::strcmp(spec.method_id, "models.multiblock.mb_pls_standardized_simpls") == 0;
    return with_bounded_components(std::make_unique<MbAdapter>(
        [standardized](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
            const auto weight = standardized ? core::MbBlockWeight::sqrt_width
                : static_cast<core::MbBlockWeight>(p.get_int("block_weighting"));
            return core::mb_pls_result(
                ctx, cfg, in.X, in.Y, in.block_sizes, in.n_blocks, weight, out);
        },
        [standardized](const Params& p, n4m_config_t* cfg) {
            cfg->query_centering = p.get_int("query_scope") != 0;
            if (cfg->query_centering && !standardized && p.get_int("block_weighting") != 0)
                return N4M_ERR_INVALID_ARGUMENT;
            if (!standardized) {
                const auto status = configure_nipals(cfg, p);
                if (status != N4M_OK) return status;
            }
            const bool standardize = !standardized && p.get_bool("standardize");
            if (standardize && cfg->query_centering) return N4M_ERR_INVALID_ARGUMENT;
            cfg->mb_standardize_y = standardize || p.get_bool("scale_y");
            const auto st = n4m_config_set_scale_x(cfg, standardized || standardize ? 1 : 0);
            if (st != N4M_OK) return st;
            const bool simpls = standardized ? p.get_int("deflation") == 0 : p.get_int("solver") == 1;
            return n4m_config_set_solver(cfg, simpls ? N4M_SOLVER_SIMPLS : N4M_SOLVER_NIPALS);
        }));
}

std::unique_ptr<Adapter> make_affine_ecr(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_estimators_ecr_fit(ctx, cfg, in.X, in.Y, p.get_double("alpha"), out);
    }, [](const Params& p, n4m_config_t* cfg) {
        cfg->ecr_relative_change = p.get_int("eigenvector_stop") == 1;
        return N4M_OK;
    });
}

std::unique_ptr<Adapter> make_affine_n_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_estimators_n_pls_fit(ctx, cfg, in.X, narrow(p.get_int("mode_j")),
                                        narrow(p.get_int("mode_k")), in.Y, out);
    });
}

// The native DI-PLS kernel requires SIMPLS with centered, unscaled X and Y.
std::unique_ptr<Adapter> make_affine_di_pls(const MethodSpec&) {
    return with_bounded_components(affine(
        [](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
            return n4m_domain_adaptation_di_pls_fit(ctx, cfg, in.X, in.Y, in.X_target,
                                                    p.get_double("di_lambda"), out);
        },
        [](const Params& p, n4m_config_t* cfg) {
            cfg->di_require_nonzero_sum = p.get_int("target_deflation") == 1;
            n4m_status_t st = n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS);
            if (st == N4M_OK) st = n4m_config_set_scale_x(cfg, 0);
            if (st == N4M_OK) st = n4m_config_set_scale_y(cfg, 0);
            return st;
        }));
}

std::unique_ptr<Adapter> make_exponential_pls(const MethodSpec&) {
    return std::make_unique<ModelFitAdapter>(
        [](const Params& params, n4m_config_t* cfg) {
            cfg->forgetting_factor = params.get_double("forgetting_factor");
            if (!(cfg->forgetting_factor > 0.0)) return N4M_ERR_INVALID_ARGUMENT;
            cfg->improved_kernel = 2;
            return n4m_config_set_solver(cfg, N4M_SOLVER_KERNEL_ALGORITHM);
        },
        N4M_ALGO_PLS_REGRESSION);
}

std::unique_ptr<Adapter> make_recursive_pls(const MethodSpec&) {
    return std::make_unique<RecursivePlsAdapter>();
}

// Multiblock fits on the column partition of X given by the `blocks` input.
std::unique_ptr<Adapter> make_affine_so_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        const std::vector<std::int64_t> sizes(in.block_sizes, in.block_sizes + in.n_blocks);
        const std::vector<n4m_matrix_view_t> views = block_views(*in.X, sizes);
        std::vector<std::int32_t> components;
        for (std::int64_t k : p.get_ints("n_components_per_block")) components.push_back(narrow(k));
        return n4m_estimators_so_pls_fit(ctx, cfg, views.data(), narrow(in.n_blocks), in.Y,
                                         components.data(),
                                         static_cast<std::int64_t>(components.size()), out);
    }, [](const Params& p, n4m_config_t* cfg) {
        cfg->pooled_prediction = p.get_int("prediction_basis") != 0;
        return N4M_OK;
    });
}

std::unique_ptr<Adapter> make_affine_rosa(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        const std::vector<std::int64_t> sizes(in.block_sizes, in.block_sizes + in.n_blocks);
        const std::vector<n4m_matrix_view_t> views = block_views(*in.X, sizes);
        // weight_rule: 0 = canonical (multiblock::rosa default), 1 = pls2.
        return n4m_estimators_rosa_fit_v2(ctx, cfg, views.data(), narrow(in.n_blocks), in.Y,
                                          narrow(p.get_int("n_components")),
                                          p.get_int("weight_rule") == 0 ? 1 : 0, out);
    }, [](const Params& p, n4m_config_t* cfg) {
        cfg->recycle_response_means = p.get_int("response_means") != 0;
        return N4M_OK;
    });
}

// Without the `draws` fit input the seeded public fit; with it, the same
// kernel on the recorded bootstrap rows (record order in extra_pls.hpp).
std::unique_ptr<Adapter> make_affine_bagging_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        const auto seed = static_cast<std::uint64_t>(p.get_int("seed"));
        const std::int32_t n_estimators = narrow(p.get_int("n_estimators"));
        if (in.draw_lengths == nullptr) {
            return n4m_ensemble_bagging_pls_fit(ctx, cfg, in.X, in.Y, n_estimators, seed, out);
        }
        core::DrawSource draws = fit_draws(in, core::DrawSource(seed));
        return with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
            return core::ensemble_bagging_pls_fit(ctx, cfg, in.X, in.Y, n_estimators, seed,
                                                  source, out);
        });
    });
}

std::unique_ptr<Adapter> make_affine_boosting_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        return n4m_ensemble_boosting_pls_fit(ctx, cfg, in.X, in.Y,
                                             narrow(p.get_int("n_estimators")),
                                             p.get_double("learning_rate"), out);
    });
}

std::unique_ptr<Adapter> make_affine_componentwise_boosting(const MethodSpec&) {
    class ComponentwiseBoosting final : public ModelAdapter {
      public:
        ComponentwiseBoosting()
            : ModelAdapter(N4M_CAP_PREDICT | N4M_CAP_AFFINE | N4M_CAP_SERIALIZABLE) {}

        n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
            reset();
            if (in.X->cols > std::numeric_limits<std::int32_t>::max()) {
                return N4M_ERR_INVALID_ARGUMENT;
            }
            if (in.Y->cols != 1) {
                ctx->set_errorf("componentwise boosting takes one target, the data has %lld",
                                static_cast<long long>(in.Y->cols));
                return N4M_ERR_SHAPE_MISMATCH;
            }
            std::vector<double> coefficients;
            double intercept = 0.0;
            const bool center = params.get_bool("center");
            const bool intercept_learner = params.get_int("constant_feature") == 1;
            if (intercept_learner && !center) {
                set_error(ctx, "constant_feature=intercept requires center=true");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            const n4m_status_t status = core::fit_componentwise_boosting(
                *in.X, *in.Y, params.get_int("mstop"), params.get_double("nu"),
                center, intercept_learner, params.get_int("zero_scale") == 1,
                params.get_doubles("offset"), coefficients, intercept);
            if (status != N4M_OK) return status;
            n4m_linear_predictor_spec_t spec{};
            spec.source_training_samples = in.X->rows;
            spec.n_features = static_cast<std::int32_t>(in.X->cols);
            spec.n_targets = 1;
            spec.coefficients = coefficients.data();
            spec.intercept = &intercept;
            n4m_model_t* model = nullptr;
            const auto imported = n4m_model_import_linear_predictor(ctx, &spec, &model);
            model_.reset(model);
            return imported;
        }
    };
    return std::make_unique<ComponentwiseBoosting>();
}

std::unique_ptr<Adapter> make_affine_random_subspace_pls(const MethodSpec&) {
    return affine([](auto ctx, auto cfg, const Params& p, const FitInputs& in, auto out) {
        const auto seed = static_cast<std::uint64_t>(p.get_int("seed"));
        const auto members = narrow(p.get_int("n_estimators"));
        const auto features = narrow(p.get_int("features_per_subspace"));
        core::DrawSource draws = fit_draws(in, core::DrawSource(seed));
        return with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
            return core::ensemble_random_subspace_pls_fit(
                ctx, cfg, in.X, in.Y, members, features, seed, source, out);
        });
    });
}

}  // namespace n4m::estimator
