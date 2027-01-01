// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Estimator adapters whose fitted state is a core kernel struct rather than
// an N4MM model: the non-affine regressors (kernel PLS, GPR-on-PLS, LW-PLS,
// PLS-GLM, Koopman PLS), PLS-Cox, missing-aware NIPALS, the OnPLS joint-score
// transformer and the DS / PDS calibration-transfer maps. Fit, predict and transform run the core
// kernels; the adapters only frame their state for N4ME.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/config.hpp"
#include "core/estimator/components_result.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/extra_pls.hpp"
#include "core/gpr_pls.hpp"
#include "core/kernel_pls.hpp"
#include "core/koopman_pls.hpp"
#include "core/lw_pls.hpp"
#include "core/multiblock_extensions.hpp"

namespace n4m::estimator {

std::vector<n4m_matrix_view_t> block_views(const n4m_matrix_view_t& X,
                                           const std::vector<std::int64_t>& sizes) {
    std::vector<n4m_matrix_view_t> views;
    std::int64_t offset = 0;
    for (std::int64_t size : sizes) {
        n4m_matrix_view_t v = X;
        v.data = static_cast<double*>(X.data) + static_cast<std::ptrdiff_t>(offset * X.col_stride);
        v.cols = size;
        views.push_back(v);
        offset += size;
    }
    return views;
}

namespace {

constexpr std::uint32_t kTagRegressor = 0x31474552u;  // "REG1"
constexpr std::uint32_t kTagOnPls = 0x314C504Fu;      // "OPL1"

// Row-major values into a possibly strided output view.
n4m_status_t write_rows(const std::vector<double>& values, n4m_matrix_view_t& out) {
    if (values.size() != static_cast<std::size_t>(out.rows * out.cols)) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    auto* dst = static_cast<double*>(out.data);
    for (std::int64_t i = 0; i < out.rows; ++i) {
        for (std::int64_t j = 0; j < out.cols; ++j) {
            dst[i * out.row_stride + j * out.col_stride] =
                values[static_cast<std::size_t>(i * out.cols + j)];
        }
    }
    return N4M_OK;
}

void write_f64s(n4m_state_writer_t* w, const std::vector<double>& v) {
    n4m_state_write_f64_array(w, v.data(), static_cast<std::int64_t>(v.size()));
}

bool read_f64s(n4m_state_reader_t* r, std::int64_t n, std::vector<double>& out) {
    out.resize(static_cast<std::size_t>(n));
    return n4m_state_read_f64_array(r, out.data(), n) != 0;
}

// Upper bound for the row count of a retained training set in a payload.
constexpr std::int64_t kMaxRows = std::int64_t{1} << 31;

// Regressors over a core kernel state: the adapter keeps the input width and
// the target count, frames the kernel fields in one block and writes the
// kernel's row-major predictions into the caller's view.
class CoreRegressor : public Adapter {
  public:
    explicit CoreRegressor(std::uint64_t extra_caps) : caps_(extra_caps) {}

    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_PREDICT | N4M_CAP_SERIALIZABLE | caps_;
    }
    std::int64_t n_features_in() const noexcept override { return n_features_; }
    std::int64_t n_outputs() const noexcept override { return n_outputs_; }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        n_features_ = 0;
        n_outputs_ = 0;
        const n4m_status_t st = fit_kernel(*ctx, params, in);
        if (st != N4M_OK) return st;
        n_features_ = in.X->cols;
        n_outputs_ = fitted_outputs(in);
        const std::int32_t used = components_used();
        if (used >= 0) result_ = components_result(used);
        return N4M_OK;
    }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

    n4m_status_t predict(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                         n4m_matrix_view_t& out) const override {
        std::vector<double> values;
        const n4m_status_t st = predict_kernel(*ctx, X, values);
        return st != N4M_OK ? st : write_rows(values, out);
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        n4m_state_writer_t w;
        n4m_state_write_i64(&w, n_features_);
        n4m_state_write_i64(&w, n_outputs_);
        save_kernel(&w);
        StateBlock block;
        block.tag = kTagRegressor;
        block.bytes = std::move(w.bytes);
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        n_features_ = 0;
        n_outputs_ = 0;
        result_.reset();
        if (blocks.size() != 1 || blocks[0].tag != kTagRegressor) return N4M_ERR_CORRUPT_BUFFER;
        n4m_state_reader_t r(blocks[0].bytes.data(), blocks[0].bytes.size());
        std::int64_t p = 0, q = 0;
        if (!n4m_state_read_i64(&r, &p) || !n4m_state_read_i64(&r, &q) || p <= 0 ||
            p > (std::int64_t{1} << 31) || q <= 0 || q > (std::int64_t{1} << 20) ||
            !load_kernel(params, &r, p, q) || r.remaining() != 0) {
            set_error(ctx, "regressor state does not match the method");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n_features_ = p;
        n_outputs_ = q;
        return N4M_OK;
    }

    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        return check_kernel(ctx, params);
    }

  protected:
    // The kernel states size their arrays from the parameters they record,
    // so load already refuses most contradictions; this checks the rest.
    virtual n4m_status_t check_kernel(n4m_context_t*, const Params&) const { return N4M_OK; }
    virtual std::int64_t fitted_outputs(const FitInputs& in) const { return in.Y->cols; }
    // -1: the method has no such number.
    virtual std::int32_t components_used() const { return -1; }
    virtual n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                                    const FitInputs& in) = 0;
    virtual n4m_status_t predict_kernel(core::Context& ctx, const n4m_matrix_view_t& X,
                                        std::vector<double>& out) const = 0;
    virtual void save_kernel(n4m_state_writer_t* w) const = 0;
    // Restores the kernel state for p features and q targets; false when the
    // payload does not match.
    virtual bool load_kernel(const Params& params, n4m_state_reader_t* r, std::int64_t p,
                             std::int64_t q) = 0;

  private:
    std::uint64_t caps_;
    std::int64_t n_features_ = 0;
    std::int64_t n_outputs_ = 0;
    std::unique_ptr<n4m_method_result_t> result_;
};

// Both kernel PLS fits predict with a centered kernel against the retained training rows.
class KernelPlsRegressor final : public CoreRegressor {
  public:
    explicit KernelPlsRegressor(bool rosipal_trejo)
        : CoreRegressor(N4M_CAP_RETAINS_TRAINING_ROWS), rosipal_trejo_(rosipal_trejo) {}

  protected:
    std::int32_t components_used() const override {
        return model_.n_components_used;
    }
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        core::Config cfg;
        cfg.n_components = to_i32(params.get_int("n_components"));
        core::KernelPlsFit fit = core::KernelPlsFit::GramSimpls;
        std::int32_t orthogonal = 0;
        if (param_index(params.spec(), "n_orthogonal") >= 0) {
            orthogonal = to_i32(params.get_int("n_orthogonal"));
            fit = core::KernelPlsFit::Orthogonal;
        } else if (rosipal_trejo_) {
            fit = params.get_int("deflation") == 0 ? core::KernelPlsFit::Bilateral
                                                     : core::KernelPlsFit::ResponseOnly;
        } else {
            const bool column = param_index(params.spec(), "gram_centering") >= 0 &&
                                params.get_int("gram_centering") == 1;
            const bool pls2 = param_index(params.spec(), "solver") >= 0 &&
                              params.get_int("solver") == 1;
            if (pls2 && !column) {
                ctx.set_error("kernel PLS: solver=pls2 requires gram_centering=column");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            if (column) {
                fit = pls2 ? core::KernelPlsFit::ColumnCenteredPls2
                           : core::KernelPlsFit::ColumnCenteredSimpls;
            }
        }
        return core::fit_kernel_pls(ctx, cfg,
                                    static_cast<core::KernelType>(params.get_int("kernel")),
                                    params.get_double("gamma"), params.get_double("coef0"),
                                    to_i32(params.get_int("degree")), *in.X, *in.Y, model_, fit,
                                    !rosipal_trejo_ && params.get_bool("scale_y"), orthogonal);
    }
    n4m_status_t predict_kernel(core::Context& ctx, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        return core::predict_kernel_pls(ctx, model_, X, out);
    }
    // The kernel parameters come from the estimator parameters, except gamma,
    // whose 0 default resolves to 1 / n_features at fit.
    void save_kernel(n4m_state_writer_t* w) const override {
        n4m_state_write_f64(w, model_.gamma);
        write_f64s(w, model_.x_train);
        write_f64s(w, model_.alpha);
        write_f64s(w, model_.y_mean);
        write_f64s(w, model_.K_train_row_means);
        n4m_state_write_f64(w, model_.K_train_global_mean);
    }
    bool load_kernel(const Params& params, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        model_ = core::KernelPlsResult{};
        std::int64_t cells = 0;
        if (!n4m_state_read_f64(r, &model_.gamma) ||
            !n4m_state_peek_array_length(r, kMaxRows * p, &cells) || cells % p != 0) {
            return false;
        }
        const std::int64_t n = cells / p;
        model_.n_train = n;
        model_.n_features = static_cast<std::int32_t>(p);
        model_.n_targets = static_cast<std::int32_t>(q);
        model_.n_components = to_i32(params.get_int("n_components"));
        model_.kernel_type = static_cast<core::KernelType>(params.get_int("kernel"));
        model_.coef0 = params.get_double("coef0");
        model_.degree = to_i32(params.get_int("degree"));
        model_.column_centered_only = !rosipal_trejo_ &&
            param_index(params.spec(), "gram_centering") >= 0 && params.get_int("gram_centering") == 1;
        return n >= 2 && read_f64s(r, n * p, model_.x_train) && read_f64s(r, n * q, model_.alpha) &&
               read_f64s(r, q, model_.y_mean) && read_f64s(r, n, model_.K_train_row_means) &&
               n4m_state_read_f64(r, &model_.K_train_global_mean);
    }
    // The state keeps the kernel's effective gamma: the requested one, or
    // 1 / n_features for a requested gamma <= 0.
    n4m_status_t check_kernel(n4m_context_t* ctx, const Params& params) const override {
        const double requested = params.get_double("gamma");
        const double effective =
            requested <= 0.0 ? 1.0 / static_cast<double>(model_.n_features) : requested;
        return model_.gamma == effective ? N4M_OK : contradicts(ctx, "gamma");
    }

  private:
    bool rosipal_trejo_;
    core::KernelPlsResult model_;
};

// GPR on PLS scores: the posterior mean needs the rotation, the training
// scores and the GP dual weights.
class GprPlsRegressor final : public CoreRegressor {
  public:
    GprPlsRegressor() : CoreRegressor(N4M_CAP_RETAINS_TRAINING_ROWS) {}

  protected:
    std::int32_t components_used() const override {
        return core::components_used(model_.rotation_r,
                                     static_cast<std::size_t>(model_.n_components));
    }
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        core::Config cfg;
        cfg.n_components = to_i32(params.get_int("n_components"));
        return core::fit_gpr_pls(ctx, cfg, *in.X, *in.Y, params.get_double("length_scale"),
                                 params.get_double("noise_level"), 0, model_);
    }
    n4m_status_t predict_kernel(core::Context& ctx, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        return core::predict_gpr_pls(ctx, model_, X, out);
    }
    void save_kernel(n4m_state_writer_t* w) const override {
        write_f64s(w, model_.x_mean);
        write_f64s(w, model_.rotation_r);
        write_f64s(w, model_.gp.T_train);
        write_f64s(w, model_.gp.alpha);
        n4m_state_write_f64(w, model_.gp.y_mean_scalar);
    }
    bool load_kernel(const Params& params, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        model_ = core::GprPlsResult{};
        const std::int64_t k = params.get_int("n_components");
        std::int64_t cells = 0;
        if (q != 1 || k > p || !read_f64s(r, p, model_.x_mean) ||
            !read_f64s(r, p * k, model_.rotation_r) ||
            !n4m_state_peek_array_length(r, kMaxRows * k, &cells) || cells % k != 0) {
            return false;
        }
        const std::int64_t n = cells / k;
        model_.n_features = static_cast<std::int32_t>(p);
        model_.n_samples = static_cast<std::int32_t>(n);
        model_.n_components = static_cast<std::int32_t>(k);
        model_.length_scale = params.get_double("length_scale");
        model_.noise_level = params.get_double("noise_level");
        model_.gp.n_train = static_cast<std::int32_t>(n);
        model_.gp.n_components = static_cast<std::int32_t>(k);
        model_.gp.length_scale = model_.length_scale;
        model_.gp.noise_level = model_.noise_level;
        return n >= 1 && read_f64s(r, n * k, model_.gp.T_train) &&
               read_f64s(r, n, model_.gp.alpha) && n4m_state_read_f64(r, &model_.gp.y_mean_scalar);
    }

  private:
    core::GprPlsResult model_;
};

// LW-PLS refits a local PLS per query row, so its state is the training set.
class LwPlsRegressor final : public CoreRegressor {
  public:
    LwPlsRegressor() : CoreRegressor(N4M_CAP_RETAINS_TRAINING_ROWS) {}

  protected:
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        configure(params);
        core::LwPlsResult result;
        const n4m_status_t st =
            core::fit_predict_lw_pls(ctx, cfg_, *in.X, *in.Y, n_neighbors_, result);
        if (st != N4M_OK) return st;
        std::vector<double> x_storage, y_storage;
        const n4m_matrix_view_t x = contiguous_view(*in.X, x_storage);
        const n4m_matrix_view_t y = contiguous_view(*in.Y, y_storage);
        const auto* xd = static_cast<const double*>(x.data);
        const auto* yd = static_cast<const double*>(y.data);
        x_train_.assign(xd, xd + static_cast<std::ptrdiff_t>(x.rows * x.cols));
        y_train_.assign(yd, yd + static_cast<std::ptrdiff_t>(y.rows * y.cols));
        n_train_ = x.rows;
        return N4M_OK;
    }
    n4m_status_t predict_kernel(core::Context& ctx, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        return core::predict_lw_pls(ctx, cfg_, x_train_, y_train_, n_train_, n_neighbors_, X,
                                    out);
    }
    void save_kernel(n4m_state_writer_t* w) const override {
        write_f64s(w, x_train_);
        write_f64s(w, y_train_);
    }
    bool load_kernel(const Params& params, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        configure(params);
        std::int64_t cells = 0;
        if (!n4m_state_peek_array_length(r, kMaxRows * p, &cells) || cells % p != 0) return false;
        n_train_ = cells / p;
        return n_train_ >= n_neighbors_ && read_f64s(r, cells, x_train_) &&
               read_f64s(r, n_train_ * q, y_train_);
    }

  private:
    // The Gaussian-weighted mode is the kernel default; SIMPLS selects its
    // k-NN cutoff variant.
    void configure(const Params& params) {
        cfg_ = core::Config{};
        cfg_.n_components = to_i32(params.get_int("n_components"));
        if (params.get_int("mode") == 1) cfg_.solver = N4M_SOLVER_SIMPLS;
        cfg_.lw_localization = params.get_double("lambda_in_similarity");
        n_neighbors_ = to_i32(params.get_int("n_neighbors"));
    }
    core::Config cfg_;
    std::int32_t n_neighbors_ = 0;
    std::vector<double> x_train_, y_train_;
    std::int64_t n_train_ = 0;
};

// Missing-aware NIPALS: NIPALS that skips missing X cells (mixOmics); rows
// with missing responses are dropped; prediction treats a missing value as
// its training mean.
class MissingAwareNipalsRegressor final : public CoreRegressor {
  public:
    MissingAwareNipalsRegressor() : CoreRegressor(0) {}

  protected:
    std::int32_t components_used() const override {
        return model_.n_components_used;
    }
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        core::Config cfg;
        cfg.n_components = to_i32(params.get_int("n_components"));
        const core::MissingNipalsOptions options{
            params.get_double("tol"), to_i32(params.get_int("max_iter")),
            params.get_int("on_exhaustion") == 1, params.get_int("missing_response") == 1,
            params.get_int("loadings") == 1};
        return core::fit_missing_aware_nipals(ctx, cfg, *in.X, *in.Y, model_, options);
    }
    n4m_status_t predict_kernel(core::Context&, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        core::predict_missing_aware_nipals(model_, X, out);
        return N4M_OK;
    }
    void save_kernel(n4m_state_writer_t* w) const override {
        write_f64s(w, model_.coefficients);
        write_f64s(w, model_.x_mean);
        write_f64s(w, model_.y_mean);
    }
    bool load_kernel(const Params&, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        model_ = core::WeightedPlsResult{};
        model_.n_features = static_cast<std::int32_t>(p);
        model_.n_targets = static_cast<std::int32_t>(q);
        return read_f64s(r, p * q, model_.coefficients) && read_f64s(r, p, model_.x_mean) &&
               read_f64s(r, q, model_.y_mean);
    }

  private:
    core::WeightedPlsResult model_;
};

// PLS-GLM: the linear predictor on the input scale and the family's inverse
// link. The family is kept in the state and must match the parameters.
class PlsGlmRegressor final : public CoreRegressor {
  public:
    PlsGlmRegressor() : CoreRegressor(0) {}

  protected:
    std::int32_t components_used() const override {
        return model_.n_components_used;
    }
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        return core::fit_pls_glm(ctx, to_i32(params.get_int("n_components")),
                                 static_cast<core::GlmFamily>(params.get_int("family")),
                                 to_i32(params.get_int("max_iter")), params.get_double("tol"),
                                 *in.X, *in.Y, model_);
    }
    n4m_status_t predict_kernel(core::Context&, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        core::predict_pls_glm(model_, X, out);
        return N4M_OK;
    }
    void save_kernel(n4m_state_writer_t* w) const override {
        n4m_state_write_i64(w, static_cast<std::int64_t>(model_.family));
        write_f64s(w, model_.coefficients);
        write_f64s(w, model_.intercept);
    }
    bool load_kernel(const Params& params, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        model_ = core::PlsGlmResult{};
        std::int64_t family = -1;
        if (!n4m_state_read_i64(r, &family) || family != params.get_int("family")) return false;
        model_.family = static_cast<core::GlmFamily>(family);
        model_.n_features = static_cast<std::int32_t>(p);
        model_.n_targets = static_cast<std::int32_t>(q);
        return read_f64s(r, p * q, model_.coefficients) && read_f64s(r, q, model_.intercept);
    }

  private:
    core::PlsGlmResult model_;
};

// Koopman PLS: the map psi is replayed from the parameters and the stored
// arrays; `groups` names the series and `external_parameter` the time step of
// each training row. New rows need neither.
class KoopmanPlsRegressor final : public CoreRegressor {
  public:
    KoopmanPlsRegressor() : CoreRegressor(N4M_CAP_TRANSFORM) {}

    std::int64_t transform_cols() const noexcept override { return model_.n_components; }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }
    n4m_status_t transform(n4m_context_t*, const n4m_matrix_view_t& X,
                           n4m_matrix_view_t& out) const override {
        std::vector<double> scores;
        core::koopman_pls_scores(model_, X, scores);
        return write_rows(scores, out);
    }
    n4m_status_t transform_with_inputs(n4m_context_t* ctx, const FitInputs& in,
                                       n4m_matrix_view_t& out) const override {
        return transform(ctx, *in.X, out);
    }

  protected:
    n4m_status_t columns(n4m_context_t* ctx, const Params& params, std::int64_t width,
                         Columns& out) const override {
        const std::int64_t asked = params.get_int("n_components");
        const std::int64_t mapped = core::koopman_map_width(
            static_cast<core::KoopmanMap>(params.get_int("feature_map")), width,
            params.get_int("degree"), params.get_bool("include_original"),
            params.get_int("n_random_features"));
        if (asked > mapped) {
            static_cast<core::Context&>(*ctx).set_errorf(
                "Koopman PLS: n_components upper bound is %lld; got %lld",
                static_cast<long long>(mapped), static_cast<long long>(asked));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        out = exactly(asked);
        return N4M_OK;
    }
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        n4m_status_t st = check_finite(static_cast<n4m_context_t*>(&ctx), in.X, "X");
        if (st == N4M_OK) st = check_finite(static_cast<n4m_context_t*>(&ctx), in.Y, "y");
        if (st != N4M_OK) return st;
        core::KoopmanPlsOptions options;
        options.n_components = to_i32(params.get_int("n_components"));
        options.standardize = params.get_bool("standardize");
        options.map = static_cast<core::KoopmanMap>(params.get_int("feature_map"));
        options.degree = to_i32(params.get_int("degree"));
        options.include_original = params.get_bool("include_original");
        options.n_random_features = to_i32(params.get_int("n_random_features"));
        options.gamma = params.get_double("gamma");
        options.seed = static_cast<std::uint64_t>(params.get_int("seed"));
        options.horizon = params.get_int("horizon");
        st = core::fit_koopman_pls(ctx, options, *in.X, *in.Y, in.groups, in.external_parameter,
                                   model_);
        publish();
        return st;
    }
    n4m_status_t predict_kernel(core::Context&, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        core::predict_koopman_pls(model_, X, out);
        return N4M_OK;
    }
    void save_kernel(n4m_state_writer_t* w) const override {
        for (const auto* values : {&model_.x_mean, &model_.x_scale, &model_.frequencies,
                                   &model_.offsets, &model_.z_mean, &model_.rotation,
                                   &model_.score_coefficients, &model_.intercept, &model_.dynamics}) {
            write_f64s(w, *values);
        }
        n4m_state_write_i64(w, model_.n_pairs);
    }
    bool load_kernel(const Params& params, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        model_ = core::KoopmanPlsModel{};
        model_.n_features = p;
        model_.n_targets = q;
        model_.n_components = params.get_int("n_components");
        model_.map = static_cast<core::KoopmanMap>(params.get_int("feature_map"));
        model_.degree = params.get_int("degree");
        model_.include_original = params.get_bool("include_original");
        model_.horizon = params.get_int("horizon");
        const std::int64_t k = model_.n_components;
        // The payload bounds the map width before any array is sized from it.
        const std::int64_t d = core::koopman_map_width(model_.map, p, model_.degree,
                                                       model_.include_original,
                                                       params.get_int("n_random_features"));
        const bool rbf = model_.map == core::KoopmanMap::Rbf;
        const std::int64_t bound = static_cast<std::int64_t>(r->remaining() / 8);
        if (d <= 0 || d > bound || k > d || k * d > bound || (rbf && p > bound / d)) return false;
        model_.n_mapped = d;
        std::int64_t dynamic = 0;
        const bool ok =
            read_f64s(r, p, model_.x_mean) && read_f64s(r, p, model_.x_scale) &&
            read_f64s(r, rbf ? p * d : 0, model_.frequencies) &&
            read_f64s(r, rbf ? d : 0, model_.offsets) && read_f64s(r, d, model_.z_mean) &&
            read_f64s(r, d * k, model_.rotation) && read_f64s(r, k * q, model_.score_coefficients) &&
            read_f64s(r, q, model_.intercept) && n4m_state_peek_array_length(r, k * k, &dynamic) &&
            (dynamic == k * k || (dynamic == 0 && model_.horizon == 0)) &&
            read_f64s(r, dynamic, model_.dynamics) &&
            n4m_state_read_i64(r, &model_.n_pairs);
        publish();
        return ok;
    }

  private:
    void publish() {
        const std::int64_t k = model_.n_components;
        result_ = std::make_unique<n4m_method_result_t>();
        result_->set_double_matrix("score_coefficients", model_.score_coefficients, k,
                                   model_.n_targets);
        result_->set_double_matrix("intercept", model_.intercept, 1, model_.n_targets);
        if (!model_.dynamics.empty()) result_->set_double_matrix("dynamics", model_.dynamics, k, k);
        result_->set_int64_vector("n_pairs", {model_.n_pairs});
        result_->set_scalar(core::kComponentsUsed,
                            core::components_used(model_.rotation, static_cast<std::size_t>(k)));
    }

    core::KoopmanPlsModel model_;
    std::unique_ptr<n4m_method_result_t> result_;
};

// PLS-Cox: Y holds the survival time (column 0) and the event indicator
// (column 1, 1 = event, 0 = censored); predict returns the risk score.
class PlsCoxRegressor final : public CoreRegressor {
  public:
    PlsCoxRegressor() : CoreRegressor(0) {}

  protected:
    std::int32_t components_used() const override {
        return model_.n_components;
    }
    std::int64_t fitted_outputs(const FitInputs&) const override { return 1; }
    n4m_status_t fit_kernel(core::Context& ctx, const Params& params,
                            const FitInputs& in) override {
        const n4m_matrix_view_t& Y = *in.Y;
        if (Y.cols != 2) {
            ctx.set_error("PLS-Cox needs Y with two columns: time, event (0 or 1)");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const auto n = static_cast<std::size_t>(Y.rows);
        const auto* y = static_cast<const double*>(Y.data);
        std::vector<double> times(n);
        std::vector<std::int32_t> events(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double* row = y + static_cast<std::int64_t>(i) * Y.row_stride;
            const double e = row[Y.col_stride];
            if (e != 0.0 && e != 1.0) {
                ctx.set_error("PLS-Cox event indicators (Y column 1) must be 0 or 1");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            times[i] = row[0];
            events[i] = e == 1.0 ? 1 : 0;
        }
        return core::fit_pls_cox(ctx, to_i32(params.get_int("n_components")),
                                 to_i32(params.get_int("max_iter")), params.get_double("tol"),
                                 *in.X, times, events, model_);
    }
    n4m_status_t predict_kernel(core::Context&, const n4m_matrix_view_t& X,
                                std::vector<double>& out) const override {
        core::predict_pls_cox(model_, X, out);
        return N4M_OK;
    }
    void save_kernel(n4m_state_writer_t* w) const override {
        write_f64s(w, model_.coefficients);
        write_f64s(w, model_.x_mean);
    }
    bool load_kernel(const Params&, n4m_state_reader_t* r, std::int64_t p,
                     std::int64_t q) override {
        model_ = core::PlsCoxResult{};
        model_.n_features = static_cast<std::int32_t>(p);
        return q == 1 && read_f64s(r, p, model_.coefficients) && read_f64s(r, p, model_.x_mean);
    }

  private:
    core::PlsCoxResult model_;
};

// OnPLS as a transformer: the joint scores of every block, concatenated in
// block order (n × n_blocks·n_joint).
class OnPlsTransformer final : public Adapter {
  public:
    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_TRANSFORM | N4M_CAP_SERIALIZABLE;
    }
    std::int64_t n_features_in() const noexcept override { return n_features_; }
    std::int64_t n_outputs() const noexcept override { return 0; }
    std::int64_t transform_cols() const noexcept override {
        return static_cast<std::int64_t>(sizes_.size()) * model_.n_joint;
    }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        reset();
        const std::vector<std::int64_t> unique = params.get_ints("n_unique_per_block");
        std::vector<std::int32_t> unique32(unique.size());
        for (std::size_t b = 0; b < unique.size(); ++b) unique32[b] = to_i32(unique[b]);
        std::vector<std::int64_t> sizes(in.block_sizes, in.block_sizes + in.n_blocks);
        const n4m_status_t st =
            core::fit_on_pls(*ctx, core::Config{}, block_views(*in.X, sizes),
                             to_i32(params.get_int("n_joint")), unique32, model_,
                             params.get_int("joint_basis") == 1);
        if (st != N4M_OK) {
            reset();
            return st;
        }
        sizes_ = std::move(sizes);
        n_features_ = in.X->cols;
        result_ = std::make_unique<n4m_method_result_t>();
        core::publish_on_pls_fit_result(*result_, model_, in.X->rows);
        return N4M_OK;
    }

    n4m_status_t transform(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                           n4m_matrix_view_t& out) const override {
        std::vector<std::vector<double>> scores;
        const n4m_status_t st = core::on_pls_joint_scores(*ctx, model_, block_views(X, sizes_), scores);
        if (st != N4M_OK) return st;
        const auto k = static_cast<std::size_t>(model_.n_joint);
        const auto nb = sizes_.size();
        std::vector<double> values(static_cast<std::size_t>(X.rows) * nb * k);
        for (std::size_t i = 0; i < static_cast<std::size_t>(X.rows); ++i) {
            for (std::size_t b = 0; b < nb; ++b) {
                for (std::size_t c = 0; c < k; ++c) {
                    values[(i * nb + b) * k + c] = scores[b][i * k + c];
                }
            }
        }
        return write_rows(values, out);
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        n4m_state_writer_t w;
        n4m_state_write_i64_array(&w, sizes_.data(), static_cast<std::int64_t>(sizes_.size()));
        for (std::size_t b = 0; b < sizes_.size(); ++b) {
            write_f64s(&w, model_.x_mean_per_block[b]);
            write_f64s(&w, model_.unique_weights_per_block[b]);
            write_f64s(&w, model_.unique_loadings_per_block[b]);
            write_f64s(&w, model_.joint_weights_per_block[b]);
            write_f64s(&w, model_.joint_loadings_per_block[b]);
        }
        StateBlock block;
        block.tag = kTagOnPls;
        block.bytes = std::move(w.bytes);
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        reset();
        if (blocks.size() != 1 || blocks[0].tag != kTagOnPls || !load(params, blocks[0])) {
            reset();
            set_error(ctx, "OnPLS state does not match the method");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return N4M_OK;
    }

    // n_joint and n_unique_per_block size the loaded weights: load refuses a
    // contradiction.
    n4m_status_t check_params(n4m_context_t*, const Params&) const override { return N4M_OK; }

  protected:
    // One `n_unique_per_block` entry for each block.
    n4m_status_t columns(n4m_context_t*, const Params& params, std::int64_t,
                         Columns& out) const override {
        const auto blocks = static_cast<std::int64_t>(params.get_ints("n_unique_per_block").size());
        out = exactly(blocks * params.get_int("n_joint"));
        return N4M_OK;
    }

  private:
    bool load(const Params& params, const StateBlock& block) {
        n4m_state_reader_t r(block.bytes.data(), block.bytes.size());
        const std::vector<std::int64_t> unique = params.get_ints("n_unique_per_block");
        const auto nb = static_cast<std::int64_t>(unique.size());
        const std::int64_t k = params.get_int("n_joint");
        std::int64_t n_blocks = 0;
        if (!n4m_state_peek_array_length(&r, nb, &n_blocks) || n_blocks != nb || nb < 2) {
            return false;
        }
        sizes_.resize(static_cast<std::size_t>(nb));
        if (!n4m_state_read_i64_array(&r, sizes_.data(), nb)) return false;
        model_.n_blocks = static_cast<std::int32_t>(nb);
        model_.n_joint = static_cast<std::int32_t>(k);
        model_.x_mean_per_block.assign(sizes_.size(), {});
        model_.unique_weights_per_block.assign(sizes_.size(), {});
        model_.unique_loadings_per_block.assign(sizes_.size(), {});
        model_.joint_weights_per_block.assign(sizes_.size(), {});
        model_.joint_loadings_per_block.assign(sizes_.size(), {});
        for (std::size_t b = 0; b < sizes_.size(); ++b) {
            const std::int64_t p = sizes_[b];
            std::int64_t extracted = 0;
            if (p <= 0 || p > (std::int64_t{1} << 31) || !read_f64s(&r, p, model_.x_mean_per_block[b]) ||
                !n4m_state_peek_array_length(&r, unique[b] * p, &extracted) || extracted % p != 0 ||
                !read_f64s(&r, extracted, model_.unique_weights_per_block[b]) ||
                !read_f64s(&r, p * unique[b], model_.unique_loadings_per_block[b]) ||
                !read_f64s(&r, p * k, model_.joint_weights_per_block[b]) ||
                !read_f64s(&r, p * k, model_.joint_loadings_per_block[b])) {
                return false;
            }
            model_.n_unique_per_block.push_back(static_cast<std::int32_t>(unique[b]));
            n_features_ += p;
        }
        return r.remaining() == 0;
    }

    void reset() noexcept {
        result_.reset();
        model_ = core::OnPlsResult{};
        sizes_.clear();
        n_features_ = 0;
    }

    core::OnPlsResult model_;
    std::unique_ptr<n4m_method_result_t> result_;
    std::vector<std::int64_t> sizes_;
    std::int64_t n_features_ = 0;
};

template <typename T>
void destroy_result(T* h) {
    delete h;
}

// DS / PDS: paired source (X) -> target-domain maps; fit and state are set
// by the method.
template <typename T>
FittedKernel<T> transfer_map(n4m_status_t (*apply)(const T&, const n4m_matrix_view_t&,
                                                   std::vector<double>&)) {
    FittedKernel<T> kernel;
    kernel.create = [](T** h, const Params&) {
        *h = new T();
        return N4M_OK;
    };
    kernel.transform = [apply](const T* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
        std::vector<double> values;
        const n4m_status_t st = apply(*h, x, values);
        return st != N4M_OK ? st : write_rows(values, out);
    };
    kernel.destroy = destroy_result<T>;
    return kernel;
}

}  // namespace

std::unique_ptr<Adapter> make_kernel_pls(const MethodSpec&) {
    return std::make_unique<KernelPlsRegressor>(false);
}

std::unique_ptr<Adapter> make_kernel_pls_rosipal_trejo(const MethodSpec&) {
    return std::make_unique<KernelPlsRegressor>(true);
}

std::unique_ptr<Adapter> make_gpr_pls(const MethodSpec&) {
    return with_bounded_components(std::make_unique<GprPlsRegressor>());
}

std::unique_ptr<Adapter> make_lw_pls(const MethodSpec&) {
    return std::make_unique<LwPlsRegressor>();
}

std::unique_ptr<Adapter> make_missing_aware_nipals(const MethodSpec&) {
    return std::make_unique<MissingAwareNipalsRegressor>();
}

std::unique_ptr<Adapter> make_pls_glm(const MethodSpec&) {
    return std::make_unique<PlsGlmRegressor>();
}

std::unique_ptr<Adapter> make_koopman_pls(const MethodSpec&) {
    return std::make_unique<KoopmanPlsRegressor>();
}

std::unique_ptr<Adapter> make_pls_cox(const MethodSpec&) {
    return std::make_unique<PlsCoxRegressor>();
}

std::unique_ptr<Adapter> make_tr_on_pls(const MethodSpec&) {
    return std::make_unique<OnPlsTransformer>();
}

std::unique_ptr<Adapter> make_tr_ds(const MethodSpec&) {
    struct T : core::DsResult {
        bool fit_intercept{false};
        std::int32_t n_components{0};
        double tolerance{0.0};
    };
    FittedKernel<T> kernel = transfer_map<T>(
        [](const T& state, const n4m_matrix_view_t& X, std::vector<double>& out) {
            return core::apply_ds(state, X, out);
        });
    kernel.create = [](T** h, const Params& p) {
        const auto count = to_i32(p.get_int("n_components"));
        *h = new T();
        (*h)->fit_intercept = p.get_bool("fit_intercept");
        (*h)->n_components = count;
        (*h)->tolerance = p.get_double("tol");
        return N4M_OK;
    };
    kernel.fit = [](n4m_context_t* ctx, T* h, const FitInputs& in) {
        return core::fit_ds_svd(*ctx, *in.X, *in.X_target, h->fit_intercept,
                                h->n_components, h->tolerance, *h);
    };
    kernel.save = [](const T* h, n4m_state_writer_t* w) {
        write_f64s(w, h->transformation);
        write_f64s(w, h->bias);
        return N4M_OK;
    };
    kernel.load = [](T* h, n4m_state_reader_t* r, std::int64_t p) {
        return read_f64s(r, p * p, h->transformation) && read_f64s(r, p, h->bias)
                   ? N4M_OK
                   : N4M_ERR_CORRUPT_BUFFER;
    };
    return with_traits(fitted(std::move(kernel)), kAffine);
}

std::unique_ptr<Adapter> make_tr_pds(const MethodSpec&) {
    using T = core::PdsResult;
    FittedKernel<T> kernel = transfer_map<T>(core::apply_pds);
    // The half-width is kept on the result, which fit_pds resets and refills.
    kernel.create = [](T** h, const Params& p) {
        const auto half_width = to_i32(p.get_int("window_half_width"));
        const auto components = to_i32(p.get_int("n_components"));
        *h = new T();
        (*h)->window_half_width = half_width;
        (*h)->options.local_model = static_cast<core::PdsLocalModel>(p.get_int("local_model"));
        (*h)->options.n_components = components;
        (*h)->options.scale = p.get_bool("scale");
        (*h)->options.blend = (*h)->options.local_model == core::PdsLocalModel::Pls
            ? p.get_double("blend") : 0.0;
        return N4M_OK;
    };
    kernel.fit = [](n4m_context_t* ctx, T* h, const FitInputs& in) {
        return core::fit_pds(*ctx, *in.X, *in.X_target, h->window_half_width, *h, h->options);
    };
    kernel.save = [](const T* h, n4m_state_writer_t* w) {
        write_f64s(w, h->transformation);
        if (!h->bias.empty()) write_f64s(w, h->bias);
        return N4M_OK;
    };
    // The map is banded: entries farther than window_half_width from the
    // diagonal are never fitted and stay zero.
    kernel.load = [](T* h, n4m_state_reader_t* r, std::int64_t p) {
        if (!read_f64s(r, p * p, h->transformation)) return N4M_ERR_CORRUPT_BUFFER;
        if (h->options.local_model == core::PdsLocalModel::Pls) {
            if (!read_f64s(r, p, h->bias)) return N4M_ERR_CORRUPT_BUFFER;
        }
        if (h->options.blend > 0.0) return N4M_OK;
        for (std::int64_t j = 0; j < p; ++j) {
            for (std::int64_t k = 0; k < p; ++k) {
                if ((j - k > h->window_half_width || k - j > h->window_half_width) &&
                    h->transformation[static_cast<std::size_t>(j * p + k)] != 0.0) {
                    return N4M_ERR_CORRUPT_BUFFER;
                }
            }
        }
        return N4M_OK;
    };
    return with_traits(fitted(std::move(kernel)), kAffine);
}

}  // namespace n4m::estimator
