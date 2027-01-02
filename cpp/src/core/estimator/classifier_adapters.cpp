// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Classifier role adapters. Class labels are arbitrary int64 ids; the fitted
// state keeps them sorted and the kernels see 0-based indices. Every
// classifier exposes labels and its decision scores; probabilities only when
// the method defines them (logistic: softmax of its logits; QDA: normalized
// posteriors). Decisions are computed by the core kernels.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "core/aom_selection.hpp"
#include "core/aom_superblock.hpp"
#include "core/config.hpp"
#include "core/estimator/components_result.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/operator_bank_params.hpp"
#include "core/estimator/state_io.hpp"
#include "core/extra_pls.hpp"
#include "core/model.hpp"
#include "core/pls_lda.hpp"
#include "core/pls_logistic.hpp"

namespace n4m::estimator {

namespace {

constexpr std::uint32_t kTagClassifier = 0x31534C43u;  // "CLS1"

struct ModelDeleter {
    void operator()(n4m_model_t* m) const noexcept { n4m_model_destroy(m); }
};
struct ConfigDeleter {
    void operator()(n4m_config_t* c) const noexcept { n4m_config_destroy(c); }
};
using ModelPtr = std::unique_ptr<n4m_model_t, ModelDeleter>;
using ConfigPtr = std::unique_ptr<n4m_config_t, ConfigDeleter>;

n4m_status_t export_model(const n4m_model_t* model, n4m_state_writer_t* w) {
    std::size_t size = 0;
    n4m_status_t st = n4m_model_export_size(model, &size);
    if (st != N4M_OK) return st;
    std::vector<unsigned char> bytes(size);
    std::size_t written = 0;
    st = n4m_model_export_to_buffer(model, bytes.data(), size, &written);
    if (st != N4M_OK) return st;
    // Stored as an i64 array of bytes is wasteful; pack 8 bytes per value.
    n4m_state_write_i64(w, static_cast<std::int64_t>(written));
    std::vector<double> packed((written + 7) / 8, 0.0);
    std::memcpy(packed.data(), bytes.data(), written);
    n4m_state_write_f64_array(w, packed.data(), static_cast<std::int64_t>(packed.size()));
    return N4M_OK;
}

n4m_status_t import_model(n4m_context_t* ctx, n4m_state_reader_t* r, ModelPtr& out) {
    std::int64_t size = 0;
    if (!n4m_state_read_i64(r, &size) || size <= 0 || size > (std::int64_t{1} << 30)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    std::vector<double> packed(static_cast<std::size_t>((size + 7) / 8));
    if (!n4m_state_read_f64_array(r, packed.data(), static_cast<std::int64_t>(packed.size()))) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    n4m_model_t* raw = nullptr;
    const n4m_status_t st =
        n4m_model_import_from_buffer(ctx, packed.data(), static_cast<std::size_t>(size), &raw);
    if (st == N4M_OK) out.reset(raw);
    return st;
}

// Row-major softmax of n x c decision scores.
std::vector<double> softmax(const std::vector<double>& decision, std::size_t c) {
    std::vector<double> proba(decision.size(), 0.0);
    for (std::size_t i = 0; i * c < decision.size(); ++i) {
        const double* row = decision.data() + i * c;
        const double top = *std::max_element(row, row + c);
        double sum = 0.0;
        for (std::size_t j = 0; j < c; ++j) sum += proba[i * c + j] = std::exp(row[j] - top);
        for (std::size_t j = 0; j < c; ++j) proba[i * c + j] /= sum;
    }
    return proba;
}

// N4MM model of the rows X * coefficients (p x q) + intercept.
n4m_status_t affine_model(n4m_context_t* ctx, std::int64_t training_rows, std::int64_t p,
                          std::int64_t q, const double* coefficients, const double* intercept,
                          ModelPtr& out) {
    n4m_linear_predictor_spec_t spec{};
    spec.source_training_samples = training_rows;
    spec.n_features = to_i32(p);
    spec.n_targets = to_i32(q);
    spec.coefficients = coefficients;
    spec.intercept = intercept;
    n4m_model_t* model = nullptr;
    const n4m_status_t st = n4m_model_import_linear_predictor(ctx, &spec, &model);
    if (st == N4M_OK) out.reset(model);
    return st;
}

// Common life cycle: label encoding, decision -> labels, state framing.
class ClassifierAdapter : public Adapter {
  public:
    explicit ClassifierAdapter(bool probabilities) : probabilities_(probabilities) {}

    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_PREDICT_LABELS | N4M_CAP_DECISION_FUNCTION | N4M_CAP_SERIALIZABLE |
               (probabilities_ ? N4M_CAP_PREDICT_PROBA : 0);
    }
    std::int64_t n_features_in() const noexcept override { return n_features_; }
    std::int64_t n_outputs() const noexcept override {
        return static_cast<std::int64_t>(classes_.size());
    }
    const std::vector<std::int64_t>* classes() const noexcept override { return &classes_; }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        classes_.assign(in.labels, in.labels + in.n_labels);
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
        if (classes_.size() < 2) {
            classes_.clear();
            set_error(ctx, "a classifier needs at least two classes");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<std::int32_t> encoded(static_cast<std::size_t>(in.n_labels));
        for (std::size_t i = 0; i < encoded.size(); ++i) {
            encoded[i] = static_cast<std::int32_t>(
                std::lower_bound(classes_.begin(), classes_.end(), in.labels[i]) -
                classes_.begin());
        }
        n_features_ = in.X->cols;
        const n4m_status_t st = fit_encoded(ctx, params, in, encoded);
        if (st != N4M_OK) {
            classes_.clear();
            n_features_ = 0;
        }
        return st;
    }

    n4m_status_t decision_function(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                                   n4m_matrix_view_t& out) const override {
        std::vector<double> decision, proba;
        n4m_status_t st = scores(ctx, X, decision, proba);
        if (st == N4M_OK) st = write(decision, out);
        return st;
    }

    n4m_status_t predict_proba(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                               n4m_matrix_view_t& out) const override {
        std::vector<double> decision, proba;
        n4m_status_t st = scores(ctx, X, decision, proba);
        if (st == N4M_OK) st = write(proba, out);
        return st;
    }

    n4m_status_t predict_labels(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                                std::int64_t* out) const override {
        std::vector<double> decision, proba;
        const n4m_status_t st = scores(ctx, X, decision, proba);
        if (st != N4M_OK) return st;
        const std::size_t c = classes_.size();
        for (std::int64_t i = 0; i < X.rows; ++i) {
            const double* row = decision.data() + static_cast<std::size_t>(i) * c;
            out[i] = classes_[static_cast<std::size_t>(std::max_element(row, row + c) - row)];
        }
        return N4M_OK;
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        n4m_state_writer_t w;
        n4m_state_write_i64(&w, n_features_);
        n4m_state_write_i64_array(&w, classes_.data(), static_cast<std::int64_t>(classes_.size()));
        const n4m_status_t st = save_head(&w);
        if (st != N4M_OK) return st;
        StateBlock block;
        block.tag = kTagClassifier;
        block.bytes = std::move(w.bytes);
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks[0].tag != kTagClassifier) return N4M_ERR_CORRUPT_BUFFER;
        n4m_state_reader_t r(blocks[0].bytes.data(), blocks[0].bytes.size());
        std::int64_t width = 0, n_classes = 0;
        if (!n4m_state_read_i64(&r, &width) || width <= 0 ||
            !n4m_state_peek_array_length(&r, std::int64_t{1} << 20, &n_classes) || n_classes < 2) {
            return N4M_ERR_CORRUPT_BUFFER;
        }
        classes_.resize(static_cast<std::size_t>(n_classes));
        if (!n4m_state_read_i64_array(&r, classes_.data(), n_classes) ||
            !std::is_sorted(classes_.begin(), classes_.end()) ||
            std::adjacent_find(classes_.begin(), classes_.end()) != classes_.end()) {
            classes_.clear();
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n_features_ = width;
        const n4m_status_t st = load_head(ctx, params, &r);
        if (st != N4M_OK || r.remaining() != 0) {
            classes_.clear();
            n_features_ = 0;
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return N4M_OK;
    }

  protected:
    // Fits on 0-based labels; the class count is classes_.size().
    virtual n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params,
                                     const FitInputs& in,
                                     const std::vector<std::int32_t>& labels) = 0;
    // Decision (n x C) and, when defined, probabilities (n x C).
    virtual n4m_status_t scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                                std::vector<double>& decision,
                                std::vector<double>& proba) const = 0;
    virtual n4m_status_t save_head(n4m_state_writer_t* w) const = 0;
    virtual n4m_status_t load_head(n4m_context_t* ctx, const Params& params,
                                   n4m_state_reader_t* r) = 0;

    std::int32_t n_classes() const noexcept { return static_cast<std::int32_t>(classes_.size()); }

    // An embedded N4MM class-score model maps the fitted width to one column
    // per class.
    n4m_status_t check_model_shape(const n4m_model_t* model) const {
        std::int32_t p = 0, c = 0;
        if (n4m_model_get_n_features(model, &p) != N4M_OK ||
            n4m_model_get_n_targets(model, &c) != N4M_OK || p != n_features_ ||
            c != n_classes()) {
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return N4M_OK;
    }

  private:
    static n4m_status_t write(const std::vector<double>& values, n4m_matrix_view_t& out) {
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

    bool probabilities_;
    std::vector<std::int64_t> classes_;
    std::int64_t n_features_ = 0;
};

// Heads on the scores of a PLS model fitted to the one-hot class matrix
// (SIMPLS, centered, unscaled: the n4m reference configuration).
class PlsHeadClassifier : public ClassifierAdapter {
  public:
    PlsHeadClassifier(bool probabilities, n4m_algorithm_t algorithm)
        : ClassifierAdapter(probabilities), algorithm_(algorithm) {}

    const n4m_method_result_t* fit_result() const noexcept override { return used_.get(); }

  protected:
    n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             const std::vector<std::int32_t>& labels) override {
        const std::int64_t n = in.X->rows;
        const std::int32_t c = n_classes();
        std::vector<double> dummy(static_cast<std::size_t>(n * c), 0.0);
        for (std::size_t i = 0; i < labels.size(); ++i) {
            dummy[i * static_cast<std::size_t>(c) + static_cast<std::size_t>(labels[i])] = 1.0;
        }
        n4m_matrix_view_t Y{};
        n4m_matrix_view_init_rowmajor(&Y, dummy.data(), n, c, N4M_DTYPE_F64);
        n4m_config_t* raw_cfg = nullptr;
        n4m_status_t st = n4m_config_create(&raw_cfg);
        if (st != N4M_OK) return st;
        ConfigPtr cfg(raw_cfg);
        const std::int32_t k = to_i32(params.get_int("n_components"));
        st = n4m_config_set_algorithm(raw_cfg, algorithm_);
        const bool pls2 = param_index(params.spec(), "solver") >= 0 &&
                            params.get_int("solver") == 1;
        if (st == N4M_OK) {
            st = n4m_config_set_solver(raw_cfg, pls2 ? N4M_SOLVER_SVD : N4M_SOLVER_SIMPLS);
        }
        if (st == N4M_OK && pls2) st = n4m_config_set_tol(raw_cfg, 1e-14);
        if (st == N4M_OK) st = n4m_config_set_deflation(raw_cfg, N4M_DEFLATION_REGRESSION);
        if (st == N4M_OK) st = n4m_config_set_n_components(raw_cfg, k);
        if (st == N4M_OK) st = n4m_config_set_scale_x(raw_cfg, 0);
        if (st == N4M_OK) st = n4m_config_set_scale_y(raw_cfg, 0);
        if (st != N4M_OK) return st;
        n4m_model_t* raw_model = nullptr;
        st = n4m_model_fit(ctx, raw_cfg, in.X, &Y, &raw_model);
        if (st != N4M_OK) return st;
        model_.reset(raw_model);
        used_ = components_result(*model_);
        std::vector<double> train_scores;
        st = latent_scores(ctx, *in.X, train_scores);
        return st != N4M_OK ? st : fit_head(ctx, params, train_scores, labels, n, k);
    }

    n4m_status_t scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                        std::vector<double>& decision, std::vector<double>& proba) const override {
        std::vector<double> latent;
        const n4m_status_t st = latent_scores(ctx, X, latent);
        if (st != N4M_OK) return st;
        const std::size_t size = static_cast<std::size_t>(X.rows) * static_cast<std::size_t>(n_classes());
        decision.assign(size, 0.0);
        proba.assign(size, 0.0);
        head_scores(latent.data(), X.rows, decision.data(), proba.data());
        return N4M_OK;
    }

    n4m_status_t save_head(n4m_state_writer_t* w) const override {
        const n4m_status_t st = export_model(model_.get(), w);
        return st != N4M_OK ? st : save_head_params(w);
    }

    n4m_status_t load_head(n4m_context_t* ctx, const Params& params,
                           n4m_state_reader_t* r) override {
        n4m_status_t st = import_model(ctx, r, model_);
        used_.reset();
        if (st == N4M_OK) st = check_model_shape(model_.get());
        return st != N4M_OK ? st : load_head_params(params, r);
    }

    // The latent model records the fitted component count.
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        return check_int(ctx, params, "n_components", components());
    }

    virtual n4m_status_t fit_head(n4m_context_t* ctx, const Params& params,
                                  const std::vector<double>& scores,
                                  const std::vector<std::int32_t>& labels, std::int64_t n,
                                  std::int32_t k) = 0;
    virtual void head_scores(const double* latent, std::int64_t n, double* decision,
                             double* proba) const = 0;
    virtual n4m_status_t save_head_params(n4m_state_writer_t* w) const = 0;
    virtual n4m_status_t load_head_params(const Params& params, n4m_state_reader_t* r) = 0;

    std::int32_t components() const noexcept {
        std::int32_t k = 0;
        n4m_model_get_n_components(model_.get(), &k);
        return k;
    }

  private:
    n4m_status_t latent_scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                               std::vector<double>& out) const {
        const std::int32_t k = components();
        out.assign(static_cast<std::size_t>(X.rows) * static_cast<std::size_t>(k), 0.0);
        n4m_matrix_view_t T{};
        n4m_matrix_view_init_rowmajor(&T, out.data(), X.rows, k, N4M_DTYPE_F64);
        return n4m_model_transform(ctx, model_.get(), &X, &T);
    }

    n4m_algorithm_t algorithm_;
    ModelPtr model_;
    std::unique_ptr<n4m_method_result_t> used_;
};

class PlsLdaClassifier final : public PlsHeadClassifier {
  public:
    // Posterior normalization needs no extra state. Keep the 2.32 header.
    std::uint64_t state_capabilities() const noexcept override {
        return capabilities() & ~N4M_CAP_PREDICT_PROBA;
    }

    PlsLdaClassifier() : PlsHeadClassifier(true, N4M_ALGO_PLS_DA) {}

  protected:
    n4m_status_t fit_head(n4m_context_t* ctx, const Params&, const std::vector<double>& scores,
                          const std::vector<std::int32_t>& labels, std::int64_t n,
                          std::int32_t k) override {
        if (n <= n_classes()) {
            set_error(ctx, "PLS-LDA requires more samples than classes");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        return core::fit_pls_lda_head(*ctx, scores, labels, n, k, n_classes(), head_);
    }
    void head_scores(const double* latent, std::int64_t n, double* decision,
                     double* proba) const override {
        core::pls_lda_decision(head_, latent, n, decision);
        const auto c = static_cast<std::size_t>(n_classes());
        for (std::int64_t i = 0; i < n; ++i) {
            const double top = *std::max_element(decision, decision + c);
            double sum = 0;
            for (std::size_t j = 0; j < c; ++j) sum += proba[j] = std::exp(decision[j] - top);
            for (std::size_t j = 0; j < c; ++j) proba[j] /= sum;
            decision += c;
            proba += c;
        }
    }
    n4m_status_t save_head_params(n4m_state_writer_t* w) const override {
        n4m_state_write_f64_array(w, head_.inv_means.data(),
                                  static_cast<std::int64_t>(head_.inv_means.size()));
        n4m_state_write_f64_array(w, head_.constants.data(),
                                  static_cast<std::int64_t>(head_.constants.size()));
        return N4M_OK;
    }
    n4m_status_t load_head_params(const Params&, n4m_state_reader_t* r) override {
        head_.n_classes = n_classes();
        head_.n_components = components();
        head_.inv_means.resize(static_cast<std::size_t>(head_.n_classes * head_.n_components));
        head_.constants.resize(static_cast<std::size_t>(head_.n_classes));
        const bool ok =
            n4m_state_read_f64_array(r, head_.inv_means.data(),
                                     static_cast<std::int64_t>(head_.inv_means.size())) &&
            n4m_state_read_f64_array(r, head_.constants.data(), head_.n_classes);
        return ok ? N4M_OK : N4M_ERR_CORRUPT_BUFFER;
    }

  private:
    core::PlsLdaHead head_;
};

class PlsLogisticClassifier final : public PlsHeadClassifier {
  public:
    PlsLogisticClassifier() : PlsHeadClassifier(true, N4M_ALGO_PLS_REGRESSION) {}

  protected:
    n4m_status_t fit_head(n4m_context_t* ctx, const Params& params,
                          const std::vector<double>& scores,
                          const std::vector<std::int32_t>& labels, std::int64_t n,
                          std::int32_t k) override {
        return core::fit_pls_logistic_head(*ctx, scores, labels, n, k, n_classes(),
                                           to_i32(params.get_int("max_iter")), head_);
    }
    void head_scores(const double* latent, std::int64_t n, double* decision,
                     double* proba) const override {
        core::pls_logistic_predict(head_.intercepts, head_.coefficients, n_classes(),
                                   components(), latent, n, decision, proba);
    }
    n4m_status_t save_head_params(n4m_state_writer_t* w) const override {
        n4m_state_write_f64_array(w, head_.intercepts.data(),
                                  static_cast<std::int64_t>(head_.intercepts.size()));
        n4m_state_write_f64_array(w, head_.coefficients.data(),
                                  static_cast<std::int64_t>(head_.coefficients.size()));
        return N4M_OK;
    }
    n4m_status_t load_head_params(const Params&, n4m_state_reader_t* r) override {
        const auto tail = static_cast<std::size_t>(n_classes() - 1);
        head_.intercepts.resize(tail);
        head_.coefficients.resize(tail * static_cast<std::size_t>(components()));
        const bool ok =
            n4m_state_read_f64_array(r, head_.intercepts.data(), static_cast<std::int64_t>(tail)) &&
            n4m_state_read_f64_array(r, head_.coefficients.data(),
                                     static_cast<std::int64_t>(head_.coefficients.size()));
        return ok ? N4M_OK : N4M_ERR_CORRUPT_BUFFER;
    }

  private:
    core::PlsLogisticResult head_;
};

// PLS-QDA: the kernel's latent model and class Gaussians; decision from
// core::pls_qda_decision, probabilities the normalized posteriors.
class PlsQdaClassifier final : public ClassifierAdapter {
  public:
    PlsQdaClassifier() : ClassifierAdapter(true) {}

    const n4m_method_result_t* fit_result() const noexcept override { return used_.get(); }

  protected:
    n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             const std::vector<std::int32_t>& labels) override {
        core::Config cfg;
        cfg.n_components = to_i32(params.get_int("n_components"));
        if (params.get_int("solver") == 1) {
            cfg.solver = N4M_SOLVER_SVD;
            cfg.tol = 1e-14;
        }
        const n4m_status_t st = core::fit_pls_qda(*ctx, cfg, *in.X, labels, model_);
        if (st != N4M_OK) return st;
        used_ = components_result(core::components_used(
            model_.rotations_r, static_cast<std::size_t>(model_.n_components)));
        return N4M_OK;
    }

    n4m_status_t scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                        std::vector<double>& decision, std::vector<double>& proba) const override {
        const n4m_status_t st = core::pls_qda_decision(*ctx, model_, X, decision);
        if (st != N4M_OK) return st;
        proba = softmax(decision, static_cast<std::size_t>(model_.n_classes));
        return N4M_OK;
    }

    n4m_status_t save_head(n4m_state_writer_t* w) const override {
        n4m_state_write_i64(w, model_.n_components);
        for (const auto* v : {&model_.x_mean, &model_.rotations_r, &model_.class_means,
                              &model_.class_covariances, &model_.log_class_priors}) {
            n4m_state_write_f64_array(w, v->data(), static_cast<std::int64_t>(v->size()));
        }
        return N4M_OK;
    }

    // The kernel keeps min(n_components, n - 1, p) components; the training
    // row count is not stored, so the requested count is an upper bound.
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        return model_.n_components <= params.get_int("n_components") ? N4M_OK
                                                                     : contradicts(ctx, "n_components");
    }

    n4m_status_t load_head(n4m_context_t*, const Params&, n4m_state_reader_t* r) override {
        used_.reset();
        std::int64_t k = 0;
        if (!n4m_state_read_i64(r, &k) || k <= 0 || k > (std::int64_t{1} << 16)) {
            return N4M_ERR_CORRUPT_BUFFER;
        }
        const auto p = static_cast<std::size_t>(n_features_in());
        const auto a = static_cast<std::size_t>(k);
        const auto c = static_cast<std::size_t>(n_classes());
        model_.n_components = static_cast<std::int32_t>(k);
        model_.n_classes = n_classes();
        model_.x_mean.resize(p);
        model_.rotations_r.resize(p * a);
        model_.class_means.resize(c * a);
        model_.class_covariances.resize(c * a * a);
        model_.log_class_priors.resize(c);
        for (auto* v : {&model_.x_mean, &model_.rotations_r, &model_.class_means,
                        &model_.class_covariances, &model_.log_class_priors}) {
            if (!n4m_state_read_f64_array(r, v->data(), static_cast<std::int64_t>(v->size()))) {
                return N4M_ERR_CORRUPT_BUFFER;
            }
        }
        return N4M_OK;
    }

  private:
    core::PlsQdaResult model_;
    std::unique_ptr<n4m_method_result_t> used_;
};

// One score per class from an N4MM model. The scores of the indicator and
// sparse heads are unbounded and are not probabilities.
class ClassScoreModel : public ClassifierAdapter {
  public:
    explicit ClassScoreModel(bool probabilities = false) : ClassifierAdapter(probabilities) {}

  protected:
    n4m_status_t scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                        std::vector<double>& decision, std::vector<double>&) const override {
        decision.assign(static_cast<std::size_t>(X.rows) * static_cast<std::size_t>(n_classes()), 0.0);
        n4m_matrix_view_t out{};
        n4m_matrix_view_init_rowmajor(&out, decision.data(), X.rows, n_classes(), N4M_DTYPE_F64);
        return n4m_model_predict(ctx, model_.get(), &X, &out);
    }

    n4m_status_t save_head(n4m_state_writer_t* w) const override { return export_model(model_.get(), w); }
    n4m_status_t load_head(n4m_context_t* ctx, const Params&, n4m_state_reader_t* r) override {
        const n4m_status_t st = import_model(ctx, r, model_);
        return st != N4M_OK ? st : check_model_shape(model_.get());
    }

    ModelPtr model_;
};

// caret::plsda fits independent Gaussian kernel densities for the first C-1
// scores. Keep the fitted grids, so inference never needs calibration rows.
constexpr std::size_t grid_size = 512;
constexpr std::size_t grid_stride = grid_size + 2;

bool fit_density(std::vector<double>& x, double* grid) {
    if (x.size() < 2) return false;
    std::sort(x.begin(), x.end());
    const double n = static_cast<double>(x.size());
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / n;
    double ss = 0;
    for (double v : x) ss += (v - mean) * (v - mean);
    const auto quantile = [&](double p) {
        const double t = (n - 1) * p;
        const auto i = static_cast<std::size_t>(t);
        return x[i] + (t - static_cast<double>(i)) * (x[i + 1] - x[i]);
    };
    const double sd = std::sqrt(ss / (n - 1));
    double scale = std::min(sd, (quantile(0.75) - quantile(0.25)) / 1.34);
    if (!scale) scale = sd ? sd : std::abs(x.front());
    const double bw = 0.9 * (scale ? scale : 1.0) * std::pow(n, -0.2);
    // R 4.3.3 density.default: linear binning on the padded grid, then
    // convolution (the pre-4.4 kernel coordinates) and linear interpolation.
    const double lo = x.front() - 7 * bw;
    const double span = x.back() + 7 * bw - lo;
    const double step = span / (grid_size - 1);
    grid[0] = x.front() - 3 * bw;
    grid[1] = (x.back() + 3 * bw - grid[0]) / (grid_size - 1);
    if (!(step > 0 && grid[1] > 0 && std::isfinite(span))) return false;
    double bins[grid_size]{}, kernel[grid_size], smooth[grid_size]{};
    for (double v : x) {
        const double t = (v - lo) / step;
        if (!(t >= 0 && t <= grid_size - 1)) return false;
        const auto i = std::min(grid_size - 2, static_cast<std::size_t>(t));
        const double w = t - static_cast<double>(i);
        bins[i] += (1 - w) / n;
        bins[i + 1] += w / n;
    }
    for (std::size_t i = 0; i < grid_size; ++i) {
        const double z = static_cast<double>(i) * 2 * span / (2 * grid_size - 1) / bw;
        kernel[i] = std::exp(-0.5 * z * z) / (2.5066282746310005 * bw);
    }
    for (std::size_t j = 0; j < grid_size; ++j) {
        if (bins[j] == 0) continue;
        for (std::size_t i = 0; i < grid_size; ++i)
            smooth[i] += bins[j] * kernel[i < j ? j - i : i - j];
    }
    for (std::size_t j = 0; j < grid_size; ++j) {
        const double t = (grid[0] + static_cast<double>(j) * grid[1] - lo) / step;
        if (!(t >= 0 && t <= grid_size - 1)) return false;
        const auto i = std::min(grid_size - 2, static_cast<std::size_t>(t));
        grid[j + 2] = smooth[i] + (t - static_cast<double>(i)) * (smooth[i + 1] - smooth[i]);
    }
    return true;
}

class IndicatorClassifier final : public ClassScoreModel {
    std::uint64_t state_capabilities() const noexcept override {
        // Only kernel Bayes adds new data to the 2.32 score model.
        return density_.empty() ? capabilities() & ~N4M_CAP_PREDICT_PROBA : capabilities();
    }

  public:
    explicit IndicatorClassifier(bool orthogonal) : ClassScoreModel(true), orthogonal_(orthogonal) {}

    const n4m_method_result_t* fit_result() const noexcept override { return used_.get(); }

  protected:
    n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             const std::vector<std::int32_t>& labels) override {
        const auto n = in.X->rows;
        const auto c = n_classes();
        std::vector<double> indicators(static_cast<std::size_t>(n * c), 0.0);
        for (std::size_t i = 0; i < labels.size(); ++i)
            indicators[i * static_cast<std::size_t>(c) + static_cast<std::size_t>(labels[i])] = 1.0;
        n4m_matrix_view_t y{};
        n4m_matrix_view_init_rowmajor(&y, indicators.data(), n, c, N4M_DTYPE_F64);
        n4m_config_t* raw = nullptr;
        auto st = n4m_config_create(&raw);
        if (st != N4M_OK) return st;
        ConfigPtr cfg(raw);
        st = n4m_config_set_n_components(raw, to_i32(params.get_int("n_components")));
        if (st == N4M_OK) st = n4m_config_set_scale_x(raw, params.get_bool("scale_x"));
        if (st == N4M_OK) st = n4m_config_set_scale_y(raw, params.get_bool("scale_y"));
        if (st == N4M_OK && orthogonal_) {
            raw->opls_predictive = to_i32(params.get_int("pls_components"));
            st = n4m_config_set_algorithm(raw, N4M_ALGO_OPLS);
            if (st == N4M_OK) st = n4m_config_set_deflation(raw, N4M_DEFLATION_ORTHOGONAL);
        }
        if (st != N4M_OK) return st;
        n4m_model_t* model = nullptr;
        st = n4m_model_fit(ctx, raw, in.X, &y, &model);
        if (st != N4M_OK) return st;
        model_.reset(model);
        used_ = components_result(*model_);
        density_.clear();
        if (params.get_int("probability") == 0) return N4M_OK;
        std::vector<double> raw_scores, unused;
        st = ClassScoreModel::scores(ctx, *in.X, raw_scores, unused);
        if (st != N4M_OK) return st;
        const auto width = static_cast<std::size_t>(c);
        density_.resize(width + width * (width - 1) * grid_stride);
        for (std::size_t k = 0; k < width; ++k) {
            for (std::size_t j = 0; j + 1 < width; ++j) {
                std::vector<double> values;
                for (std::size_t i = 0; i < labels.size(); ++i)
                    if (static_cast<std::size_t>(labels[i]) == k)
                        values.push_back(raw_scores[i * width + j]);
                if (!fit_density(values, density_.data() + width + (k * (width - 1) + j) * grid_stride)) {
                    set_error(ctx, "Bayes probabilities need at least two finite scores per class and a usable bandwidth");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                density_[k] = std::log(static_cast<double>(values.size()) / static_cast<double>(n));
            }
        }
        return N4M_OK;
    }

    n4m_status_t scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                        std::vector<double>& decision, std::vector<double>& proba) const override {
        auto st = ClassScoreModel::scores(ctx, X, decision, proba);
        if (st != N4M_OK) return st;
        const auto c = static_cast<std::size_t>(n_classes());
        if (density_.empty()) {
            proba = softmax(decision, c);
            return N4M_OK;
        }
        std::vector<double> logits(decision.size());
        for (std::size_t i = 0; i < logits.size(); i += c) {
            for (std::size_t k = 0; k < c; ++k) {
                double v = density_[k];
                for (std::size_t j = 0; j + 1 < c; ++j) {
                    const auto* grid = density_.data() + c + (k * (c - 1) + j) * grid_stride;
                    const double pos = (decision[i + j] - grid[0]) / grid[1];
                    if (std::isnan(pos)) return N4M_ERR_NUMERICAL_FAILURE;
                    const auto index = static_cast<std::size_t>(std::ceil(std::clamp(pos, 0.0, 511.0) - 0.5));
                    const double d = grid[2 + index];
                    v += std::log(d == 0 ? 0.001 : d);
                }
                logits[i + k] = v;
            }
        }
        proba = softmax(logits, c);
        return N4M_OK;
    }

    n4m_status_t save_head(n4m_state_writer_t* w) const override {
        const auto st = ClassScoreModel::save_head(w);
        if (st == N4M_OK && !density_.empty())
            n4m_state_write_f64_array(w, density_.data(), static_cast<std::int64_t>(density_.size()));
        return st;
    }

    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        if (model_->algorithm != (orthogonal_ ? N4M_ALGO_OPLS : N4M_ALGO_PLS_REGRESSION) ||
            !model_->center_x || !model_->center_y || model_->solver != N4M_SOLVER_NIPALS)
            return N4M_ERR_CORRUPT_BUFFER;
        auto st = check_int(ctx, params, "n_components", model_->n_components);
        if (st == N4M_OK) st = check_int(ctx, params, "scale_x", model_->scale_x);
        if (st == N4M_OK) st = check_int(ctx, params, "scale_y", model_->scale_y);
        return st;
    }

    n4m_status_t load_head(n4m_context_t* ctx, const Params& params,
                           n4m_state_reader_t* r) override {
        used_.reset();
        auto st = ClassScoreModel::load_head(ctx, params, r);
        density_.clear();
        if (st != N4M_OK || params.get_int("probability") == 0) return st;
        const std::int64_t c = n_classes();
        const auto size = c + c * (c - 1) * static_cast<std::int64_t>(grid_stride);
        std::int64_t actual = 0;
        if (!n4m_state_peek_array_length(r, size, &actual) || actual != size ||
            static_cast<std::uint64_t>(size) > r->remaining() / sizeof(double))
            return N4M_ERR_CORRUPT_BUFFER;
        density_.resize(static_cast<std::size_t>(size));
        if (!n4m_state_read_f64_array(r, density_.data(), size)) return N4M_ERR_CORRUPT_BUFFER;
        for (std::size_t i = 0; i < density_.size(); ++i) {
            if (!std::isfinite(density_[i])) return N4M_ERR_CORRUPT_BUFFER;
            if (i < static_cast<std::size_t>(c)) continue;
            const auto part = (i - static_cast<std::size_t>(c)) % grid_stride;
            if ((part == 1 && density_[i] <= 0) || (part > 1 && density_[i] < 0))
                return N4M_ERR_CORRUPT_BUFFER;
        }
        return N4M_OK;
    }

  private:
    std::vector<double> density_;
    bool orthogonal_;
    std::unique_ptr<n4m_method_result_t> used_;
};

// Sparse PLS-DA: affine class scores from the kernel's coefficients.
class SparsePlsDaClassifier final : public ClassScoreModel {
  protected:
    n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             const std::vector<std::int32_t>& labels) override {
        n4m_config_t* raw_cfg = nullptr;
        n4m_status_t st = n4m_config_create(&raw_cfg);
        if (st != N4M_OK) return st;
        ConfigPtr cfg(raw_cfg);
        st = n4m_config_set_n_components(raw_cfg, to_i32(params.get_int("n_components")));
        if (st == N4M_OK) st = n4m_config_set_solver(raw_cfg, N4M_SOLVER_SIMPLS);
        if (st == N4M_OK) st = n4m_config_set_scale_x(raw_cfg, 0);
        if (st == N4M_OK) st = n4m_config_set_scale_y(raw_cfg, 0);
        // `spls::spls` direction-vector defaults: eps = 1e-4, maxstep = 100.
        if (st == N4M_OK) st = n4m_config_set_tol(raw_cfg, 1e-4);
        if (st == N4M_OK) st = n4m_config_set_max_iter(raw_cfg, 100);
        if (st != N4M_OK) return st;
        // The kernel reads the soft-threshold from the core config, which has
        // no public setter.
        auto* core_config = static_cast<core::Config*>(raw_cfg);
        core_config->sparsity_lambda = params.get_double("sparsity_lambda");
        core_config->sparse_pls_da_pls2 = params.get_int("select") == 1;
        core_config->sparse_pls_da_lda = params.get_int("classifier") == 1;
        n4m_method_result_t* raw = nullptr;
        const auto k = params.get_int("n_components");
        const auto nfit = in.X->rows;
        const auto transformed_p = in.X->cols;
        if (k < 1 || k > std::min(nfit - 1, transformed_p)) {
            ctx->set_errorf(
                "n_components k=%lld requires 1 <= k <= min(nfit-1, p_transformed); "
                "nfit=%lld, p_transformed=%lld",
                static_cast<long long>(k), static_cast<long long>(nfit),
                static_cast<long long>(transformed_p));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = n4m_estimators_sparse_pls_da_fit(ctx, raw_cfg, in.X, labels.data(),
                                              static_cast<std::int64_t>(labels.size()), &raw);
        if (st != N4M_OK) return st;
        std::unique_ptr<n4m_method_result_t, void (*)(n4m_method_result_t*)> result(
            raw, n4m_method_result_destroy);
        // Class scores are the affine map (x - x_mean) B + y_mean; the result's
        // "predictions" are one-hot argmax rows, so it is not an affine result.
        const double *coef = nullptr, *x_mean = nullptr, *y_mean = nullptr;
        std::int64_t p = 0, c = 0, rows = 0, cols = 0;
        st = n4m_method_result_get_double_matrix(result.get(), "coefficients", &coef, &p, &c);
        if (st == N4M_OK) st = n4m_method_result_get_double_matrix(result.get(), "x_mean", &x_mean, &rows, &cols);
        if (st == N4M_OK) st = n4m_method_result_get_double_matrix(result.get(), "y_mean", &y_mean, &rows, &cols);
        if (st != N4M_OK) return st;
        std::vector<double> intercept(static_cast<std::size_t>(c));
        for (std::int64_t j = 0; j < c; ++j) {
            double v = y_mean[j];
            for (std::int64_t f = 0; f < p; ++f) v -= x_mean[f] * coef[f * c + j];
            intercept[static_cast<std::size_t>(j)] = v;
        }
        return affine_model(ctx, in.X->rows, p, c, coef, intercept.data(), model_);
    }

    // The affine class-score map keeps no latent dimension: n_components and
    // sparsity_lambda are provenance.
    n4m_status_t check_params(n4m_context_t*, const Params&) const override { return N4M_OK; }

};

// Common parts of the classifiers that fit a regression to balanced class
// columns, then a balanced logistic head on its latent scores. The scores are
// affine in X, so the state is one N4MM model from X to the class logits.
class BalancedHeadClassifier : public ClassScoreModel {
  public:
    BalancedHeadClassifier() : ClassScoreModel(true) {}

  protected:
    n4m_status_t scores(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                        std::vector<double>& decision, std::vector<double>& proba) const override {
        const n4m_status_t st = ClassScoreModel::scores(ctx, X, decision, proba);
        if (st == N4M_OK) proba = softmax(decision, static_cast<std::size_t>(n_classes()));
        return st;
    }

    // The logits carry no trace of the parameters: they are provenance.
    n4m_status_t check_params(n4m_context_t*, const Params&) const override { return N4M_OK; }

    // n x C: 1 / sqrt(share of the class) in the column of the row's class,
    // else 0. A column then has the variance 1 - share.
    std::vector<double> balanced_targets(const std::vector<std::int32_t>& labels) const {
        const auto c = static_cast<std::size_t>(n_classes());
        const auto n = static_cast<double>(labels.size());
        std::vector<double> counts(c, 0.0), targets(labels.size() * c, 0.0);
        for (std::int32_t label : labels) counts[static_cast<std::size_t>(label)] += 1.0;
        for (std::size_t i = 0; i < labels.size(); ++i) {
            const auto j = static_cast<std::size_t>(labels[i]);
            targets[i * c + j] = 1.0 / std::sqrt(counts[j] / n);
        }
        return targets;
    }

    // The caller's folds, or those of scikit-learn's StratifiedKFold(cv)
    // without shuffle: rows sorted by class (classes by first appearance) are
    // dealt to the folds in turn, which gives the count of every class in every
    // fold, and the rows of a class then fill the folds in data order.
    n4m_status_t folds(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                       const std::vector<std::int32_t>& labels,
                       std::vector<std::int32_t>& ids, std::int32_t& n_folds) const {
        ids.assign(labels.size(), 0);
        if (in.fold_ids != nullptr) {
            n_folds = caller_folds(in, ids);
            return N4M_OK;
        }
        if (params.get_int("cv") > size_of(labels)) {
            set_error(ctx, "cv must be in [2, n_samples]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        n_folds = to_i32(params.get_int("cv"));
        const auto cv = static_cast<std::size_t>(n_folds);
        std::vector<bool> seen(static_cast<std::size_t>(n_classes()), false);
        std::size_t dealt = 0;
        for (const std::int32_t cls : labels) {
            if (seen[static_cast<std::size_t>(cls)]) continue;
            seen[static_cast<std::size_t>(cls)] = true;
            std::vector<std::int64_t> room(cv, 0);
            for (std::int32_t label : labels) {
                if (label == cls) ++room[dealt++ % cv];
            }
            std::size_t fold = 0;
            for (std::size_t i = 0; i < labels.size(); ++i) {
                if (labels[i] != cls) continue;
                while (room[fold] == 0) ++fold;
                --room[fold];
                ids[i] = static_cast<std::int32_t>(fold);
            }
        }
        return N4M_OK;
    }

    // Logistic head on the training scores X * directions (p x k).
    n4m_status_t fit_head(n4m_context_t* ctx, const Params& params, const n4m_matrix_view_t& X,
                          const std::vector<std::int32_t>& labels,
                          std::vector<double> directions) {
        const std::size_t k = directions.size() / static_cast<std::size_t>(X.cols);
        std::vector<double> latent(static_cast<std::size_t>(X.rows) * k), offset(k, 0.0);
        ModelPtr projection;
        n4m_status_t st = affine_model(ctx, X.rows, X.cols, size_of(offset), directions.data(),
                                       offset.data(), projection);
        n4m_matrix_view_t T{};
        n4m_matrix_view_init_rowmajor(&T, latent.data(), X.rows, size_of(offset), N4M_DTYPE_F64);
        if (st == N4M_OK) st = n4m_model_predict(ctx, projection.get(), &X, &T);
        if (st != N4M_OK) return st;
        return fit_head(ctx, params, X, labels, std::move(latent), std::move(directions),
                        std::move(offset));
    }

    // Logistic head on the given scores (n x k) of the training rows, each
    // column standardized (population deviation), folded into the class logits
    // for rows of scores X * directions + offset. The logit of the first class
    // is 0.
    n4m_status_t fit_head(n4m_context_t* ctx, const Params& params, const n4m_matrix_view_t& X,
                          const std::vector<std::int32_t>& labels, std::vector<double> latent,
                          std::vector<double> directions, std::vector<double> offset) {
        const auto n = static_cast<std::size_t>(X.rows);
        const auto p = static_cast<std::size_t>(X.cols);
        const auto c = static_cast<std::size_t>(n_classes());
        const std::size_t k = offset.size();
        for (std::size_t a = 0; a < k; ++a) {
            double mean = 0.0, squares = 0.0;
            for (std::size_t i = 0; i < n; ++i) mean += latent[i * k + a];
            mean /= static_cast<double>(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double d = latent[i * k + a] - mean;
                squares += d * d;
            }
            const double deviation = std::sqrt(squares / static_cast<double>(n));
            const double scale = deviation > 0.0 ? deviation : 1.0;
            for (std::size_t i = 0; i < n; ++i) {
                latent[i * k + a] = (latent[i * k + a] - mean) / scale;
            }
            for (std::size_t f = 0; f < p; ++f) directions[f * k + a] /= scale;
            offset[a] = (mean - offset[a]) / scale;
        }
        core::PlsLogisticResult head;
        const n4m_status_t st = core::fit_pls_logistic_head(
            *ctx, latent, labels, X.rows, to_i32(size_of(offset)), n_classes(),
            to_i32(params.get_int("max_iter")), head, params.get_double("C"));
        if (st != N4M_OK) return st;
        std::vector<double> coefficients(p * c, 0.0), intercept(c, 0.0);
        for (std::size_t j = 1; j < c; ++j) {
            const double* beta = head.coefficients.data() + (j - 1) * k;
            intercept[j] = head.intercepts[j - 1];
            for (std::size_t a = 0; a < k; ++a) {
                intercept[j] -= offset[a] * beta[a];
                for (std::size_t f = 0; f < p; ++f) {
                    coefficients[f * c + j] += directions[f * k + a] * beta[a];
                }
            }
        }
        return affine_model(ctx, X.rows, X.cols, n_classes(), coefficients.data(),
                            intercept.data(), model_);
    }
};

// AOM-PLS-DA, or POP-PLS-DA with selection "per_component": the AOM or POP
// selection of operators and component count on the balanced class columns.
class AomPlsDaClassifier final : public BalancedHeadClassifier {
  public:
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

  protected:
    n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             const std::vector<std::int32_t>& labels) override {
        result_.reset();
        std::vector<std::int32_t> ids;
        std::int32_t n_folds = 0;
        BankPtr bank;
        PlanPtr plan;
        n4m_status_t st = operator_bank(ctx, params, bank);
        if (st == N4M_OK) st = folds(ctx, params, in, labels, ids, n_folds);
        if (st == N4M_OK) st = validation_plan(ctx, ids, n_folds, plan);
        if (st != N4M_OK) return st;
        // Centred PLS of k components needs k < rows in every training fold.
        std::int64_t limit = in.X->cols;
        for (const auto& fold : plan->folds) {
            limit = std::min(limit, size_of(fold.train_indices) - 1);
        }
        const std::int64_t fixed = params.get_int("n_components");
        if (limit < std::max<std::int64_t>(fixed, 1)) {
            ctx->set_errorf("n_components=%lld needs as many columns and more rows in every "
                            "training fold; the data allow %lld",
                            static_cast<long long>(fixed), static_cast<long long>(limit));
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const std::int32_t most =
            to_i32(fixed > 0 ? fixed : std::min(limit, params.get_int("max_components")));
        const std::int32_t least = fixed > 0 ? most : 1;

        core::Config cfg;
        cfg.solver = N4M_SOLVER_SIMPLS;
        cfg.scale_x = 0;
        cfg.scale_y = 0;
        std::vector<double> targets = balanced_targets(labels);
        n4m_matrix_view_t Y{};
        n4m_matrix_view_init_rowmajor(&Y, targets.data(), in.X->rows, n_classes(), N4M_DTYPE_F64);
        auto result = std::make_unique<n4m_method_result_s>();
        std::vector<std::int64_t> operators;  // one per component
        std::vector<double> directions;
        if (params.get_int("selection") == 0) {
            core::AomGlobalSelectionResult r;
            st = core::select_aom_global(*ctx, cfg, *bank, *in.X, Y, *plan, most, r, least);
            if (st != N4M_OK) return st;
            directions = std::move(r.score_directions);
            operators.assign(static_cast<std::size_t>(r.selected_n_components),
                             r.selected_operator_index);
            result->set_scalar("best_score", r.best_score);
            result->set_double_matrix("rmse_curves", std::move(r.rmse_curves), r.n_operators, most);
        } else {
            core::AomPerComponentSelectionResult r;
            st = core::select_aom_per_component(*ctx, cfg, *bank, *in.X, Y, *plan, most, r, least);
            if (st != N4M_OK) return st;
            directions = std::move(r.score_directions);
            operators = r.selected_operator_indices;
            result->set_scalar("best_score", r.best_score);
            result->set_double_matrix("component_scores", std::move(r.component_scores), most,
                                      r.n_operators);
        }
        set_operators(*result, params);
        result->set_int64_vector("selected_operator_indices", operators);
        result->set_scalar("selected_n_components", static_cast<double>(operators.size()));
        st = fit_head(ctx, params, *in.X, labels, std::move(directions));
        if (st == N4M_OK) result_ = std::move(result);
        return st;
    }

    n4m_status_t load_head(n4m_context_t* ctx, const Params& params,
                           n4m_state_reader_t* r) override {
        result_.reset();
        return BalancedHeadClassifier::load_head(ctx, params, r);
    }

  private:
    std::unique_ptr<n4m_method_result_s> result_;
};

// Ridge on the outputs of all operators together, fitted to the balanced class
// columns. The head learns from the held-out ridge outputs of the folds: with
// more channels than rows, the outputs of the rows that fitted the ridge follow
// their own labels too closely to calibrate probabilities.
class AomRidgeClassifier final : public BalancedHeadClassifier {
  public:
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

  protected:
    n4m_status_t fit_encoded(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             const std::vector<std::int32_t>& labels) override {
        result_.reset();
        std::vector<std::int32_t> ids;
        std::int32_t n_folds = 0;
        BankPtr bank;
        n4m_status_t st = operator_bank(ctx, params, bank);
        if (st == N4M_OK) st = folds(ctx, params, in, labels, ids, n_folds);
        if (st != N4M_OK) return st;
        // The held-out outputs of a class that its ridge never saw say nothing.
        std::vector<std::int32_t> first(static_cast<std::size_t>(n_classes()), -1);
        std::vector<bool> spread(first.size(), false);
        for (std::size_t i = 0; i < labels.size(); ++i) {
            const auto c = static_cast<std::size_t>(labels[i]);
            if (first[c] < 0) first[c] = ids[i];
            if (ids[i] != first[c]) spread[c] = true;
        }
        if (std::find(spread.begin(), spread.end(), false) != spread.end()) {
            set_error(ctx, "every class needs rows in at least two folds");
            return N4M_ERR_INVALID_ARGUMENT;
        }

        // Blocks of unit mean square give the kernel a mean diagonal of
        // operators x channels: the grid is relative to it.
        core::SuperblockOptions options;
        options.fold_mean = true;
        options.ridge_path = true;
        const double unit = static_cast<double>(in.X->cols) *
                            static_cast<double>(bank->entries().size());
        const double low = params.get_double("alpha_grid_low");
        const std::int64_t size = params.get_int("alpha_grid_size");
        const double step = size > 1 ? (params.get_double("alpha_grid_high") - low) /
                                           static_cast<double>(size - 1)
                                     : 0.0;
        for (std::int64_t i = 0; i < size; ++i) {
            options.lambdas.push_back(unit * std::pow(10.0, low + static_cast<double>(i) * step));
        }

        std::vector<double> targets = balanced_targets(labels);
        n4m_matrix_view_t Y{};
        n4m_matrix_view_init_rowmajor(&Y, targets.data(), in.X->rows, n_classes(), N4M_DTYPE_F64);
        auto result = std::make_unique<n4m_method_result_s>();
        st = core::fit_aom_superblock(*ctx, bank->entries(), *in.X, Y, ids, options, *result);
        if (st == N4M_OK) {
            st = fit_head(ctx, params, *in.X, labels,
                          result->double_arrays.at("oof_predictions"),
                          result->double_arrays.at("input_coefficients"),
                          result->double_arrays.at("intercept"));
        }
        if (st != N4M_OK) return st;
        set_operators(*result, params);
        result_ = std::move(result);
        return N4M_OK;
    }

    n4m_status_t load_head(n4m_context_t* ctx, const Params& params,
                           n4m_state_reader_t* r) override {
        result_.reset();
        return BalancedHeadClassifier::load_head(ctx, params, r);
    }

  private:
    std::unique_ptr<n4m_method_result_s> result_;
};

}  // namespace

std::unique_ptr<Adapter> make_cls_aom_ridge_classifier(const MethodSpec&) {
    return std::make_unique<AomRidgeClassifier>();
}
std::unique_ptr<Adapter> make_cls_aom_pls_da(const MethodSpec&) {
    return std::make_unique<AomPlsDaClassifier>();
}
std::unique_ptr<Adapter> make_cls_pls_da(const MethodSpec&) {
    return with_bounded_components(std::make_unique<IndicatorClassifier>(false));
}
std::unique_ptr<Adapter> make_cls_opls_da(const MethodSpec&) {
    return with_bounded_components(std::make_unique<IndicatorClassifier>(true));
}
std::unique_ptr<Adapter> make_cls_pls_lda(const MethodSpec&) {
    return with_bounded_components(std::make_unique<PlsLdaClassifier>());
}
std::unique_ptr<Adapter> make_cls_pls_logistic(const MethodSpec&) {
    return with_bounded_components(std::make_unique<PlsLogisticClassifier>());
}
std::unique_ptr<Adapter> make_cls_pls_qda(const MethodSpec&) {
    return std::make_unique<PlsQdaClassifier>();
}
std::unique_ptr<Adapter> make_cls_sparse_pls_da(const MethodSpec&) {
    return with_bounded_components(std::make_unique<SparsePlsDaClassifier>());
}

}  // namespace n4m::estimator
