// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Catalog of PLS variants required to close the Overview taxonomy.
// Internal kernels — public ABI exposure ships with the binding tranche.
//
// Each method exposes a `fit_*` entry point that returns its own result
// struct. Predict-time helpers are provided where the model is not the
// usual (coefficients, intercept) linear shape.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"
#include "core/common/draws.hpp"

namespace n4m::core {

// ---- §7 Sparse variants ------------------------------------------------

// Sparse PLS-DA: dummy-encodes Y class labels then runs sparse SIMPLS.
struct SparsePlsDaResult {
    std::int32_t n_classes{0};
    std::vector<double> class_priors;       // n_classes
    std::vector<double> coefficients;       // n_features × n_classes
    std::vector<double> x_mean;
    std::vector<double> y_mean;             // n_classes
};

[[nodiscard]] n4m_status_t fit_sparse_pls_da(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const std::vector<std::int32_t>& y_labels,
    SparsePlsDaResult& out);

// Group sparse PLS: soft-thresholds groups of features together. Groups
// are described by a `group_assignment` vector of length n_features
// (0-based group ids).
struct GroupSparsePlsResult {
    std::int32_t n_features{0};
    std::int32_t n_components{0};
    std::int32_t n_components_used{0};      // fewer when the data hold no further one
    std::int32_t n_targets{0};
    std::int32_t n_groups{0};
    std::vector<double> coefficients;       // p × q
    std::vector<double> x_mean;
    std::vector<double> y_mean;
    std::vector<std::int32_t> iterations;   // gPLS inner iterations per component
};

// Group PLS of Liquet et al. (2016), as sgPLS::gPLS: per component the X
// weight is the group soft-thresholded power iteration on X_h'Y_h keeping
// keep_groups groups (0 = all), then sgPLS deflation (regression or
// canonical); X and Y centred and, when scale, divided by their standard
// deviation (n - 1). Coefficients follow predict.gPLS, on the raw scale.
[[nodiscard]] n4m_status_t fit_gpls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const std::vector<std::int32_t>& group_assignment,
    const std::vector<std::int32_t>& keep_groups,
    bool canonical,
    bool scale,
    std::int32_t max_iter,
    double tol,
    GroupSparsePlsResult& out);

// Fused sparse PLS: penalizes consecutive feature pairs (|w_i - w_{i+1}|)
// in addition to the elementwise L1. Returns the standard PLS shape.
[[nodiscard]] n4m_status_t fit_fused_sparse_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    double l1_lambda,
    double fusion_lambda,
    GroupSparsePlsResult& out);

// ---- §1 CPPLS / powered PLS -------------------------------------------

struct CpplsResult {
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_components{0};
    std::int32_t n_components_used{0};      // fewer when the data hold no further one
    double gamma{0.5};
    std::vector<double> coefficients;
    std::vector<double> x_mean;
    std::vector<double> y_mean;
};

[[nodiscard]] n4m_status_t fit_cppls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    double gamma,
    CpplsResult& out);

// ---- Weighted / robust / ridge / continuum -----------------------------

struct WeightedPlsResult {
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_components{0};
    std::int32_t n_components_used{0};      // fewer when the data hold no further one
    std::vector<double> coefficients;
    std::vector<double> x_mean;
    std::vector<double> y_mean;
    std::vector<double> x_scale;  // Fitted PRM scales, when available.
    std::vector<double> y_scale;
};

// Weighted PLS: each sample has a positive weight; centres and scales X and
// Y with weighted statistics as the center_* / scale_* flags declare,
// pre-multiplies the rows by sqrt(weight) and fits PLS (NIPALS or SIMPLS).
[[nodiscard]] n4m_status_t fit_weighted_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const std::vector<double>& sample_weights,
    WeightedPlsResult& out,
    std::int64_t ddof = 1, bool weighted_mean_scale = false);

[[nodiscard]] n4m_status_t weighted_pls_result(
    n4m_context_t* ctx, const n4m_config_t* cfg, const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y, const double* weights, std::int64_t weight_count,
    std::int64_t ddof, bool weighted_mean_scale, n4m_method_result_t** out);

// Robust PLS: partial robust M-regression (chemometrics::prm) on X and y
// centred with medians and optionally scaled by R-compatible MAD.
// The legacy option runs Huber IRLS over weighted PLS.
[[nodiscard]] n4m_status_t fit_robust_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    double huber_k,
    std::int32_t max_irls_iter,
    WeightedPlsResult& out);

// Ridge PLS: PLS on X and Y centred and scaled as the flags declare, with
// sqrt(lambda) I_p rows appended to X and zero rows to Y (no re-centring).
// With NIPALS, `prefixes` receives the coefficients of 1, 2, ... components.
// `shared` keeps the QR of a wide X for the fits of the same X with other
// penalties or numbers of components.
struct RowReduction {
    std::vector<double> qr;
    std::vector<double> tau;
};
[[nodiscard]] n4m_status_t fit_ridge_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    double ridge_lambda,
    WeightedPlsResult& out,
    std::vector<std::vector<double>>* prefixes = nullptr,
    RowReduction* shared = nullptr);

// Stone and Brooks (1990) continuum regression with continuum parameter
// alpha in [0, 1) (0 = OLS, 1/2 = PLS, -> 1 = PCR), each response column
// fitted on its own: component k maximises (w'X'y)^2 (w'X'Xw)^(gamma - 1),
// gamma = alpha / (1 - alpha), over unit w with X w orthogonal to the earlier
// scores. Only the JICO preset selects the Newton branch. In both cases
// the coefficients are the least-squares fit of y on the scores.
enum class ContinuumRootStop { roundoff, tolerance };

[[nodiscard]] n4m_status_t fit_continuum_regression_stone_brooks(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    double alpha,
    WeightedPlsResult& out,
    ContinuumRootStop root_stop = ContinuumRootStop::roundoff,
    std::vector<double>* directions = nullptr,
    std::vector<std::int32_t>* direction_counts = nullptr);

[[nodiscard]] n4m_status_t continuum_regression_result(
    n4m_context_t* ctx, const n4m_config_t* cfg, const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y, double alpha, ContinuumRootStop root_stop,
    n4m_method_result_t** out);

// ---- §13 classifier / GLM heads ----------------------------------------

enum class GlmFamily : std::int32_t { Gaussian = 0, Poisson = 1, Binomial = 2 };

struct PlsGlmResult {
    GlmFamily family{GlmFamily::Gaussian};
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_components{0};           // min(n_components, n - 1, p)
    std::int32_t n_components_used{0};      // of the target that uses the most
    std::vector<double> coefficients;       // p × q, linear-predictor scale
    std::vector<double> intercept;          // q
};

// PLS generalized linear regression (Bastien, Esposito Vinzi & Tenenhaus
// 2005), as plsRglm runs it with scaleX = FALSE, one model per Y column.
// Component k takes as weight of column j the coefficient of the deflated
// X_j in the GLM of y on (1, t_1..t_{k-1}, X_j) (Gaussian: closed-form
// partial regression; Poisson log / binomial logit: IRLS), normalized;
// X is deflated on each score. The final GLM on (1, T) is folded back to
// the input scale through W (P'W)^{-1}. Every IRLS fit follows R
// stats::glm.fit, which plsRglm calls with the default glm.control: start
// mu = y + 0.1 (Poisson) or (y + 0.5) / 2 (binomial), stop after `max_iter`
// steps (maxit, 25) or once |dev - dev_old| / (|dev| + 0.1) < `tol`
// (epsilon, 1e-8).
[[nodiscard]] n4m_status_t fit_pls_glm(
    Context& ctx,
    std::int32_t n_components,
    GlmFamily family,
    std::int32_t max_iter,
    double tol,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,           // n × q; Poisson >= 0, binomial in [0, 1]
    PlsGlmResult& out);

// Mean response g^{-1}(X B + b), row-major n × q.
void predict_pls_glm(const PlsGlmResult& model, const n4m_matrix_view_t& X,
                     std::vector<double>& out);

struct PlsQdaResult {
    std::int32_t n_classes{0};
    std::int32_t n_components{0};
    std::vector<double> class_means;        // n_classes × n_components
    std::vector<double> class_covariances;  // n_classes × n_components × n_components
    std::vector<double> log_class_priors;
    std::vector<double> rotations_r;        // p × n_components
    std::vector<double> x_mean;
};

// PLS-QDA: the latent space of the PLS-DA SIMPLS solver (fit_model) on the
// one-hot labels, centred and unscaled, with min(cfg.n_components, n - 1, p)
// components (only n_components is read from cfg). The scores
// t = (x - x_mean) R have unit norm, so the class Gaussians do not depend on
// the units of X; a component the solver publishes as null (flagged
// unresolved, zero rotation column) is not a latent direction and keeps zero
// class means and covariance rows / columns.
[[nodiscard]] n4m_status_t fit_pls_qda(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const std::vector<std::int32_t>& y_labels,
    PlsQdaResult& out);

// Quadratic discriminant decision for new rows of X (row-major n x
// n_classes): with s = (x - x_mean) R on the m latent directions (nonzero
// rotation columns), the score of class c is
//   -0.5 * ((s - mu_c)' Sigma_c^{-1} (s - mu_c) + log|Sigma_c|) + log pi_c,
// the scikit-learn QuadraticDiscriminantAnalysis decision (log pi_c alone
// when m = 0). Fails with N4M_ERR_NUMERICAL_FAILURE when a class covariance
// on the latent directions is not positive definite.
[[nodiscard]] n4m_status_t pls_qda_decision(
    Context& ctx,
    const PlsQdaResult& model,
    const n4m_matrix_view_t& X,
    std::vector<double>& decision);

struct PlsCoxResult {
    std::int32_t n_features{0};
    std::int32_t n_components{0};
    std::vector<double> coefficients;       // p, risk score (x - x_mean) . coefficients
    std::vector<double> x_mean;
    std::vector<double> event_times;        // distinct event times, ascending
    std::vector<double> baseline_hazard;    // Breslow increments at event_times
};

// Deviance-residual PLS-Cox (Bastien 2008; plsRcox::coxplsDR): X is
// standardized (population sd), the deviance residuals of the null Cox
// model are regressed on it by NIPALS PLS1, and a Breslow Cox model is
// fitted on the scores by Newton-Raphson (at most `max_iter` steps, stopping
// when no coefficient moves by `tol`). Ties use the Breslow risk sets.
// `event_indicators` is nonzero for an observed event, 0 for censoring.
[[nodiscard]] n4m_status_t fit_pls_cox(
    Context& ctx,
    std::int32_t n_components,
    std::int32_t max_iter,
    double tol,
    const n4m_matrix_view_t& X,
    const std::vector<double>& survival_times,
    const std::vector<std::int32_t>& event_indicators,
    PlsCoxResult& out);

// Risk scores (linear predictors) of new rows.
void predict_pls_cox(const PlsCoxResult& model, const n4m_matrix_view_t& X,
                     std::vector<double>& out);

// ---- Calibration transfer + MIR-PLS + missing-aware NIPALS -------------

enum class PdsLocalModel { LeastSquares, Pls };

struct PdsOptions {
    PdsLocalModel local_model{PdsLocalModel::LeastSquares};
    std::int32_t n_components{2};
    bool scale{true};
    double blend{0.0};
};

struct PdsResult {
    std::int32_t window_half_width{0};
    PdsOptions options;
    std::vector<double> transformation;     // p_target × p_source
    std::vector<double> bias;
};

[[nodiscard]] n4m_status_t fit_pds(
    Context& ctx,
    const n4m_matrix_view_t& X_source,
    const n4m_matrix_view_t& X_target,
    std::int32_t window_half_width,
    PdsResult& out,
    PdsOptions options = {});

// Maps source rows to the target space: X @ transformation' (n × p_target).
// N4M_ERR_SHAPE_MISMATCH when X does not have the source width.
[[nodiscard]] n4m_status_t apply_pds(
    const PdsResult& model,
    const n4m_matrix_view_t& X,
    std::vector<double>& out);

struct DsResult {
    std::vector<double> transformation;     // p_source × p_target
    std::vector<double> bias;               // p_target
};

[[nodiscard]] n4m_status_t fit_ds_svd(
    Context& ctx, const n4m_matrix_view_t& X_source, const n4m_matrix_view_t& X_target,
    bool center, std::int32_t n_components, double tolerance, DsResult& out);

// Maps source rows to the target space: X @ transformation + bias.
// N4M_ERR_SHAPE_MISMATCH when X does not have the source width.
[[nodiscard]] n4m_status_t apply_ds(
    const DsResult& model,
    const n4m_matrix_view_t& X,
    std::vector<double>& out);

struct MirPlsResult {
    std::int32_t n_components_used{0};      // of the regression of X on Y
    std::vector<double> coefficients;       // p × q  (X → Y mapping)
    std::vector<double> x_mean;
    std::vector<double> y_mean;
};

[[nodiscard]] n4m_status_t fit_mir_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    MirPlsResult& out);

// Missing-aware NIPALS: PLS regression NIPALS that skips missing (non-finite)
// X cells, as mixOmics `pls` (regression mode, unscaled) does; rows with a
// missing response are not used as training targets (complete-case responses).
struct MissingNipalsOptions {
    double tolerance{1e-26};
    std::int32_t max_iterations{10000};
    bool keep_last_on_exhaustion{false};
    bool observed_responses{false};
    bool zero_filled_loadings{false};  // mixOmics: final loadings count a missing cell as 0
};

[[nodiscard]] n4m_status_t fit_missing_aware_nipals(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    WeightedPlsResult& out,
    const MissingNipalsOptions& options = {});

// Predictions with the fit's imputation: a non-finite entry of X is replaced
// by its column mean, so it contributes nothing to y_mean + (x - x_mean) B.
void predict_missing_aware_nipals(
    const WeightedPlsResult& model,
    const n4m_matrix_view_t& X,
    std::vector<double>& out);

// ---- §18 approximate-PRESS / Bayesian rules ----------------------------

struct ApproximatePressResult {
    std::int32_t n_components{0};
    std::int32_t selected_n_components{0};
    std::vector<double> press_per_component;
    std::vector<double> rmse_per_component;
};

[[nodiscard]] n4m_status_t approximate_press(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    std::int32_t max_components,
    ApproximatePressResult& out);

// ---- §20 Ensembles ----------------------------------------------------

struct EnsemblePlsResult {
    std::int32_t n_estimators{0};
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_components{0};
    // Averaged coefficients across base learners.
    std::vector<double> coefficients;
    std::vector<double> x_mean;
    // Ensemble prediction at x_mean (the training X mean).
    std::vector<double> y_mean;
};

[[nodiscard]] n4m_status_t fit_bagging_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    std::int32_t n_estimators,
    std::uint64_t seed,
    EnsemblePlsResult& out);

// Bagging on a draw source. Draw records: one choices(n, n) record per
// estimator, in estimator order: the n bootstrap row indices drawn with
// replacement (= the sample indices scikit-learn's BaggingRegressor draws by
// RandomState.randint(0, n, n)). The seeded overload above uses
// std::mt19937_64(seed) with the portable bounded draw.
[[nodiscard]] n4m_status_t fit_bagging_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    std::int32_t n_estimators,
    DrawSource& draws,
    EnsemblePlsResult& out);

[[nodiscard]] n4m_status_t fit_boosting_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    std::int32_t n_estimators,
    double learning_rate,
    EnsemblePlsResult& out);

[[nodiscard]] n4m_status_t fit_random_subspace_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    std::int32_t n_estimators,
    std::int32_t features_per_subspace,
    std::uint64_t seed,
    EnsemblePlsResult& out);

// One record of distinct feature indices per member, in sampled order.
[[nodiscard]] n4m_status_t fit_random_subspace_pls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    std::int32_t n_estimators,
    std::int32_t features_per_subspace,
    std::uint64_t seed,
    EnsemblePlsResult& out,
    DrawSource& draws);

}  // namespace n4m::core
