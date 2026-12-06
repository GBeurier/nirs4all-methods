// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "n4m/fanova.h"
#include "n4m/estimator.h"
#include "n4m/explain.h"
#include "n4m/mixed_effects.h"
#include "n4m/n4m.h"

namespace {
template<class T>
T scalar() {
    T value{};
    if (!(std::cin >> value))
        throw std::runtime_error("Invalid scalar input");
    return value;
}

template<>
double scalar<double>() {
    return std::stod(scalar<std::string>());
}

template<class T>
std::vector<T> output(int64_t length) {
    if (length < 0)
        throw std::runtime_error("Negative buffer length");
    return std::vector<T>(static_cast<size_t>(length));
}

template<class T>
int64_t length(const std::vector<T>& values) {
    return static_cast<int64_t>(values.size());
}

template<class T>
std::vector<T> input(int64_t length) {
    auto result = output<T>(length);
    for (auto& value : result)
        value = scalar<T>();
    return result;
}

template<>
std::vector<uint8_t> input(int64_t length) {
    const auto values = input<int>(length);
    return {values.begin(), values.end()};
}

template<class T>
void emit(const char* label, const std::vector<T>& values) {
    std::cout << label;
    for (auto value : values)
        std::cout << ' ' << +value;
    std::cout << '\n';
}

template<class T>
void emit(const char* label, T value) {
    emit(label, std::vector<T>{value});
}

template<class T>
struct Matrix {
    int64_t rows, cols;
    std::vector<T> data;

    Matrix(int64_t r, int64_t c) : rows(r), cols(c), data(output<T>(r * c)) {
    }
    Matrix(int64_t r, int64_t c, std::vector<T> values)
        : rows(r), cols(c), data(std::move(values)) {
    }

    static Matrix read() {
        const auto rows = scalar<int64_t>();
        const auto cols = scalar<int64_t>();
        if (rows < 1 || cols < 1 || rows > 100000 || cols > 10000)
            throw std::runtime_error("Invalid matrix dimensions");
        return {rows, cols, input<T>(rows * cols)};
    }

    n4m_matrix_view_t view() {
        const auto dtype = std::is_same_v<T, int64_t> ? N4M_DTYPE_I64 : N4M_DTYPE_F64;
        return {data.data(), rows, cols, cols, 1, dtype, 0};
    }
};

void require(n4m_status_t status, n4m_context_t* ctx = nullptr) {
    if (status != N4M_OK)
        throw std::runtime_error(std::to_string(status)
                                 + (ctx ? std::string(": ") + n4m_context_last_error(ctx) : ""));
}

void model_agnostic_shap(n4m_context_t* ctx) {
    auto query = Matrix<double>::read();
    auto background = Matrix<double>::read();
    const auto method = scalar<std::string>();
    const auto model = scalar<std::string>();
    if (background.cols != query.cols
        || !((model == "nonlinear" && query.cols == 5)
             || (model == "three-feature" && query.cols == 3) || model == "ridge"))
        throw std::runtime_error("Unexpected SHAP predictor or feature count");

    n4m_explain_options_v1_t options{};
    require(n4m_explain_options_init_v1(&options), ctx);
    if (method == "exact_shap")
        options.method = N4M_EXPLAIN_EXACT_SHAP;
    else if (method == "kernel_shap")
        options.method = N4M_EXPLAIN_KERNEL_SHAP;
    else if (method == "permutation_shap")
        options.method = N4M_EXPLAIN_PERMUTATION_SHAP;
    else
        throw std::runtime_error("Unknown SHAP method");
    options.n_outputs = 1;
    options.n_permutations = scalar<int64_t>();
    options.seed = scalar<uint64_t>();
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> predictor(nullptr, n4m_estimator_destroy);
    if (model == "ridge") {
        constexpr auto ridge = "models.regularized.ridge";
        int32_t index = -1;
        require(n4m_method_find(ridge, &index), ctx);
        n4m_params_t* raw_params = nullptr;
        require(n4m_params_create(ctx, index, &raw_params), ctx);
        const std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw_params, n4m_params_destroy);
        require(n4m_params_set_double(params.get(), "alpha", 1.0), ctx);
        require(n4m_params_set_bool(params.get(), "center_x", 1), ctx);
        require(n4m_params_set_bool(params.get(), "center_y", 1), ctx);
        require(n4m_params_set_bool(params.get(), "scale_x", 0), ctx);
        n4m_estimator_t* fitted = nullptr;
        require(n4m_estimator_create(ctx, ridge, params.get(), &fitted), ctx);
        predictor.reset(fitted);
        auto train = Matrix<double>::read();
        auto target = Matrix<double>::read();
        const auto x = train.view();
        const auto y = target.view();
        n4m_fit_inputs_v1_t fit{};
        fit.struct_size = sizeof(fit);
        fit.X = &x;
        fit.Y = &y;
        require(n4m_estimator_fit(ctx, predictor.get(), &fit), ctx);
    }

    const auto q = query.view();
    const auto b = background.view();
    auto groups = output<int64_t>(query.cols);
    std::iota(groups.begin(), groups.end(), int64_t{0});
    n4m_explain_session_t* created = nullptr;
    require(n4m_explain_session_create_v1(ctx, &q, &b, groups.data(), query.cols, &options, &created), ctx);
    const std::unique_ptr<n4m_explain_session_t, decltype(&n4m_explain_session_destroy)>
        session(created, n4m_explain_session_destroy);

    auto rows = output<double>(options.max_batch_rows * query.cols);
    auto predictions = output<double>(options.max_batch_rows);
    for (;;) {
        int64_t count = 0;
        require(n4m_explain_session_next_batch_v1(ctx, session.get(), rows.data(), options.max_batch_rows, &count), ctx);
        if (count == 0)
            break;
        if (predictor) {
            const n4m_matrix_view_t x{rows.data(), count, query.cols, query.cols, 1, N4M_DTYPE_F64, 0};
            n4m_matrix_view_t y{predictions.data(), count, 1, 1, 1, N4M_DTYPE_F64, 0};
            require(n4m_estimator_predict(ctx, predictor.get(), &x, &y), ctx);
        } else {
            for (int64_t index = 0; index < count; ++index) {
                const auto* x = rows.data() + index * query.cols;
                predictions.data()[index] = model == "three-feature" ? x[0] * x[1] + 2.0 * x[2]
                    : x[0] * x[1] + std::sin(x[2]) * x[3] + x[4] * x[4];
            }
        }
        require(n4m_explain_session_submit_v1(ctx, session.get(), predictions.data(), count), ctx);
    }

    auto attributions = output<double>(query.rows * query.cols);
    auto expected = output<double>(query.rows);
    auto explained = output<double>(query.rows);
    auto errors = output<double>(method == "permutation_shap" ? length(attributions) : 0);
    require(n4m_explain_session_result_v1(ctx, session.get(), attributions.data(), length(attributions),
                                         expected.data(), length(expected), explained.data(), length(explained),
                                         errors.empty() ? nullptr : errors.data(), length(errors)), ctx);
    emit("attributions", attributions);
    emit("expected", expected);
    emit("predictions", explained);
    if (!errors.empty() && model == "nonlinear")
        emit("attribution_standard_error", errors);
}

void tree_shap(n4m_context_t* ctx) {
    auto x = Matrix<double>::read();
    const auto view = x.view();
    const auto trees = scalar<int64_t>();
    const auto offsets = input<int64_t>(trees + 1);
    const auto nodes = offsets.back();
    const auto feature = input<int64_t>(nodes);
    const auto threshold = input<double>(nodes);
    const auto left = input<int64_t>(nodes);
    const auto right = input<int64_t>(nodes);
    const auto cover = input<double>(nodes);
    const auto value = input<double>(nodes);
    const auto scale = scalar<double>();
    const auto base = scalar<double>();
    auto attribution = output<double>(x.rows * x.cols);
    auto expected = output<double>(x.rows), predicted = output<double>(x.rows);
    require(n4m_explain_tree_path_dependent_v1(ctx,
                                               &view,
                                               trees,
                                               offsets.data(),
                                               feature.data(),
                                               threshold.data(),
                                               left.data(),
                                               right.data(),
                                               nullptr,
                                               cover.data(),
                                               value.data(),
                                               1,
                                               0,
                                               &base,
                                               scale,
                                               nullptr,
                                               x.cols,
                                               attribution.data(),
                                               length(attribution),
                                               expected.data(),
                                               length(expected),
                                               predicted.data(),
                                               length(predicted)),
            ctx);
    emit("attributions", attribution);
    emit("expected", expected);
    emit("predictions", predicted);
}

void fanova() {
    auto x = Matrix<double>::read();
    auto y = Matrix<double>::read();
    auto domain = Matrix<double>::read();
    auto validation_x = Matrix<double>::read();
    auto validation_y = Matrix<double>::read();
    const auto types = input<uint32_t>(x.cols);
    const auto X = x.view(), Y = y.view(), bounds = domain.view();
    const auto valid_x = validation_x.view(), valid_y = validation_y.view();
    n4m_fanova_options_v1_t options{};
    require(n4m_fanova_options_init_v1(&options));
    options.seed = scalar<uint64_t>();
    options.num_trees = 16;
    options.min_samples_leaf = 1;
    options.max_depth = 8;
    const auto p = static_cast<size_t>(x.cols);
    std::vector<double> main(2 * p), pair(2 * p * p);
    n4m_fanova_summary_v1_t summary{};
    summary.struct_size = sizeof(summary);
    require(n4m_fanova_fit_v1(&X,
                              &Y,
                              &bounds,
                              types.data(),
                              &valid_x,
                              &valid_y,
                              &options,
                              main.data(),
                              length(main),
                              pair.data(),
                              length(pair),
                              &summary));
    if (summary.fit_state != N4M_FANOVA_FITTED)
        throw std::runtime_error("fANOVA fit unavailable: " + std::to_string(summary.fit_state));
    std::vector<double> main_fractions, pair_fractions;
    for (size_t j = 0; j < p; ++j) {
        main_fractions.push_back(main[2 * j]);
        for (size_t k = j + 1; k < p; ++k)
            pair_fractions.push_back(pair[2 * (j * p + k)]);
    }
    emit("main_fractions", main_fractions);
    emit("pair_fractions", pair_fractions);
    emit("informative_trees", summary.informative_trees);
    emit("total_variance", summary.mean_tree_variance);
    emit("remaining_fraction", summary.remainder_fraction);
    emit("validation_rmse", summary.validation_rmse);
}

void mixed() {
    auto x = Matrix<double>::read();
    auto y = Matrix<double>::read();
    auto groups = Matrix<int64_t>::read();
    const auto X = x.view(), Y = y.view(), G = groups.view();
    n4m_mixed_effects_options_v1_t options{};
    require(n4m_mixed_effects_options_init_v1(&options));
    options.reml = scalar<int>();
    options.tolerance = 1e-10;
    options.max_evaluations = 3000;
    const auto p = x.cols;
    auto beta = output<double>(p), covariance = output<double>(p * p), se = output<double>(p);
    auto variances = output<double>(groups.cols + 1);
    n4m_mixed_effects_summary_v1_t summary{};
    summary.struct_size = sizeof(summary);
    require(n4m_mixed_effects_fit_v1(&X,
                                     &Y,
                                     &G,
                                     &options,
                                     beta.data(),
                                     length(beta),
                                     covariance.data(),
                                     length(covariance),
                                     se.data(),
                                     length(se),
                                     variances.data(),
                                     length(variances),
                                     &summary));
    if (summary.fit_state != N4M_MIXED_EFFECTS_FITTED)
        throw std::runtime_error("Mixed-effects fit unavailable: "
                                 + std::to_string(summary.fit_state));
    emit("beta", beta);
    emit("variances", variances);
    emit("covariance", covariance);
    emit("standard_errors", se);
    emit("log_likelihood", summary.log_likelihood);
}

void preflight(n4m_context_t* ctx, const std::string& operation) {
    auto x = Matrix<double>::read();
    const auto view = x.view();
    const auto n = x.rows, p = x.cols;
    if (operation == "pca" || operation == "pca_resolved") {
        const auto k = scalar<int32_t>();
        Matrix<double> scores(n, k), loadings(k, p);
        const auto s = scores.view(), l = loadings.view();
        auto energies = output<double>(k), moments = output<double>(2);
        if (operation == "pca_resolved") {
            auto flags = output<uint8_t>(k);
            double resolution{};
            require(n4m_preflight_pca_compute_resolved(ctx,
                                                       &view,
                                                       k,
                                                       &s,
                                                       &l,
                                                       energies.data(),
                                                       moments.data(),
                                                       &resolution,
                                                       flags.data()),
                    ctx);
            emit("resolution", resolution);
            emit("unresolved", flags);
        } else {
            require(
                n4m_preflight_pca_compute(ctx, &view, k, &s, &l, energies.data(), moments.data()),
                ctx);
        }
        emit("scores", scores.data);
        emit("loadings", loadings.data);
        emit("eigenvalues", energies);
        emit("moments", moments);
    } else if (operation == "repeatability") {
        const auto groups = input<int64_t>(n);
        const auto valid = input<uint8_t>(n * p);
        auto sd = output<double>(p), icc = output<double>(p);
        auto counts = output<int64_t>(p);
        auto status = output<int32_t>(p);
        require(n4m_preflight_repeatability_compute(ctx,
                                                    &view,
                                                    groups.data(),
                                                    valid.data(),
                                                    sd.data(),
                                                    icc.data(),
                                                    counts.data(),
                                                    status.data()),
                ctx);
        emit("sd", sd);
        emit("icc", icc);
        emit("counts", counts);
        emit("band_status", status);
    } else if (operation == "summary") {
        const auto valid = input<uint8_t>(n);
        std::vector<double> summary(8);
        require(n4m_preflight_summary_compute(ctx, x.data.data(), valid.data(), n, summary.data()),
                ctx);
        emit("summary", summary);
    } else if (operation == "neighbors_and_contrast") {
        const auto groups = input<int64_t>(n);
        const auto targets = input<double>(n);
        const auto k = scalar<int32_t>();
        const auto categorical = scalar<int32_t>();
        auto indices = output<int64_t>(n * k);
        auto distances = output<double>(n * k), contrast = output<double>(4);
        require(n4m_preflight_nearest_neighbors(ctx,
                                                &view,
                                                &view,
                                                groups.data(),
                                                groups.data(),
                                                k,
                                                indices.data(),
                                                distances.data()),
                ctx);
        require(n4m_preflight_local_contrast(ctx,
                                             targets.data(),
                                             indices.data(),
                                             groups.data(),
                                             n,
                                             k,
                                             categorical,
                                             contrast.data()),
                ctx);
        emit("indices", indices);
        emit("distances", distances);
        emit("contrast", contrast);
    } else if (operation == "noise_proxy") {
        const auto valid = input<uint8_t>(n * p);
        const auto width = scalar<int32_t>();
        const auto degree = scalar<int32_t>();
        auto noise = output<double>(p), pooled = output<double>(2);
        auto counts = output<int64_t>(p);
        require(n4m_preflight_noise_proxy_compute(ctx,
                                                  &view,
                                                  valid.data(),
                                                  width,
                                                  degree,
                                                  noise.data(),
                                                  counts.data(),
                                                  pooled.data()),
                ctx);
        emit("noise", noise);
        emit("counts", counts);
        emit("pooled", pooled);
    } else if (operation == "grouped_snv") {
        const auto groups = input<int64_t>(n);
        const auto count = scalar<int64_t>();
        Matrix<double> normalized(count, p);
        const auto normalized_view = normalized.view();
        auto rounding = output<double>(count);
        require(n4m_preflight_snv_compute(
                    ctx, &view, groups.data(), count, &normalized_view, rounding.data()),
                ctx);
        emit("normalized", normalized.data);
        emit("rounding", rounding);
    } else if (operation == "tolerance_pairs") {
        auto reference = Matrix<double>::read();
        const auto ref = reference.view();
        const auto q_groups = input<int64_t>(n);
        const auto r_groups = input<int64_t>(reference.rows);
        const auto tolerance = scalar<double>();
        const auto max_pairs = n * reference.rows;
        auto indices = output<int64_t>(2 * max_pairs), counts = output<int64_t>(2);
        auto distances = output<double>(max_pairs);
        auto q_flags = output<uint8_t>(n), r_flags = output<uint8_t>(reference.rows);
        require(n4m_preflight_pairs_within_tolerance(ctx,
                                                     &view,
                                                     &ref,
                                                     q_groups.data(),
                                                     r_groups.data(),
                                                     tolerance,
                                                     max_pairs,
                                                     indices.data(),
                                                     distances.data(),
                                                     q_flags.data(),
                                                     r_flags.data(),
                                                     counts.data()),
                ctx);
        indices.resize(static_cast<size_t>(2 * counts[0]));
        distances.resize(static_cast<size_t>(counts[0]));
        emit("indices", indices);
        emit("distances", distances);
        emit("counts", counts);
        emit("query_flags", q_flags);
        emit("reference_flags", r_flags);
    } else if (operation == "factor_association") {
        const auto groups = input<int64_t>(n);
        const auto categorical = scalar<int32_t>();
        const auto permutations = scalar<int32_t>();
        const auto seed = scalar<uint64_t>();
        std::vector<double> statistics(8);
        std::vector<int64_t> counts(2);
        require(n4m_preflight_factor_association(ctx,
                                                 groups.data(),
                                                 x.data.data(),
                                                 n,
                                                 categorical,
                                                 permutations,
                                                 seed,
                                                 statistics.data(),
                                                 counts.data()),
                ctx);
        emit("statistics", statistics);
        emit("counts", counts);
    } else {
        throw std::runtime_error("Unknown Preflight operation");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Expected one qualification operation");
        const std::string operation(argv[1]);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::cout << "REVISION " << n4m_get_git_revision() << '\n';
        if (operation == "--identity") {
            std::cout << "VERSION " << n4m_get_version_string() << '\n';
            return 0;
        }
        n4m_context_t* context = nullptr;
        require(n4m_context_create(&context));
        const std::unique_ptr<n4m_context_t, decltype(&n4m_context_destroy)> ctx(
            context, n4m_context_destroy);
        require(n4m_context_set_num_threads(ctx.get(), 1), ctx.get());
        if (operation == "tree_shap")
            tree_shap(ctx.get());
        else if (operation == "diagnostics.explain.model_agnostic")
            model_agnostic_shap(ctx.get());
        else if (operation == "fanova")
            fanova();
        else if (operation == "mixed")
            mixed();
        else
            preflight(ctx.get(), operation);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
