// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Procedure runners that expose the dedicated statistical, clustering and
// assignment diagnostics of metrics.h through n4m_procedure_run. Each runner
// only maps the typed fit inputs and named parameters onto the existing C
// kernel and publishes the kernel's outputs under names; it computes nothing
// itself. Kernel statuses and context messages are returned unchanged, so the
// numerical-domain, limit and argument refusals of the dedicated entry points
// are the refusals of the role.
//
// Operand mapping (the same for every runner):
//   X       the operand table the kernel reads (p-values, coordinates, a cost
//           matrix, the predictions); when a kernel reads none (the label-only
//           runners) X only fixes the number of analysed units.
//   y       the paired reference vector (targets, reference values).
//   labels  the first categorical operand (term, factor, partition A).
//   groups  the second categorical operand (strata, conditions, groups,
//           partition B).
//   target_domain  the monitored rows of pca_monitor.
// Identifiers are preserved: categorical codes stay arbitrary int64 values and
// each result that is indexed by group publishes the ascending `group_ids` it
// follows.

#include "c_api/energy_distance.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "c_api/permutation_draws.hpp"
#include "core/clustering/_vendored/hdbscan.hpp"
#include "core/estimator/fit_draws.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/paired_bootstrap.hpp"

namespace n4m::estimator {

namespace {

using ResultPtr = std::unique_ptr<n4m_method_result_s>;

// Kernel work limits that bound an allocation made before the kernel runs
// (metrics.h: Jaccard matrix cells, energy-distance group table cells).
constexpr std::int64_t kJaccardMaxCells = 100000000;
constexpr std::int64_t kEnergyMaxTableCells = 10000000;

n4m_status_t finish(ResultPtr result, n4m_method_result_t** out) {
    *out = result.release();
    return N4M_OK;
}

n4m_status_t refuse(n4m_context_t* ctx, n4m_status_t status, const char* what,
                    const char* name) {
    set_error_named(ctx, what, name);
    return status;
}

n4m_status_t validity_mask(n4m_context_t* ctx, const Params& params, const n4m_matrix_view_t& X,
                           std::vector<std::uint8_t>& mask) {
    const std::vector<std::int64_t> mask_values = params.get_ints("valid_mask");
    if (!mask_values.empty()) {
        if (static_cast<std::int64_t>(mask_values.size()) != X.rows * X.cols) {
            set_error(ctx, "valid_mask must have one value per element of X");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        mask.reserve(mask_values.size());
        for (const std::int64_t m : mask_values) mask.push_back(m != 0 ? 1 : 0);
    }
    return N4M_OK;
}

// One-column operand copied into a contiguous vector.
n4m_status_t column_of(n4m_context_t* ctx, const n4m_matrix_view_t& view, const char* name,
                       std::vector<double>& out) {
    if (view.cols != 1) return refuse(ctx, N4M_ERR_SHAPE_MISMATCH, "input must be one column", name);
    std::vector<double> storage;
    const n4m_matrix_view_t rows = contiguous_view(view, storage);
    const auto* values = static_cast<const double*>(rows.data);
    out.assign(values, values + rows.rows);
    return N4M_OK;
}

// Ascending distinct identifiers and each row's index among them.
struct DenseCodes {
    std::vector<std::int64_t> ids;
    std::vector<std::int64_t> codes;
};

DenseCodes dense_codes(const std::int64_t* values, std::int64_t n) {
    DenseCodes dense;
    dense.ids.assign(values, values + n);
    std::sort(dense.ids.begin(), dense.ids.end());
    dense.ids.erase(std::unique(dense.ids.begin(), dense.ids.end()), dense.ids.end());
    dense.codes.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        dense.codes[static_cast<std::size_t>(i)] =
            std::lower_bound(dense.ids.begin(), dense.ids.end(), values[i]) - dense.ids.begin();
    }
    return dense;
}

std::uint64_t seed_of(const Params& params) {
    return static_cast<std::uint64_t>(params.get_int("seed"));
}

std::int32_t int32_param(const Params& params, const char* name) {
    return to_i32(params.get_int(name));
}

// The multiple-testing adjustments share one signature: X holds the m p-values
// of one family in one column and the result is aligned with those rows.
using AdjustKernel = n4m_status_t (*)(n4m_context_t*, const double*, std::int64_t, double*);

n4m_status_t adjust_p_values(n4m_context_t* ctx, const FitInputs& in, AdjustKernel kernel,
                             n4m_method_result_t** out) {
    std::vector<double> p;
    n4m_status_t st = column_of(ctx, *in.X, "X", p);
    if (st != N4M_OK) return st;
    std::vector<double> adjusted(p.size());
    st = kernel(ctx, p.data(), static_cast<std::int64_t>(p.size()), adjusted.data());
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("adjusted", std::move(adjusted), in.X->rows, 1);
    return finish(std::move(result), out);
}

}  // namespace

// ---- Multiple testing --------------------------------------------------

n4m_status_t run_bh_adjust(n4m_context_t* ctx, const Params&, const FitInputs& in,
                           n4m_method_result_t** out) {
    return adjust_p_values(ctx, in, n4m_stats_bh_adjust, out);
}

n4m_status_t run_holm_adjust(n4m_context_t* ctx, const Params&, const FitInputs& in,
                             n4m_method_result_t** out) {
    return adjust_p_values(ctx, in, n4m_preflight_holm_adjust, out);
}

// ---- Paired vectors ----------------------------------------------------

// X holds the predictions and y the reference values (as regression_metrics).
// R^2 is published as the kernel returns it: significand * 2^exponent.
n4m_status_t run_regression_scores(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                   n4m_method_result_t** out) {
    std::vector<double> predicted, reference;
    n4m_status_t st = column_of(ctx, *in.X, "X", predicted);
    if (st == N4M_OK) st = column_of(ctx, *in.Y, "y", reference);
    if (st != N4M_OK) return st;
    double four[4];
    st = n4m_stats_regression_scores(ctx, reference.data(), predicted.data(),
                                     static_cast<std::int64_t>(reference.size()), four);
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("rmse", four[0]);
    result->set_scalar("mae", four[1]);
    const auto convention = params.get_int("constant_target");
    if (convention != 0 &&
        std::all_of(reference.begin(), reference.end(),
                    [&](double value) { return value == reference.front(); })) {
        const bool perfect = reference == predicted;
        four[2] = (convention == 1 && reference.size() > 1 && !perfect)
            ? -std::numeric_limits<double>::infinity()
            : std::numeric_limits<double>::quiet_NaN();
    }
    result->set_scalar("r2_significand", four[2]);
    result->set_scalar("r2_exponent", four[3]);
    return finish(std::move(result), out);
}

// X is the first vector and y the second, one column each; the optional
// Monte Carlo test permutes y over all units.
n4m_status_t run_correlation_test(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                  n4m_method_result_t** out) {
    std::vector<double> x, y;
    n4m_status_t st = column_of(ctx, *in.X, "X", x);
    if (st == N4M_OK) st = column_of(ctx, *in.Y, "y", y);
    if (st != N4M_OK) return st;
    double five[5];
    std::int64_t two[2];
    st = n4m_stats_correlation_test(ctx, x.data(), y.data(), static_cast<std::int64_t>(x.size()),
                                    int32_param(params, "method"),
                                    int32_param(params, "n_permutations"), seed_of(params), five,
                                    two);
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("coefficient", five[0]);
    result->set_scalar("distinct_x", five[1]);
    result->set_scalar("distinct_y", five[2]);
    result->set_scalar("log10_permutation_bound", five[3]);
    result->set_scalar("p_value", five[4]);
    result->set_scalar("exceedances", static_cast<double>(two[0]));
    result->set_scalar("permutations_executed", static_cast<double>(two[1]));
    return finish(std::move(result), out);
}

// labels are the factor codes of the n units and y their targets.
n4m_status_t run_factor_association_exact(n4m_context_t* ctx, const Params& params,
                                          const FitInputs& in, n4m_method_result_t** out) {
    std::vector<double> targets;
    n4m_status_t st = column_of(ctx, *in.Y, "y", targets);
    if (st != N4M_OK) return st;
    double four[4];
    st = n4m_stats_factor_association_exact(ctx, in.labels, targets.data(), in.X->rows,
                                            params.get_bool("categorical") ? 1 : 0,
                                            params.get_int("max_arrangements"), four);
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("arrangements", four[0]);
    result->set_scalar("p_value", four[1]);
    result->set_scalar("min_p_value", four[2]);
    result->set_scalar("max_statistic", four[3]);
    return finish(std::move(result), out);
}

// ---- Partition comparison ----------------------------------------------

// labels and groups are the two partitions of the n units.
n4m_status_t run_adjusted_rand_index(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                     n4m_method_result_t** out) {
    double ari = 0.0;
    const n4m_status_t st =
        n4m_preflight_adjusted_rand_index(ctx, in.labels, in.groups, in.X->rows, &ari);
    if (st != N4M_OK) return st;
    if (std::isnan(ari) && params.get_int("trivial_partition") == 1) ari = 1.0;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_scalar("ari", ari);
    return finish(std::move(result), out);
}

// labels and groups are the cluster indices of partitions A and B (negative =
// unassigned). Tables are n_clusters_a x n_clusters_b, row-major.
n4m_status_t run_cluster_jaccard_matrix(n4m_context_t* ctx, const Params& params,
                                        const FitInputs& in, n4m_method_result_t** out) {
    const std::int64_t na = params.get_int("n_clusters_a");
    const std::int64_t nb = params.get_int("n_clusters_b");
    if (na > 0 && nb > kJaccardMaxCells / na) {
        set_error(ctx, "Jaccard matrix exceeds 100 million cells");
        return N4M_ERR_UNSUPPORTED;
    }
    const auto cells = static_cast<std::size_t>(na * nb);
    std::vector<double> jaccard(cells);
    std::vector<std::int64_t> intersections(cells), sizes_a(static_cast<std::size_t>(na)),
        sizes_b(static_cast<std::size_t>(nb));
    const n4m_status_t st = n4m_cluster_jaccard_matrix(
        ctx, in.labels, in.groups, in.X->rows, na, nb, jaccard.data(), intersections.data(),
        sizes_a.data(), sizes_b.data());
    if (st != N4M_OK) return st;
    // Counts are at most n <= 2^53 (the kernel refuses more): exact as doubles.
    std::vector<double> counts;
    counts.reserve(intersections.size());
    for (const std::int64_t count : intersections) {
        counts.push_back(static_cast<double>(count));
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("jaccard", std::move(jaccard), na, nb);
    result->set_double_matrix("intersections", std::move(counts), na, nb);
    result->set_int64_vector("sizes_a", std::move(sizes_a));
    result->set_int64_vector("sizes_b", std::move(sizes_b));
    return finish(std::move(result), out);
}

// X is the cost matrix (its rows and columns are the two sets to pair, not
// samples). The pairs are in increasing row order.
n4m_status_t run_linear_sum_assignment(n4m_context_t* ctx, const Params& params,
                                       const FitInputs& in, n4m_method_result_t** out) {
    const auto pairs = static_cast<std::size_t>(std::min(in.X->rows, in.X->cols));
    std::vector<std::int64_t> row_ind(pairs), col_ind(pairs);
    std::int64_t n_assigned = 0;
    const n4m_status_t st = n4m_linear_sum_assignment(
        ctx, in.X, params.get_bool("maximize") ? 1 : 0, row_ind.data(), col_ind.data(),
        &n_assigned);
    if (st != N4M_OK) return st;
    row_ind.resize(static_cast<std::size_t>(n_assigned));
    col_ind.resize(static_cast<std::size_t>(n_assigned));
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_int64_vector("row_ind", std::move(row_ind));
    result->set_int64_vector("col_ind", std::move(col_ind));
    result->set_scalar("n_assigned", static_cast<double>(n_assigned));
    return finish(std::move(result), out);
}

// ---- Clustering --------------------------------------------------------

// Per-row outputs (labels, membership, outlier_scores) follow the rows of X;
// persistence follows the clusters and the tree_* entries the nodes of
// the condensed cluster tree. min_samples left unset is min_cluster_size, the
// scikit-learn convention.
n4m_status_t run_hdbscan(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                         n4m_method_result_t** out) {
    using namespace core::hdbscan;
    const std::int64_t min_cluster_size = params.get_int("min_cluster_size");
    const bool min_samples_set =
        params.raw(param_index(params.spec(), "min_samples")).set;
    const std::int64_t min_samples =
        min_samples_set ? params.get_int("min_samples") : min_cluster_size;
    const auto n = in.X->rows;
    const auto k = params.get_bool("count_self") || min_samples >= n
                       ? min_samples
                       : min_samples + 1;
    std::vector<std::int64_t> order;
    if (in.n_draw_calls || in.n_draws) {
        if (!params.get_int("mst_tie_order") || n < 2) {
            set_error(ctx, "Prim edge replay requires hdbscan_generic and at least two rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        auto draws = fit_draws(in, core::DrawSource::pcg64(0));
        auto st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
            return source.permutation(*ctx, "Prim edge order", static_cast<std::size_t>(n - 1), order);
        });
        if (st != N4M_OK) return st;
    }
    const core::hdbscan::Params options{
        min_cluster_size, k, static_cast<Selection>(params.get_int("selection_method")),
        params.get_bool("allow_single_cluster"), std::move(order)};
    Result cluster;
    const auto status = fit_view(ctx, in.X, options, cluster);
    if (status != N4M_OK) return status;

    const auto n_clusters = static_cast<std::int64_t>(cluster.persistence.size());
    const auto n_tree_nodes = static_cast<std::int64_t>(cluster.tree.size());
    const auto nodes = cluster.tree.size();
    std::vector<std::int64_t> tree_parent(nodes), tree_size(nodes), tree_label(nodes);
    std::vector<double> lambda_birth(nodes), lambda_death(nodes), stability(nodes);
    for (std::size_t i = 0; i < nodes; ++i) {
        const auto& node = cluster.tree[i];
        tree_parent[i] = node.parent;
        tree_size[i] = node.size;
        tree_label[i] = node.label;
        lambda_birth[i] = node.lambda_birth;
        lambda_death[i] = node.lambda_death;
        stability[i] = node.stability;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_int64_vector("labels", std::move(cluster.labels));
    result->set_double_matrix("membership", std::move(cluster.membership), in.X->rows, 1);
    result->set_double_matrix("outlier_scores", std::move(cluster.outlier_scores), in.X->rows, 1);
    result->set_scalar("n_clusters", static_cast<double>(n_clusters));
    result->set_double_matrix("persistence", std::move(cluster.persistence), n_clusters, 1);
    result->set_scalar("n_tree_nodes", static_cast<double>(n_tree_nodes));
    result->set_int64_vector("tree_parent", std::move(tree_parent));
    result->set_int64_vector("tree_size", std::move(tree_size));
    result->set_int64_vector("tree_label", std::move(tree_label));
    result->set_double_matrix("tree_lambda_birth", std::move(lambda_birth), n_tree_nodes, 1);
    result->set_double_matrix("tree_lambda_death", std::move(lambda_death), n_tree_nodes, 1);
    result->set_double_matrix("tree_stability", std::move(stability), n_tree_nodes, 1);
    return finish(std::move(result), out);
}

// ---- Multivariate monitoring and group tests ---------------------------

// X holds the reference rows and target_domain the monitored rows.
n4m_status_t run_pca_monitor(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             n4m_method_result_t** out) {
    const std::int32_t max_components = int32_param(params, "max_components");
    if (max_components > in.X->cols) {
        set_error(ctx, "max_components exceeds the number of columns");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> reference_storage, monitored_storage;
    const n4m_matrix_view_t reference = contiguous_view(*in.X, reference_storage);
    const n4m_matrix_view_t monitored = contiguous_view(*in.X_target, monitored_storage);
    const auto n_ref = static_cast<std::size_t>(reference.rows);
    const auto n_mon = static_cast<std::size_t>(monitored.rows);
    std::vector<double> eigenvalues(static_cast<std::size_t>(max_components)), reference_t2(n_ref),
        reference_q(n_ref), monitored_t2(n_mon), monitored_q(n_mon);
    std::int32_t effective = 0;
    std::int64_t counts[6];
    double t[13];
    const n4m_status_t st = n4m_stats_pca_monitor(
        ctx, &reference, &monitored, max_components, int32_param(params, "n_folds"),
        params.get_double("alpha"), eigenvalues.data(), reference_t2.data(), reference_q.data(),
        monitored_t2.data(), monitored_q.data(), &effective, counts, t);
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("eigenvalues", std::move(eigenvalues), max_components, 1);
    result->set_double_matrix("reference_t2", std::move(reference_t2), reference.rows, 1);
    result->set_double_matrix("reference_q", std::move(reference_q), reference.rows, 1);
    result->set_double_matrix("monitored_t2", std::move(monitored_t2), monitored.rows, 1);
    result->set_double_matrix("monitored_q", std::move(monitored_q), monitored.rows, 1);
    result->set_scalar("effective_components", static_cast<double>(effective));
    // Monitored rows above the limit by more than the tolerance, and those
    // inside the tolerance band below it (undetermined), each for T^2, Q, either.
    result->set_int64_vector("above_counts", {counts[0], counts[1], counts[2]});
    result->set_int64_vector("undetermined_counts", {counts[3], counts[4], counts[5]});
    static const char* const kThirteen[13] = {
        "t2_limit",
        "q_limit",
        "reference_variance",
        "monitored_variance",
        "centroid_distance",
        "centroid_in_subspace",
        "centroid_residual",
        "centroid_t2",
        "retained_fraction",
        "tolerance",
        "condition_number",
        "q_tolerance_scale",
        "eigenvalue_resolution"};
    for (int i = 0; i < 13; ++i) result->set_scalar(kThirteen[i], t[i]);
    return finish(std::move(result), out);
}

namespace {
void publish_permutation_count(n4m_method_result_s& result, const std::int64_t (&two)[2]) {
    result.set_scalar("exceedances", static_cast<double>(two[0]));
    result.set_scalar("permutations_executed", static_cast<double>(two[1]));
}
}  // namespace

// X are the coordinates (n x k), labels the term codes and the optional groups
// the strata (scheme stratified) or the condition (scheme freedman_lane).
// Sums of squares carry the kernel's `ss_exponent`: true value = ss * 2^exp.
n4m_status_t run_permanova(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                           n4m_method_result_t** out) {
    const std::int64_t scheme = params.get_int("scheme");
    if (scheme == 0 && in.groups != nullptr) {
        return refuse(ctx, N4M_ERR_INVALID_ARGUMENT,
                      "fit input is not used by scheme 'unrestricted'", "groups");
    }
    if (scheme != 0 && in.groups == nullptr) {
        return refuse(ctx, N4M_ERR_INVALID_ARGUMENT, "scheme requires fit input", "groups");
    }
    std::vector<double> storage;
    const n4m_matrix_view_t X = contiguous_view(*in.X, storage);
    const std::int32_t permutations = int32_param(params, "n_permutations");
    std::int64_t two[2];
    std::int32_t exponent = 0;
    auto result = std::make_unique<n4m_method_result_s>();
    // The `draws` fit input replaces numpy.random.default_rng(seed) record by
    // record (record order in c_api/permutation_draws.hpp).
    core::DrawSource draws = fit_draws(in, core::DrawSource::pcg64(seed_of(params)));
    if (scheme == 2) {
        double v[14];
        const n4m_status_t st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
            return core::stats_permanova_freedman_lane(ctx, &X, in.labels, in.groups, 1,
                                                       permutations, source, v, two, &exponent);
        });
        if (st != N4M_OK) return st;
        // ss_covariates is the model SS of the reduced design (the condition).
        static const char* const kNames[14] = {
            "ss_total",     "ss_covariates", "ss_term",
            "ss_residual",  "r_squared",     "partial_r_squared",
            "pseudo_f",     "df_term",       "df_residual",
            "reduced_rank", "log10_permutation_bound", "p_value",
            "resolution_ratio", "numerically_unresolved"};
        for (int i = 0; i < 14; ++i) result->set_scalar(kNames[i], v[i]);
    } else {
        double v[15];
        const n4m_status_t st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
            return core::stats_permanova(ctx, &X, in.labels, in.groups, permutations, source, v,
                                         two, &exponent);
        });
        if (st != N4M_OK) return st;
        // ss_covariates is the between-strata SS (0 for the unrestricted scheme).
        static const char* const kNames[15] = {
            "ss_total",      "ss_covariates",      "ss_term",
            "ss_residual",   "r_squared",          "partial_r_squared",
            "pseudo_f",      "df_term",            "df_residual",
            "n_term_levels", "n_strata",           "log10_permutation_bound",
            "p_value",       "resolution_ratio",   "numerically_unresolved"};
        for (int i = 0; i < 15; ++i) result->set_scalar(kNames[i], v[i]);
    }
    result->set_scalar("ss_exponent", static_cast<double>(exponent));
    publish_permutation_count(*result, two);
    return finish(std::move(result), out);
}

// groups are the group codes of the n rows. `distances` follow the rows of X
// and `group_mean_distances` the ascending `group_ids`; both carry the
// kernel's `distance_exponent` (true value = value * 2^exponent).
n4m_status_t run_permdisp(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                          n4m_method_result_t** out) {
    std::vector<double> storage;
    const n4m_matrix_view_t X = contiguous_view(*in.X, storage);
    const auto n = static_cast<std::size_t>(X.rows);
    std::vector<double> distances(n), group_means(n);
    double eight[8];
    std::int64_t two[2];
    std::int32_t exponent = 0;
    auto draws = fit_draws(in, core::DrawSource::pcg64(seed_of(params)));
    const n4m_status_t st = with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
        return core::stats_permdisp(
            ctx, &X, in.groups, params.get_bool("bias_adjust"), int32_param(params, "n_permutations"), source,
            distances.data(), group_means.data(), eight, two, &exponent);
    });
    if (st != N4M_OK) return st;
    DenseCodes ids = dense_codes(in.groups, X.rows);
    group_means.resize(ids.ids.size());
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("distances", std::move(distances), X.rows, 1);
    result->set_double_matrix("group_mean_distances", std::move(group_means),
                              static_cast<std::int64_t>(ids.ids.size()), 1);
    result->set_int64_vector("group_ids", std::move(ids.ids));
    static const char* const kNames[8] = {"f",        "df_between",        "df_within",
                                          "n_groups", "log10_permutation_bound", "p_value",
                                          "resolution_ratio", "numerically_unresolved"};
    for (int i = 0; i < 8; ++i) result->set_scalar(kNames[i], eight[i]);
    result->set_scalar("distance_exponent", static_cast<double>(exponent));
    publish_permutation_count(*result, two);
    return finish(std::move(result), out);
}

// groups are the group identifiers of the n rows; the G x G tables follow the
// ascending `group_ids`.
n4m_status_t run_energy_distance(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                 n4m_method_result_t** out) {
    DenseCodes dense = dense_codes(in.groups, in.X->rows);
    const auto groups = static_cast<std::int64_t>(dense.ids.size());
    if (groups > 0 && groups > kEnergyMaxTableCells / groups) {
        set_error(ctx, "energy distance group table exceeds 10 million cells");
        return N4M_ERR_UNSUPPORTED;
    }
    std::vector<double> storage;
    const n4m_matrix_view_t X = contiguous_view(*in.X, storage);
    const auto cells = static_cast<std::size_t>(groups * groups);
    std::vector<double> energy(cells), bounds(cells), mean_distances(cells);
    double five[5];
    std::int64_t three[3];
    const n4m_status_t st = energy_distance_impl(
        params.get_int("permutation_tail") == 1, ctx, &X, dense.codes.data(), to_i32(groups), int32_param(params, "n_permutations"),
        seed_of(params), energy.data(), bounds.data(), mean_distances.data(), five, three);
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("energy", std::move(energy), groups, groups);
    result->set_double_matrix("energy_bounds", std::move(bounds), groups, groups);
    result->set_double_matrix("mean_distances", std::move(mean_distances), groups, groups);
    result->set_int64_vector("group_ids", std::move(dense.ids));
    static const char* const kNames[5] = {"statistic", "statistic_bound",
                                          "log10_permutation_bound", "p_value",
                                          "conservative_p_value"};
    for (int i = 0; i < 5; ++i) result->set_scalar(kNames[i], five[i]);
    result->set_scalar("exceedances", static_cast<double>(three[0]));
    result->set_scalar("permutations_executed", static_cast<double>(three[1]));
    result->set_scalar("undecidable", static_cast<double>(three[2]));
    return finish(std::move(result), out);
}

// Equal-weight column means of the rows of each group: `means` is G x k and
// `counts` follows the ascending `group_ids`.
n4m_status_t run_group_means(n4m_context_t* ctx, const Params&, const FitInputs& in,
                             n4m_method_result_t** out) {
    DenseCodes dense = dense_codes(in.groups, in.X->rows);
    const auto groups = static_cast<std::int64_t>(dense.ids.size());
    std::vector<double> means(static_cast<std::size_t>(groups * in.X->cols));
    std::vector<std::int64_t> counts(static_cast<std::size_t>(groups));
    const n4m_status_t st = n4m_stats_group_means(ctx, in.X, dense.codes.data(), groups,
                                                  means.data(), counts.data());
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("means", std::move(means), groups, in.X->cols);
    result->set_int64_vector("counts", std::move(counts));
    result->set_int64_vector("group_ids", std::move(dense.ids));
    return finish(std::move(result), out);
}

n4m_status_t run_preflight_pca(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                               n4m_method_result_t** out) {
    const auto n = in.X->rows, p = in.X->cols;
    const auto k = int32_param(params, "n_components");
    if (k > std::min(n, p)) {
        return refuse(ctx, N4M_ERR_INVALID_ARGUMENT, "too many components", "n_components");
    }
    std::vector<double> scores(static_cast<size_t>(n * k)), loadings(static_cast<size_t>(p * k)), values(static_cast<size_t>(k)), moments(2);
    std::vector<std::uint8_t> flags(static_cast<size_t>(k));
    double resolution;
    n4m_matrix_view_t s{}, l{};
    n4m_matrix_view_init_rowmajor(&s, scores.data(), n, k, N4M_DTYPE_F64);
    // The kernel writes component x feature; expose feature x component.
    n4m_matrix_view_init_rowmajor(&l, loadings.data(), k, p, N4M_DTYPE_F64);
    l.row_stride = 1;
    l.col_stride = k;
    const auto st = n4m_preflight_pca_compute_resolved(
        ctx, in.X, k, &s, &l, values.data(), moments.data(), &resolution, flags.data());
    if (st != N4M_OK) return st;
    auto r = std::make_unique<n4m_method_result_s>();
    r->set_double_matrix("scores", std::move(scores), n, k);
    r->set_double_matrix("loadings", std::move(loadings), p, k);
    r->set_double_matrix("eigenvalues", std::move(values), k, 1);
    r->set_double_matrix("full_moments", std::move(moments), 1, 2);
    r->set_scalar("resolution", resolution);
    r->set_int_vector("unresolved", std::vector<std::int32_t>(flags.begin(), flags.end()));
    return finish(std::move(r), out);
}

n4m_status_t run_preflight_repeatability(n4m_context_t* ctx, const Params& params,
                                         const FitInputs& in, n4m_method_result_t** out) {
    const auto p = in.X->cols;
    std::vector<std::uint8_t> mask;
    auto st = validity_mask(ctx, params, *in.X, mask);
    if (st != N4M_OK) return st;
    std::vector<double> sd(static_cast<size_t>(p)), icc(static_cast<size_t>(p));
    std::vector<std::int64_t> counts(static_cast<size_t>(p));
    std::vector<std::int32_t> status(static_cast<size_t>(p));
    st = n4m_preflight_repeatability_compute(ctx, in.X, in.groups, mask.empty() ? nullptr : mask.data(),
                                             sd.data(), icc.data(), counts.data(), status.data());
    if (st != N4M_OK) return st;
    auto r = std::make_unique<n4m_method_result_s>();
    r->set_double_matrix("pooled_sd", std::move(sd), p, 1);
    r->set_double_matrix("icc", std::move(icc), p, 1);
    r->set_int64_vector("n_complete_groups", std::move(counts));
    r->set_int_vector("status", std::move(status));
    return finish(std::move(r), out);
}

n4m_status_t run_preflight_noise_proxy(n4m_context_t* ctx, const Params& params,
                                       const FitInputs& in, n4m_method_result_t** out) {
    const auto p = in.X->cols;
    std::vector<std::uint8_t> mask;
    auto st = validity_mask(ctx, params, *in.X, mask);
    if (st != N4M_OK) return st;
    std::vector<double> noise(static_cast<size_t>(p)), summary(2);
    std::vector<std::int64_t> counts(static_cast<size_t>(p));
    st = n4m_preflight_noise_proxy_compute(ctx, in.X, mask.empty() ? nullptr : mask.data(),
          int32_param(params, "window_length"), int32_param(params, "polyorder"),
          noise.data(), counts.data(), summary.data());
    if (st != N4M_OK) return st;
    auto r = std::make_unique<n4m_method_result_s>();
    r->set_double_matrix("band_noise", std::move(noise), p, 1);
    r->set_int64_vector("band_counts", std::move(counts));
    r->set_double_matrix("summary", std::move(summary), 1, 2);
    return finish(std::move(r), out);
}

n4m_status_t run_preflight_snv(n4m_context_t* ctx, const Params&, const FitInputs& in,
                               n4m_method_result_t** out) {
    auto rows = in.X->rows;
    if (in.groups) {
        const auto largest = *std::max_element(in.groups, in.groups + rows);
        if (largest < 0 || largest >= rows) {
            return refuse(ctx, N4M_ERR_INVALID_ARGUMENT, "expected dense zero-based", "groups");
        }
        rows = largest + 1;
    }
    std::vector<double> values(static_cast<size_t>(rows * in.X->cols)), bounds(static_cast<size_t>(rows));
    n4m_matrix_view_t v{};
    n4m_matrix_view_init_rowmajor(&v, values.data(), rows, in.X->cols, N4M_DTYPE_F64);
    const auto st = n4m_preflight_snv_compute(ctx, in.X, in.groups, rows, &v, bounds.data());
    if (st != N4M_OK) return st;
    auto r = std::make_unique<n4m_method_result_s>();
    r->set_double_matrix("snv", std::move(values), rows, in.X->cols);
    r->set_double_matrix("error_bounds", std::move(bounds), rows, 1);
    return finish(std::move(r), out);
}

n4m_status_t run_preflight_factor_association(n4m_context_t* ctx, const Params& params,
                                              const FitInputs& in, n4m_method_result_t** out) {
    std::vector<double> targets;
    auto st = column_of(ctx, *in.Y, "y", targets);
    if (st != N4M_OK) return st;
    double stats[8];
    std::vector<std::int64_t> counts(2);
    st = n4m_preflight_factor_association(ctx, in.labels, targets.data(), in.X->rows,
         params.get_bool("categorical"), int32_param(params, "n_permutations"), seed_of(params),
         stats, counts.data());
    if (st != N4M_OK) return st;
    auto r = std::make_unique<n4m_method_result_s>();
    const char* names[] = {"effect", "statistic", "df1", "df2", "factor_levels",
                           "target_levels", "log10_permutation_bound", "p_value"};
    for (int i = 0; i < 8; ++i) r->set_scalar(names[i], stats[i]);
    r->set_int64_vector("counts", std::move(counts));
    return finish(std::move(r), out);
}

// One-way REML variance components of every column of X, grouped by `groups`;
// each entry is one value per column and `status` is the kernel's band status
// (0 interior optimum ... 5 not converged). valid_mask (n x k, row-major, 0 =
// excluded) is optional. A positive within_sd_confidence adds the exact
// within-group standard deviation interval at the requested confidence level.
n4m_status_t run_variance_components(n4m_context_t* ctx, const Params& params,
                                     const FitInputs& in, n4m_method_result_t** out) {
    const auto cols = in.X->cols;
    std::vector<std::uint8_t> mask;
    const auto mask_status = validity_mask(ctx, params, *in.X, mask);
    if (mask_status != N4M_OK) return mask_status;
    std::vector<double> storage;
    const n4m_matrix_view_t X = contiguous_view(*in.X, storage);
    std::vector<double> table(static_cast<std::size_t>(cols) * 8);
    std::vector<std::int32_t> band_status(static_cast<std::size_t>(cols));
    const n4m_status_t st = n4m_stats_variance_components_reml(
        ctx, &X, in.groups, mask.empty() ? nullptr : mask.data(), table.data(),
        band_status.data());
    if (st != N4M_OK) return st;
    static const char* const kNames[8] = {"between", "within",       "icc",        "log_likelihood",
                                          "groups",  "observations", "candidates", "iterations"};
    auto result = std::make_unique<n4m_method_result_s>();
    for (int c = 0; c < 8; ++c) {
        std::vector<double> column(static_cast<std::size_t>(cols));
        for (std::int64_t j = 0; j < cols; ++j) {
            column[static_cast<std::size_t>(j)] = table[static_cast<std::size_t>(j * 8 + c)];
        }
        result->set_double_matrix(kNames[c], std::move(column), cols, 1);
    }
    result->set_int_vector("status", std::move(band_status));
    const double confidence = params.get_double("within_sd_confidence");
    if (confidence != 0.0) {
        std::vector<double> intervals(static_cast<std::size_t>(cols) * 8);
        std::vector<std::int64_t> valid_replicates(static_cast<std::size_t>(cols));
        const n4m_status_t interval_status = n4m_stats_variance_components_intervals(
            ctx, &X, in.groups, nullptr, mask.empty() ? nullptr : mask.data(), confidence, 0, 0,
            intervals.data(), valid_replicates.data());
        if (interval_status != N4M_OK) return interval_status;
        std::vector<double> lower(static_cast<std::size_t>(cols));
        std::vector<double> upper(static_cast<std::size_t>(cols));
        for (std::size_t j = 0; j < lower.size(); ++j) {
            lower[j] = intervals[j * 8];
            upper[j] = intervals[j * 8 + 1];
        }
        result->set_double_matrix("within_sd_lower", std::move(lower), cols, 1);
        result->set_double_matrix("within_sd_upper", std::move(upper), cols, 1);
    }
    return finish(std::move(result), out);
}

// ---- Difference between two models --------------------------------------

n4m_status_t run_paired_bootstrap(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                                  n4m_method_result_t** out) {
    if (in.X->cols != 2) {
        set_error(ctx, "X must have two columns, one for each model");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const auto metric = static_cast<core::PairedMetric>(params.get_int("metric"));
    const bool uses_y = metric != core::PairedMetric::mean_score;
    if (in.Y != nullptr && !uses_y) {
        set_error(ctx, "metric=mean_score averages the columns of X and has no use for y: "
                       "choose rmse, mae, r2 or accuracy");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const double confidence = params.get_double("confidence");
    if (!(confidence > 0.0 && confidence < 1.0)) {
        set_error(ctx, "confidence must be between 0 and 1, both excluded");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<double> y;
    if (uses_y) {
        const n4m_status_t st = column_of(ctx, *in.Y, "y", y);
        if (st != N4M_OK) return st;
    }
    DenseCodes units;
    if (in.groups != nullptr) {
        units = dense_codes(in.groups, in.X->rows);
    } else {
        units.codes.resize(static_cast<std::size_t>(in.X->rows));
        std::iota(units.codes.begin(), units.codes.end(), std::int64_t{0});
    }
    const std::int64_t n_units =
        in.groups != nullptr ? static_cast<std::int64_t>(units.ids.size()) : in.X->rows;
    std::vector<double> storage;
    const n4m_matrix_view_t X = contiguous_view(*in.X, storage);
    core::PairedBootstrap found;
    const n4m_status_t st = core::paired_bootstrap(
        ctx, static_cast<const double*>(X.data), uses_y ? y.data() : nullptr, units.codes, n_units,
        metric, static_cast<core::BootstrapInterval>(params.get_int("interval")), confidence,
        params.get_int("n_resamples"), seed_of(params), found);
    if (st != N4M_OK) return st;
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("scores", {found.first, found.second}, 1, 2);
    result->set_scalar("difference", found.difference);
    result->set_double_matrix("interval", {found.lower, found.upper}, 1, 2);
    result->set_scalar("standard_error", found.standard_error);
    result->set_scalar("n_units", static_cast<double>(n_units));
    const auto count = static_cast<std::int64_t>(found.resampled.size());
    result->set_scalar("n_valid_resamples", static_cast<double>(count));
    result->set_double_matrix("resampled_differences", std::move(found.resampled), count, 1);
    return finish(std::move(result), out);
}

}  // namespace n4m::estimator
