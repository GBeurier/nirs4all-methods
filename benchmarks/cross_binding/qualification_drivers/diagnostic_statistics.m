function diagnostic_statistics(fixture_path)
fixture = jsondecode(fileread(fixture_path));
ari_error = 0;
for k = 1:numel(fixture.partitions)
    partition = fixture.partitions(k);
    actual = n4m.adjusted_rand_index(partition.a, partition.b);
    assert(actual == partition.adjusted_rand);
    ari_error = max(ari_error, abs(actual - partition.adjusted_rand));
end
large = intmax('int64');
a = [large, large, large - int64(1), large - int64(1)];
assert(n4m.adjusted_rand_index(a, int64([1, 1, -1, -1])) == 1);
assert(isnan(n4m.adjusted_rand_index([], [])));
assert(isnan(n4m.adjusted_rand_index([1, 1], [-1, -1])));
expect_refusal(@() n4m.adjusted_rand_index([1, 2.5], [1, 2]));
expect_refusal(@() n4m.adjusted_rand_index([1, NaN], [1, 2]));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.adjusted_rand_index %.17g\n', ari_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.adjusted_rand_index\n');

max_error = verify_adjustment(@n4m.bh_adjust, fixture.p_values, fixture.bh_adjusted);
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.bh_adjust %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.bh_adjust\n');
max_error = verify_adjustment(@n4m.holm_adjust, fixture.p_values, fixture.holm_adjusted);
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.holm_adjust %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.holm_adjust\n');

overlap = fixture.cluster_overlap;
actual = n4m.cluster_jaccard_matrix(overlap.labels_a, overlap.labels_b, ...
    numel(overlap.sizes_a), numel(overlap.sizes_b));
defined = overlap.defined;
assert(isequal(isnan(actual.jaccard), ~defined));
assert(isequal(double(actual.intersections), overlap.intersections));
assert(isequal(double(actual.sizes_a(:)), overlap.sizes_a(:)));
assert(isequal(double(actual.sizes_b(:)), overlap.sizes_b(:)));
max_error = max(abs(actual.jaccard(defined) - overlap.jaccard(defined)));
assert(max_error < 1e-14);
expect_refusal(@() n4m.cluster_jaccard_matrix(3, 0, 3, 4));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.cluster_jaccard_matrix %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.cluster_jaccard_matrix\n');

assignment = fixture.assignment;
columns = {assignment.min_columns, assignment.max_columns};
max_error = 0;
for maximize = [false true]
    actual = n4m.linear_sum_assignment(assignment.cost, maximize);
    expected_columns = columns{1 + maximize};
    assert(numel(actual.rows) == numel(assignment.rows));
    assert(numel(actual.columns) == numel(expected_columns));
    max_error = max([max_error; abs(double(actual.rows(:)) - 1 - assignment.rows(:)); ...
        abs(double(actual.columns(:)) - 1 - expected_columns(:))]);
end
assert(max_error == 0);
expect_refusal(@() n4m.linear_sum_assignment([Inf Inf; 0 1]));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.linear_sum_assignment %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.linear_sum_assignment\n');

groups = fixture.group_means;
actual = n4m.group_means(groups.x, groups.groups, numel(groups.counts));
assert(isequal(size(actual.means), size(groups.means)));
assert(isequal(double(actual.counts(:)), groups.counts(:)));
max_error = max(abs(actual.means(:) - groups.means(:)));
assert(max_error < 1e-14);
expect_refusal(@() n4m.group_means(groups.x, groups.groups, 4));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.group_means %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.group_means\n');

scores = fixture.regression_scores;
actual = n4m.regression_scores(scores.actual, scores.forecast);
values = [actual.rmse, actual.mae, actual.r2_significand, actual.r2_exponent];
max_error = max(abs(values(:) - scores.expected(:)));
large = 2 ^ scores.scaled_forecast_exponent;
scaled = n4m.regression_scores([0, 2 ^ scores.scaled_y_exponent], [large, large]);
assert(max_error <= 1e-14);
assert(isequal([scaled.r2_significand; scaled.r2_exponent], scores.scaled_r2(:)));
constant = n4m.regression_scores([1, 1], [2, 2]);
assert(constant.r2_significand == 0);
perfect = n4m.regression_scores([1, 1], [1, 1]);
assert(perfect.r2_significand == 1);
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.regression_scores %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.regression_scores\n');

correlation = fixture.correlation_test;
max_error = 0;
for k = 1:numel(correlation.cases)
    profile = correlation.cases(k);
    seed = uint64(0);
    for digit = profile.seed
        seed = uint64(10) * seed + uint64(digit - '0');
    end
    actual = n4m.correlation_test(correlation.x, correlation.y, profile.method, correlation.draws, seed);
    values = [actual.coefficient, actual.distinct_x, actual.distinct_y, ...
        actual.log10_permutation_bound, actual.p_value, actual.exceedances, actual.permutations_executed];
    expected = [profile.coefficient, correlation.distinct_x, correlation.distinct_y, ...
        correlation.log10_distinct_permutations, (1 + profile.exceedances) / (1 + correlation.draws), ...
        profile.exceedances, correlation.draws];
    assert(all(isfinite(values)));
    max_error = max(max_error, max(abs(values - expected)));
end
assert(max_error <= 1e-14);
constant = n4m.correlation_test(ones(size(correlation.x)), correlation.y, ...
    'spearman', correlation.draws, intmax('uint64'));
assert(isnan(constant.coefficient) && isnan(constant.p_value) && constant.permutations_executed == 0);
expect_refusal(@() n4m.correlation_test(correlation.x, correlation.y, ...
    'pearson', correlation.draws, double(intmax('uint64'))));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.correlation_test %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.correlation_test\n');
factor = fixture.factor_association_exact;
max_error = 0;
for k = 1:numel(factor.cases)
    profile = factor.cases(k);
    actual = n4m.factor_association_exact(factor.groups, profile.target, profile.categorical, 6);
    values = [actual.arrangements, actual.p_value, actual.minimum_p_value, actual.maximum_statistic];
    assert(all(isfinite(values)));
    max_error = max(max_error, max(abs(values(:) - profile.expected(:))));
    expect_refusal(@() n4m.factor_association_exact(factor.groups, profile.target, profile.categorical, 5));
end
assert(max_error <= 1e-14);
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.factor_association_exact %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.factor_association_exact\n');

losses = fixture.normalize_loss;
actual = n4m.normalize_loss(losses.losses, losses.baselines);
assert(isequal(actual(:), losses.expected(:)));
max_error = max(abs(actual(:) - losses.expected(:)));
expect_refusal(@() n4m.normalize_loss(1, 0));
expect_refusal(@() n4m.normalize_loss(1e308, 1e-308));
fprintf('N4M_DIAGNOSTIC_DELTA model_selection.normalize_loss %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS model_selection.normalize_loss\n');

energy = fixture.energy_distance;
seed = uint64(0);
for digit = energy.seed
    seed = uint64(10) * seed + uint64(digit - '0');
end
actual = n4m.energy_distance(energy.x, energy.groups, 2, energy.draws, seed);
values = [actual.energy(:); actual.mean_distances(:); actual.statistic; ...
    actual.log10_permutation_bound; actual.p_value];
expected = [energy.energy(:); energy.mean_distances(:); energy.statistic; ...
    energy.log10_permutation_bound; energy.p_value];
assert(all(isfinite(values)));
max_error = max(abs(values - expected));
assert(max_error <= 1e-14 && actual.conservative_p_value == energy.p_value);
assert(all(actual.energy_bounds(:) >= 0) && actual.statistic_bound >= 0);
assert(isequal([actual.exceedances; actual.permutations_executed; actual.undecidable], energy.counts(:)));
expect_refusal(@() n4m.energy_distance([1; 2^33], [0, 1], 2));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.energy_distance %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.energy_distance\n');

linear = fixture.linear_shap;
actual = n4m.linear_shap(linear.x, linear.coefficients, linear.reference, linear.intercept, linear.groups);
assert(isequal(actual.attributions, linear.attributions));
assert(isequal(actual.expected, linear.expected));
assert(isequal(actual.predictions, linear.predictions));
max_error = max(abs([actual.attributions(:) - linear.attributions(:); ...
    actual.expected(:) - linear.expected(:); actual.predictions(:) - linear.predictions(:)]));
expect_refusal(@() n4m.linear_shap(linear.x, linear.coefficients, linear.reference, linear.intercept, [0, 0, 2]));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.explain.linear_shap %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.explain.linear_shap\n');

pca = fixture.pca_monitor;
actual = n4m.pca_monitor(pca.reference(:), pca.monitored(:), pca.max_components, pca.folds, pca.alpha);
assert(actual.effective_components == pca.effective_components);
assert(isequal(double(actual.above_counts), pca.above_counts(:)));
assert(isequal(double(actual.undetermined_counts), pca.undetermined_counts(:)));
fields = {'eigenvalues', 'reference_t2', 'reference_q', 'monitored_t2', 'monitored_q'};
max_error = 0;
for k = 1:numel(fields)
    values = actual.(fields{k});
    wanted = pca.(fields{k});
    assert(numel(values) == numel(wanted) && all(isfinite(values)));
    max_error = max(max_error, max(abs(values(:) - wanted(:))));
end
summary = cell2mat(struct2cell(actual.summary));
assert(all(isfinite(summary)));
max_error = max(max_error, max(abs(summary(:) - pca.summary(:))));
assert(max_error <= 1e-14);
expect_refusal(@() n4m.pca_monitor(pca.reference(:), pca.monitored(:), pca.max_components, 1, pca.alpha));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.pca_monitor %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.pca_monitor\n');

dispersion = fixture.permdisp;
seed = uint64(0);
for digit = dispersion.seed
    seed = uint64(10) * seed + uint64(digit - '0');
end
actual = n4m.permdisp(dispersion.x(:), dispersion.groups, dispersion.draws, seed);
assert(isequal([actual.df_between; actual.df_within], dispersion.df(:)));
assert(actual.exceedances == dispersion.exceedances && actual.permutations_executed == dispersion.draws);
assert(actual.distance_exponent == 0 && ~actual.numerically_unresolved && actual.resolution_ratio >= 0);
values = [actual.distances(:); actual.group_mean_distances(:); actual.f; ...
    actual.log10_permutation_bound; actual.p_value];
expected = [dispersion.distances(:); dispersion.means(:); dispersion.f; ...
    dispersion.log10_permutation_bound; dispersion.p_value];
assert(all(isfinite(values)));
max_error = max(abs(values - expected));
assert(max_error <= 1e-14);
expect_refusal(@() n4m.permdisp([1; 2^33], [0, 1]));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.permdisp %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.permdisp\n');

manova = fixture.permanova;
seed = uint64(0);
for digit = manova.seed
    seed = uint64(10) * seed + uint64(digit - '0');
end
within = n4m.permanova(manova.x(:), manova.groups, manova.strata, [], manova.draws, seed);
residual = n4m.permanova(manova.x(:), manova.groups, [], manova.conditions, manova.draws, seed);
assert(isequal([within.n_term_levels, within.n_strata, residual.reduced_rank], [2, 2, 2]));
results = {within, residual};
reference = {manova.stratified, manova.freedman_lane};
max_error = 0;
for k = 1:numel(results)
    actual = results{k};
    expected = reference{k};
    assert(isequal([actual.df_term; actual.df_residual], manova.df(:)));
    assert(actual.exceedances == expected.exceedances && actual.permutations_executed == manova.draws);
    assert(actual.ss_exponent == 0 && ~actual.numerically_unresolved && actual.resolution_ratio >= 0);
    values = [actual.ss_total; actual.ss_covariates; actual.ss_term; actual.ss_residual; ...
        actual.r_squared; actual.partial_r_squared; actual.pseudo_f; actual.log10_permutation_bound; actual.p_value];
    wanted = [manova.summary(:); expected.log10_bound; expected.p_value];
    assert(all(isfinite(values)));
    max_error = max(max_error, max(abs(values - wanted)));
end
assert(max_error <= 1e-14);
expect_refusal(@() n4m.permanova(manova.x(:), manova.groups, manova.strata, manova.conditions));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.permanova %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.permanova\n');

end

function max_error = verify_adjustment(adjust, p_values, expected)
actual = adjust(p_values);
assert(isequal(size(actual), size(p_values)));
max_error = max(abs(actual(:) - expected(:)));
assert(max_error <= 1e-14);
assert(isequal(adjust([realmin, 1]), [2 * realmin, 1]));
expect_refusal(@() adjust([0, realmin / 2]));
expect_refusal(@() adjust([0, 1.1]));
end

function expect_refusal(run)
try
    ignored = run(); %#ok<NASGU>
catch problem
    assert(strcmp(problem.identifier, 'n4m:diagnostic_statistics'));
    return
end
error('Expected native diagnostic to reject invalid input');
end
