function test_statistics_roles()
% Statistics, clustering and assignment procedure roles through the MATLAB/Octave
% host: every role must give, bit for bit, the outputs of the dedicated function
% of the same kernel, and refuse unused or missing inputs and kernel-domain
% violations. No numerical method is implemented here.
% Run from bindings/matlab with the fresh libn4m on the library path.

spectra = grid(6, 3, 0);
components = n4m.procedure('diagnostics.preflight_pca', spectra);
assert(isequal(size(components.scores), [6, 2]));
repeats = n4m.procedure('diagnostics.preflight_repeatability', spectra, struct(), [], [], ...
    struct('groups', int64([1; 1; 2; 2; 3; 3])));
assert(all(repeats.n_complete_groups == 3));
p = [0.01; 0.04; 0.03; 0.2; 0; 1; 0.5; 0.04];
r = n4m.procedure('diagnostics.bh_adjust', p);
same(r.adjusted, n4m.bh_adjust(p));
singleton = n4m.procedure('diagnostics.bh_adjust', 0.125, struct(), [], [], struct(), 'typed');
assert(strcmp(singleton.name, 'adjusted') && strcmp(singleton.kind, 'double_matrix'));
assert(isequal(singleton.value, 0.125));
partition = int64([1; 1; 2; 2]);
agreement = n4m.procedure('diagnostics.adjusted_rand_index', zeros(4, 1), struct(), [], [], ...
    struct('labels', partition, 'groups', partition), 'typed');
assert(strcmp(agreement.name, 'ari') && strcmp(agreement.kind, 'scalar') && agreement.value == 1);
refuses(@() n4m.procedure('diagnostics.bh_adjust', p, struct(), [], [], struct(), 'other'), 'output format');
r = n4m.procedure('diagnostics.holm_adjust', p);
same(r.adjusted, n4m.holm_adjust(p));
for bad = [1.5, -0.1, NaN, 1e-310]
    q = p;
    q(3) = bad;
    refuses(@() n4m.procedure('diagnostics.bh_adjust', q), '');
end
refuses(@() n4m.procedure('diagnostics.bh_adjust', p, struct(), [], p), 'not used');
refuses(@() n4m.procedure('diagnostics.holm_adjust', grid(8, 2)), '');

y = grid(17, 1, 2);
pred = grid(17, 1, 5);
scores = n4m.procedure('diagnostics.regression_scores', pred, struct(), [], y);
dedicated = n4m.regression_scores(y, pred);
same_fields(scores, dedicated, {'rmse', 'mae', 'r2_significand', 'r2_exponent'});
refuses(@() n4m.procedure('diagnostics.regression_scores', pred), 'y');
for scale = [1e-200, 3.2e-162, 1e200, 16 * realmin * eps]
    expected = [0; scale];
    predicted = [0; 0];
    scaled = n4m.regression_scores(expected, predicted);
    assert(scaled.r2_significand == -1 && scaled.r2_exponent == 0);
    assert(scaled.mae == scale / 2);
    metrics = n4m.procedure('diagnostics.regression_metrics', predicted, struct(), [], expected);
    assert(metrics.r2 == -1);
end
test_descriptive_regression_metrics();
test_classification_metrics();

x = grid(14, 1, 1);
z = grid(14, 1, 9);
test = n4m.procedure('diagnostics.correlation_test', x, ...
    struct('method', 'spearman', 'n_permutations', 199, 'seed', 11), [], z);
dedicated = n4m.correlation_test(x, z, 'spearman', 199, uint64(11));
same_fields(test, dedicated, fieldnames(dedicated)');
assert(double(test.permutations_executed) == 199);
refuses(@() n4m.procedure('diagnostics.correlation_test', x, struct('method', 'kendall'), [], z), '');

factor = int64([-2147483647 -2147483647 -2147483647 5 5 5 2147483647 2147483647 2147483647])';
target = [1; 2.5; 0.5; 3; 2; 4; 1.5; 3.5; 0.25];
got = n4m.procedure('diagnostics.factor_association_exact', grid(9, 2), struct(), [], target, ...
    struct('labels', factor));
dedicated = n4m.factor_association_exact(factor, target, false, 1000000);
same(got.arrangements, dedicated.arrangements);
same(got.p_value, dedicated.p_value);
refuses(@() n4m.procedure('diagnostics.factor_association_exact', grid(9, 2), ...
    struct('max_arrangements', 100), [], target, struct('labels', factor)), 'arrangements');

a = int64([0 0 1 1 2 2 -1 0 1])';
b = int64([0 1 1 1 0 -1 0 0 1])';
both = struct('labels', a, 'groups', b);
r = n4m.procedure('diagnostics.adjusted_rand_index', grid(9, 1), struct(), [], [], both);
same(r.ari, n4m.adjusted_rand_index(a, b));
refuses(@() n4m.procedure('diagnostics.adjusted_rand_index', grid(9, 1), struct(), [], [], ...
    struct('labels', a)), 'groups');
overlap = n4m.procedure('diagnostics.cluster_jaccard_matrix', grid(9, 1), ...
    struct('n_clusters_a', 3, 'n_clusters_b', 2), [], [], both);
dedicated = n4m.cluster_jaccard_matrix(a, b, 3, 2);
same_fields(overlap, dedicated, fieldnames(dedicated)');
refuses(@() n4m.procedure('diagnostics.cluster_jaccard_matrix', grid(9, 1), ...
    struct('n_clusters_a', 100000, 'n_clusters_b', 100000), [], [], both), '100 million');

cost = [4 1 3; 2 0 5; 3 2 2; Inf 7 1];
assigned = n4m.procedure('diagnostics.linear_sum_assignment', cost);
dedicated = n4m.linear_sum_assignment(cost, false);
same(double(assigned.row_ind) + 1, dedicated.rows);
same(double(assigned.col_ind) + 1, dedicated.columns);
assert(double(assigned.n_assigned) == 3);
bad = cost;
bad(2, 3) = NaN;
refuses(@() n4m.procedure('diagnostics.linear_sum_assignment', bad), '');

points = zeros(40, 2);
for i = 1:40
    points(i, :) = (i > 20) * 6 + 0.4 * (grid(1, 2, i - 1) - 1);
end
out = n4m.procedure('diagnostics.hdbscan', points, ...
    struct('min_cluster_size', 6, 'min_samples', 4, 'selection_method', 'leaf'));
dedicated = n4m.hdbscan(points, 6, 4, 'leaf', false);
same(out.labels, dedicated.labels);
same(out.membership, dedicated.membership);
same(out.outlier_scores, dedicated.outlier_scores);
assert(double(out.n_clusters) == 2);
unset = n4m.procedure('diagnostics.hdbscan', points, struct('min_cluster_size', 7));
reference_run = n4m.hdbscan(points, 7, 7, 'eom', false);
same(unset.labels, reference_run.labels);
refuses(@() n4m.procedure('diagnostics.hdbscan', points, struct('min_samples', 41)), '');

n = 24;
x = grid(n, 3, 2) + 0.3 * mod((0:n - 1)', 3);
levels = int64([-9 7 1000007]);
term = levels(mod((0:n - 1)', 3) + 1)(:);
blocks = int64([-5 40 41 1000]);
strata = blocks(floor((0:n - 1)' / 6) + 1)(:);
free = n4m.procedure('diagnostics.permanova', x, ...
    struct('n_permutations', 99, 'seed', 5), [], [], struct('labels', term));
dedicated = n4m.permanova(x, term, [], [], 99, uint64(5));
same_fields(free, dedicated, {'pseudo_f', 'p_value', 'ss_term', 'ss_exponent', 'exceedances', 'n_term_levels'});
within = n4m.procedure('diagnostics.permanova', x, ...
    struct('scheme', 'stratified', 'n_permutations', 99, 'seed', 5), [], [], ...
    struct('labels', term, 'groups', strata));
dedicated = n4m.permanova(x, term, strata, [], 99, uint64(5));
same_fields(within, dedicated, {'pseudo_f', 'p_value', 'ss_covariates', 'n_strata'});
refuses(@() n4m.procedure('diagnostics.permanova', x, struct(), [], [], ...
    struct('labels', term, 'groups', strata)), 'groups');
refuses(@() n4m.procedure('diagnostics.permanova', x, struct('scheme', 'stratified'), [], [], ...
    struct('labels', term)), 'groups');

reference = grid(30, 4, 1);
monitored = grid(10, 4, 8) + 0.35;
out = n4m.procedure('diagnostics.pca_monitor', reference, ...
    struct('max_components', 2, 'n_folds', 5, 'alpha', 0.1), monitored);
dedicated = n4m.pca_monitor(reference, monitored, 2, 5, 0.1);
same(out.eigenvalues, dedicated.eigenvalues);
same(out.reference_t2, dedicated.reference_t2);
same(out.monitored_q, dedicated.monitored_q);
refuses(@() n4m.procedure('diagnostics.pca_monitor', reference, struct('max_components', 2)), 'target_domain');
refuses(@() n4m.procedure('diagnostics.pca_monitor', reference, ...
    struct('max_components', 5), monitored), '');

ids = int64([30 10 30 20 10 20 30 10 20 30 10 20])';
table = grid(12, 3, 5);
means = n4m.procedure('diagnostics.group_means', table, struct(), [], [], struct('groups', ids));
dense = int64(arrayfun(@(v) find([10 20 30] == v) - 1, double(ids)));
dedicated = n4m.group_means(table, dense, 3);
same(means.means, dedicated.means);
same(means.counts, dedicated.counts);
same(means.group_ids, int64([10; 20; 30]));

fprintf('statistics roles: Octave host pipeline PASS\n');
end

function test_descriptive_regression_metrics()
method = 'diagnostics.regression_metrics';
params = struct('conventions', 'descriptive');
truth = [-3; 0; 2; 2; 7; 9];
prediction = [6; 4; 0; -1; 0; -8];
residual = prediction - truth;
absolute = abs(residual);
mse = mean(residual .^ 2);
nmse = mse / var(truth, 1);
span = max(truth) - min(truth);
pearson = corrcoef(truth, prediction);
% Hand-computed average ranks, with ties at different positions in each vector.
spearman = corrcoef([1; 2; 3.5; 3.5; 5; 6], [6; 5; 3.5; 2; 3.5; 1]);
expected = struct('mse', mse, 'max_error', max(absolute), ...
    'median_ae', median(absolute), 'mape', mean(absolute ./ max(abs(truth), eps)), ...
    'explained_variance', 1 - var(residual, 1) / var(truth, 1), ...
    'consistency', 1 - sqrt(nmse), 'nmse', nmse, 'nmae', mean(absolute) / span, ...
    'nrmse_range', sqrt(mse) / span, 'pearson_r', pearson(1, 2), ...
    'spearman_r', spearman(1, 2));
out = n4m.procedure(method, prediction, params, [], truth);
typed = n4m.procedure(method, prediction, params, [], truth, struct(), 'typed');
extended = n4m.procedure(method, prediction, struct('conventions', 'extended'), [], truth);
keys = fieldnames(expected);
same_fields(out, extended, fieldnames(extended));
assert(isequal(setdiff(fieldnames(out), fieldnames(extended)), sort(keys)));
for k = 1:numel(keys)
    name = keys{k};
    entry = typed(strcmp({typed.name}, name));
    assert(isscalar(entry) && strcmp(entry.kind, 'scalar'));
    assert(isa(entry.value, 'double') && isscalar(entry.value));
    assert(isequal(entry.value, out.(name)));
    assert(abs(out.(name) - expected.(name)) <= 1e-12 * (1 + abs(expected.(name))), name);
end

truth = [1; 2; 2; 4; 6];
shifted = n4m.procedure(method, truth + 1, params, [], truth);
assert(shifted.explained_variance == 1 && shifted.mse == 1);
assert(abs(shifted.nrmse_range - 1 / 5) <= 1e-12);
constant = n4m.procedure(method, [1; 2; 4], params, [], repmat(0.1, 3, 1));
assert(constant.explained_variance == 0 && constant.consistency == 0);
assert(all([constant.nmse, constant.nmae, constant.nrmse_range] == Inf));
assert(isnan(constant.pearson_r) && isnan(constant.spearman_r));

refuses(@() n4m.procedure(method, [truth, truth], params, [], truth), ...
    'one prediction column');
refuses(@() n4m.procedure(method, truth, struct('conventions', 'unknown'), [], truth), ...
    'conventions');
end

function m = grid(rows, cols, salt)
if nargin < 3
    salt = 0;
end
m = zeros(rows, cols);
for r = 1:rows
    for c = 1:cols
        a = (r - 1) + salt;
        b = (c - 1) + 3 * salt;
        m(r, c) = 0.5 + mod(a * 7919 + b * 104729 + 13 + a * b * 31, 1000) / 1000;
    end
end
end

function same(actual, expected)
assert(isequal(double(actual(:)), double(expected(:))), 'role output differs from the dedicated function');
end

function same_fields(actual, expected, keys)
for k = 1:numel(keys)
    assert(isfield(actual, keys{k}), ['missing role output ', keys{k}]);
    assert(isfield(expected, keys{k}), ['missing dedicated output ', keys{k}]);
    same(actual.(keys{k}), expected.(keys{k}));
end
end

function refuses(fn, pattern)
failed = false;
try
    fn();
catch err
    failed = true;
    assert(isempty(pattern) || ~isempty(strfind(err.message, pattern)), ...
        ['refusal does not mention "', pattern, '": ', err.message]);
end
assert(failed, 'expected a refusal');
end
