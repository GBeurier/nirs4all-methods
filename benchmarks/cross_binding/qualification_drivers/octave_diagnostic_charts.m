function octave_diagnostic_charts(directory, mode)
% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% Route the diagnostic recipes to the public Octave binding.
if nargin == 2
    octave_standalone_charts(directory, @measure, mode);
    return;
elseif nargin == 1
    octave_standalone_charts(directory, @measure);
    return;
end
module = fileread([mfilename('fullpath') '.m']);
dispatcher = fileread(which('octave_methods_roles_adapter'));
host = struct('operators', {{'n4m:diagnostics.preflight_qualification', ...
    'n4m:diagnostics.explain.tree_shap', 'n4m:diagnostics.explain.linear_shap', ...
    'n4m:diagnostics.explain.model_agnostic', 'n4m:models.heads.pls_cox', ...
    'n4m:models.multiblock.on_pls', 'n4m:models.multiblock.so_pls', ...
    'n4m:qualification.affine_stack_predict', ...
    'n4m:model_selection.fanova', 'n4m:model_selection.mixed_effects'}}, ...
    'run', @measure, 'sha256', hash('sha256', [module dispatcher]));
octave_methods_roles_adapter(host);
end

function fields = measure(operator, p, X)
if strcmp(operator, 'n4m:qualification.affine_stack_predict')
    base = p.base_coefficients;
    training = p.source_training_samples;
    p = rmfield(p, {'base_coefficients', 'source_training_samples', 'entry'});
    p.meta_weights = reshape(p.meta_weights.', [], 1);
    stack = n4m.procedure('aom_pop.linear_stack_compress', base, p);
    prediction = n4m.affine_predict(X, stack.coefficients, stack.intercept, training);
    fields = [matrix('prediction', prediction), matrix('coefficients', stack.coefficients), ...
              matrix('intercept', stack.intercept)];
    return;
end
if strcmp(operator, 'n4m:models.multiblock.on_pls') || strcmp(operator, 'n4m:models.multiblock.so_pls')
    assert(strcmp(operator, ['n4m:' p.entry]), 'Unexpected multiblock observation');
    aux = struct('block_sizes', int64(p.blocks));
    if strcmp(p.operation, 'block_reconstruction_0')
        params = struct('n_joint', p.n_joint, 'n_unique_per_block', p.n_unique_per_block);
        result = n4m.fit_diagnostics(p.entry, X, [], params, aux);
        fields = matrix('block_reconstruction', result.block_reconstruction_0);
    else
        params = struct('n_components_per_block', p.n_components_per_block);
        targets = reshape(p.fit_y, p.target_cols, []).';
        if strcmp(p.operation, 'heldout_predict')
            calibration = reshape(p.fit_x, size(X, 2), []).';
            [~, values] = n4m.fit_diagnostics(p.entry, calibration, targets, params, aux, X);
            fields = matrix('heldout_response_values', values);
        else
            assert(strcmp(p.operation, 'calibration_fitted'), 'Unexpected SO-PLS observation');
            result = n4m.fit_diagnostics(p.entry, X, targets, params, aux);
            fields = matrix('calibration_fitted_values', result.predictions);
        end
    end
    return;
end
if strcmp(operator, 'n4m:models.heads.pls_cox')
    assert(strcmp(p.entry, 'models.heads.pls_cox'), 'Unexpected PLS-Cox operation');
    params = rmfield(p, {'entry', 'fit_x', 'fit_y'});
    step = struct('method_id', p.entry, 'params', params);
    model = n4m.RolePipeline({step}, {}, struct('num_threads', 1));
    cleanup = onCleanup(@() model.close());
    model.fit(reshape(p.fit_x, size(X, 2), []).', reshape(p.fit_y, 2, []).');
    fields = vector('linear_risk', model.predict(X));
    return;
end
if strcmp(operator, 'n4m:diagnostics.explain.linear_shap')
    assert(strcmp(p.entry, 'diagnostics.explain.linear_shap'), 'Unexpected Linear SHAP operation');
    coefficients = reshape(p.target, p.coefficient_cols, []).';
    background = reshape(p.target_domain, size(X, 2), []).';
    r = n4m.linear_shap(X, coefficients, mean(background, 1), p.intercept, p.feature_group, p.n_groups);
    attributions = reshape(permute(r.attributions, [1, 3, 2]), size(X, 1), []);
    fields = [matrix('attributions', attributions), matrix('expected', r.expected), ...
        matrix('predictions', r.predictions)];
    return;
end
if strcmp(operator, 'n4m:diagnostics.explain.model_agnostic')
    fields = model_agnostic_fields(p, X);
    return;
end
if strcmp(operator, 'n4m:diagnostics.explain.tree_shap')
    assert(strcmp(p.entry, 'tree_shap'), 'Unexpected Tree SHAP operation');
    tree = struct('tree_offsets', p.offsets, 'feature', p.feature, 'threshold', p.threshold, ...
        'left', p.left, 'right', p.right, 'cover', p.cover, 'value', p.value(:), ...
        'base_offset', p.base, 'tree_scale', p.scale);
    r = n4m.tree_shap(X, tree);
    fields = [matrix('attributions', reshape(r.attributions, size(X))), ...
        vector('expected', r.expected), vector('predictions', r.predictions)];
    return;
end
switch p.entry
    case 'fanova'
        assert(strcmp(operator, 'n4m:model_selection.fanova'), 'Unexpected fANOVA operation');
        options = struct('seed', p.seed, 'num_trees', p.num_trees, ...
            'min_samples_leaf', p.min_samples_leaf, 'max_depth', p.max_depth);
        r = n4m.fanova(X, p.fit_y, p.types, reshape(p.domain, 2, []).', ...
            reshape(p.validation_x, size(X, 2), []).', p.validation_y, options);
        assert(strcmp(r.state, 'ready'), 'fANOVA did not fit the qualification design');
        pairs = nchoosek(1:size(X, 2), 2);
        fractions = r.pair_effects(:, :, 1);
        pair_fractions = fractions(sub2ind(size(fractions), pairs(:, 1), pairs(:, 2)));
        fields = [vector('main_fractions', r.main_effects(:, 1)), vector('pair_fractions', pair_fractions), ...
            ints('informative_trees', r.diagnostics.informative_trees), ...
            scalar('total_variance', r.diagnostics.mean_tree_variance), ...
            scalar('remaining_fraction', r.diagnostics.remainder_fraction), ...
            scalar('validation_rmse', r.diagnostics.validation_rmse)];
    case 'mixed'
        assert(strcmp(operator, 'n4m:model_selection.mixed_effects'), 'Unexpected mixed-effects operation');
        groups = int64(reshape(p.group_matrix, p.group_cols, []).');
        options = struct('reml', logical(p.reml), ...
            'max_evaluations', p.max_evaluations, 'tolerance', p.tolerance);
        r = n4m.mixed_effects(X, p.fit_y, groups, options);
        assert(strcmp(r.state, 'ready'), 'Mixed effects did not fit the qualification design');
        fields = [vector('beta', r.beta), vector('variances', r.variances), matrix('covariance', r.covariance), ...
            vector('standard_errors', r.standard_errors), scalar('log_likelihood', r.diagnostics.log_likelihood)];
    case 'pca_resolved'
        r = n4m.preflight_pca(X, p.components);
        fields = [matrix('scores', r.scores), matrix('loadings', r.loadings), ...
            vector('eigenvalues', r.eigenvalues), vector('moments', r.full_moments), ...
            scalar('resolution', r.resolution), ints('unresolved', r.unresolved)];
    case 'repeatability'
        r = n4m.preflight_repeatability(X, p.groups, row_mask(p.valid, X));
        fields = [vector('sd', r.pooled_sd), vector('icc', r.icc), ints('counts', r.n_complete_groups), ...
            ints('band_status', r.band_status)];
    case 'summary'
        fields = vector('summary', n4m.preflight_summary(X(:), logical(p.valid(:))));
    case 'neighbors_and_contrast'
        r = n4m.preflight_nearest_neighbors(X, X, p.neighbors, p.groups, p.groups);
        c = n4m.preflight_local_contrast(p.targets, r.indices, p.groups, logical(p.categorical));
        fields = [ints('indices', r.indices.'), matrix('distances', r.distances), ...
            vector('contrast', [c.contrast, c.fraction_rows_with_neighbors, c.observed_same_class_fraction, ...
            c.expected_same_class_fraction])];
    case 'noise_proxy'
        r = n4m.preflight_noise_proxy(X, p.width, p.degree, row_mask(p.valid, X));
        fields = [vector('noise', r.band_noise), ints('counts', r.band_counts), vector('pooled', [r.pooled, r.gain])];
    case 'grouped_snv'
        r = n4m.preflight_snv(X, p.groups, p.n_groups);
        fields = [matrix('normalized', r.matrix), vector('rounding', r.error_bounds)];
    case 'tolerance_pairs'
        reference = reshape(p.reference, p.reference_cols, []).';
        r = n4m.preflight_tolerance_pairs(X, p.tolerance, reference, size(X, 1) * size(reference, 1), ...
            p.q_groups, p.r_groups);
        fields = [ints('indices', r.pairs.'), vector('distances', r.distances), ...
            ints('counts', [r.total_pairs, r.candidate_pairs]), ints('query_flags', r.query_flags), ...
            ints('reference_flags', r.reference_flags)];
    case 'factor_association'
        r = n4m.preflight_factor_association(p.groups, X(:), logical(p.categorical), p.permutations, p.seed);
        fields = [vector('statistics', [r.effect_size, r.statistic, r.df1, r.df2, r.n_levels, ...
            r.n_target_values, r.log10_distinct_permutations, r.p_value]), ...
            ints('counts', [r.n_at_least_observed, r.n_permutations_executed])];
    otherwise
        error('Unknown Preflight diagnostic %s', p.entry);
end
end

function mask = row_mask(values, X)
mask = logical(reshape(values, size(X, 2), size(X, 1)).');
end

function fields = model_agnostic_fields(p, X)
assert(strcmp(p.entry, 'diagnostics.explain.model_agnostic'), 'Unexpected model-agnostic SHAP operation');
width = size(X, 2);
switch p.model
    case 'three-feature'
        predict = @(z) z(:, 1) .* z(:, 2) + 2 * z(:, 3);
    case 'nonlinear'
        predict = @(z) z(:, 1) .* z(:, 2) + sin(z(:, 3)) .* z(:, 4) + z(:, 5) .^ 2;
    case 'ridge'
        params = struct('alpha', p.ridge_alpha, 'center_x', p.ridge_center_x, ...
            'center_y', p.ridge_center_y, 'scale_x', p.ridge_scale_x);
        model = n4m.RolePipeline({struct('method_id', 'models.regularized.ridge', 'params', params)}, ...
            {}, struct('num_threads', 1));
        cleanup = onCleanup(@() model.close());
        model.fit(reshape(p.train_x, width, []).', p.train_y(:));
        predict = @(z) model.predict(z);
    otherwise
        error('Unknown model-agnostic SHAP predictor %s', p.model);
end
options = struct('method', p.method, 'n_outputs', 1);
if isfield(p, 'n_permutations'), options.n_permutations = p.n_permutations; end
if isfield(p, 'seed'), options.seed = p.seed; end
background = reshape(p.background, width, []).';
r = n4m.model_agnostic_shap(X, background, predict, options);
fields = [matrix('attributions', r.attributions), vector('expected', r.expected), ...
    vector('predictions', r.predictions)];
if strcmp(p.model, 'nonlinear') && strcmp(p.method, 'permutation_shap')
    fields(end + 1) = matrix('attribution_standard_error', r.std_error);
end
end

function result = vector(name, value)
result = matrix(name, reshape(value, 1, []));
end

function result = matrix(name, value)
result = struct('name', name, 'kind', 'double_matrix', 'value', double(value));
end

function result = ints(name, value)
result = struct('name', name, 'kind', 'int64_vector', 'value', int64(value(:)));
end

function result = scalar(name, value)
result = struct('name', name, 'kind', 'scalar', 'value', double(value));
end
