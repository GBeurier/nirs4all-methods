function octave_diagnostic_charts()
% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% Route the diagnostic recipes to the public Octave binding.
module = fileread([mfilename('fullpath') '.m']);
dispatcher = fileread(which('octave_methods_roles_adapter'));
host = struct('operators', {{'n4m:diagnostics.preflight_qualification', ...
    'n4m:diagnostics.explain.tree_shap', 'n4m:diagnostics.explain.linear_shap'}}, ...
    'run', @measure, 'sha256', hash('sha256', [module dispatcher]));
octave_methods_roles_adapter(host);
end

function fields = measure(operator, p, X)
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
    case 'pca_resolved'
        r = n4m.preflight_pca(X, p.components);
        fields = [matrix('scores', r.scores), matrix('loadings', r.loadings), ...
            vector('eigenvalues', r.eigenvalues), vector('moments', r.full_moments), ...
            struct('name', 'resolution', 'kind', 'scalar', 'value', r.resolution), ints('unresolved', r.unresolved)];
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

function result = vector(name, value)
result = matrix(name, reshape(value, 1, []));
end

function result = matrix(name, value)
result = struct('name', name, 'kind', 'double_matrix', 'value', double(value));
end

function result = ints(name, value)
result = struct('name', name, 'kind', 'int64_vector', 'value', int64(value(:)));
end
