function result = tree_shap(x, ensemble, feature_group, n_groups)
% Path-dependent TreeSHAP over a flat ensemble with local zero-based child indices.
% The value matrix is nodes by outputs, and optional feature grouping sums feature SHAP values.
if nargin < 3, feature_group = []; end
if ~isnumeric(x) || ~isstruct(ensemble) || ~isscalar(ensemble)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix and a flat tree ensemble');
end
feature_group = n4m.internal.diagnostic_labels(feature_group);
if nargin < 4
    if isempty(feature_group), n_groups = size(x, 2);
    else, n_groups = double(max(feature_group)) + 1; end
end
required = {'tree_offsets', 'feature', 'threshold', 'left', 'right', 'cover', 'value'};
for i = 1:numel(required)
    if ~isfield(ensemble, required{i}) || ~isnumeric(ensemble.(required{i}))
        error('n4m:diagnostic_statistics', 'Missing numeric tree field %s', required{i});
    end
end
if ~isfield(ensemble, 'default_left'), ensemble.default_left = false(0, 0); end
if ~islogical(ensemble.default_left)
    error('n4m:diagnostic_statistics', 'Expected logical default branches');
end
if ~isfield(ensemble, 'base_offset'), ensemble.base_offset = []; end
if ~isfield(ensemble, 'decision_type'), ensemble.decision_type = 0; end
if ~isfield(ensemble, 'tree_scale'), ensemble.tree_scale = 1; end
if ~isnumeric(ensemble.base_offset) || ~isnumeric(ensemble.decision_type) || ~isnumeric(ensemble.tree_scale)
    error('n4m:diagnostic_statistics', 'Expected numeric tree options');
end
tree = {n4m.internal.diagnostic_labels(ensemble.tree_offsets), ...
    n4m.internal.diagnostic_labels(ensemble.feature), double(ensemble.threshold), ...
    n4m.internal.diagnostic_labels(ensemble.left), n4m.internal.diagnostic_labels(ensemble.right), ...
    double(ensemble.cover), double(ensemble.value.'), uint8(ensemble.default_left), ...
    double(ensemble.base_offset), double(ensemble.decision_type), double(ensemble.tree_scale)};
result = n4m.n4m_diagnostic_statistics_mex('treeshp', double(x), tree, feature_group, double(n_groups));
result.attributions = permute(result.attributions, [3 2 1]);
result.expected = result.expected.';
result.predictions = result.predictions.';
end
