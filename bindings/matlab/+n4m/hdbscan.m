function result = hdbscan(values, min_cluster_size, min_samples, selection, allow_single_cluster)
% HDBSCAN Fit native Euclidean HDBSCAN. Labels are zero-based, -1 is noise.
% Selection is 'eom' (default) or 'leaf'. The optional single cluster flag
% allows selection of the root. min_samples counts the observations themselves.
if nargin < 4, selection = 'eom'; end
if nargin < 5, allow_single_cluster = false; end
if ~(strcmp(selection, 'eom') || strcmp(selection, 'leaf'))
    error('n4m:hdbscan', 'Selection must be eom or leaf');
end
raw = n4m.n4m_diagnostic_statistics_mex('hdbscan', double(values), ...
    double(min_cluster_size), double(min_samples), strcmp(selection, 'leaf'), allow_single_cluster);
nodes = 1:raw.counts(2);
result.labels = raw.labels;
result.membership = raw.membership;
result.outlier_scores = raw.outlier_scores;
result.persistence = raw.persistence(1:raw.counts(1));
result.tree = struct('parent', raw.tree_parent(nodes), 'size', raw.tree_size(nodes), ...
    'label', raw.tree_label(nodes), 'lambda_birth', raw.tree_lambda_birth(nodes), ...
    'lambda_death', raw.tree_lambda_death(nodes), 'stability', raw.tree_stability(nodes));
end
