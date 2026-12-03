function result = preflight_nearest_neighbors(query, reference, k, query_groups, reference_groups)
% Euclidean neighbors with zero-based indices and -1 for unavailable slots.
if nargin < 4, query_groups = []; end
if nargin < 5, reference_groups = []; end
if ~isnumeric(query) || ~isnumeric(reference) || ~isnumeric(k)
    error('n4m:diagnostic_statistics', 'Expected numeric matrices and a neighbor count');
end
result = n4m.n4m_diagnostic_statistics_mex('pf_near', double(query), double(reference), ...
    n4m.internal.diagnostic_labels(query_groups), n4m.internal.diagnostic_labels(reference_groups), double(k));
result.indices = result.indices.';
result.distances = result.distances.';
end
