function result = preflight_tolerance_pairs(query, tolerance, reference, max_pairs, query_groups, reference_groups)
% Pairs within the RMS tolerance, using zero-based row indices.
% An omitted reference compares rows within the query matrix.
if nargin < 3, reference = []; end
if nargin < 4, max_pairs = 0; end
if nargin < 5, query_groups = []; end
if nargin < 6, reference_groups = []; end
if ~isnumeric(query) || ~isnumeric(reference) || ~isnumeric(tolerance) || ~isnumeric(max_pairs)
    error('n4m:diagnostic_statistics', 'Expected numeric matrices, a tolerance and a storage capacity');
end
result = n4m.n4m_diagnostic_statistics_mex('pf_pair', double(query), double(reference), ...
    n4m.internal.diagnostic_labels(query_groups), n4m.internal.diagnostic_labels(reference_groups), ...
    double(tolerance), double(max_pairs));
stored = min(double(result.total_pairs), max_pairs);
result.pairs = result.pairs(:, 1:stored).';
result.distances = result.distances(1:stored);
end
