function result = preflight_local_contrast(targets, neighbors, groups, categorical)
% Local contrast for a zero-based observation-by-slot table using -1 for missing slots.
if nargin < 3, groups = []; end
if nargin < 4, categorical = false; end
if ~isnumeric(targets) || ~ismatrix(neighbors)
    error('n4m:diagnostic_statistics', 'Expected numeric targets and a neighbor table');
end
values = n4m.n4m_diagnostic_statistics_mex('pf_ctr', double(targets), ...
    n4m.internal.diagnostic_labels(neighbors.'), n4m.internal.diagnostic_labels(groups), categorical);
names = {'contrast', 'fraction_rows_with_neighbors', ...
    'observed_same_class_fraction', 'expected_same_class_fraction'};
result = cell2struct(num2cell(values), names, 2);
end
