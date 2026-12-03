function result = group_means(x, groups, n_groups)
% Return column means and counts in zero-based group code order.
if ~isnumeric(x) || ~isnumeric(n_groups)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix and group count');
end
result = n4m.n4m_diagnostic_statistics_mex('means', double(x), ...
    n4m.internal.diagnostic_labels(groups), double(n_groups));
end
