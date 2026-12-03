function result = preflight_snv(x, groups, n_groups)
% Population standard normal variates and their absolute rounding bounds.
% For group averages, supply dense zero-based group codes and the group count.
if nargin < 2, groups = []; end
if nargin < 3, n_groups = size(x, 1); end
if ~isnumeric(x) || ~isnumeric(n_groups)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix and group count');
end
if ~isempty(groups), groups = n4m.internal.diagnostic_labels(groups); end
result = n4m.n4m_diagnostic_statistics_mex('pf_snv', double(x), groups, double(n_groups));
end
