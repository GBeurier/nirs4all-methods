function result = factor_association_exact(factor_codes, target, categorical, max_arrangements)
% Enumerate the exact permutation distribution of eta-squared or Cramer's V-squared.
if nargin < 3
    categorical = false;
end
if nargin < 4
    max_arrangements = 10000000;
end
if ~isnumeric(target) || ~islogical(categorical) || ~isscalar(categorical) ...
        || ~isnumeric(max_arrangements) || ~isreal(max_arrangements) || ~isscalar(max_arrangements) ...
        || ~(max_arrangements >= 1 && max_arrangements <= 10000000 ...
              && fix(max_arrangements) == max_arrangements)
    error('n4m:diagnostic_statistics', 'Expected targets, a logical flag and an integral arrangement limit');
end
values = n4m.n4m_diagnostic_statistics_mex('exact', n4m.internal.diagnostic_labels(factor_codes), ...
    double(target), categorical, int32(max_arrangements));
names = {'arrangements', 'p_value', 'minimum_p_value', 'maximum_statistic'};
result = cell2struct(num2cell(values), names, 2);
end
