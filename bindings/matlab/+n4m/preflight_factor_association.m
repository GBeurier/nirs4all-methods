function result = preflight_factor_association(codes, targets, categorical, permutations, seed)
% Factor association with continuous or categorical targets and optional permutations.
if nargin < 3, categorical = false; end
if nargin < 4, permutations = 0; end
if nargin < 5, seed = uint64(0); end
if ~isnumeric(targets) || ~isnumeric(permutations)
    error('n4m:diagnostic_statistics', 'Expected numeric targets and a permutation count');
end
if ~isnumeric(seed) || ~isreal(seed) || ~isscalar(seed) || issparse(seed) || seed < 0 || ...
        (isfloat(seed) && ~(seed <= flintmax(class(seed)) - 1 && fix(seed) == seed))
    error('n4m:diagnostic_statistics', 'Expected a uint64 seed or an exact nonnegative number');
end
values = n4m.n4m_diagnostic_statistics_mex('pf_fac', n4m.internal.diagnostic_labels(codes), ...
    double(targets), categorical, double(permutations), uint64(seed));
names = {'effect_size', 'statistic', 'df1', 'df2', 'n_levels', 'n_target_values', ...
    'log10_distinct_permutations', 'p_value', 'n_at_least_observed', 'n_permutations_executed'};
result = cell2struct(num2cell(values), names, 2);
end
