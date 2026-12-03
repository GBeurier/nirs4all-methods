function result = correlation_test(x, y, method, permutations, seed)
% Pearson or Spearman correlation with optional unrestricted permutations.
% Use a uint64 seed for the full ABI range. Floating seeds must be safe integers.
if nargin < 3
    method = 'pearson';
end
if nargin < 4
    permutations = 0;
end
if nargin < 5
    seed = uint64(0);
end
if ~isnumeric(x) || ~isnumeric(y) || ~ischar(method) || size(method, 1) ~= 1 ...
        || ~(strcmp(method, 'pearson') || strcmp(method, 'spearman')) ...
        || ~isnumeric(permutations) || ~isreal(permutations) || ~isscalar(permutations) ...
        || ~(permutations >= 0 && permutations <= 1000000 && fix(permutations) == permutations)
    error('n4m:diagnostic_statistics', 'Expected paired vectors, pearson or spearman and an integral permutation count');
end
if ~isnumeric(seed) || ~isreal(seed) || ~isscalar(seed) || issparse(seed) || seed < 0 ...
        || (isfloat(seed) && ~(seed <= flintmax(class(seed)) - 1 && fix(seed) == seed))
    error('n4m:diagnostic_statistics', 'Expected a uint64 seed or an exact nonnegative number');
end
values = n4m.n4m_diagnostic_statistics_mex('corr', double(x), double(y), ...
    int32(strcmp(method, 'spearman')), int32(permutations), uint64(seed));
names = {'coefficient', 'distinct_x', 'distinct_y', 'log10_permutation_bound', ...
    'p_value', 'exceedances', 'permutations_executed'};
result = cell2struct(num2cell(values), names, 2);
end
