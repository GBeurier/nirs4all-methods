function result = energy_distance(x, groups, n_groups, permutations, seed)
% Compare groups of rows using the energy V-statistic and optional permutations.
% Supply one zero-based group code per row and a uint64 seed for the full range.
if nargin < 4
    permutations = 0;
end
if nargin < 5
    seed = uint64(0);
end
if ~isnumeric(x) || ~isnumeric(n_groups) || ~isreal(n_groups) || ~isscalar(n_groups) ...
        || ~isnumeric(permutations) || ~isreal(permutations) || ~isscalar(permutations) ...
        || ~(permutations >= 0 && permutations <= 1000000 && fix(permutations) == permutations)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix, group count and integral permutation count');
end
if ~isnumeric(seed) || ~isreal(seed) || ~isscalar(seed) || issparse(seed) || seed < 0 ...
        || (isfloat(seed) && ~(seed <= flintmax(class(seed)) - 1 && fix(seed) == seed))
    error('n4m:diagnostic_statistics', 'Expected a uint64 seed or an exact nonnegative number');
end
result = n4m.n4m_diagnostic_statistics_mex('energy', double(x), ...
    n4m.internal.diagnostic_labels(groups), double(n_groups), int32(permutations), uint64(seed));
end
