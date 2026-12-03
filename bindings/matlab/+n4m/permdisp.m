function result = permdisp(x, groups, permutations, seed)
% Compare centroid dispersions with ANOVA and optional residual permutations.
% Distances and group mean distances are scaled by 2^result.distance_exponent.
if nargin < 3
    permutations = 0;
end
if nargin < 4
    seed = uint64(0);
end
if ~isnumeric(x) || ~isnumeric(permutations) || ~isreal(permutations) || ~isscalar(permutations) ...
        || ~(permutations >= 0 && permutations <= 1000000 && fix(permutations) == permutations)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix and an integral permutation count');
end
if ~isnumeric(seed) || ~isreal(seed) || ~isscalar(seed) || issparse(seed) || seed < 0 ...
        || (isfloat(seed) && ~(seed <= flintmax(class(seed)) - 1 && fix(seed) == seed))
    error('n4m:diagnostic_statistics', 'Expected a uint64 seed or an exact nonnegative number');
end
result = n4m.n4m_diagnostic_statistics_mex('disp', double(x), ...
    n4m.internal.diagnostic_labels(groups), int32(permutations), uint64(seed));
end
