function result = permanova(x, groups, strata, conditions, permutations, seed)
% Test a categorical term in Euclidean coordinates with optional permutations.
% Supply either stratum codes or an observation-by-factor condition matrix.
% Multiply sums of squares by 2^result.ss_exponent for their original units.
if nargin < 3
    strata = [];
end
if nargin < 4
    conditions = [];
end
if nargin < 5
    permutations = 0;
end
if nargin < 6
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
if ~isempty(conditions) || size(conditions, 1) > 0
    if ~isempty(strata) || ~ismatrix(conditions) || size(conditions, 1) ~= size(x, 1) ...
            || size(conditions, 2) > intmax('int32')
        error('n4m:diagnostic_statistics', 'Supply either strata or a condition matrix with one row per observation');
    end
    adjustment = n4m.internal.diagnostic_labels(conditions.');
    adjustment = adjustment(:);
    factors = size(conditions, 2);
    dimensions = {'reduced_rank'};
else
    adjustment = n4m.internal.diagnostic_labels(strata);
    factors = -1;
    dimensions = {'n_term_levels', 'n_strata'};
end
values = n4m.n4m_diagnostic_statistics_mex('manova', double(x), ...
    n4m.internal.diagnostic_labels(groups), adjustment, int32(factors), int32(permutations), uint64(seed));
names = [{'ss_total', 'ss_covariates', 'ss_term', 'ss_residual', 'r_squared', ...
     'partial_r_squared', 'pseudo_f', 'df_term', 'df_residual'}, dimensions, ...
    {'log10_permutation_bound', 'p_value', 'resolution_ratio', 'numerically_unresolved', ...
     'exceedances', 'permutations_executed', 'ss_exponent'}];
result = cell2struct(num2cell(values), names, 2);
if ~isnan(result.numerically_unresolved)
    result.numerically_unresolved = logical(result.numerically_unresolved);
end
end
