function result = fanova(x, y, feature_types, bounds, x_validation, y_validation, options)
% Fit surrogate fANOVA under independent uniform product domains.
% Feature type 0 is continuous, otherwise give the number of categories.
% The reported tree standard deviation describes dispersion, without confidence intervals.
if nargin < 5, x_validation = []; end
if nargin < 6, y_validation = []; end
if nargin < 7, options = struct(); end
if ~isnumeric(x) || ~isnumeric(y) || ~isnumeric(feature_types) || ~isnumeric(bounds) || ...
        ~isnumeric(x_validation) || ~isnumeric(y_validation) || ~isstruct(options) || ~isscalar(options)
    error('n4m:diagnostic_statistics', 'Expected numeric fANOVA inputs and a scalar options structure');
end
if ~isreal(feature_types) || ~isvector(feature_types) || issparse(feature_types) || ...
        any(~isfinite(feature_types) | feature_types < 0 | feature_types > 128 | fix(feature_types) ~= feature_types)
    error('n4m:diagnostic_statistics', 'Expected a feature-type vector with codes from 0 to 128');
end
names = {'num_trees', 'max_depth', 'min_samples_leaf', 'max_features', 'max_order', 'max_marginal_evaluations'};
if any(~ismember(fieldnames(options), [names {'seed'}]))
    error('n4m:diagnostic_statistics', 'Unknown fANOVA option');
end
selected = NaN(1, numel(names));
for i = 1:numel(names)
    field = names{i};
    if isfield(options, field)
        value = options.(field);
        if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ~isfinite(value) || ...
                ~(value >= 0 && value <= intmax('int32') && fix(value) == value)
            error('n4m:diagnostic_statistics', 'fANOVA option counts must be nonnegative integers');
        end
        selected(i) = double(value);
    end
end
seed = uint64([]);
if isfield(options, 'seed')
    seed = options.seed;
    if ~isnumeric(seed) || ~isreal(seed) || ~isscalar(seed) || issparse(seed) || seed < 0 || ...
            (isfloat(seed) && ~(seed <= flintmax(class(seed)) - 1 && fix(seed) == seed))
        error('n4m:diagnostic_statistics', 'Expected a uint64 seed or an exact nonnegative number');
    end
    seed = uint64(seed);
end
result = n4m.n4m_diagnostic_statistics_mex('fanova', double(x), double(y), ...
    uint32(feature_types), double(bounds), double(x_validation), double(y_validation), selected, seed);
if isempty(result)
    result = struct('state', 'unavailable', 'reason', 'fanova_backend_not_compiled');
    return;
end
result.main_effects = result.main_effects.';
result.pair_effects = permute(result.pair_effects, [3 2 1]);
names = {'fit_state', 'observations', 'features', 'trees', 'informative_trees', ...
    'marginal_evaluations', 'mean_tree_variance', 'remainder_fraction', ...
    'train_rmse', 'validation_rmse', 'validation_r2'};
result.diagnostics = cell2struct(num2cell(result.diagnostics), names, 2);
result.state = 'ready';
if result.diagnostics.fit_state ~= 0, result.state = 'unavailable'; end
result.domain_measure = 'uniform_product';
result.uncertainty_kind = 'tree_dispersion_not_confidence';
end
