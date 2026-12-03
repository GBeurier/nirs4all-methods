function result = mixed_effects(x, y, groups, options)
% Gaussian random intercepts with explicit fixed design and conditional plug-in SE.
% Each group column uses exact nonnegative int64 codes; nested codes encode their parent.
if nargin < 4, options = struct(); end
if ~isnumeric(x) || ~isnumeric(y) || ~isstruct(options) || ~isscalar(options)
    error('n4m:diagnostic_statistics', 'Expected numeric design and response and a scalar options structure');
end
names = {'reml', 'max_evaluations', 'tolerance', 'rank_tolerance', 'boundary_tolerance'};
if any(~ismember(fieldnames(options), names))
    error('n4m:diagnostic_statistics', 'Unknown mixed-effects option');
end
values = NaN(1, numel(names));
for i = 1:numel(names)
    field = names{i};
    if isfield(options, field)
        value = options.(field);
        if (~isnumeric(value) && ~islogical(value)) || ~isreal(value) || ~isscalar(value) || ~isfinite(value)
            error('n4m:diagnostic_statistics', 'Mixed-effects options must be real finite scalars');
        end
        values(i) = double(value);
    end
end
result = n4m.n4m_diagnostic_statistics_mex('mixed', double(x), double(y), ...
    n4m.internal.diagnostic_labels(groups), values);
if isempty(result)
    result = struct('state', 'unavailable', 'reason', 'mixed_effects_backend_not_compiled');
    return;
end
result.covariance = result.covariance.';
names = {'fit_state', 'reason', 'converged', 'singular', 'boundary', 'optimizer_status', ...
    'observations', 'fixed_effects', 'group_terms', 'design_rank', 'total_group_levels', ...
    'evaluations', 'objective', 'log_likelihood', 'residual_df', 'condition_number'};
result.diagnostics = cell2struct(num2cell(result.diagnostics), names, 2);
result.state = 'ready';
if result.diagnostics.fit_state > 1, result.state = 'unavailable'; end
result.uncertainty_kind = 'conditional_plugin_standard_error';
end
