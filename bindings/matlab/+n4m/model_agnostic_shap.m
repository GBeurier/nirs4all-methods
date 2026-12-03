function result = model_agnostic_shap(x, background, predict_batch, options)
% Compute group-game SHAP with a host batch prediction function.
% Options are method, baseline, feature_group (zero-based), n_outputs,
% n_permutations, n_coalitions, max_batch_rows and seed.
% The predictor receives rows-by-features and returns rows-by-outputs.
if nargin < 4
    options = struct();
end
if ~isa(predict_batch, 'function_handle')
    error('n4m:shap', 'Expected a batch predictor function handle');
end
if ~isstruct(options) || ~isscalar(options)
    error('n4m:shap', 'Expected a scalar options structure');
end
defaults = struct('method', 'permutation_shap', 'baseline', 'background', ...
    'feature_group', [], 'n_outputs', 1, 'n_permutations', 10, 'n_coalitions', 0, ...
    'max_batch_rows', 4096, 'seed', 0);
fields = fieldnames(options);
for i = 1:numel(fields)
    field = fields{i};
    if ~isfield(defaults, field)
        error('n4m:shap', 'Unknown SHAP option %s', field);
    end
    defaults.(field) = options.(field);
end
x = real_matrix(x);
if isempty(background) && isequal(size(background), [0, 0])
    background = zeros(0, size(x, 2));
end
background = real_matrix(background);
methods = {'exact_shap', 'permutation_shap', 'kernel_shap'};
baselines = {'background', 'mean', 'interpolate'};
method = find(strcmp(defaults.method, methods));
baseline = find(strcmp(defaults.baseline, baselines));
if ~isscalar(method) || ~isscalar(baseline)
    error('n4m:shap', 'Unknown SHAP method or baseline');
end
groups = n4m.internal.diagnostic_labels(defaults.feature_group);
values = {defaults.n_outputs, defaults.n_permutations, defaults.n_coalitions, ...
    defaults.max_batch_rows, defaults.seed};
for i = 1:numel(values)
    values{i} = full_scalar(values{i});
end
args = [method - 1, baseline - 1, values{:}];
[result, failure] = n4m.n4m_model_agnostic_shap_mex(x, background, groups, args, @guarded_predict);
if ~isempty(failure)
    rethrow(failure);
end
result.attributions = permute(result.attributions, [3, 2, 1]);
result.expected = result.expected.';
result.predictions = result.predictions.';
if ~isempty(result.std_error)
    result.std_error = permute(result.std_error, [3, 2, 1]);
end

    function [prediction, failure] = guarded_predict(batch)
        failure = [];
        try
            prediction = real_matrix(predict_batch(batch));
        catch failure
            prediction = [];
        end
    end
end

function value = real_matrix(value)
if ~isnumeric(value) || ~isreal(value) || issparse(value) || ~ismatrix(value)
    error('n4m:shap', 'Expected a full real numeric matrix');
end
value = double(value);
end

function value = full_scalar(value)
value = real_matrix(value);
if ~isscalar(value)
    error('n4m:shap', 'Expected a numeric scalar option');
end
end
