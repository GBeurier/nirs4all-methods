function result = linear_shap(x, coefficients, reference, intercept, feature_group, n_groups)
% Compute exact interventional SHAP for an affine model.
% Coefficients are features by outputs. Group codes are zero-based.
if nargin < 4
    intercept = [];
end
if nargin < 5
    feature_group = [];
end
if ~isnumeric(x) || ~isnumeric(coefficients) || ~isnumeric(reference) || ~isnumeric(intercept)
    error('n4m:diagnostic_statistics', 'Expected numeric inputs for linear SHAP');
end
feature_group = n4m.internal.diagnostic_labels(feature_group);
if nargin < 6
    if isempty(feature_group)
        n_groups = size(x, 2);
    else
        n_groups = double(max(feature_group)) + 1;
    end
end
result = n4m.n4m_diagnostic_statistics_mex('linshap', double(x), double(coefficients), ...
    double(reference), double(intercept), feature_group, double(n_groups));
result.attributions = permute(result.attributions, [3, 2, 1]);
result.expected = result.expected.';
result.predictions = result.predictions.';
end
