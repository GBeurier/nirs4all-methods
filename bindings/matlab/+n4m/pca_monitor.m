function result = pca_monitor(reference, monitored, max_components, n_folds, alpha)
% Compare held-out rows against the calibration PCA's out-of-fold T-squared and Q limits.
% Counts in each vector are ordered T-squared, Q, then either.
if nargin < 5
    alpha = 0.05;
end
if ~isnumeric(reference) || ~isnumeric(monitored) || ~isnumeric(max_components) ...
        || ~isnumeric(n_folds) || ~isnumeric(alpha)
    error('n4m:diagnostic_statistics', 'Expected numeric matrices, component and fold counts and an alpha level');
end
result = n4m.n4m_diagnostic_statistics_mex('pcamon', double(reference), double(monitored), ...
    double(max_components), double(n_folds), double(alpha));
names = {'t2_limit', 'q_limit', 'reference_variance', 'monitored_variance', 'centroid_distance', ...
    'centroid_in_subspace', 'centroid_residual', 'centroid_t2', 'retained_fraction', 'tolerance', ...
    'condition_number', 'q_tolerance_scale', 'eigenvalue_resolution'};
result.summary = cell2struct(num2cell(result.summary), names, 2);
end
