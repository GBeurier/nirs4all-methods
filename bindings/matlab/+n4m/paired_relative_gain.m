function result = paired_relative_gain(baseline, candidate, present, variances)
% Summarize (baseline - candidate) / baseline for present positive losses.
% Optional variances are sampling variances of relative effects and include
% paired covariance. Random-effects inference requires independent studies.
if nargin < 4
    variances = [];
end
if ~isnumeric(baseline) || ~isvector(baseline) || ~isnumeric(candidate) || ~isvector(candidate) ...
    || ~(islogical(present) || isnumeric(present)) || ~isvector(present) ...
    || (~isempty(variances) && (~isnumeric(variances) || ~isvector(variances)))
    error('n4m:relative_gain', 'Expected loss, presence and optional variance vectors');
end
values = n4m.n4m_relative_gain_mex(double(baseline), double(candidate), ...
    double(present), double(variances));
keys = {'n', 'mean_gain', 'sample_sd', 'pooled_gain', 'standard_error', ...
    'tau_squared', 'q', 'i_squared'};
result = cell2struct(num2cell(values), keys, 2);
end
