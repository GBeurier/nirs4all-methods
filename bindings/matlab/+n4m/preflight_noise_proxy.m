function result = preflight_noise_proxy(x, window_length, polyorder, valid_mask)
% Savitzky-Golay residual noise proxy, excluding edges and masked windows.
if nargin < 4, valid_mask = []; end
if ~isnumeric(x) || ~isnumeric(window_length) || ~isnumeric(polyorder)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix and smoothing options');
end
result = n4m.n4m_diagnostic_statistics_mex('pf_noi', double(x), ...
    n4m.internal.preflight_mask(valid_mask, x), double(window_length), double(polyorder));
end
