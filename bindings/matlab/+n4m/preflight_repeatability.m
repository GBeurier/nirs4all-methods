function result = preflight_repeatability(x, groups, valid_mask)
% Pooled within-group SD and balanced ICC(1,1) by feature.
if nargin < 3, valid_mask = []; end
if ~isnumeric(x)
    error('n4m:diagnostic_statistics', 'Expected a numeric observation matrix');
end
result = n4m.n4m_diagnostic_statistics_mex('pf_rep', double(x), ...
    n4m.internal.diagnostic_labels(groups), n4m.internal.preflight_mask(valid_mask, x));
end
