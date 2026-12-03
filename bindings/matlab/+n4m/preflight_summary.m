function result = preflight_summary(values, valid_mask)
% Count, min, max, mean, sample SD and type-7 quartiles Q1, median and Q3.
if nargin < 2
    valid_mask = false(0, 0);
end
if ~isnumeric(values) || ~islogical(valid_mask)
    error('n4m:diagnostic_statistics', 'Expected numeric values and an optional logical mask');
end
result = n4m.n4m_diagnostic_statistics_mex('pf_sum', double(values), valid_mask);
end
