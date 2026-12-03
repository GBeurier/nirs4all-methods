function result = normalize_loss(values, baselines)
% Compute paired ratios of finite nonnegative losses to finite positive baselines.
if ~isnumeric(values) || ~isnumeric(baselines)
    error('n4m:diagnostic_statistics', 'Expected paired numeric loss vectors');
end
result = n4m.n4m_diagnostic_statistics_mex('loss', double(values), double(baselines));
end
