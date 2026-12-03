function result = regression_scores(actual, forecast)
% Return RMSE, MAE and R-squared as a significand times two to an exponent.
if ~isnumeric(actual) || ~isnumeric(forecast)
    error('n4m:diagnostic_statistics', 'Expected paired numeric vectors');
end
values = n4m.n4m_diagnostic_statistics_mex('scores', double(actual), double(forecast));
result = cell2struct(num2cell(values), {'rmse', 'mae', 'r2_significand', 'r2_exponent'}, 2);
end
