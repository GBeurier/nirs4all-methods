function result = output_columns(method_id, nColumns, params)
% OUTPUT_COLUMNS Columns of X after a step with this method, before any fit.
% result = n4m.output_columns(method_id, nColumns, params)
% nColumns is the number of columns of the X that the step receives; params is
% one optional scalar struct. result.form is 'exact', 'at_most' (the data
% decide) or 'unknown'; result.columns is an int64, or [] when unknown. A number
% of columns on which the fit would fail for the same reason, such as too many
% PLS components, is an error.
if nargin < 3
    params = struct();
end
result = n4m.n4m_role_pipeline_mex('output_columns', method_id, nColumns, params);
end
