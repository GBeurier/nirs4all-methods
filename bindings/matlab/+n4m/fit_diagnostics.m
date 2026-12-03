function [result, predicted] = fit_diagnostics(method_id, X, Y, params, aux, query)
% FIT_DIAGNOSTICS Fit a native estimator and return its named diagnostics.
% X and Y are aligned input and response matrices. Use [] for an optional Y.
% The native manifest defines params. Aux has the same fields as RolePipeline.fit.
% Diagnostics retain native zero-based IDs and internal scores. A method
% without diagnostics returns an empty struct. Supply query to request a
% second output with predictions from the same fitted regressor.
if nargin < 3
    Y = [];
end
if nargin < 4
    params = struct();
end
if nargin < 5
    aux = struct();
end
if nargin >= 6
    [result, predicted] = n4m.n4m_procedure_mex(method_id, X, params, Y, 'fit_diagnostics', aux, query);
elseif nargout < 2
    result = n4m.n4m_procedure_mex(method_id, X, params, Y, 'fit_diagnostics', aux);
else
    error('n4m:fit_diagnostics', 'A query matrix is required for predictions');
end
end
