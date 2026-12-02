function result = fit_diagnostics(method_id, X, Y, params)
% FIT_DIAGNOSTICS Fit a native estimator and return its named diagnostics.
% X and Y are aligned input and response matrices. Use [] for an optional Y.
% The native manifest defines params. Diagnostics retain native zero-based IDs
% and internal scores. A method without diagnostics returns an empty struct.
if nargin < 3
    Y = [];
end
if nargin < 4
    params = struct();
end
result = n4m.n4m_procedure_mex(method_id, X, params, Y, true);
end
