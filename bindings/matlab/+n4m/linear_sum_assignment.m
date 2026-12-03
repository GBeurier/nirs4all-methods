function result = linear_sum_assignment(cost, maximize)
% Solve a rectangular assignment and return one-based row and column indices.
% Positive infinity forbids a pair for minimization, negative for maximization.
if nargin < 2
    maximize = false;
end
if ~isnumeric(cost)
    error('n4m:diagnostic_statistics', 'Expected a numeric cost matrix');
end
result = n4m.n4m_diagnostic_statistics_mex('assign', double(cost), maximize);
end
