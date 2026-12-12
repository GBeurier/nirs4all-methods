classdef ContinuumRegression < n4m.MethodResultRegression
% n4m.ContinuumRegression  Continuum regression (alpha ∈ [0, 1)).
    properties (SetAccess = private)
        Alpha = 0.5
    end
    methods
        function obj = ContinuumRegression(X, y, n_components, alpha)
            if nargin < 4 || isempty(alpha), alpha = 0.5; end
            if isvector(y), y = y(:); end
            res = n4m.continuum_regression(X, y, n_components, alpha);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.Alpha = double(alpha);
            obj.Method = "continuum_regression";
            obj.Extra = struct("alpha", obj.Alpha);
        end
    end
end
