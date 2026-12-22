classdef EcrRegression < n4m.MethodResultRegression
% n4m.EcrRegression  Elastic Component Regression (Liu 2009).
    properties (SetAccess = private)
        Alpha
    end
    methods
        function obj = EcrRegression(X, y, n_components, alpha)
            if nargin < 4 || isempty(alpha), alpha = []; end
            if isvector(y), y = y(:); end
            res = n4m.ecr(X, y, n_components, alpha);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.Alpha = double(res.params.alpha);
            obj.Method = "ecr";
            obj.Extra = struct("alpha", obj.Alpha);
        end
    end
end
