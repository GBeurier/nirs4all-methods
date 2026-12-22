classdef RobustPlsRegression < n4m.MethodResultRegression
% n4m.RobustPlsRegression  Partial robust M-regression with median centring and no scaling.
    properties (SetAccess = private)
        HuberK
        MaxIrlsIter
    end
    methods
        function obj = RobustPlsRegression(X, y, n_components, huber_k, max_irls_iter)
            if nargin < 4 || isempty(huber_k),        huber_k = [];       end
            if nargin < 5 || isempty(max_irls_iter),  max_irls_iter = [];    end
            if isvector(y), y = y(:); end
            res = n4m.robust_pls(X, y, n_components, huber_k, max_irls_iter);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.HuberK = double(res.params.huber_k);
            obj.MaxIrlsIter = int32(res.params.max_irls_iter);
            obj.Method = "robust_pls";
            obj.Extra = struct("huber_k", obj.HuberK, ...
                                "max_irls_iter", obj.MaxIrlsIter);
        end
    end
end
