classdef O2plsRegression < n4m.MethodResultRegression
% n4m.O2plsRegression  O2-PLS (bi-directional OPLS).
    properties (SetAccess = private)
        NPredictive
        NXOrthogonal
        NYOrthogonal
    end
    methods
        function obj = O2plsRegression(X, y, n_predictive, n_x_orthogonal, n_y_orthogonal)
            if nargin < 4 || isempty(n_x_orthogonal), n_x_orthogonal = []; end
            if nargin < 5 || isempty(n_y_orthogonal), n_y_orthogonal = []; end
            if isvector(y), y = y(:); end
            res = n4m.o2pls(X, y, n_predictive, n_x_orthogonal, n_y_orthogonal);
            obj = obj.absorb_result(res, n_predictive, size(X, 2));
            obj.NPredictive = int32(n_predictive);
            obj.NXOrthogonal = int32(res.params.n_x_orthogonal);
            obj.NYOrthogonal = int32(res.params.n_y_orthogonal);
            obj.Method = "o2pls";
            obj.Extra = struct("n_predictive", obj.NPredictive, ...
                                "n_x_orthogonal", obj.NXOrthogonal, ...
                                "n_y_orthogonal", obj.NYOrthogonal);
        end
    end
end
