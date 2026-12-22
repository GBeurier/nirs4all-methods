classdef BaggingPlsRegression < n4m.MethodResultRegression
    properties (SetAccess = private)
        NEstimators
        Seed
    end
    methods
        function obj = BaggingPlsRegression(X, y, n_components, n_estimators, seed)
            if nargin < 4 || isempty(n_estimators), n_estimators = []; end
            if nargin < 5 || isempty(seed),         seed = [];          end
            if isvector(y), y = y(:); end
            res = n4m.bagging_pls(X, y, n_components, n_estimators, seed);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.NEstimators = int32(res.params.n_estimators);
            obj.Seed = uint64(res.params.seed);
            obj.Method = "bagging_pls";
            obj.Extra = struct("n_estimators", obj.NEstimators);
        end
    end
end
