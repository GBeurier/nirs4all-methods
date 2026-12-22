classdef BoostingPlsRegression < n4m.MethodResultRegression
    properties (SetAccess = private)
        NEstimators
        LearningRate
    end
    methods
        function obj = BoostingPlsRegression(X, y, n_components, n_estimators, learning_rate)
            if nargin < 4 || isempty(n_estimators),  n_estimators = [];  end
            if nargin < 5 || isempty(learning_rate), learning_rate = []; end
            if isvector(y), y = y(:); end
            res = n4m.boosting_pls(X, y, n_components, n_estimators, learning_rate);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.NEstimators = int32(res.params.n_estimators);
            obj.LearningRate = double(res.params.learning_rate);
            obj.Method = "boosting_pls";
            obj.Extra = struct("n_estimators", obj.NEstimators, ...
                                "learning_rate", obj.LearningRate);
        end
    end
end
