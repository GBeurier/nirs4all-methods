classdef CpplsRegression < n4m.MethodResultRegression
% n4m.CpplsRegression — Canonical Powered PLS (Indahl 2005).
    properties (SetAccess = private)
        Gamma
    end
    methods
        function obj = CpplsRegression(X, y, n_components, gamma)
            if nargin < 4 || isempty(gamma), gamma = []; end
            if isvector(y), y = y(:); end
            res = n4m.cppls(X, y, n_components, gamma);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.Gamma  = double(res.params.gamma);
            obj.Method = "cppls";
            obj.Extra  = struct("gamma", obj.Gamma);
        end
    end
end
