function res = cppls(X, Y, n_components, gamma)
% n4m.cppls  Canonical Powered PLS (Indahl 2005).
%
%   res = n4m.cppls(X, Y, K, gamma)
%
% gamma ∈ [0, 1] (default 0.5). 0 → largest standard deviation only,
% 0.5 → covariance (PLS), 1 → largest correlation only.
if nargin < 4 || isempty(gamma), gamma = 0.5; end
params = struct("gamma", double(gamma));
res = n4m.n4m_method_fit_mex("cppls", double(X), double(Y), ...
                                  int32(n_components), params);
end
