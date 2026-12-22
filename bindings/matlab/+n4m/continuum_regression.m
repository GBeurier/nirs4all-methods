function res = continuum_regression(X, Y, n_components, alpha)
% n4m.continuum_regression  Continuum regression (alpha=0 → OLS, alpha=0.5 → PLS).
if nargin < 4 || isempty(alpha), alpha = 0.5; end
params = struct("alpha", double(alpha));
res = n4m.n4m_method_fit_mex("continuum_regression", double(X), double(Y), ...
                                  int32(n_components), params);
end
