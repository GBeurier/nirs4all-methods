function res = o2pls(X, Y, n_predictive, n_x_orthogonal, n_y_orthogonal)
% n4m.o2pls  O2-PLS (bi-directional OPLS, Trygg & Wold 2003).
if nargin < 4 || isempty(n_x_orthogonal), n_x_orthogonal = []; end
if nargin < 5 || isempty(n_y_orthogonal), n_y_orthogonal = []; end
params = struct("n_predictive",   int32(n_predictive), ...
                "n_x_orthogonal", int32(n_x_orthogonal), ...
                "n_y_orthogonal", int32(n_y_orthogonal));
res = n4m.n4m_method_fit_mex("o2pls", double(X), double(Y), ...
                                  int32(n_predictive), params);
end
