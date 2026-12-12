function res = ipw_select(X, Y, n_components, n_iterations, threshold, scale, seed)
% n4m.ipw_select  Iterative predictor weighting PLS (IPW-PLS).
%
%   res = n4m.ipw_select(X, Y, n_components, n_iterations, threshold, scale, seed)
%
% Defaults: n_iterations 10, threshold 0.01, scale true (standardize X and
% y), seed 0. res.selected_indices is 1-based.
if nargin < 4 || isempty(n_iterations), n_iterations = 10;  end
if nargin < 5 || isempty(threshold),    threshold = 0.01;   end
if nargin < 6 || isempty(scale),        scale = true;       end
if nargin < 7 || isempty(seed),         seed = 0;           end
params = struct("n_iterations", int32(n_iterations), "threshold", double(threshold), ...
                "scale", int32(logical(scale)), "seed", uint64(seed));
res = n4m.n4m_method_fit_mex("ipw_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
