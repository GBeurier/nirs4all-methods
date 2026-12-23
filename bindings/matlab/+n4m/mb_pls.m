function res = mb_pls(X, Y, n_components, block_sizes, scale_y)
% n4m.mb_pls  Multi-block PLS (block-weighted NIPALS).
%
%   res = n4m.mb_pls(X, Y, K, block_sizes)
%   res = n4m.mb_pls(X, Y, K, block_sizes, scale_y)
%
% block_sizes : integer vector summing to size(X, 2).
% scale_y     : true divides every response by its sample standard deviation
%               for the fit, so that all responses weigh the same (default
%               false). Predictions and coefficients keep the units of Y.
%
% The returned struct exposes `block_weights` per block plus the
% per-block intercept-folded coefficients (predict via
% `X @ coef + intercept`, no centering).
if nargin < 4
    error("n4m:nargin", "block_sizes is required");
end
if nargin < 5, scale_y = false; end
params = struct("block_sizes", int32(block_sizes(:)), "scale_y", double(scale_y));
res = n4m.n4m_method_fit_mex("mb_pls", double(X), double(Y), ...
                                  int32(n_components), params);
end
