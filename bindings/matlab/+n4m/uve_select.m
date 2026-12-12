function res = uve_select(X, Y, n_components, noise_features, noise_scale, noise_seed)
% n4m.uve_select  Uninformative Variable Elimination (artificial-noise threshold).
%
%   res = n4m.uve_select(X, Y, n_components, noise_features, noise_scale, noise_seed)
%
% Defaults: noise_features size(X, 2), noise_scale 1e-10, noise_seed 0.
if nargin < 4 || isempty(noise_features), noise_features = size(X, 2); end
if nargin < 5 || isempty(noise_scale),    noise_scale = 1e-10;         end
if nargin < 6 || isempty(noise_seed),     noise_seed = 0;              end
params = struct("noise_features", int32(noise_features), ...
                "noise_scale",    double(noise_scale), ...
                "noise_seed",     uint64(noise_seed));
res = n4m.n4m_method_fit_mex("uve_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
