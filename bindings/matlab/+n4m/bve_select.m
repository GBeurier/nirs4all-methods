function res = bve_select(X, Y, n_components, ratio, vip_threshold, seed)
% n4m.bve_select  Backward variable elimination PLS (BVE-PLS).
%
%   res = n4m.bve_select(X, Y, n_components, ratio, vip_threshold, seed)
%
% Defaults: ratio 0.75 (calibration fraction), vip_threshold 1, seed 0.
% res.selected_indices is 1-based.
if nargin < 4 || isempty(ratio),         ratio = 0.75;       end
if nargin < 5 || isempty(vip_threshold), vip_threshold = 1;  end
if nargin < 6 || isempty(seed),          seed = 0;           end
params = struct("ratio", double(ratio), "vip_threshold", double(vip_threshold), ...
                "seed", uint64(seed));
res = n4m.n4m_method_fit_mex("bve_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
