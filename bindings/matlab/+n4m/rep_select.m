function res = rep_select(X, Y, n_components, ratio, vip_threshold, n_repeats, seed)
% n4m.rep_select  Repeated backward variable elimination PLS (REP-PLS).
%
%   res = n4m.rep_select(X, Y, n_components, ratio, vip_threshold, n_repeats, seed)
%
% Defaults: ratio 0.75, vip_threshold 1, n_repeats 3, seed 0.
% res.selected_indices is 1-based.
if nargin < 4 || isempty(ratio),         ratio = 0.75;       end
if nargin < 5 || isempty(vip_threshold), vip_threshold = 1;  end
if nargin < 6 || isempty(n_repeats),     n_repeats = 3;      end
if nargin < 7 || isempty(seed),          seed = 0;           end
params = struct("ratio",         double(ratio), ...
                "vip_threshold", double(vip_threshold), ...
                "n_repeats",     int32(n_repeats), ...
                "seed",          uint64(seed));
res = n4m.n4m_method_fit_mex("rep_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
