function res = t2_select(X, Y, n_components, alpha_thresholds, ratio, seed)
% n4m.t2_select  Hotelling T2-based selection (R plsVarSel T2_pls).
%
%   res = n4m.t2_select(X, Y, n_components, alpha_thresholds, ratio, seed)
%
% Defaults: n_components 10, alpha_thresholds [0.2 0.15 0.1 0.05 0.01],
% ratio 0.75 (calibration fraction of a random split), seed 0.
% res.selected_indices is 1-based.
if nargin < 3 || isempty(n_components),     n_components = 10; end
if nargin < 4 || isempty(alpha_thresholds), alpha_thresholds = [0.2 0.15 0.1 0.05 0.01]; end
if nargin < 5 || isempty(ratio),            ratio = 0.75;      end
if nargin < 6 || isempty(seed),             seed = 0;          end
params = struct("alpha_thresholds", double(alpha_thresholds(:)), ...
                "ratio", double(ratio), "seed", uint64(seed));
res = n4m.n4m_method_fit_mex("t2_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
