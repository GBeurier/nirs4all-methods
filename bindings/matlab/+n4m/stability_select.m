function res = stability_select(X, Y, n_components, top_k, pretreatment, n_runs, ratio, seed)
% n4m.stability_select  MC-UVE (Cai et al. 2008; libPLS mcuvepls).
%
%   res = n4m.stability_select(X, Y, n_components, top_k, pretreatment, ...
%                              n_runs, ratio, seed)
%
% pretreatment 0 center / 1 autoscaling. Defaults: pretreatment 0,
% n_runs 1000, ratio 0.75, seed 0. The selection is the top_k variables of
% decreasing |mean / sd| of the regression coefficients (1-based).
if nargin < 5 || isempty(pretreatment), pretreatment = 0; end
if nargin < 6 || isempty(n_runs),       n_runs = 1000;    end
if nargin < 7 || isempty(ratio),        ratio = 0.75;     end
if nargin < 8 || isempty(seed),         seed = 0;         end
params = struct("pretreatment", int32(pretreatment), ...
                "n_runs",       int32(n_runs), ...
                "ratio",        double(ratio), ...
                "top_k",        int32(top_k), ...
                "seed",         uint64(seed));
res = n4m.n4m_method_fit_mex("stability_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
