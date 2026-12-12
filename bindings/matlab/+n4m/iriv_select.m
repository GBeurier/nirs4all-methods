function res = iriv_select(X, Y, n_components, n_folds, pretreatment, seed)
% n4m.iriv_select  IRIV, Iteratively Retaining Informative Variables (libPLS iriv).
%
%   res = n4m.iriv_select(X, Y, n_components, n_folds, pretreatment, seed)
%
% n_components is A_max (the number used is the plscv RMSECV minimum).
% pretreatment 0 center / 1 autoscaling. Defaults: n_components 10,
% n_folds 5, pretreatment 0, seed 0. res.selected_indices is 1-based.
if nargin < 3 || isempty(n_components), n_components = 10; end
if nargin < 4 || isempty(n_folds),      n_folds = 5;       end
if nargin < 5 || isempty(pretreatment), pretreatment = 0;  end
if nargin < 6 || isempty(seed),         seed = 0;          end
params = struct("n_folds",      int32(n_folds), ...
                "pretreatment", int32(pretreatment), ...
                "seed",         uint64(seed));
res = n4m.n4m_method_fit_mex("iriv_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
