function res = st_select(X, Y, n_components, shrink, n_segments, seed)
% n4m.st_select  Soft-threshold PLS (ST-PLS).
%
%   res = n4m.st_select(X, Y, n_components, shrink, n_segments, seed)
%
% shrink holds the shrinkage values in [0, 1) (default 0.1:0.1:0.9); the
% (components, shrinkage) pair of least n_segments-fold CV PRESS (default
% 10 segments) selects the variables. seed defaults to 0.
% res.selected_indices is 1-based.
if nargin < 4 || isempty(shrink),     shrink = 0.1:0.1:0.9; end
if nargin < 5 || isempty(n_segments), n_segments = 10;      end
if nargin < 6 || isempty(seed),       seed = 0;             end
params = struct("shrink",     double(shrink(:)), ...
                "n_segments", int32(n_segments), ...
                "seed",       uint64(seed));
res = n4m.n4m_method_fit_mex("st_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
