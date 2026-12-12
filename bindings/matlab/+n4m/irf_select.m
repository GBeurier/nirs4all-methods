function res = irf_select(X, Y, n_components, pretreatment, n_iterations, window_size, ...
                            initial_intervals, seed)
% n4m.irf_select  Interval Random Frog (libPLS irf).
%
%   res = n4m.irf_select(X, Y, n_components, pretreatment, n_iterations, ...
%                        window_size, initial_intervals, seed)
%
% pretreatment 0 center / 1 autoscaling. Defaults: n_components 10,
% pretreatment 0, n_iterations 1000, window_size 10, initial_intervals 20,
% seed 0. The selection is the union of the leading ranked windows with
% the lowest RMSECV (1-based selected_indices).
if nargin < 3 || isempty(n_components),      n_components = 10;       end
if nargin < 4 || isempty(pretreatment),      pretreatment = 0;        end
if nargin < 5 || isempty(n_iterations),      n_iterations = 1000;     end
if nargin < 6 || isempty(window_size),       window_size = 10;        end
if nargin < 7 || isempty(initial_intervals), initial_intervals = 20;  end
if nargin < 8 || isempty(seed),              seed = 0;                end
params = struct("pretreatment",      int32(pretreatment), ...
                "n_iterations",      int32(n_iterations), ...
                "window_size",       int32(window_size), ...
                "initial_intervals", int32(initial_intervals), ...
                "seed",              uint64(seed));
res = n4m.n4m_method_fit_mex("irf_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
