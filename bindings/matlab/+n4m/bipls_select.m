function res = bipls_select(X, Y, n_components, n_intervals, min_intervals)
% biPLS (Leardi & Norgaard 2004, iToolbox bipls): n_components is the largest
% number of components, n_intervals the number of equidistant intervals and
% min_intervals the intervals left at the end of the elimination path.
if nargin < 4 || isempty(n_intervals),   n_intervals = 10;  end
if nargin < 5 || isempty(min_intervals), min_intervals = 1; end
params = struct("n_intervals",   int32(n_intervals), ...
                "min_intervals", int32(min_intervals));
res = n4m.n4m_method_fit_mex("bipls_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
