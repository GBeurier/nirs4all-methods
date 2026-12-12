function res = group_sparse_pls(X, Y, n_components, group_assignment, keep_groups)
% n4m.group_sparse_pls  Group PLS (gPLS) with a count of retained groups per
% component. A scalar count applies to all components. Zero retains all groups.
if nargin < 5 || isempty(keep_groups), keep_groups = 0; end
params = struct("group_assignment", double(group_assignment(:)), ...
                "keep_groups", double(keep_groups(:)));
res = n4m.n4m_method_fit_mex("group_sparse_pls", double(X), double(Y), ...
                                  int32(n_components), params);
end
