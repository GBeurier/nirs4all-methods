function res = wvc_threshold_select(X, Y, n_components, normalize, threshold)
% n4m.wvc_threshold_select  Thresholded WVC-PLS (R plsVarSel WVC_pls with threshold).
%
%   res = n4m.wvc_threshold_select(X, Y, n_components, normalize, threshold)
%
% Loading weights whose WVC is below threshold are set to zero before
% deflation; variables with a nonzero weight are selected. Defaults:
% n_components 2, normalize 1, threshold 0.5. res.selected_indices is 1-based.
if nargin < 3 || isempty(n_components), n_components = 2; end
if nargin < 4 || isempty(normalize),    normalize = 1;    end
if nargin < 5 || isempty(threshold),    threshold = 0.5;  end
params = struct("normalize", int32(normalize), "threshold", double(threshold));
res = n4m.n4m_method_fit_mex("wvc_threshold_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
