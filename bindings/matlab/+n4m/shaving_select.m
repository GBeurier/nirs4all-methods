function res = shaving_select(X, Y, n_components, method, prop, min_left, comp_type, ...
                             n_segments, seed)
% n4m.shaving_select  Repeated shaving of variables (R plsVarSel shaving).
%
%   res = n4m.shaving_select(X, Y, n_components, method, prop, min_left, ...
%                            comp_type, n_segments, seed)
%
% method: 0 SR, 1 VIP, 3 LW, 4 RC (2, sMC, is refused); comp_type: 0 CV,
% 1 max. Defaults: n_components 10, method 0, prop 0.2, min_left 2,
% comp_type 0, n_segments 10 (random CV segments), seed 0.
% res.selected_indices is 1-based.
if nargin < 3 || isempty(n_components), n_components = 10; end
if nargin < 4 || isempty(method),       method = 0;        end
if nargin < 5 || isempty(prop),         prop = 0.2;        end
if nargin < 6 || isempty(min_left),     min_left = 2;      end
if nargin < 7 || isempty(comp_type),    comp_type = 0;     end
if nargin < 8 || isempty(n_segments),   n_segments = 10;   end
if nargin < 9 || isempty(seed),         seed = 0;          end
params = struct("method", int32(method), "prop", double(prop), ...
                "min_left", double(min_left), "comp_type", int32(comp_type), ...
                "n_segments", int32(n_segments), "seed", uint64(seed));
res = n4m.n4m_method_fit_mex("shaving_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
