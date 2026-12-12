function res = vip_spa_select(X, Y, n_components, vip_threshold, m_min, m_max, ...
                              autoscaling, elimination)
% n4m.vip_spa_select  VIP filter (Wold et al. 2001), then n4m.spa_select on
% the columns with VIP above vip_threshold (default 1).
if nargin < 4 || isempty(vip_threshold), vip_threshold = 1;    end
if nargin < 5 || isempty(m_min),         m_min = 1;            end
if nargin < 6 || isempty(m_max),         m_max = 0;            end
if nargin < 7 || isempty(autoscaling),   autoscaling = false;  end
if nargin < 8 || isempty(elimination),   elimination = true;   end
params = struct("vip_threshold", double(vip_threshold), "m_min", int32(m_min), ...
                "m_max", int32(m_max), "autoscaling", int32(logical(autoscaling)), ...
                "elimination", int32(logical(elimination)));
res = n4m.n4m_method_fit_mex("vip_spa_select", double(X), double(Y), ...
                                  int32(n_components), params);
end
