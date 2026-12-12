function res = spa_select(X, Y, m_min, m_max, autoscaling, elimination)
% n4m.spa_select  Successive Projections Algorithm (Araujo et al. 2001).
%
%   res = n4m.spa_select(X, Y)
%   res = n4m.spa_select(X, Y, m_min, m_max, autoscaling, elimination)
%
% The algorithm of the authors' spa.m with the variable elimination of
% Galvao et al. 2008; leave-one-out cross-validation scores the chains.
% m_max = 0 selects min(N - 2, K). Defaults: m_min 1, m_max 0,
% autoscaling false, elimination true.
%
% Output struct fields:
%   selected_indices : 1-based selected feature indices (ascending).
%   phase2_indices   : 1-based chain prefix before the elimination.
%   press_scree      : PRESS of the most relevant 1..m variables.
%   press_critical   : F-test PRESS bound of the elimination.
%   n_selected       : number of selected variables.
if nargin < 3 || isempty(m_min),       m_min = 1;            end
if nargin < 4 || isempty(m_max),       m_max = 0;            end
if nargin < 5 || isempty(autoscaling), autoscaling = false;  end
if nargin < 6 || isempty(elimination), elimination = true;   end
params = struct("m_min", int32(m_min), "m_max", int32(m_max), ...
                "autoscaling", int32(logical(autoscaling)), ...
                "elimination", int32(logical(elimination)));
res = n4m.n4m_method_fit_mex("spa_select", double(X), double(Y), int32(1), params);
% The MEX dispatcher converts *_indices fields to 1-based MATLAB
% indices on the way out; no further adjustment needed here.
end
