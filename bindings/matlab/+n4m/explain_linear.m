function result = explain_linear(model, X, background, groups)
% Explain a fitted single-step or multi-step RolePipeline in raw feature space.
if nargin < 4
    groups = int64([]);
end
result = model.explainLinear(X, background, groups);
end
