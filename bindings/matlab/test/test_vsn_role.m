function test_vsn_role()
% Exercise VSN through the native generic pipeline with recorded draws.
X = [0 1 2 3 4; 1 3 5 7 30; 2 5 8 42 61];
query = [1 3 5 7 9; 1 5 8 12 31];
params = struct('n_pairs', 2, 'n_iterations', 2, 'tolerance', 0.125);
steps = {struct('method_id', 'preprocessing.scatter.vsn', 'params', params), ...
    struct('method_id', 'models.regularized.ridge', 'params', struct('alpha', 1))};
model = n4m.RolePipeline(steps);
aux = struct('draws', {{[1 0], [0 1], [0 4], [2 0], [0 1], [0 4]}});
model.fit(X, [1; 2; 3], aux);
diagnostics = model.stepFitResult(0);
assert(isequal(diagnostics.raw_weights, [1 1 1 0.5 0]));
result = model.transform(query);
assert(max(abs(result(1,:) - [-18 -4 10 24 38] / sqrt(146))) < 1e-12);
assert(isequal(result, [model.transform(query(1,:)); model.transform(query(2,:))]));
replayed = n4m.RolePipeline(steps);
replayed.importStates(model.exportStates());
assert(isequal(replayed.transform(query), result));
replayed.close();
model.close();
end
