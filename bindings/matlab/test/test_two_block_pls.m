function test_two_block_pls()
% Orthogonal columns with distinct norms give the first two coordinate axes.
X = [diag([3 2 1]); -diag([3 2 1])];
Y = X(:, 1:2);
query = [1 -2 4];
for id = {'models.pls.pls_canonical', 'models.pls.pls_svd'}
    params = struct('scale_x', false, 'scale_y', false);
    steps = {struct('method_id', id{1}, 'params', params)};
    model = n4m.RolePipeline(steps);
    model.fit(X, Y);
    replay = n4m.RolePipeline(steps);
    replay.importStates(model.exportStates());
    if strcmp(id{1}, 'models.pls.pls_canonical')
        result = model.predict(query);
        assert(isequal(replay.predict(query), result));
    else
        result = model.transform(query);
        assert(isequal(replay.transform(query), result));
    end
    assert(max(abs(result - [1 -2])) < 1e-12);
    replay.close();
    model.close();
end
disp('test_two_block_pls: OK');
end
