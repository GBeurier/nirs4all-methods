function test_genomic_roles()
X = [0 0 1; 0 1 NaN; 1 0 1; 1 1 0; 2 1 0; 2 2 2; 1 0 1; 0 2 0; 1 1 2; 2 2 2];
y = [1;2;5;1;4;6;3;0;2;5];
query = [0 2 NaN; 2 0 1];
ids = {'selection.genomic.marker_qc', 'selection.genomic.ld_prune', ...
       'models.genomic.gblup', 'models.genomic.rkhs'};
expected = [1.1275958495028804 1.8006643291939177; 4.672404150497119 3.817084745871445];
for i = 1:4
    steps = {struct('method_id', ids{i}, 'params', struct())};
    fit = n4m.RolePipeline(steps);
    replay = n4m.RolePipeline(steps);
    if i < 3
        aux = struct();
        if i == 2
            aux.feature_groups = ones(1, 5);
        end
        panel = [X X(:, 1) ones(10, 1)];
        fit.fit(panel, [], aux);
        replay.importStates(fit.exportStates());
        assert(isequaln(fit.transform(panel), panel(:, 1:(5-i))));
        assert(isequaln(replay.transform(panel), fit.transform(panel)));
    else
        fit.fit(X, y);
        replay.importStates(fit.exportStates(i == 4));
        assert(max(abs(fit.predict(query) - expected(:, i-2))) < 1e-9);
        assert(isequal(replay.predict(query), fit.predict(query)));
    end
    fit.close();
    replay.close();
end
end
