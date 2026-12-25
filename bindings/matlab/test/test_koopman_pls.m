function test_koopman_pls()
% The stored reference is scikit-learn for the PLS and PyDMD for the dynamics.
here = fileparts(mfilename('fullpath'));
path = fullfile(here, '..', '..', '..', 'parity', 'fixtures', 'koopman_pls_v1.json');
fixture = jsondecode(fileread(path));
names = fieldnames(fixture.cases);
for i = 1:numel(names)
    c = fixture.cases.(names{i});
    aux = struct('groups', c.groups.', 'external_parameter', c.time.');
    steps = {struct('method_id', 'models.specialized.koopman_pls', 'params', c.params)};
    model = n4m.RolePipeline(steps);
    model.fit(c.X, c.y, aux);
    predictions = model.predict(c.X_new);
    assert(max(abs(predictions(:) - c.predictions(:))) < 1e-9, names{i});
    replayed = n4m.RolePipeline(steps);
    replayed.importStates(model.exportStates());
    assert(isequal(replayed.predict(c.X_new), predictions), names{i});
    replayed.close();
    model.close();
end
printf("Koopman PLS gives the forecasts of the reference\n");
end
