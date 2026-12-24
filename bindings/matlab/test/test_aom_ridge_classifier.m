function test_aom_ridge_classifier()
% The stored reference is an enumeration by scikit-learn.
here = fileparts(mfilename('fullpath'));
path = fullfile(here, '..', '..', '..', 'parity', 'fixtures', 'aom_ridge_classifier_v1.json');
fixture = jsondecode(fileread(path));
names = fieldnames(fixture.cases);
for i = 1:numel(names)
    c = fixture.cases.(names{i});
    data = fixture.data.(c.data);
    params = struct('alpha_grid_low', c.grid(1), 'alpha_grid_high', c.grid(2), ...
        'alpha_grid_size', c.grid(3), 'C', c.C);
    if c.n_operators == 1
        params.op_kinds = 0; params.param_offsets = [0 0]; params.op_params = [];
    end
    aux = struct('labels', data.y.');
    if ~c.default_folds, aux.fold_ids = c.fold_ids.'; end
    steps = {struct('method_id', 'aom_pop.aom_ridge_classifier', 'params', params)};
    model = n4m.RolePipeline(steps);
    model.fit(data.X, [], aux);
    fitted = n4m.fit_diagnostics('aom_pop.aom_ridge_classifier', data.X, [], params, aux);
    assert(fitted.selected_candidate_id == c.selected_candidate, names{i});
    probabilities = model.predictProba(data.X_new);
    assert(max(abs(probabilities(:) - c.probabilities(:))) < 1e-9, names{i});
    labels = double(model.predictLabels(data.X_new));
    assert(isequal(labels(:), c.labels(:)), names{i});
    replayed = n4m.RolePipeline(steps);
    replayed.importStates(model.exportStates());
    assert(isequal(replayed.predictProba(data.X_new), probabilities), names{i});
    replayed.close();
    model.close();
end
printf("The AOM-Ridge classifier gives the enumerated penalty and probabilities\n");
end
