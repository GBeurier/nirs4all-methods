function test_aom_pls_da()
% The stored reference is an enumeration by pls::simpls.fit and scikit-learn.
here = fileparts(mfilename('fullpath'));
path = fullfile(here, '..', '..', '..', 'parity', 'fixtures', 'aom_pls_da_v1.json');
fixture = jsondecode(fileread(path));
names = fieldnames(fixture.cases);
for i = 1:numel(names)
    c = fixture.cases.(names{i});
    data = fixture.data.(c.data);
    params = struct('selection', c.selection, 'n_components', c.n_components, ...
        'max_components', c.max_components, 'C', c.C);
    if c.n_operators == 1
        params.op_kinds = 0; params.param_offsets = [0 0]; params.op_params = [];
    end
    aux = struct('labels', data.y.');
    if ~c.default_folds, aux.fold_ids = c.fold_ids.'; end
    steps = {struct('method_id', 'aom_pop.aom_pls_da', 'params', params)};
    model = n4m.RolePipeline(steps);
    model.fit(data.X, [], aux);
    fitted = n4m.fit_diagnostics('aom_pop.aom_pls_da', data.X, [], params, aux);
    chosen = double(fitted.selected_operator_indices);
    assert(isequal(chosen(:), repmat(c.selected_operator, c.selected_n_components, 1)), names{i});
    probabilities = model.predictProba(data.X_new);
    assert(max(abs(probabilities(:) - c.probabilities(:))) < 2e-8, names{i});
    labels = double(model.predictLabels(data.X_new));
    assert(isequal(labels(:), c.labels(:)), names{i});
    replayed = n4m.RolePipeline(steps);
    replayed.importStates(model.exportStates());
    assert(isequal(replayed.predictProba(data.X_new), probabilities), names{i});
    replayed.close();
    model.close();
end
printf("AOM-PLS-DA gives the enumerated selection and probabilities\n");
end
