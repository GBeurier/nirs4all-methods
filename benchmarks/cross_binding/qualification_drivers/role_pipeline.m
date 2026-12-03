function qualified = role_pipeline(fixture_path)
% Execute fixture estimators through the public MATLAB/Octave role pipeline.
% Intermediate transformer and selector outputs are read before the ridge
% terminal. Sample filters and procedures are exercised through other routes.
    if exist('OCTAVE_VERSION', 'builtin')
        fixture = jsondecode(fileread(fixture_path), 'makeValidName', false);
    else
        fixture = jsondecode(fileread(fixture_path));
    end
    runtime = struct('language', 'MATLAB', 'language_version', version(), ...
                     'binding', 'n4m', 'native_version', n4m.version());
    if exist('OCTAVE_VERSION', 'builtin')
        runtime.language = 'Octave';
    end
    fprintf('%s\n', jsonencode(struct('runtime', runtime)));
    cases = as_cells(fixture.cases);
    qualified = true;
    for i = 1:numel(cases)
        item = cases{i};
        if has_value(item, 'predict') || has_value(item, 'predict_labels')
            operation = 'terminal_fit';
        elseif has_value(item, 'transform')
            operation = 'intermediate_fit_transform';
        elseif has_value(item, 'filtered_predict')
            operation = 'training_filter_ridge_prediction';
        else
            continue;
        end
        row = struct('method_id', item.method_id, 'operation', operation, 'status', 'pass');
        try
            compare_case(fixture, item, operation);
        catch problem
            qualified = false;
            row.status = 'failure';
            row.reason = problem.message;
        end
        fprintf('%s\n', jsonencode(row));
    end
    procedures = as_cells(fixture.procedures);
    for i = 1:numel(procedures)
        item = procedures{i};
        row = struct('method_id', item.method_id, 'operation', 'run', 'status', 'pass');
        try
            compare_procedure(fixture, item);
        catch problem
            qualified = false;
            row.status = 'failure';
            row.reason = problem.message;
        end
        fprintf('%s\n', jsonencode(row));
    end
end

function cases = as_cells(value)
    if iscell(value)
        cases = value;
    else
        cases = num2cell(value);
    end
end

function answer = has_value(item, field)
    answer = isfield(item, field) && ~isempty(item.(field));
end

function compare_case(fixture, item, operation)
    steps = {struct('method_id', item.method_id, 'params', item.params)};
    if ~strcmp(operation, 'terminal_fit')
        steps{2} = struct('method_id', 'models.regularized.ridge');
    end
    pipeline = n4m.RolePipeline(steps, {}, struct('num_threads', 1));
    cleanup = onCleanup(@() pipeline.close()); %#ok<NASGU>
    aux = struct();
    for j = 1:numel(item.fit_inputs)
        name = item.fit_inputs{j};
        switch name
            case 'blocks'
                aux.block_sizes = fixture.blocks;
            case 'X_target'
                aux.X_target = fixture.x_target;
            otherwise
                aux.(name) = fixture.(name);
        end
    end
    y = fixture.y_train;
    if has_value(item, 'predict_labels')
        y = [];
        aux.labels = int64(fixture.labels_train);
    elseif has_value(item, 'y')
        y = fixture.(item.y);
    end
    pipeline.fit(fixture.x_train, y, aux);
    assert_outputs(pipeline, fixture.x_test, item, operation);
    states = pipeline.exportStates(true);
    pipeline.importStates(states);
    assert_outputs(pipeline, fixture.x_test, item, operation);
end

function compare_procedure(fixture, item)
    y = [];
    reference = [];
    aux = struct();
    if any(strcmp(item.inputs, 'y'))
        y = fixture.y_train;
    end
    if any(strcmp(item.inputs, 'X_target'))
        reference = fixture.x_target;
    end
    if any(strcmp(item.inputs, 'groups'))
        aux.groups = int64(fixture.groups);
    end
    if any(strcmp(item.inputs, 'axis'))
        aux.axis = fixture.axis;
    end
    actual = n4m.procedure(item.method_id, fixture.(item.x), item.params, reference, y, aux);
    if has_value(item, 'folds')
        assert(isequal(fieldnames(actual), {'folds'}));
        expected = item.folds;
        assert(numel(actual.folds) == numel(expected), 'Fold counts differ');
        for fold = 1:numel(expected)
            train = int64(expected{fold}{1}(:));
            test = int64(expected{fold}{2}(:));
            assert(isequal(actual.folds(fold).train(:), train), 'Training fold indices differ');
            assert(isequal(actual.folds(fold).test(:), test), 'Testing fold indices differ');
        end
    elseif has_value(item, 'X')
        assert_close(actual.X, item.X);
        if has_value(item, 'Y')
            assert_close(actual.Y, item.Y);
        end
    else
        assert(isequal(sort(fieldnames(actual)), sort(fieldnames(item.outputs))), 'Named outputs differ');
        names = fieldnames(item.outputs);
        for i = 1:numel(names)
            a = actual.(names{i});
            e = item.outputs.(names{i});
            if isinteger(a)
                assert(isequal(double(a(:)), e(:)), 'Integer-vector output differs');
            else
                assert_close(a, e);
            end
        end
    end
end

function assert_outputs(pipeline, x, item, operation)
    if strcmp(operation, 'intermediate_fit_transform')
        assert_close(pipeline.transform(x), item.transform);
    elseif has_value(item, 'predict_labels')
        assert(isequal(pipeline.predictLabels(x), int64(item.predict_labels)));
        classes = pipeline.classes();
        assert(isequal(classes(:), int64(item.classes(:))));
        assert_close(pipeline.decisionFunction(x), item.decision_function);
        if has_value(item, 'predict_proba')
            assert_close(pipeline.predictProba(x), item.predict_proba);
        end
    elseif has_value(item, 'filtered_predict')
        assert_close(pipeline.predict(x), item.filtered_predict);
    else
        assert_close(pipeline.predict(x), item.predict);
    end
end

function assert_close(actual, expected)
    assert(isequal(size(actual), size(expected)), 'Output shapes differ');
    assert(all(isfinite(actual(:))) && all(isfinite(expected(:))), 'Output is nonfinite');
    error_by_element = abs(actual - expected) ./ (1 + abs(expected));
    assert(all(error_by_element(:) <= 1e-9), ...
           'Maximum scaled absolute error %.17g exceeds 1e-9', max(error_by_element(:)));
end
