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
            row.operands = compare_case(fixture, item, operation);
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
            row.operands = compare_procedure(fixture, item);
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

function operands = compare_case(fixture, item, operation)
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
    fit = assert_outputs(pipeline, fixture.x_test, item, operation, 'fit');
    states = pipeline.exportStates(true);
    pipeline.importStates(states);
    replay = assert_outputs(pipeline, fixture.x_test, item, operation, 'replay');
    operands = [fit, replay];
end

function operands = compare_procedure(fixture, item)
    operands = {};
    y = [];
    reference = [];
    aux = struct();
    if any(strcmp(item.inputs, 'y'))
        if has_value(item, 'y')
            y = fixture.(item.y);
        else
            y = fixture.y_train;
        end
    end
    if any(strcmp(item.inputs, 'X_target'))
        reference = fixture.x_target;
    end
    if any(strcmp(item.inputs, 'groups'))
        aux.groups = int64(fixture.groups);
    end
    if any(strcmp(item.inputs, 'labels'))
        aux.labels = int64(item.labels);
    end
    if any(strcmp(item.inputs, 'fold_ids'))
        aux.fold_ids = int64(fixture.fold_ids);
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
            operands{end + 1} = assert_close(double(actual.folds(fold).train(:)), double(train), ...
                                            sprintf('fold %d train', fold), 0);
            operands{end + 1} = assert_close(double(actual.folds(fold).test(:)), double(test), ...
                                            sprintf('fold %d test', fold), 0);
        end
    elseif has_value(item, 'X')
        operands{end + 1} = assert_close(actual.X, item.X, 'augmented X');
        if has_value(item, 'Y')
            operands{end + 1} = assert_close(actual.Y, item.Y, 'augmented Y');
        end
    else
        assert(isequal(sort(fieldnames(actual)), sort(fieldnames(item.outputs))), 'Named outputs differ');
        names = fieldnames(item.outputs);
        for i = 1:numel(names)
            a = actual.(names{i});
            e = item.outputs.(names{i});
            if isfield(item, 'nan_masks') && isfield(item.nan_masks, names{i})
                mask = item.nan_masks.(names{i});
                operands{end + 1} = assert_close(double(isnan(a)), mask, [names{i} ' NaN mask'], 0);
                a = a(~mask);
                e = e(~mask);
            end
            if iscellstr(e)
                assert(isequal(a(:), e(:)), 'String-vector output differs');
            elseif isempty(e)
                assert(isempty(a), 'Empty output differs');
            elseif isinteger(a)
                assert(isequal(double(a(:)), e(:)), 'Integer-vector output differs');
            else
                operands{end + 1} = assert_close(a, e, names{i});
            end
        end
    end
end

function operands = assert_outputs(pipeline, x, item, operation, stage)
    operands = {};
    if strcmp(operation, 'intermediate_fit_transform')
        operands{end + 1} = assert_close(pipeline.transform(x), item.transform, [stage ' transform']);
    elseif has_value(item, 'predict_labels')
        assert(isequal(pipeline.predictLabels(x), int64(item.predict_labels)));
        classes = pipeline.classes();
        assert(isequal(classes(:), int64(item.classes(:))));
        operands{end + 1} = assert_close(pipeline.decisionFunction(x), item.decision_function, [stage ' decision']);
        if has_value(item, 'predict_proba')
            operands{end + 1} = assert_close(pipeline.predictProba(x), item.predict_proba, [stage ' probabilities']);
        end
    elseif has_value(item, 'filtered_predict')
        operands{end + 1} = assert_close(pipeline.predict(x), item.filtered_predict, [stage ' filtered prediction']);
    else
        operands{end + 1} = assert_close(pipeline.predict(x), item.predict, [stage ' prediction']);
    end
end

function operand = assert_close(actual, expected, label, tolerance)
    if nargin < 4
        tolerance = 1e-9;
    end
    assert(isequal(size(actual), size(expected)), 'Output shapes differ');
    assert(all(isfinite(actual(:))) && all(isfinite(expected(:))), 'Output is nonfinite');
    % Record the same row-major values as the shared fixture and other bindings.
    error_by_element = abs(actual - expected) ./ (1 + abs(expected));
    maximum = max([0; error_by_element(:)]);
    assert(maximum <= tolerance, 'Maximum scaled absolute error %.17g exceeds %.17g', maximum, tolerance);
    % The runtime JSON encoder may round adjacent binary64 values together.
    % Encode their decimal representations explicitly for the report verifier.
    decimal = @(v) sprintf('%.17g', v);
    operand = struct('label', label, 'samples', numel(actual), 'max_scaled_error', decimal(maximum), ...
                     'tolerance', decimal(tolerance), ...
                     'actual', {arrayfun(decimal, reshape(actual.', [], 1), 'UniformOutput', false)}, ...
                     'reference', {arrayfun(decimal, reshape(expected.', [], 1), 'UniformOutput', false)});
end
