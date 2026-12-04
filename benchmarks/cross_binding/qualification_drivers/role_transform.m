function role_transform(plan_path, output_path)
% Fit archived spectral role recipes through the Octave n4m.RolePipeline MEX
% and write the held-out spectra after the tested transform.
%
% transform() returns the input of the terminal learner. The exported N4ME
% states are imported into a new pipeline, which must reproduce the spectra
% and terminal predictions exactly. No state is written.
    native = getenv('N4M_QUALIFICATION_NATIVE_LIBRARY');
    assert(~isempty(native), 'The Methods library must be given explicitly');
    mapped = mapped_libraries();
    assert(numel(mapped) == 1 && strcmp(mapped{1}, native), ...
        'Octave did not load exactly the requested Methods library');
    plan = jsondecode(fileread(plan_path), 'makeValidName', false);
    if ~iscell(plan), plan = num2cell(plan); end
    mex_file = which('n4m.n4m_role_pipeline_mex');
    runtime = struct('language', 'Octave', 'language_version', version(), ...
        'execution_api', 'n4m.RolePipeline fit/transform (Octave MEX)', ...
        'native_version', n4m.version(), 'loaded_libn4m', native, ...
        'mex', mex_file, 'mex_sha256', file_sha256(mex_file), ...
        'native_sha256', file_sha256(native), 'methods_binding_linkage', 'dynamic');
    results = cell(1, numel(plan));
    for i = 1:numel(plan)
        results{i} = measure(plan{i});
    end
    mapped_after = mapped_libraries();
    assert(isequal(mapped_after, mapped), 'Another Methods library was mapped during the run');
    fid = fopen(output_path, 'w');
    fprintf(fid, '%s', jsonencode(struct('runtime', runtime, 'results', {results})));
    fclose(fid);
end

function result = measure(item)
    % Octave 10.3 jsondecode is not correctly rounded for long decimals: the
    % spectra and targets come from the binary64 files staged next to the
    % dataset, and the numeric recipe parameters are echoed for an exact check.
    data = jsondecode(fileread(item.dataset), 'makeValidName', false);
    recipe = jsondecode(fileread(item.recipe), 'makeValidName', false);
    folder = fileparts(item.dataset);
    width = numel(data.fit.axis);
    assert(isequal(data.fit.axis, data.evaluate.axis), 'Fit and evaluation axes differ');
    [ids_fit, x_fit] = partition(data.fit, fullfile(folder, 'x_train.f64'), width);
    [ids_eval, x_eval] = partition(data.evaluate, fullfile(folder, 'x_eval.f64'), width);
    y_fit = read_f64(fullfile(folder, 'y_train.f64'), numel(ids_fit), 1);
    assert(all(isfinite(y_fit)), 'Expected one finite calibration target per sample');
    steps = recipe.pipeline;
    if ~iscell(steps), steps = num2cell(steps); end
    native_steps = cell(1, numel(steps));
    parameters = cell(1, numel(steps));
    for k = 1:numel(steps)
        token = steps{k}.class;
        assert(strncmp(token, 'n4m:', 4), 'Recipe steps must be n4m:<method id> tokens');
        native_steps{k} = struct('method_id', token(5:end), 'params', steps{k}.params);
        parameters{k} = numeric_parameters(steps{k}.params);
    end
    pipeline = n4m.RolePipeline(native_steps, {}, struct('num_threads', 1));
    cleanup = onCleanup(@() pipeline.close()); %#ok<NASGU>
    pipeline.fit(x_fit, y_fit);
    spectra = pipeline.transform(x_eval);
    prediction = pipeline.predict(x_eval);
    restored = n4m.RolePipeline(native_steps, {}, struct('num_threads', 1));
    restored_cleanup = onCleanup(@() restored.close()); %#ok<NASGU>
    restored.importStates(pipeline.exportStates(false));
    assert(isequal(size(spectra), size(x_eval)) && all(isfinite(spectra(:))) && ...
        numel(prediction) == numel(ids_eval) && all(isfinite(prediction(:))), ...
        'Expected finite same-axis held-out spectra and one prediction per sample');
    info = pipeline.stepsInfo();
    described = cell(1, numel(info));
    for k = 1:numel(info)
        described{k} = struct('method_id', info(k).method_id, 'role', info(k).role);
    end
    decimal = @(v) arrayfun(@(x) sprintf('%.17g', x), v, 'UniformOutput', false);
    result = struct('id', item.id, ...
        'effective_input_raw_f64le_sha256', struct('x_train', raw_sha256(x_fit.'), ...
            'y_train', raw_sha256(y_fit), 'x_eval', raw_sha256(x_eval.')), ...
        'effective_input_shapes', struct('x_train', size(x_fit), ...
            'y_train', size(y_fit), 'x_eval', size(x_eval)), ...
        'steps', {described}, 'numeric_parameters', {parameters}, ...
        'fitted_state_replay_exact', isequal(restored.transform(x_eval), spectra) && ...
            isequal(restored.predict(x_eval), prediction), ...
        'terminal_prediction_raw_f64le_sha256', raw_sha256(prediction), ...
        'sample_ids', {ids_eval}, 'shape', size(spectra), ...
        'values', {decimal(reshape(spectra.', [], 1))});
end

function [ids, x] = partition(part, path, width)
    ids = part.sample_ids;
    assert(iscellstr(ids) && numel(unique(ids)) == numel(ids), 'Expected unique sample IDs');
    ids = ids(:).';
    x = read_f64(path, numel(ids), width);
    assert(all(isfinite(x(:))), 'Expected finite spectra');
end

function x = read_f64(path, rows, columns)
    % Row-major little-endian binary64 matrix with exactly rows x columns values.
    fid = fopen(path, 'r');
    values = fread(fid, Inf, 'double', 0, 'ieee-le');
    fclose(fid);
    assert(numel(values) == rows * columns, 'Binary input has the wrong size');
    x = reshape(values, columns, rows).';
end

function echoed = numeric_parameters(params)
    % The parameter values as parsed by this host, for an exact comparison.
    echoed = struct();
    names = fieldnames(params);
    for i = 1:numel(names)
        value = params.(names{i});
        if isnumeric(value)
            echoed.(names{i}) = sprintf('%.17g', value);
        end
    end
end

function digest = raw_sha256(values)
    % Little-endian binary64 bytes in the order given (transpose for row-major).
    digest = hash('sha256', char(typecast(double(values(:)).', 'uint8')));
end

function digest = file_sha256(path)
    fid = fopen(path, 'r');
    bytes = fread(fid, Inf, 'uint8=>uint8');
    fclose(fid);
    digest = hash('sha256', char(bytes.'));
end

function mapped = mapped_libraries()
    lines = strsplit(fileread('/proc/self/maps'), "\n");
    lines = lines(~cellfun(@isempty, regexp(lines, '/libn4m\.so(\.[0-9]+)*$')));
    mapped = unique(cellfun(@(line) line(find(line == '/', 1):end), lines, ...
        'UniformOutput', false));
end
