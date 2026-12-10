function octave_standalone_charts(directory, measure, mode)
% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% Pass each published binary64 operand straight to a Methods binding call.
jobs = jsondecode(fileread(fullfile(directory, 'initial-workload.json')));
results = cell(numel(jobs), 1);
fresh = nargin == 3;
for k = 1:numel(jobs)
    job = jobs(k);
    path = fullfile(directory, job.input);
    assert(strcmp(hash('sha256', fileread(path)), job.sha), 'The binary64 input differs');
    input = fopen(path, 'rb', 'ieee-le');
    cleanup_input = onCleanup(@() fclose(input)); %#ok<NASGU>
    X = fread(input, [job.width, Inf], '*double').';
    clear cleanup_input;
    assert(size(X, 1) == numel(job.ids), 'The binary64 input row count differs');
    recipe = jsondecode(job.dsl);
    terminal = recipe.steps(1).terminal_procedures(1);
    started = tic();
    if fresh && strcmp(mode, 'sdk')
        recipePath = fullfile(directory, [num2str(k) '-octave-pipeline.json']);
        controllers = containers.Map();
        controllers(terminal.operator) = @(params) struct( ...
            'run', @(data, unused) measure(terminal.operator, params, data));
        outcome = nirs4all.runHostPipeline(recipePath, X, [], [], controllers, 'operation', 'procedure');
        fields = outcome.values;
    else
        fields = measure(terminal.operator, terminal.params, X);
    end
    elapsed = 1000 * toc(started);
    results{k} = struct('method', job.method, 'id', job.id, 'outputs', fields, ...
                        'input_sha256', job.sha, 'octave', OCTAVE_VERSION);
    if fresh
        results{k}.elapsed_ms = elapsed;
        if strcmp(mode, 'sdk')
            results{k}.recipe_sha256 = hash('sha256', fileread(recipePath));
            assert(isempty(outcome.state), 'A host procedure retained fitted state');
        end
        results{k}.outputs = encoded(fields);
    end
end
filename = 'octave-direct.json';
if fresh
    mappings = strsplit(fileread('/proc/self/maps'), "\n");
    libraries = {};
    for i = 1:numel(mappings)
        if ~isempty(regexp(mappings{i}, '/libn4m\.so', 'once'))
            libraries{end + 1} = regexprep(mappings{i}, '^.*? (/)', '/'); %#ok<AGROW>
        end
    end
    results = struct('rows', {results}, 'libraries', {unique(libraries)});
    filename = ['octave-' mode '.json'];
end
output = fopen(fullfile(directory, filename), 'wt');
cleanup_output = onCleanup(@() fclose(output)); %#ok<NASGU>
fputs(output, jsonencode(results));
end

function outputs = encoded(fields)
outputs = cell(1, numel(fields));
for i = 1:numel(fields)
    field = fields(i);
    record = struct('name', field.name, 'kind', field.kind);
    switch field.kind
        case 'double_matrix'
            [record.rows, record.cols] = size(field.value);
            record.hex = cellstr(num2hex(reshape(field.value.', [], 1)));
        case 'scalar'
            record.hex = num2hex(field.value);
        case 'int64_vector'
            record.values = arrayfun(@(v) sprintf('%ld', v), field.value, 'UniformOutput', false);
        otherwise
            error('qualification:kind', 'Unsupported diagnostic output kind %s', field.kind);
    end
    outputs{i} = record;
end
end
