% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function octave_named_predictions(mode, request, response)
jobs = jsondecode(fileread(request));
rows = cell(1, numel(jobs));
for i = 1:numel(jobs)
    if iscell(jobs), job = jobs{i}; else, job = jobs(i); end
    try
        x = operand(job.x);
        y = operand(job.y);
        query = operand(job.query);
        inputs = struct();
        for name = fieldnames(job.named).'
            field = name{1};
            inputs.(field) = operand(job.named.(field));
        end
        started = tic();
        if strcmp(mode, 'sdk')
            controllers = containers.Map();
            controllers(job.method) = @(params) struct( ...
                'fit', @(calibration, targets) fit(job.method, params, calibration, targets, inputs), ...
                'apply', @(model, evaluation) model.predict(evaluation));
            result = nirs4all.runHostPipeline(job.recipe, x, y, query, controllers);
            values = result.values;
            result.state.close();
        else
            model = fit(job.method, job.params, x, y, inputs);
            values = model.predict(query);
            model.close();
        end
        elapsed = 1000 * toc(started);
        rows{i} = struct('id', job.id, 'status', 'ok', 'elapsed_ms', elapsed, ...
            'fit_ids', {job.fit_ids}, 'query_ids', {job.query_ids}, ...
            'values', {num2cell(values, 2)});
        if strcmp(mode, 'sdk')
            rows{i}.recipe_sha256 = hash('sha256', fileread(job.recipe));
        end
    catch err
        rows{i} = struct('id', job.id, 'status', 'error', 'reason', err.message);
    end
end
maps = strsplit(fileread('/proc/self/maps'), "\n");
libraries = {};
for i = 1:numel(maps)
    if ~isempty(regexp(maps{i}, '/libn4m\.so', 'once'))
        libraries{end + 1} = regexprep(maps{i}, '^.*? (/)', '/'); %#ok<AGROW>
    end
end
file = fopen(response, 'w');
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
fputs(file, jsonencode(struct('rows', {rows}, 'libraries', {unique(libraries)})));
end

function data = operand(item)
file = fopen(item.path, 'rb', 'ieee-le');
if file < 0, error('qualification:input', 'Could not open %s', item.path); end
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
data = fread(file, [item.cols, item.rows], 'double=>double').';
assert(isequal(size(data), [item.rows, item.cols]), 'Incomplete binary64 matrix');
end

function model = fit(method, params, x, y, inputs)
model = n4m.RolePipeline({struct('method_id', method, 'params', params)}, ...
    {}, struct('num_threads', 1));
model.fit(x, y, inputs);
end
