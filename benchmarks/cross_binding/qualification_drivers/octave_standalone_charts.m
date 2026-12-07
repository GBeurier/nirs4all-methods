function octave_standalone_charts(directory, measure)
% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% Pass each published binary64 operand straight to a Methods binding call.
jobs = jsondecode(fileread(fullfile(directory, 'initial-workload.json')));
results = cell(numel(jobs), 1);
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
    fields = measure(terminal.operator, terminal.params, X);
    results{k} = struct('method', job.method, 'id', job.id, 'outputs', fields, ...
                        'input_sha256', job.sha, 'octave', OCTAVE_VERSION);
end
output = fopen(fullfile(directory, 'octave-direct.json'), 'wt');
cleanup_output = onCleanup(@() fclose(output)); %#ok<NASGU>
fputs(output, jsonencode(results));
end
