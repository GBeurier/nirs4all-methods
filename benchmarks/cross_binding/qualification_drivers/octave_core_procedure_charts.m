% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function octave_core_procedure_charts(requestPath, outputPath)
request = jsondecode(fileread(requestPath));
addpath(request.sdk);
rows = cell(1, numel(request.jobs));
for i = 1:numel(request.jobs)
  job = request.jobs(i);
  try
    file = fopen(job.x.f64le_file, 'rb', 'ieee-le');
    if file < 0, error('qualification:input', 'Could not open the fixture matrix'); end
    closeFile = onCleanup(@() fclose(file));
    X = fread(file, [job.x.shape(2), job.x.shape(1)], 'double=>double').';
    clear closeFile;
    [~, result] = nirs4all.runProcedureCharts(job.recipe_path, job.envelope_path, X, ...
        job.sample_ids, 'packageId', job.package_id, 'cli', request.cli, ...
        'methodsLibrary', request.library, 'methodsLibrarySha256', request.library_sha256);
    rows{i} = struct('id', job.id, 'status', 'measured', 'result', result);
  catch err
    rows{i} = struct('id', job.id, 'status', 'error', 'reason', err.message);
  end
end
file = fopen(outputPath, 'w');
if file < 0, error('qualification:output', 'Could not write the chart receipts'); end
closeFile = onCleanup(@() fclose(file)); %#ok<NASGU>
fputs(file, jsonencode(struct('octave', version(), 'cases', {rows})));
end
