% Run with octave-cli --no-gui --quiet --norc predict_octave.m request.json.
request = jsondecode(fileread(argv(){1}));
matrix = @(x) reshape(x.data, x.cols, x.rows).';
train = matrix(request.x_train);
target = matrix(request.y_train);
evaluate = matrix(request.x_eval);
params = struct('n_components', int32(request.components));
aux = struct();
if isfield(request, 'method_id')
    method = request.method_id;
    aux.block_sizes = request.blocks;
else
    params.center_x = true; params.center_y = true;
    params.scale_x = false; params.scale_y = false;
    if strcmp(request.method, 'pls')
        method = 'models.pls.pls_regression';
        params.solver = 'simpls';
    else
        method = 'models.pls.pcr';
    end
end
samples = zeros(1, request.repeats + 1);
for i = 1:numel(samples)
    started = tic;
    model = n4m.RolePipeline({struct('method_id', method, 'params', params)}, ...
                             {}, struct('num_threads', 1));
    model.fit(train, target, aux);
    pred = model.predict(evaluate);
    samples(i) = 1000 * toc(started);
    model.close();
end
response = struct('output', reshape(pred.', 1, []), 'rows', size(pred, 1), ...
    'cols', size(pred, 2), 'native_version', n4m.version(), 'samples_ms', samples, ...
    'language_version', version());
if isfield(request, 'method_id')
    response.endpoint_path = which('n4m.n4m_role_pipeline_mex');
end
disp(jsonencode(response));
