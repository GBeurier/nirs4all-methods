% Run with octave-cli --no-gui --quiet --norc predict_octave.m request.json.
request = jsondecode(fileread(argv(){1}));
matrix = @(x) reshape(x.data, x.cols, x.rows).';
train = matrix(request.x_train);
target = matrix(request.y_train);
evaluate = matrix(request.x_eval);
params = struct('n_components', int32(request.components), ...
                'center_x', true, 'center_y', true, 'scale_x', false, 'scale_y', false);
if strcmp(request.method, 'pls')
    method = 'models.pls.pls_regression';
    params.solver = 'simpls';
else
    method = 'models.pls.pcr';
end
samples = zeros(1, request.repeats + 1);
for i = 1:numel(samples)
    started = tic;
    model = n4m.RolePipeline({struct('method_id', method, 'params', params)}, ...
                             {}, struct('num_threads', 1));
    model.fit(train, target);
    pred = model.predict(evaluate);
    samples(i) = 1000 * toc(started);
    model.close();
end
disp(jsonencode(struct('output', reshape(pred.', 1, []), 'rows', size(pred, 1), ...
    'cols', size(pred, 2), 'native_version', n4m.version(), 'samples_ms', samples, ...
    'language_version', version())));
