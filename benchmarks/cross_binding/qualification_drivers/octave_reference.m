% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function octave_reference(mode, request_path, response_path)
if strcmp(mode, 'beads-warm-session')
    beads_warm_session(request_path);
    return;
end
request = jsondecode(fileread(request_path), 'makeValidName', false);
response = cell(numel(request), 1);
for index = 1:numel(request)
    if iscell(request)
        job = request{index};
    else
        job = request(index);
    end
    try
        if strcmp(mode, 'paired-sdk')
            response{index} = measure_pair(job, 'sdk');
        elseif strcmp(mode, 'paired-sdk-operator')
            response{index} = measure_pair(job, 'sdk', true);
        elseif strcmp(mode, 'paired-cli')
            response{index} = measure_pair(job, 'cli', true);
        else
            response{index} = measure(job, mode);
        end
    catch problem
        response{index} = struct('error', problem.message);
    end
end
if ~isempty(getenv('N4M_ANCHORED_LIBRARY_SHA256'))
    n4m.version();
    entries = strsplit(fileread('/proc/self/maps'), "\n");
    mapped = unique(regexp(entries, '/[^ ]*/libn4m\.so(\.[0-9]+)*$', 'match', 'once'));
    mapped = mapped(~cellfun('isempty', mapped));
    assert(numel(mapped) == 1, 'Expected one mapped Methods library.');
    lib = fopen(mapped{1}, 'rb');
    assert(lib >= 0);
    unwind_protect
        digest = hash('sha256', char(fread(lib, Inf, '*uint8').'));
    unwind_protect_cleanup
        fclose(lib);
    end_unwind_protect
    assert(strcmp(digest, getenv('N4M_ANCHORED_LIBRARY_SHA256')), 'Unexpected mapped Methods library.');
    for index = 1:numel(response)
        response{index}.native_library_sha256 = digest;
    end
end
output = fopen(response_path, 'w');
assert(output >= 0);
unwind_protect
    fwrite(output, jsonencode(response));
unwind_protect_cleanup
    fclose(output);
end_unwind_protect
end

function output = measure_pair(job, mode, operator_clock)
% Warm both arms, then alternate their order. The direct command keeps the
% warm-up pair first so its consumer can verify and discard it. With
% operator_clock, each row also reports the time spent in the fit and apply
% calls of the arm's controller.
if nargin < 3
    operator_clock = false;
end
warm_reference = measure(job, mode, 'reference', operator_clock);
warm_binding = measure(job, mode, 'methods', operator_clock);
pairs = cell(3, 1);
for i = 1:numel(pairs)
    if mod(i, 2) == 1
        reference = measure(job, mode, 'reference', operator_clock);
        binding = measure(job, mode, 'methods', operator_clock);
    else
        binding = measure(job, mode, 'methods', operator_clock);
        reference = measure(job, mode, 'reference', operator_clock);
    end
    assert(strcmp(reference.matrix_sha256, binding.matrix_sha256));
    pairs{i} = struct('reference', reference.reference, 'binding', binding.methods);
end
if strcmp(mode, 'cli')
    pairs = [{struct('reference', warm_reference.reference, 'binding', warm_binding.methods)}; pairs];
end
output = struct('pairs', {pairs}, 'octave', OCTAVE_VERSION, 'matrix_sha256', reference.matrix_sha256);
end

function row = measure(job, mode, arm_override, operator_clock)
global N4M_OPERATOR_CLOCK
if nargin < 4
    operator_clock = false;
end
arms = {'methods', 'reference'};
if nargin >= 3
    arms = {arm_override};
elseif any(strcmp(job.operation, {'spectra', 'selection'}))
    arms = {'reference'};
elseif any(strcmp(job.operation, {'native-spectra', 'native-selection', 'retention'}))
    arms = {'methods'};
end
f = fopen(job.input_path, 'r', 'ieee-le');
assert(f >= 0);
unwind_protect
    raw = fread(f, Inf, '*uint8');
    frewind(f);
    job.x = read_matrix(f, job.x_shape);
    job.y = read_matrix(f, job.y_shape);
    job.query = read_matrix(f, job.query_shape);
    if isfield(job, 'axis_size')
        job.axis = fread(f, job.axis_size, '*double').';
    end
unwind_protect_cleanup
    fclose(f);
end_unwind_protect
for a = 1:numel(arms)
    arm = arms{a};
    recipe = job.recipes.(arm);
    if strcmp(arm, 'methods')
        factory = @(p) methods_controller(job, p);
    else
        factory = @(p) reference_controller(job, p);
    end
    if operator_clock
        factory = @(p) clocked_controller(factory(p));
        N4M_OPERATOR_CLOCK = struct('fit', 0, 'apply', 0, 'fit_calls', 0, 'apply_calls', 0);
    end
    operation = sprintf('octave.qualification.%s', arm);
    registry = containers.Map({operation}, {factory});
    folds = cell(numel(job.folds), 1);
    started = tic();
    for f = 1:numel(job.folds)
        fold = job.folds(f);
        folds{f} = struct('indices', fold.validation(:).', ...
            'values', execute(mode, recipe, factory, job.parameters.(arm), ...
                              job.x(fold.train, :), job.y(fold.train, :), job.x(fold.validation, :), registry));
    end
    [values, recipe_text, state] = execute(mode, recipe, factory, job.parameters.(arm), job.x, job.y, job.query, registry);
    elapsed = 1000 * toc(started);
    row.(arm) = struct('values', values, 'folds', {folds}, 'elapsed_ms', elapsed, ...
                       'recipe_sha256', '');
    if strcmp(mode, 'sdk')
        row.(arm).recipe_sha256 = hash('sha256', recipe_text);
    end
    if strcmp(job.operation, 'selection')
        row.(arm).selected_columns = state(:).' - 1;
    end
    if operator_clock
        row.(arm).operator_ms = struct('fit', N4M_OPERATOR_CLOCK.fit, 'apply', N4M_OPERATOR_CLOCK.apply);
        row.(arm).operator_calls = struct('fit', N4M_OPERATOR_CLOCK.fit_calls, ...
                                          'apply', N4M_OPERATOR_CLOCK.apply_calls);
    end
end
row.octave = OCTAVE_VERSION;
row.matrix_sha256 = hash('sha256', char(raw.'));
end

function controller = clocked_controller(controller)
fit = controller.fit;
apply = controller.apply;
controller.fit = @(x, y) clocked_call('fit', fit, x, y);
controller.apply = @(state, query) clocked_call('apply', apply, state, query);
end

function value = clocked_call(name, handle, first, second)
global N4M_OPERATOR_CLOCK
started = tic();
value = handle(first, second);
N4M_OPERATOR_CLOCK.(name) = N4M_OPERATOR_CLOCK.(name) + 1000 * toc(started);
N4M_OPERATOR_CLOCK.([name '_calls']) = N4M_OPERATOR_CLOCK.([name '_calls']) + 1;
end

function value = read_matrix(file, shape)
value = fread(file, [shape(2), shape(1)], '*double').';
end

function [values, recipe_text, state] = execute(mode, path, factory, params, x, y, query, registry)
recipe_text = '';
if strcmp(mode, 'sdk')
    result = nirs4all.runHostPipeline(path, x, y, query, registry);
    values = result.values;
    recipe_text = result.recipe;
    state = result.state;
else
    controller = factory(params);
    state = controller.fit(x, y);
    values = controller.apply(state, query);
end
end

function controller = methods_controller(job, params)
if strcmp(job.operation, 'spectra')
    controller = struct('fit', @(x, y) struct('x', x, 'y', y), ...
                        'apply', @(state, query) n4m.fit_transform(job.method, state.x, query, params, state.y));
elseif any(strcmp(job.operation, {'native-spectra', 'native-selection'}))
    controller = struct('fit', @(x, y) spectral_fit(job, params, x, y), ...
                        'apply', @(model, query) model.transform(query));
elseif strcmp(job.operation, 'retention')
    controller = struct('fit', @(x, y) methods_fit(job.method, params, x, y), ...
                        'apply', @(model, query) double(model.fitKeepMask()));
else
    controller = struct('fit', @(x, y) methods_fit(job.method, params, x, y), ...
                        'apply', @(model, query) model.predict(query));
end
end

function model = methods_fit(method, params, x, y)
model = n4m.RolePipeline(struct('method_id', method, 'params', params), {}, struct('num_threads', 1));
model.fit(x, y);
end

function model = spectral_fit(job, params, x, y)
transform = struct('method_id', job.method, 'params', params);
terminal = struct('method_id', 'models.regularized.ridge', 'params', struct('alpha', 1));
if strcmp(job.operation, 'native-selection')
    terminal.params = struct('alpha', 0.125, 'center_x', true, 'center_y', true, 'scale_x', false);
end
model = n4m.RolePipeline({transform, terminal}, {}, struct('num_threads', 1));
aux = struct();
if isfield(job, 'axis') && ~isempty(job.axis)
    aux.axis = job.axis;
end
if isfield(job, 'fold_ids')
    aux.fold_ids = int64(job.fold_ids(:));
end
if isempty(y)
    y = (0:size(x, 1) - 1).';
end
model.fit(x, y, aux);
end

function controller = reference_controller(job, params)
if strcmp(job.operation, 'spectra')
    controller = struct('fit', @(x, y) [], 'apply', @(state, query) beads_apply(query));
elseif strcmp(job.operation, 'selection')
    controller = struct('fit', @(x, y) libpls_selector(job.method, params, x, y), ...
                        'apply', @(state, query) query(:, state));
else
    controller = struct('fit', @(x, y) ecr_fit(params, x, y), 'apply', @(model, query) ...
                        (query - model.x_mean) * model.coefficients + model.y_mean);
end
end

function selected = libpls_selector(method, params, X, Y)
Y = Y(:, 1);
switch method
  case 'selection.cars'
    rng(0, 'twister');
    model = carspls(X, Y, double(params.n_components), 5, 'center', double(params.n_iterations), 1, 0, 0);
    selected = model.vsel;
  case 'selection.iriv'
    pkg load statistics;
    rng(params.seed, 'twister');
    model = iriv(X, Y, params.n_components, params.fold, 'center');
    selected = model.SelectedVariables;
  case 'selection.random_frog'
    rng(mod(params.seed, 2^32), 'twister');
    model = randomfrog_pls(X, Y, params.n_components, 'center', params.n_iterations, params.initial_size, 'regcoef');
    selected = model.Vrank(1:params.top_k);
  case 'selection.irf'
    rng(mod(params.seed, 2^32), 'twister');
    model = irf(X, Y, params.n_iterations, params.window_size, params.initial_intervals, params.n_components, 'center');
    ranking = model.Intervalsrank(1:params.top_k);
    selected = bsxfun(@plus, ranking(:), 0:(params.window_size - 1));
  otherwise
    error('octave_reference:selector', 'Unsupported libPLS selector %s', method);
end
selected = sort(unique(selected(:)));
end

function model = ecr_fit(params, x, y)
fit = ecr(x, y, params.n_components, 'center', params.alpha);
model = struct('x_mean', mean(x, 1), 'y_mean', mean(y, 1), 'coefficients', fit.regcoef(:, end));
end

function corrected = beads_apply(x)
[row_count, width] = size(x);
corrected = zeros(row_count, width);
coordinate = -1 + (2 / (width - 1)) * (0:width-1);
for i = 1:row_count
    signal = x(i, :);
    ymin = min(signal);
    left = signal(1) - ymin;
    right = signal(end) - ymin;
    c = 0.5 * (right + left);
    b = c - left;
    parabola = ymin + b * coordinate + (c * coordinate) .* coordinate;
    [~, baseline] = beads(signal - parabola, 1, 0.005, 6, 0.15, 0.5, 0.5);
    corrected(i, :) = signal - (baseline.' + parabola);
end
end

function beads_warm_session(request_path)
% Read the same prepared spectra once and keep Octave warm between paired requests.
request = jsondecode(fileread(request_path));
file = fopen(request.input_path, 'r', 'ieee-le');
assert(file >= 0);
unwind_protect
    query = read_matrix(file, request.shape);
unwind_protect_cleanup
    fclose(file);
end_unwind_protect
while true
    request = fread(stdin, 4, '*char').';
    if isempty(request)
        break;
    end
    assert(numel(request) == 4);
    calls = str2double(request);
    assert(isfinite(calls) && calls >= 1 && calls == fix(calls));
    elapsed = zeros(calls, 1);
    for i = 1:calls
        started = tic();
        values = beads_apply(query);
        elapsed(i) = 1000 * toc(started);
    end
    fprintf(stdout, '%s\n', jsonencode(struct( ...
        'values', values, 'clock_ms', elapsed, 'version', OCTAVE_VERSION)));
    fflush(stdout);
end
end
