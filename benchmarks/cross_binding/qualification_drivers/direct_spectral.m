% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function direct_spectral(package, request_path, out_path)
% DIRECT_SPECTRAL Fit and transform matched spectral cases through the Methods Octave MEX package.
%
%   direct_spectral(PACKAGE, REQUEST.json, OUT.json)
%
% The standard transform case fits the tested step followed by the shared terminal Ridge of the
% matched transform cohort (spectral_replay_evidence.WASM_TERMINAL), exactly as role_transform.m
% does. SNV with zero_spread=nan runs alone because Ridge rejects undefined rows.
% A case without targets fits the terminal on row indices, as role_transform.R does
% (terminal_row_targets), and says so in its result. Matrices are row-major little-endian float64
% files; doubles in the request are IEEE-754 bit patterns.
addpath(package);
request = jsondecode(fileread(request_path));
cases = request.cases;
results = cell(1, numel(cases));
for k = 1:numel(cases)
  started = tic();
  results{k} = run_case(at(cases, k), request.terminal);
  results{k}.elapsed_ms = 1000 * toc(started);
end
maps = strsplit(fileread('/proc/self/maps'), "\n");
mapped = {};
for k = 1:numel(maps)
  if ~isempty(regexp(maps{k}, '/libn4m\.so', 'once'))
    mapped{end + 1} = regexprep(maps{k}, '^.*? (/)', '/'); %#ok<AGROW>
  end
end
runtime = struct('octave', version(), 'octave_home', getenv('OCTAVE_HOME'), ...
                 'package', package, 'package_version', n4m.version(), ...
                 'mapped_libn4m', {unique(mapped)});
fid = fopen(out_path, 'w');
fputs(fid, jsonencode(struct('runtime', runtime, 'cases', {results})));
fclose(fid);
end

function result = run_case(item, terminal)
result = struct('id', item.id);
try
  X = matrix(item.files.x, item.rows, item.x_cols);
  if isempty(item.files.x_eval)
    Xe = X;
  else
    eval_cols = item.x_cols;
    if isfield(item, 'eval_cols'), eval_cols = item.eval_cols; end
    Xe = matrix(item.files.x_eval, item.eval_rows, eval_cols);
  end
  Y = [];
  result.terminal_targets = 'row-index';
  if ~isempty(item.files.y)
    Y = matrix(item.files.y, item.rows, item.y_cols);
    result.terminal_targets = 'cell-y';
  else
    Y = (0:item.rows - 1).';
  end
  aux = struct();
  if ~isempty(item.files.axis)
    aux.axis = read_binary(item.files.axis).';
  end
  if isfield(item.files, 'sample_weight') && ~isempty(item.files.sample_weight)
    aux.sample_weight = read_binary(item.files.sample_weight);
  end
  evaluate_aux = struct();
  if isfield(item.files, 'external_parameter') && ~isempty(item.files.external_parameter)
    aux.external_parameter = read_binary(item.files.external_parameter);
    evaluate_aux.external_parameter = read_binary(item.files.evaluate_parameter);
  end
  if ~isempty(item.files.x_target)
    aux.X_target = matrix(item.files.x_target, item.target_rows, item.x_cols);
  end
  if isfield(item, 'fit_inputs')
    if isfield(item.fit_inputs, 'blocks'), aux.block_sizes = int64(item.fit_inputs.blocks(:)); end
    if isfield(item.fit_inputs, 'feature_groups'), aux.feature_groups = int64(item.fit_inputs.feature_groups(:)); end
    if isfield(item.fit_inputs, 'fold_ids'), aux.fold_ids = int64(item.fit_inputs.fold_ids(:)); end
    if isfield(item.fit_inputs, 'draws')
      records = item.fit_inputs.draws;
      aux.draws = cell(1, numel(records));
      for j = 1:numel(records)
        record = at(records, j);
        aux.draws{j} = double(record.values(:));
      end
    end
  end
  if isfield(item.files, 'labels'), aux.labels = read_categories(item.files.labels); end
  if isfield(item.files, 'groups'), aux.groups = read_categories(item.files.groups); end
  params = struct();
  for j = 1:numel(item.params)
    p = at(item.params, j);
    switch p.type
      case 'int'
        params.(p.name) = p.int;
      case 'double'
        params.(p.name) = hex_to_double(p.bits);
      case 'bool'
        params.(p.name) = logical(p.bool);
      case 'enum'
        params.(p.name) = p.text;
      case 'double_array'
        values = zeros(1, 0);
        if ~isempty(p.list)
          values = cellfun(@hex_to_double, cellstr(p.list(:)), 'UniformOutput', true).';
        end
        params.(p.name) = values;
      case 'int_array'
        params.(p.name) = int64(p.integers(:)).';
      otherwise
        error('direct_spectral:parameter', 'unsupported parameter type %s', p.type);
    end
  end
  if isfield(item, 'operation') && strcmp(item.operation, 'selector_fit')
    % Shipped generic route: a one-step RolePipeline and the step fit result
    % restored from its N4ME state. Transient fit traces are not part of the
    % state and are therefore not reported by this host.
    pipeline = n4m.RolePipeline({struct('method_id', item.method_id, 'params', params)});
    pipeline.fit(X, Y, aux);
    fitted = pipeline.stepFitResult(0);
    indices = fitted.selected_indices;
    fitted = rmfield(fitted, 'selected_indices');
    fields = fieldnames(fitted);
    outputs = cell(1, numel(fields));
    for j = 1:numel(fields)
      name = fields{j};
      value = fitted.(name);
      field = struct('name', name, 'kind', 'string_vector');
      if isnumeric(value)
        field.kind = 'double_matrix';
        field.values = arrayfun(@(k) cellstr(num2hex(double(value(k, :).'))), ...
                                1:size(value, 1), 'UniformOutput', false);
      else
        field.values = value;
      end
      outputs{j} = field;
    end
    result.status = 'ok';
    result.selected_indices = num2cell(indices(:));
    result.outputs = outputs;
    result.numeric_encoding = 'f64be-hex';
    return;
  end
  if isfield(item, 'operation') && strcmp(item.operation, 'procedure')
    if isempty(item.files.y), Y = []; end
    if isfield(item.files, 'fold_ids'), aux.fold_ids = read_categories(item.files.fold_ids); end
    if isfield(item, 'sdk_recipe')
      addpath(item.sdk_path);
      result.recipe_sha256 = hash('sha256', fileread(item.sdk_recipe));
      controllers = containers.Map();
      if isfield(item, 'sdk_chart')
        controllers(item.method_id) = @(options) struct( ...
            'run', @(x, y) n4m.procedure(item.method_id, x, options, [], y, aux, 'typed'));
        run = nirs4all.runHostPipeline(item.sdk_recipe, X, Y, [], controllers, 'operation', 'procedure');
        raw = run.values;
      else
        controllers(item.method_id) = @(options) struct( ...
            'fit', @(x, y) n4m.procedure(item.method_id, x, options, [], y, aux, 'typed'), ...
            'apply', @(generated, query) generated(strcmp({generated.name}, 'X')).value);
        run = nirs4all.runHostPipeline(item.sdk_recipe, X, Y, X, controllers);
        raw = run.state;
      end
    else
      raw = n4m.procedure(item.method_id, X, params, [], Y, aux, 'typed');
    end
    outputs = cell(1, numel(raw));
    for j = 1:numel(raw)
      entry = raw(j);
      field = struct('name', entry.name, 'kind', entry.kind);
      switch entry.kind
        case 'double_matrix'
          field.values = arrayfun(@(k) cellstr(num2hex(entry.value(k, :).')), 1:size(entry.value, 1), ...
                                  'UniformOutput', false);
        case 'scalar'
          field.value = num2hex(entry.value);
        case 'int64_vector'
          field.values = arrayfun(@(k) sprintf('%ld', k), entry.value(:), 'UniformOutput', false);
        otherwise
          field.values = num2cell(entry.value(:));
      end
      outputs{j} = field;
    end
    result.status = 'ok';
    result.outputs = outputs;
    result.numeric_encoding = 'f64be-hex';
    return
  end
  tail = struct();
  for j = 1:numel(terminal.params)
    q = at(terminal.params, j);
    if strcmp(q.type, 'double'), tail.(q.name) = hex_to_double(q.bits); else tail.(q.name) = logical(q.bool); end
  end
  if isfield(item, 'operation') && strcmp(item.operation, 'affine_stack_prediction')
    affine = n4m.procedure(item.method_id, X, params);
    out = n4m.affine_predict(Xe, affine.coefficients, affine.intercept, item.source_training_samples);
  elseif isfield(item, 'operation') && strcmp(item.operation, 'augment')
    if isfield(item, 'sdk_recipe')
      addpath(item.sdk_path);
      controllers = containers.Map();
      controllers(item.method_id) = @(options) struct( ...
          'fit', @(x, y) n4m.procedure(item.method_id, x, options, [], [], aux), ...
          'apply', @(generated, query) generated.X);
      run = nirs4all.runHostPipeline(item.sdk_recipe, X, Y, X, controllers);
      out = run.values;
      result.recipe_sha256 = hash('sha256', fileread(item.sdk_recipe));
    else
      augmented = n4m.procedure(item.method_id, X, params, [], [], aux);
      out = augmented.X;
    end
  else
    kind = 'transform';
    if isfield(item, 'operation')
      kind = item.operation;
    end
    if isfield(item, 'sdk_recipe')
      addpath(item.sdk_path);
      controllers = containers.Map();
      if strcmp(kind, 'transform')
        controllers(item.method_id) = @(params) struct( ...
            'fit', @(x, y) fit_projection(item.method_id, params, x, y, aux), ...
            'apply', @(model, query) apply_projection(model, query, evaluate_aux));
      else
        controllers(item.method_id) = @(params) struct( ...
            'fit', @(x, y) fit_classifier(item.method_id, params, x, y, numel(item.classes)), ...
            'apply', @(model, query) classifier_output(model, query, kind));
      end
      run = nirs4all.runHostPipeline(item.sdk_recipe, X, Y, Xe, controllers);
      out = run.values;
      if isfield(item, 'observe_calibration') && item.observe_calibration
        write_binary([item.output '.calibration'], run.state.transform(X).');
      end
      if isfield(item, 'observe_axis') && item.observe_axis
        fitted_result = run.state.stepFitResult(0);
        write_binary([item.output '.axis'], fitted_result.axis(:));
        result.axis_unit = fitted_result.axis_unit;
      end
      run.state.close();
      write_binary(item.output, out.');
      result.status = 'ok';
      result.rows = size(out, 1);
      result.cols = size(out, 2);
      result.recipe_sha256 = hash('sha256', fileread(item.sdk_recipe));
      return;
    end
    steps = {struct('method_id', item.method_id, 'params', params)};
    if strcmp(kind, 'transform')
      if strcmp(item.method_id, 'preprocessing.scatter.snv') && ...
          isfield(params, 'zero_spread') && strcmp(params.zero_spread, 'nan')
        result.terminal_targets = 'none';
        if isempty(item.files.y), Y = []; end
      else
        steps{end + 1} = struct('method_id', terminal.method_id, 'params', tail);
      end
    end
    model = n4m.RolePipeline(steps, {}, struct('num_threads', 1));
    cleanup = onCleanup(@() model.close()); %#ok<NASGU>
    if any(strcmp(kind, {'predict_labels', 'decision_scores', 'predict_probabilities'}))
      aux.labels = int64(Y(:));
      Y = [];
    end
    if strcmp(kind, 'retention') && isempty(item.files.y)
      Y = [];
    end
    model.fit(X, Y, aux);
    switch kind
      case 'predict'
        out = model.predict(Xe);
      case 'predict_labels'
        out = double(model.predictLabels(Xe));
        out = out(:);
      case 'decision_scores'
        out = model.decisionFunction(Xe);
      case 'predict_probabilities'
        out = model.predictProba(Xe);
      case 'retention'
        out = double(model.fitKeepMask());
        out = out(:);
      otherwise
        if isfield(evaluate_aux, 'external_parameter')
          out = model.transformWithInputs(Xe, evaluate_aux);
        else
          out = model.transform(Xe);
        end
    end
    if isfield(item, 'observe_calibration') && item.observe_calibration
      calibrated = model.transform(X);
      write_binary([item.output '.calibration'], calibrated.');
    end
    if isfield(item, 'observe_axis') && item.observe_axis
      fitted_result = model.stepFitResult(0);
      write_binary([item.output '.axis'], fitted_result.axis(:));
      result.axis_unit = fitted_result.axis_unit;
    end
  end
  write_binary(item.output, out.');
  result.status = 'ok';
  result.rows = size(out, 1);
  result.cols = size(out, 2);
catch err
  result.status = 'refused';
  result.reason = err.message;
  result.error_kind = err.identifier;
  result.native_status = [];
end
end

function model = fit_projection(method, params, x, y, aux)
if isfield(params, 'steps')
  steps = params.steps;
  if isstruct(steps), steps = num2cell(steps); end
else
  steps = {struct('method_id', method, 'params', params.selector), params.terminal};
end
model = n4m.RolePipeline(steps, {}, struct('num_threads', 1));
model.fit(x, y, aux);
end

function output = apply_projection(model, query, inputs)
if isempty(fieldnames(inputs))
  output = model.transform(query);
else
  output = model.transformWithInputs(query, inputs);
end
end

function model = fit_classifier(method, params, x, y, classes)
model = n4m.RolePipeline({struct('method_id', method, 'params', params)}, {}, struct('num_threads', 1));
model.fit(x, [], struct('labels', int64(y(:))));
actual = model.classes();
if ~isequal(double(actual(:)).', 0:classes-1)
  error('direct_spectral:classes', 'The classifier changed the declared class order.');
end
end

function out = classifier_output(model, query, kind)
switch kind
  case 'predict_labels'
    out = double(model.predictLabels(query));
    out = out(:);
  case 'decision_scores'
    out = model.decisionFunction(query);
  case 'predict_probabilities'
    out = model.predictProba(query);
  otherwise
    error('direct_spectral:output', 'Unsupported classifier output %s', kind);
end
end

function values = read_categories(path)
file = fopen(path, 'rb', 'ieee-le');
if file < 0, error('direct_spectral:input', 'cannot open %s', path); end
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
values = fread(file, Inf, '*int64');
end

function value = at(collection, k)
% jsondecode returns a struct array for uniform objects and a cell array otherwise.
if iscell(collection)
  value = collection{k};
else
  value = collection(k);
end
end

function x = matrix(path, rows, cols)
values = read_binary(path);
if numel(values) ~= rows * cols
  error('direct_spectral:input', '%s: expected %d values, got %d', path, rows * cols, numel(values));
end
x = reshape(values, cols, rows).';
end

function values = read_binary(path)
fid = fopen(path, 'rb');
if fid < 0
  error('direct_spectral:input', 'cannot open %s', path);
end
values = fread(fid, Inf, 'float64=>double', 0, 'ieee-le');
fclose(fid);
end

function write_binary(path, values)
fid = fopen(path, 'wb');
fwrite(fid, values(:), 'float64', 0, 'ieee-le');
fclose(fid);
end

function value = hex_to_double(bits)
bytes = uint8(sscanf(bits, '%2x'));
value = typecast(bytes(end:-1:1).', 'double');
end
