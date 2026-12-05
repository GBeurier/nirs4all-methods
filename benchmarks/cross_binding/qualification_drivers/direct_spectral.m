% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function direct_spectral(package, request_path, out_path)
% DIRECT_SPECTRAL Fit and transform matched spectral cases through the Methods Octave MEX package.
%
%   direct_spectral(PACKAGE, REQUEST.json, OUT.json)
%
% n4m.RolePipeline is the generic estimator transport of the package. It ends with one regressor
% or classifier, so each case fits the tested step followed by the shared terminal Ridge of the
% matched transform cohort (spectral_replay_evidence.WASM_TERMINAL), exactly as role_transform.m
% does; transform() returns the input of that terminal learner, i.e. the tested step's output.
% A case without targets fits the terminal on row indices, as role_transform.R does
% (terminal_row_targets), and says so in its result. Matrices are row-major little-endian float64
% files; doubles in the request are IEEE-754 bit patterns.
addpath(package);
request = jsondecode(fileread(request_path));
cases = request.cases;
results = cell(1, numel(cases));
for k = 1:numel(cases)
  results{k} = run_case(at(cases, k), request.terminal);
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
    Xe = matrix(item.files.x_eval, item.eval_rows, item.x_cols);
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
  if ~isempty(item.files.x_target)
    aux.X_target = matrix(item.files.x_target, item.target_rows, item.x_cols);
  end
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
        params.(p.name) = cellfun(@hex_to_double, cellstr(p.list(:)), 'UniformOutput', true).';
      otherwise
        error('direct_spectral:parameter', 'unsupported parameter type %s', p.type);
    end
  end
  tail = struct();
  for j = 1:numel(terminal.params)
    q = at(terminal.params, j);
    if strcmp(q.type, 'double'), tail.(q.name) = hex_to_double(q.bits); else tail.(q.name) = logical(q.bool); end
  end
  steps = {struct('method_id', item.method_id, 'params', params), ...
           struct('method_id', terminal.method_id, 'params', tail)};
  model = n4m.RolePipeline(steps, {}, struct('num_threads', 1));
  cleanup = onCleanup(@() model.close()); %#ok<NASGU>
  model.fit(X, Y, aux);
  out = model.transform(Xe);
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
