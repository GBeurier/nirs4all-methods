% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function splitter_hosts(package, request_path, out_path)
% SPLITTER_HOSTS Run planned splitter cases through the Methods Octave MEX package.
%
%   splitter_hosts(PACKAGE, REQUEST.json, OUT.json)
%
% Every case calls n4m.procedure, the generic native procedure transport of the package, on the
% exact inputs of the cohort: row-major little-endian float64 files for X and Y and an int64
% file for the sample groups. Doubles in the request are IEEE-754 bit patterns. The MEX
% returns zero-based int64 train and test indices in the order Methods reports them.
addpath(package);
request = jsondecode(fileread(request_path));
if isfield(request, 'octave_sdk'), addpath(request.octave_sdk); end
cases = request.cases;
results = cell(1, numel(cases));
for k = 1:numel(cases)
  results{k} = run_case(at(cases, k));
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

function result = run_case(item)
result = struct('id', item.id, 'route', 'octave-procedure');
try
  X = reshape(read_binary(item.files.x, 'float64=>double'), item.x_cols, item.rows).';
  Y = [];
  if ~isempty(item.files.y)
    Y = reshape(read_binary(item.files.y, 'float64=>double'), item.y_cols, item.rows).';
  end
  aux = struct();
  if ~isempty(item.files.groups)
    aux.groups = read_binary(item.files.groups, 'int64=>int64');
  end
  started = tic();
  if isfield(item, 'sdk_recipe')
    beside = {};
    if isempty(Y), Y = (0:item.rows - 1).'; end
    if isfield(aux, 'groups'), beside = {'groups', aux.groups}; end
    ids = arrayfun(@(row) sprintf('r%d', row), 1:item.rows, 'UniformOutput', false);
    run = nirs4all.run(item.sdk_recipe, nirs4all.dataset(X, Y, 'sample_ids', ids, beside{:}), ...
                       'save_artifacts', false, 'save_charts', false);
  else
    native = n4m.procedure(item.method_id, X, decode_params(item.params), [], Y, aux);
  end
  elapsed_ms = toc(started) * 1000;
  if isfield(item, 'sdk_recipe')
    result.recipe_sha256 = hash('sha256', fileread(item.sdk_recipe));
    result.fold_ranks = fold_ranks(jsondecode(nirs4all.native_json(run)).split.fold_set.folds, item.rows);
  else
    folds = cell(1, numel(native.folds));
    for f = 1:numel(native.folds)
      folds{f} = struct('train', double(native.folds(f).train(:)).', ...
                        'test', double(native.folds(f).test(:)).');
    end
    result.folds = folds;
  end
  result.status = 'ok';
  result.elapsed_ms = elapsed_ms;
catch err
  result.status = 'refused';
  result.reason = err.message;
  result.error_kind = err.identifier;
  result.native_status = [];
end
end

function values = fold_ranks(folds, n)
values = zeros(n, numel(folds));
for f = 1:numel(folds)
    train = cellfun(@(id) sscanf(id, 'r%d'), folds(f).train_sample_ids);
    test = cellfun(@(id) sscanf(id, 'r%d'), folds(f).validation_sample_ids);
    if ~isequal(sort([train(:); test(:)]), (1:n).')
        error('splitter_hosts:folds', 'The splitter did not partition the calibration rows.');
    end
    values(train, f) = 1:numel(train);
    values(test, f) = -(1:numel(test));
end
end

function params = decode_params(entries)
params = struct();
for j = 1:numel(entries)
  p = at(entries, j);
  switch p.type
    case 'int'
      params.(p.name) = p.int;
    case 'double'
      params.(p.name) = hex_to_double(p.bits);
    case 'bool'
      params.(p.name) = logical(p.bool);
    case 'enum'
      params.(p.name) = p.text;
    otherwise
      error('splitter_hosts:parameter', 'unsupported parameter type %s', p.type);
  end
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

function values = read_binary(path, precision)
fid = fopen(path, 'rb');
if fid < 0
  error('splitter_hosts:input', 'cannot open %s', path);
end
values = fread(fid, Inf, precision, 0, 'ieee-le');
fclose(fid);
end

function value = hex_to_double(bits)
bytes = uint8(sscanf(bits, '%2x'));
value = typecast(bytes(end:-1:1).', 'double');
end
