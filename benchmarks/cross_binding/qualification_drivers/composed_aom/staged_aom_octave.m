% SPDX-License-Identifier: AGPL-3.0-or-later
function staged_aom_octave(request, output)
% Qualify staged selection through the DAG-ML and Methods MEX bindings.
calibration = jsondecode(fileread(getenv('AOM_CALIBRATION')));
scope = '';
x = []; y = []; fold_ids = []; cv = 0; model = [];
start = tic();
if strcmp(getenv('N4M_AOM_MODE'), 'sdk')
  outcome = nirs4all.runStagedSelectionPipeline(fileread(request), @invoke);
else
  outcome = dagml_staged_selection_mex(fileread(request), @invoke);
endif
timing_stream = fopen(getenv('AOM_ELAPSED_MS'), 'w');
fprintf(timing_stream, '%.17g', toc(start) * 1000);
fclose(timing_stream);
stream = fopen(output, 'w');
fprintf(stream, '%s', outcome);
fclose(stream);

function response = invoke(payload)
  task = jsondecode(payload);
  try
  reply = struct('fold_set_fingerprint', task.fold_set_fingerprint);
  switch task.operation
    case 'plan'
      scope = task.fold_set_fingerprint;
      sample_ids = task.fold_set.sample_ids;
      [present, index] = ismember(sample_ids, calibration.calibration_ids);
      assert(all(present) && numel(index) == numel(calibration.calibration_ids));
      x = calibration.x(index, :);
      y = calibration.y(index);
      fold_ids = zeros(numel(index), 1, 'int64');
      cv = numel(task.fold_set.folds);
      for j = 1:cv
        valid = ismember(sample_ids, task.fold_set.folds(j).validation_sample_ids);
        fold_ids(valid) = j - 1;
      endfor
      reply.operation = 'ready';
    case 'refit'
      assert(strcmp(scope, task.fold_set_fingerprint));
      candidate = task.candidate;
      params = describe_candidate(candidate);
      params.head = candidate.group;
      params.param = candidate.params.parameter;
      model = n4m.RolePipeline({struct('method_id', 'aom_pop.aom_chain_fixed_fit', ...
                                     'params', params)});
      model.fit(x, y);
      holdout = jsondecode(fileread(getenv('AOM_HOLDOUT')));
      prediction_stream = fopen(getenv('AOM_PREDICTIONS'), 'w');
      fprintf(prediction_stream, '%s', jsonencode(model.predict(holdout)));
      fclose(prediction_stream);
      reply.operation = 'fitted';
      reply.candidate_id = candidate.id;
      reply.model = struct('handle', 1, 'kind', 'model', 'owner_controller', 'controller:methods.aom');
    case {'screen', 'exact_score'}
      assert(strcmp(scope, task.fold_set_fingerprint));
      reply.operation = 'scores';
      reply.scores = cell(numel(task.candidates), 1);
      for j = 1:numel(task.candidates)
        candidate = task.candidates(j);
        params = describe_candidate(candidate);
        params.chain_offsets = [0, numel(params.op_kinds)];
        params.cv = cv;
        params.heads = candidate.group;
        params.ridge_lambdas = [];
        params.pls_components = [];
        if strcmp(candidate.group, 'ridge')
          params.ridge_lambdas = candidate.params.parameter;
        else
          params.pls_components = candidate.params.parameter;
        endif
        if isfield(task, 'policy')
          params = overlay(params, task.policy);
        endif
        result = n4m.procedure('aom_pop.aom_chain_scores', x, params, [], y, ...
                               struct('fold_ids', fold_ids));
        assert(result.score_only == 1 && rows(result.candidate_scores) == 1);
        reply.scores{j} = struct('candidate_id', candidate.id, 'loss', result.candidate_scores(1, 5));
      endfor
    otherwise
      error('Unknown staged selection operation');
  endswitch
  response = jsonencode(reply);
  catch problem
    fprintf(stderr, "%s: %s\n", task.operation, problem.message);
    rethrow(problem);
  end_try_catch
endfunction
endfunction

function params = describe_candidate(candidate)
  chain = candidate.params.chain;
  operators = struct('identity', 0, 'finite_difference', 15, 'detrend_poly', 7);
  kinds = [];
  offsets = 0;
  parameters = [];
  for j = 1:rows(chain)
    entry = chain{j};
    kind = entry{1};
    if ischar(kind), kind = operators.(kind); endif
    kinds(end+1) = kind;
    parameters = [parameters, entry{2}(:).'];
    offsets(end+1) = numel(parameters);
  endfor
  params = struct('op_kinds', kinds, 'param_offsets', offsets, 'chain_params', parameters, ...
                  'scale_x', false, 'scale_y', false);
  if isfield(candidate.params, 'fit')
    params = overlay(params, candidate.params.fit);
  endif
endfunction

function params = overlay(params, settings)
  names = fieldnames(settings);
  for j = 1:numel(names)
    name = names{j};
    params.(name) = settings.(name);
  endfor
endfunction
