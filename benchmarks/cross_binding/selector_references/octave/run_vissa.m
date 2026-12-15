function run_vissa(infile, outfile)
  % n4m selector draw-recording harness (benchmarks/cross_binding).
  % Runs the authors' S vissa.m with the draw-recording shadows; with
  % time_repeats (timing run, no recording shadows), the call is timed.
  global N4M_REC N4M_DEPTH N4M_ROUNDS
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  methods = {'center', 'autoscaling'};
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, 0);
  for rep = 1:reps
    builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
    N4M_REC = {}; N4M_DEPTH = 0; N4M_ROUNDS = {};
    t0 = tic;
    V = vissa(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1}, p.n_submodels, p.ratio);
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  rounds = cell(1, numel(N4M_ROUNDS));
  for r = 1:numel(N4M_ROUNDS)
    R = N4M_ROUNDS{r};
    rounds{r} = struct('meanRMSECV', R.meanRMSECV(:)', 'W', R.weight', 'variable_index', R.variable_index(:)', 'minRMSECV', R.minRMSECV);
  end
  res = struct('RMSECV', V.RMSECV(:)', 'minRMSECV', V.minRMSECV, 'Variable_index', V.Variable_index', ...
               'selected', find(V.variable_index(:)')-1);
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w'); fprintf(fid, '%s', jsonencode(struct('result', res, 'rounds', {rounds}, 'calls', {rec}, 'elapsed_ms', elapsed, 'octave', version()), 'PrettyPrint', false)); fclose(fid);
end
