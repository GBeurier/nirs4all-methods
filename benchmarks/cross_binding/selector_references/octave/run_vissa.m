function run_vissa(infile, outfile)
  % n4m selector draw-recording harness (benchmarks/cross_binding).
  % Runs the authors' S vissa.m with the draw-recording shadows.
  global N4M_REC N4M_DEPTH N4M_ROUNDS
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
  N4M_REC = {}; N4M_DEPTH = 0; N4M_ROUNDS = {};
  methods = {'center', 'autoscaling'};
  V = vissa(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1}, p.n_submodels, p.ratio);
  rounds = cell(1, numel(N4M_ROUNDS));
  for r = 1:numel(N4M_ROUNDS)
    R = N4M_ROUNDS{r};
    rounds{r} = struct('meanRMSECV', R.meanRMSECV(:)', 'W', R.weight', 'variable_index', R.variable_index(:)', 'minRMSECV', R.minRMSECV);
  end
  res = struct('RMSECV', V.RMSECV(:)', 'minRMSECV', V.minRMSECV, 'Variable_index', V.Variable_index', ...
               'selected', find(V.variable_index(:)')-1);
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w'); fprintf(fid, '%s', jsonencode(struct('result', res, 'rounds', {rounds}, 'calls', {rec}), 'PrettyPrint', false)); fclose(fid);
end
