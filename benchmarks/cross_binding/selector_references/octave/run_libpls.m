function run_libpls(infile, outfile)
  % Run a libPLS 1.95 selector with its random calls recorded (n4m harness).
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
  N4M_REC = {}; N4M_DEPTH = 0;
  methods = {'center', 'autoscaling'};
  switch d.method
    case 'cars'
      F = carspls(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1}, ...
                  p.n_runs, p.select_lv, 1, p.order);
      res = struct('W', F.W', 'RMSECV', F.RMSECV, 'vsel', F.vsel(:)' - 1, ...
                   'ratio', F.ratio, 'iterOPT', F.iterOPT - 1);
    case 'random_frog'
      F = randomfrog_pls(X, y, p.n_components, methods{p.pretreatment + 1}, ...
                         p.n_iterations, p.initial_size, 'regcoef');
      res = struct('probability', F.probability(:)', 'Vrank', F.Vrank(:)' - 1, ...
                   'RMSEP', F.RMSEP(:)', 'nVar', F.nVar(:)');
    otherwise
      error('unknown method %s', d.method);
  end
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'octave', version())));
  fclose(fid);
end
