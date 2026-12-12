function run_libpls(infile, outfile)
  % Run a libPLS 1.95 selector with its random calls recorded (n4m harness).
  % With params.time_repeats (timing run, no recording shadows on the path),
  % the published call alone is timed that many times.
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  methods = {'center', 'autoscaling'};
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, 0);
  for rep = 1:reps
    builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
    N4M_REC = {}; N4M_DEPTH = 0;
    t0 = tic;
    switch d.method
      case 'cars'
        F = carspls(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1}, ...
                    p.n_runs, p.select_lv, 1, p.order);
      case 'random_frog'
        F = randomfrog_pls(X, y, p.n_components, methods{p.pretreatment + 1}, ...
                           p.n_iterations, p.initial_size, 'regcoef');
      otherwise
        error('unknown method %s', d.method);
    end
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  if strcmp(d.method, 'cars')
    res = struct('W', F.W', 'RMSECV', F.RMSECV, 'vsel', F.vsel(:)' - 1, ...
                 'ratio', F.ratio, 'iterOPT', F.iterOPT - 1);
  else
    res = struct('probability', F.probability(:)', 'Vrank', F.Vrank(:)' - 1, ...
                 'RMSEP', F.RMSEP(:)', 'nVar', F.nVar(:)');
  end
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'octave', version(), ...
                                       'elapsed_ms', elapsed)));
  fclose(fid);
end
