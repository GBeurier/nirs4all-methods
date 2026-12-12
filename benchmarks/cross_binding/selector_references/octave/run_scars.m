function run_scars(infile, outfile)
  % n4m selector draw-recording harness (benchmarks/cross_binding).
  % With time_repeats (timing run, no recording shadows), the call is timed.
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
    F = scars_ref(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1}, p.n_loops, ...
                  p.n_monte_carlo, p.sample_ratio, p.select_lv, p.order);
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  res = struct('stability', F.stability', 'subsets', F.subsets', 'ratio', F.ratio, 'RMSECV', F.RMSECV, ...
               'LV', F.LV, 'iterOPT', F.iterOPT - 1, 'vsel', F.vsel - 1);
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w'); fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'elapsed_ms', elapsed), 'PrettyPrint', false)); fclose(fid);
end
