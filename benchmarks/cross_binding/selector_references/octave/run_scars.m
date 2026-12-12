function run_scars(infile, outfile)
  % n4m selector draw-recording harness (benchmarks/cross_binding).
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
  N4M_REC = {}; N4M_DEPTH = 0;
  methods = {'center', 'autoscaling'};
  F = scars_ref(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1}, p.n_loops, ...
                p.n_monte_carlo, p.sample_ratio, p.select_lv, p.order);
  res = struct('stability', F.stability', 'subsets', F.subsets', 'ratio', F.ratio, 'RMSECV', F.RMSECV, ...
               'LV', F.LV, 'iterOPT', F.iterOPT - 1, 'vsel', F.vsel - 1);
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w'); fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}), 'PrettyPrint', false)); fclose(fid);
end
