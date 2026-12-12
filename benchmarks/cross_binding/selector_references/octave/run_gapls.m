function run_gapls(infile, outfile)
  % n4m selector draw-recording harness (benchmarks/cross_binding).
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  builtin('rand', 'state', d.seed);
  N4M_REC = {}; N4M_DEPTH = 0;
  [b, fin, sel, T] = gapls_ref(d.X, d.y(:), d.params);
  rec = N4M_REC; N4M_REC = [];
  res = struct('b', b(:)', 'fin', fin, 'sel', sel(:)', 'T', T);
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}), 'PrettyPrint', false));
  fclose(fid);
end
