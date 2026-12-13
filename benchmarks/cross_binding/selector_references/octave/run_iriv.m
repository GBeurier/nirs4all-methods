function run_iriv(infile, outfile)
  % Compare public libPLS outputs and record RNG calls for native replay.
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  methods = {'center', 'autoscaling'};
  timed = isfield(d, 'time_repeats');
  if timed
    elapsed = zeros(1, d.time_repeats + 1);
    for rep = 1:numel(elapsed)
      builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
      t0 = tic;
      evalc('iriv(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1});');
      elapsed(rep) = 1000 * toc(t0);
    end
    elapsed = elapsed(2:end);  % the first call parses the sources
    fid = fopen(outfile, 'w');
    fprintf(fid, '%s', jsonencode(struct('elapsed_ms', elapsed)));
    fclose(fid);
    return
  end
  builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
  N4M_REC = {}; N4M_DEPTH = 0;
  evalc('F = iriv(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1});');
  vars = []; pv = [];
  for j = 1:numel(F.Pvalue)
    vars = [vars, F.Pvalue{j}(1, :) - 1];
    pv = [pv, F.Pvalue{j}(2, :)];
  end
  res = struct('selected', F.SelectedVariables(:)' - 1, 'remaining', F.Remain_number(:)', ...
               'round_variables', vars, 'p_values', {arrayfun(@(v) sprintf('%.17g', v), pv, 'UniformOutput', false)});
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'octave', version())));
  fclose(fid);
end
