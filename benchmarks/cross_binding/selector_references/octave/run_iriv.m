function run_iriv(infile, outfile)
  % Run libPLS 1.95 iriv with its random calls recorded (n4m harness).
  % The recorded run calls iriv_traced, the vendored iriv.m with statements
  % that copy its intermediate values into a global (see
  % selector_references/libpls_iriv.py); a timing run (params.time_repeats,
  % no recording shadows on the path) times the vendored iriv itself.
  global N4M_REC N4M_DEPTH N4M_IRIV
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
  N4M_IRIV = struct('cv0', [], 'A', 0, 'origin', {{}}, 'replace', {{}}, 'rows', [], ...
                    'dmean', {{}}, 'h', {{}}, 'backward', [], 'removed', []);
  evalc('F = iriv_traced(X, y, p.n_components, p.n_folds, methods{p.pretreatment + 1});');
  T = N4M_IRIV;
  vars = []; pv = [];
  for j = 1:numel(F.Pvalue)
    vars = [vars, F.Pvalue{j}(1, :) - 1];
    pv = [pv, F.Pvalue{j}(2, :)];
  end
  res = struct('selected', F.SelectedVariables(:)' - 1, 'remaining', F.Remain_number(:)', ...
               'round_variables', vars, 'p_values', pv, 'initial_rmsecv', T.cv0(:)', ...
               'n_components', T.A, 'rmsecv_origin', [T.origin{:}], ...
               'rmsecv_replace', [T.replace{:}], 'rows', T.rows, 'dmean', [T.dmean{:}], ...
               'significant', [T.h{:}], 'backward_rmsecv', T.backward, ...
               'backward_removed', T.removed - 1);
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'octave', version())));
  fclose(fid);
end
