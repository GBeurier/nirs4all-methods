function run_swpa_classification(infile, outfile, stock, shims)
  pkg load statistics
  addpath(stock, '-begin');
  addpath(shims, '-begin');
  global N4M_REC N4M_DEPTH
  inputs = jsondecode(fileread(infile));
  builtin('rand', 'state', inputs.seed);
  N4M_REC = {};
  N4M_DEPTH = 0;
  tic;
  fit = spa(inputs.X, inputs.y(:), 2, 4, columns(inputs.X), 24, 0.75, 'center', 0, 0);
  elapsed_ms = 1000 * toc;
  output = struct('p_values', fit.p, 'ordered_ranking', fit.RankedVariable - 1, ...
                  'classification_errors', fit.NPE, ...
                  'permuted_classification_errors', fit.PPE, 'components', fit.nLV);
  receipt = struct('output', output, 'draws', {N4M_REC}, 'elapsed_ms', elapsed_ms, ...
                   'octave', version());
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(receipt));
  fclose(fid);
end
