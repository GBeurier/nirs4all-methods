% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% N-PLS of the authors' N-way Toolbox 3.5 (Bro 1996): npls fits the calibration rows, npred
% predicts held-out rows. Arrays arrive as raw little-endian binary64 files (column-major).
function npls_octave(directory)
  job = jsondecode(fileread(fullfile(directory, 'in.json')));
  addpath(job.params.toolbox);
  shapes = job.shapes;
  X = read_array(directory, 'X', shapes.X);
  y = read_array(directory, 'y', shapes.y);
  Xt = read_array(directory, 'Xt', shapes.Xt);
  factors = job.params.ncomp;
  % Calibration centring of both arrays across the first mode, as the toolbox documents.
  x_mean = mean(X, 1);
  Xc = X - repmat(x_mean, [size(X, 1), 1, 1]);
  Xtc = Xt - repmat(x_mean, [size(Xt, 1), 1, 1]);
  y_mean = mean(y(:));
  [Xf, Yf, Core, B] = npls(Xc, y(:) - y_mean, factors, NaN);
  prediction = npred(Xtc, factors, Xf, Yf, Core, B, NaN) + y_mean;
  write_array(directory, 'predictions', prediction(:));
  fid = fopen(fullfile(directory, 'out.json'), 'w');
  fprintf(fid, '{"shapes":{"predictions":[%d]},"versions":{"octave":"%s","nway_toolbox":"3.5"}}', numel(prediction), version());
  fclose(fid);
end

function value = read_array(directory, name, shape)
  fid = fopen(fullfile(directory, [name '.f64']), 'rb');
  raw = fread(fid, Inf, 'double', 0, 'ieee-le');
  fclose(fid);
  shape = double(shape(:))';
  if numel(shape) == 1
    shape = [shape 1];
  end
  value = reshape(raw, shape);
end

function write_array(directory, name, value)
  fid = fopen(fullfile(directory, ['out_' name '.f64']), 'wb');
  fwrite(fid, value, 'double', 0, 'ieee-le');
  fclose(fid);
end
