% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function made = octave_library_operator(action, varargin)
% OCTAVE_LIBRARY_OPERATOR The stock BEADS, libPLS and ECR references of the timings.
%
%   Without arguments, the controller of a transformation that a nirs4all recipe names. Its parameters are `operation`, `method`
%   and `settings`, the parameters of the reference.
%   OCTAVE_LIBRARY_OPERATOR('fit', x, y, params) and ('apply', state, x) are the direct calls.
if nargin == 0
  made = nirs4all.controller('fit', @learn, 'transform', @apply);
elseif strcmp(action, 'fit')
  made = learn(varargin{:});
else
  made = apply(varargin{:});
end
end

function state = learn(x, y, params)
state = struct('operation', params.operation, 'selected', [], 'fit', []);
switch params.operation
  case 'spectra'
  case 'selection'
    state.selected = libpls_selector(params.method, params.settings, x, y);
  otherwise
    state.fit = ecr_fit(params.settings, x, y);
end
end

function values = apply(state, x)
switch state.operation
  case 'spectra'
    values = beads_apply(x);
  case 'selection'
    values = x(:, state.selected);
  otherwise
    values = (x - state.fit.x_mean) * state.fit.coefficients + state.fit.y_mean;
end
end

function selected = libpls_selector(method, params, X, Y)
Y = Y(:, 1);
switch method
  case 'selection.cars'
    rng(0, 'twister');
    model = carspls(X, Y, double(params.n_components), 5, 'center', double(params.n_iterations), 1, 0, 0);
    selected = model.vsel;
  case 'selection.iriv'
    pkg load statistics;
    rng(params.seed, 'twister');
    model = iriv(X, Y, params.n_components, params.fold, 'center');
    selected = model.SelectedVariables;
  case 'selection.random_frog'
    rng(mod(params.seed, 2^32), 'twister');
    model = randomfrog_pls(X, Y, params.n_components, 'center', params.n_iterations, params.initial_size, 'regcoef');
    selected = model.Vrank(1:params.top_k);
  case 'selection.irf'
    rng(mod(params.seed, 2^32), 'twister');
    model = irf(X, Y, params.n_iterations, params.window_size, params.initial_intervals, params.n_components, 'center');
    ranking = model.Intervalsrank(1:params.top_k);
    selected = bsxfun(@plus, ranking(:), 0:(params.window_size - 1));
  otherwise
    error('octave_reference:selector', 'Unsupported libPLS selector %s', method);
end
selected = sort(unique(selected(:)));
end

function model = ecr_fit(params, x, y)
fit = ecr(x, y, params.n_components, 'center', params.alpha);
model = struct('x_mean', mean(x, 1), 'y_mean', mean(y, 1), 'coefficients', fit.regcoef(:, end));
end

function corrected = beads_apply(x)
[row_count, width] = size(x);
corrected = zeros(row_count, width);
coordinate = -1 + (2 / (width - 1)) * (0:width-1);
for i = 1:row_count
    signal = x(i, :);
    ymin = min(signal);
    left = signal(1) - ymin;
    right = signal(end) - ymin;
    c = 0.5 * (right + left);
    b = c - left;
    parabola = ymin + b * coordinate + (c * coordinate) .* coordinate;
    [~, baseline] = beads(signal - parabola, 1, 0.005, 6, 0.15, 0.5, 0.5);
    corrected(i, :) = signal - (baseline.' + parabola);
end
end

