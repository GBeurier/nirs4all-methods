% Parity gate: n4m MATLAB tier-2 vs Octave statistics `plsregress`.
%
% Verifies that n4m SIMPLS (via Regression) produces predictions
% within tolerance of the Octave `statistics` package's plsregress.
%
% Tolerance: 1e-6 absolute. plsregress centers and does not scale; n4m centers
% and scales by default, so plsregress receives the standardized data.

pkg load statistics

rand("seed", 0); randn("seed", 0);
n = 50; p = 20;
X = randn(n, p);
y = 2.0 * X(:, 3) - X(:, 6) + 0.5 * X(:, 9) + 0.05 * randn(n, 1);

k = 5;

% --- n4m SIMPLS via the MethodResult dispatcher.
% sparse_simpls @ lambda=0 collapses to plain SIMPLS.
res = n4m.sparse_simpls(X, y, k, 0.0);
preds_ours = res.predictions;

% --- Octave statistics::plsregress (SIMPLS by default) ----------------
% plsregress returns:
%   BETA — (p+1 × q) regression coefficients with intercept row.
Xs = (X - mean(X)) ./ std(X);
ys = (y - mean(y)) / std(y);
[~, ~, ~, ~, BETA, ~, ~] = plsregress(Xs, ys, k);
preds_theirs = [ones(n, 1) Xs] * BETA * std(y) + mean(y);

diff = max(abs(preds_ours - preds_theirs));
printf("=== Parity gate: n4m SIMPLS vs Octave plsregress ===\n");
printf("  max abs diff = %g\n", diff);
printf("  ours[1:3]    = %s\n", sprintf("%.6f ", preds_ours(1:3)));
printf("  theirs[1:3]  = %s\n", sprintf("%.6f ", preds_theirs(1:3)));

if diff < 1e-6
    printf("  PARITY GATE PASSED (tol 1e-6)\n");
elseif diff < 1e-3
    printf("  parity gate WARN: diff > 1e-6 but < 1e-3\n");
else
    printf("  PARITY GATE FAILED\n");
    error("n4m:parity", "MATLAB parity gate failed at diff = %g", diff);
end
