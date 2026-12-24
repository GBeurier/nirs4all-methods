% Defaults that the Octave wrappers have published since 1.10.0. Some differ from
% the defaults of the native roles. Both are valid settings, so a change of
% either is a change of published results. AOM-PLS, POP-PLS and robust PLS are the
% exception: every form has the defaults of the paper.
[i, j] = ndgrid(1:80, 1:12);
X = (sin(0.7 * i .* j) + cos(0.3 * i + j)) .* j / 4;
y = 10 * X(:, 2) - 5 * X(:, 5) + sin(5 * i(:, 1));
same = @(a, b) assert(a.predictions, b.predictions, 1e-10);
same(n4m.ridge_pls(X, y, 2), n4m.ridge_pls(X, y, 2, 1.0));
same(n4m.robust_pls(X, y, 2), n4m.robust_pls(X, y, 2, 4, 30));
same(n4m.recursive_pls(X, y, 2), n4m.recursive_pls(X, y, 2, 50));
same(n4m.lw_pls(X, y, 2), n4m.lw_pls(X, y, 2, 30));
same(n4m.gpr_pls(X, y, 2), n4m.gpr_pls(X, y, 2, 1.0, 1e-4));
same(n4m.sparse_simpls(X, y, 2), n4m.sparse_simpls(X, y, 2, 0.05));
same(n4m.aom_pls(X, y), n4m.aom_pls(X, y, 15, 9, 5));
same(n4m.pop_pls(X, y), n4m.pop_pls(X, y, 15, 9, 5));
defaults = {n4m.aom_pls(X, y), "aom_pop.aom_pls"; n4m.pop_pls(X, y), "aom_pop.pop_pls"};
for k = 1:2
    role = n4m.RolePipeline({struct("method_id", defaults{k, 2}, "params", struct())});
    role.fit(X, y);
    assert(defaults{k, 1}.predictions(:), role.predict(X)(:), 1e-8);
end

% Default fits centre and do not scale. With one response, PLS predictions are
% the projection on the Krylov space of X'X and X'y.
Xc = X - mean(X);
yc = y - mean(y);
basis = Xc * [Xc' * yc, (Xc' * Xc) * (Xc' * yc)];
pls = basis * (basis \ yc) + mean(y);
fits = {n4m.sparse_simpls(X, y, 2, 0), n4m.ridge_pls(X, y, 2, 0)};
for k = 1:2
    assert(fits{k}.predictions(:), pls, 1e-8);
end
printf("published wrapper defaults kept\n");
