% The threshold of sparse_pls_da reaches the native fit.
[i, j] = ndgrid(1:30, 1:12);
labels = int32(mod((0:29)', 3));
X = sin(0.7 * i .* j) + cos(0.3 * i + j) .* j / 4;
for k = 1:3
    X(:, k) = X(:, k) + 2 * (labels == k - 1);
end
% First two rows of the linear discriminants on the scores of the R package spls 2.3.2:
% splsda(X, labels, K = 2, eta = eta, eps = 1e-10, maxstep = 5000).
eta = [0.05, 0.5, 0.8];
dropped = [3, 8, 9];
expected = [3.3199232259, -12.3015202591, -8.2676453824, -10.9033401768, 6.7313030956, -13.0772053344;
            0.8866394027, -3.6500310607, -11.4115276919, -5.5932606068, 6.3578827124, -14.9395414555;
            1.0324213341, -7.2290135373, -9.1477088873, -5.5555377124, 6.5245983644, -16.3133617426];
% The field predictions holds class indicators, so the decision values come from the coefficients.
centred = X(1:2, :) - mean(X);
for c = 1:3
    fit = n4m.sparse_pls_da(X, labels, 2, eta(c));
    assert(sum(all(fit.coefficients == 0, 2)) == dropped(c));
    values = fit.y_mean + centred * fit.coefficients;
    assert(max(abs(reshape(values', 1, []) - expected(c, :))) < 1e-8);
end
printf("sparse_pls_da uses its threshold\n");

% scale_y of MB-PLS gives every response the same weight.
[i, j] = ndgrid(1:30, 1:12);
X = sin(0.7 * i .* j) + cos(0.3 * i + j) .* j / 4;
k = (1:30)';
Y = [X(:, 1) + X(:, 7) + 0.1 * sin(k .^ 2), 100 * X(:, 2) + cos(5 * k)];
% First two rows of a NumPy calculation: PLS2 on the blocks divided by the root of
% their width, on the centred (and scaled) responses, back in their units.
expected = [-0.901655360655, 47.759052348898, -0.419791085003, -17.189178048957;
            0.481912299338, -43.159306869847, 0.668663444932, -68.504371549762];
for scale_y = [false, true]
    fit = n4m.mb_pls(X, Y, 2, [4, 8], scale_y);
    assert(max(abs(reshape(fit.predictions(1:2, :)', 1, []) - expected(1 + scale_y, :))) < 1e-9);
    model = n4m.fit("mb_pls", X, Y, "NumComponents", 2, "BlockSizes", [4, 8], "ScaleY", scale_y);
    values = predict(model, X(1:2, :));
    assert(max(abs(reshape(values', 1, []) - expected(1 + scale_y, :))) < 1e-9);
    assert(model.ScaleY == scale_y);
end
default = n4m.mb_pls(X, Y, 2, [4, 8]);
unscaled = n4m.mb_pls(X, Y, 2, [4, 8], false);
assert(isequal(default.coefficients, unscaled.coefficients));
printf("mb_pls uses scale_y\n");
