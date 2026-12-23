% The threshold of sparse_pls_da reaches the native fit.
[i, j] = ndgrid(1:30, 1:12);
labels = int32(mod((0:29)', 3));
X = sin(0.7 * i .* j) + cos(0.3 * i + j) .* j / 4;
for k = 1:3
    X(:, k) = X(:, k) + 2 * (labels == k - 1);
end
% First two rows of the predictions of the R package spls 2.3.2:
% spls(X, classes, K = 2, eta = eta, eps = 1e-10, maxstep = 5000).
eta = [0.05, 0.5, 0.8];
dropped = [3, 8, 9];
expected = [0.9970298857, 0.1994212089, -0.1964510946, 0.2718802760, 0.9937053051, -0.2655855811;
            0.8030858736, 0.3514304476, -0.1545163213, 0.1655224506, 1.0317909577, -0.1973134084;
            0.9235299047, 0.2375653487, -0.1610952533, 0.3655690720, 0.9199726966, -0.2855417685];
% The field predictions holds class indicators, so the decision values come from the coefficients.
centred = X(1:2, :) - mean(X);
for c = 1:3
    fit = n4m.sparse_pls_da(X, labels, 2, eta(c));
    assert(sum(all(fit.coefficients == 0, 2)) == dropped(c));
    values = 1 / 3 + centred * fit.coefficients;
    assert(max(abs(reshape(values', 1, []) - expected(c, :))) < 1e-9);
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
