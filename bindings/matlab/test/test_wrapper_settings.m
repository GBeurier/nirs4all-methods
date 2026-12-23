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
