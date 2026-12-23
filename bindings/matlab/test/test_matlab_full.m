% Comprehensive smoke test for the full MATLAB / Octave tier-1 +
% tier-2 surface (33 method-result fits + 25 portable selectors + 2
% transformers + 4 diagnostics). Each call is checked for "didn't throw + shapes
% look right"; numerical correctness is covered by the parity tests.

rand("seed", 0); randn("seed", 0);
n = 60; p = 30;
X = randn(n, p);
y = 2.0 * X(:, 3) - X(:, 6) + 0.5 * X(:, 9) + 0.05 * randn(n, 1);

% O2PLS fits two predictive components and one orthogonal component per
% block by default. Give its response block independent response channels.
Y_o2pls = [y, 1.2 * X(:, 4) + X(:, 8), X(:, 13) - 0.5 * X(:, 15), ...
           X(:, 17) + 0.25 * sin((1:n)')];

% Integer labels for classifier-style fits.
y_cls = (X(:, 1) > 0) + (X(:, 2) > 0) * 2;  % 0..3 → 4 classes
y_cls = int32(y_cls);

ok = 0; fail = 0; fail_names = {};

function check(name, fn)
    try
        fn();
        printf("  %s OK\n", name);
        evalin("caller", "ok = ok + 1;");
    catch err
        printf("  %s FAIL: %s\n", name, err.message);
        evalin("caller", "fail = fail + 1;");
        evalin("caller", sprintf("fail_names{end+1} = '%s';", name));
    end
end

printf("=== MethodResult fits ===\n");
check("sparse_simpls",        @() n4m.sparse_simpls(X, y, 5));
check("cppls",                @() n4m.cppls(X, y, 5));
check("ecr",                  @() n4m.ecr(X, y, 5));
check("weighted_pls",         @() n4m.weighted_pls(X, y, 5, ones(n, 1)));
check("robust_pls",           @() n4m.robust_pls(X, y, 5));
check("ridge_pls",            @() n4m.ridge_pls(X, y, 5));
check("continuum_regression", @() n4m.continuum_regression(X, y, 5));
check("recursive_pls",        @() n4m.recursive_pls(X, y, 5, 20));
check("n_pls",                @() n4m.n_pls(X, y, 3, 5, 6));
check("kernel_pls",           @() n4m.kernel_pls(X, y, 5));
check("o2pls",                @() n4m.o2pls(X, Y_o2pls, 2));
check("group_sparse_pls",     @() n4m.group_sparse_pls(X, y, 5, floor((0:p-1)/5)));
check("fused_sparse_pls",     @() n4m.fused_sparse_pls(X, y, 5));
check("bagging_pls",          @() n4m.bagging_pls(X, y, 5, 10));
check("boosting_pls",         @() n4m.boosting_pls(X, y, 5, 10));
check("random_subspace_pls",  @() n4m.random_subspace_pls(X, y, 5, 10, 15));
check("mb_pls",               @() n4m.mb_pls(X, y, 3, [15, 15]));
check("mir_pls",              @() n4m.mir_pls(X, y, 5));
check("missing_aware_nipals", @() n4m.missing_aware_nipals(X, y, 5));
check("pls_glm gaussian",     @() n4m.pls_glm(X, y, 5, "gaussian"));
check("lw_pls",               @() n4m.lw_pls(X, y, 3, 5));
check("sparse_pls_da",        @() n4m.sparse_pls_da(X, y_cls, 3));
check("pls_qda",              @() n4m.pls_qda(X, y_cls, 3));
check("pls_lda",              @() n4m.pls_lda(X, y_cls, 3));
check("pls_logistic",         @() n4m.pls_logistic(X, y_cls, 3));
check("pls_cox",              @() n4m.pls_cox(X, 5, abs(y) + 0.5, ones(n, 1, "int32")));
check("di_pls",               @() n4m.di_pls(X, y, 3, X(1:30, :)));
check("so_pls",               @() n4m.so_pls(X, y, [2, 2], [15, 15]));
check("rosa",                 @() n4m.rosa(X, y, 3, [15, 15]));
check("pds",                  @() n4m.pds(X, X + 0.01 * randn(n, p), 2));
check("ds",                   @() n4m.ds(X, X + 0.01 * randn(n, p)));
check("gpr_pls",              @() n4m.gpr_pls(X, y, 3));

printf("\n=== Selectors ===\n");
check("spa_select",           @() n4m.spa_select(X, y, 1, 5));
check("cars_select",          @() n4m.cars_select(X, y, 3, 5, 0, 20));
check("interval_select",      @() n4m.interval_select(X, y, 3, 5, 1));
check("stability_select",     @() n4m.stability_select(X, y, 3, [], [], [], 5));
check("uve_select",           @() n4m.uve_select(X, y, 3, [], [], 7));
check("random_frog_select",   @() n4m.random_frog_select(X, y, 3, 0, 300, 2, 5));
check("scars_select",         @() n4m.scars_select(X, y, 3, 5, 0, 10, 20));
check("ga_select",            @() n4m.ga_select(X, y, 2, 5, 30, 5, 30, 0.01, 0.5, 100, 2, 5, 60));
check("pso_select",           @() n4m.pso_select(X, y, 3, 10, 10, [], [], [], [], 7));
check("vissa_select",         @() n4m.vissa_select(X, y, 3, 5, 0, 200));
check("shaving_select",       @() n4m.shaving_select(X, y, 3, 1, 0.2, 2, 0, 4, 7));
check("bve_select",           @() n4m.bve_select(X, y, 3));
check("t2_select",            @() n4m.t2_select(X, y, 3, [0.05, 0.1], 0.75, 7));
check("wvc_select",           @() n4m.wvc_select(X, y, 3, 5));
check("wvc_threshold_select", @() n4m.wvc_threshold_select(X, y, 3, 1, 0.4));
check("emcuve_select",        @() n4m.emcuve_select(X, y, 3, [], [], [], [], 7));
check("randomization_select", @() n4m.randomization_select(X, y, 3, 30, 7));
check("bipls_select",         @() n4m.bipls_select(X, y, 3, 5));
check("sipls_select",         @() n4m.sipls_select(X, y, 3, 5, 2));
check("rep_select",           @() n4m.rep_select(X, y, 3));
check("ipw_select",           @() n4m.ipw_select(X, y, 3));
check("st_select",            @() n4m.st_select(X, y, 3, [0.1, 0.2, 0.3], 5));
% IRIV refuses a round with 4 or fewer retained variables (iriv.m cannot draw
% its binary matrix); every column of this design carries the response.
check("iriv_select",          @() n4m.iriv_select(X(:, 1:12), X(:, 1:12) * linspace(1, 2, 12)', 3, 5));
check("irf_select",           @() n4m.irf_select(X, y, 3, 0, 20, 5, 5, 2));
check("vip_spa_select",       @() n4m.vip_spa_select(X, y, 3));

% A portable selector fits its catalog selector role: the same selection as
% the role's RolePipeline step, enum integer codes, required arguments.
function portable_selector_route(X, y)
    res = n4m.cars_select(X, y, 3, 3, 1, 10, [], [], 5);
    model = n4m.RolePipeline({struct('method_id', 'selection.cars', 'params', ...
        struct('n_components', 3, 'n_folds', 3, 'pretreatment', 'autoscaling', ...
               'n_runs', 10, 'seed', 5))});
    model.fit(X, y);
    kept = model.transform(X);
    model.close();
    assert(isequal(kept, X(:, sort(res.selected_indices))));
    assert(numel(res.rmsecv_by_run) == 10);
    expect_error(@() n4m.wvc_select(X, y, 3), 'requires explicit top_k');
    expect_error(@() n4m.cars_select(X, y, 3, [], 2), 'integer code');
    expect_error(@() n4m.spa_select(X, y, 1, 5, false, true, 1), 'at most 4 arguments');
    % Position entries keep the historical 1-based convention.
    frog = n4m.random_frog_select(X, y, 3, 0, 50, 2, 5);
    assert(isequal(sort(frog.variable_rank(:))', 1:size(X, 2)));
end
function expect_error(fn, pattern)
    try
        fn();
    catch err
        assert(~isempty(strfind(err.message, pattern)), err.message);
        return;
    end
    error("n4m:smoke", "expected an error matching '%s'", pattern);
end
check("portable selector route", @() portable_selector_route(X, y));

% Without a seed: the result of seed 0 and of the role with its default.
function default_seed_route(X, y)
    same = @(a, b) assert(isequaln(a, b));
    same(n4m.uve_select(X, y, 3), n4m.uve_select(X, y, 3, [], [], 0));
    same(n4m.emcuve_select(X, y, 3), n4m.emcuve_select(X, y, 3, [], [], [], [], 0));
    same(n4m.pso_select(X, y, 3, 10, 10), n4m.pso_select(X, y, 3, 10, 10, [], [], [], [], 0));
    same(n4m.randomization_select(X, y, 3, 30), n4m.randomization_select(X, y, 3, 30, 0));
    cv = min(3, floor(size(X, 1) / 2));
    role_equals(n4m.uve_select(X, y, 3), 'selection.uve', ...
        struct('n_components', 3, 'cv', cv), X, y);
    role_equals(n4m.emcuve_select(X, y, 3), 'selection.emcuve', ...
        struct('n_components', 3), X, y);
    role_equals(n4m.pso_select(X, y, 3, 10, 10), 'selection.pso', ...
        struct('n_components', 3, 'n_swarm', 10, 'n_iterations', 10, 'cv', cv), X, y);
    role_equals(n4m.randomization_select(X, y, 3, 30), 'selection.randomization', ...
        struct('n_components', 3, 'n_permutations', 30), X, y);
end
function role_equals(res, method_id, params, X, y)
    fit = n4m.fit_diagnostics(method_id, double(X), double(y(:)), params);
    assert(isequal(res.selected_indices(:), double(fit.selected_indices(:)) + 1));
end
check("default selector seed", @() default_seed_route(X, y));

printf("\n=== Diagnostics ===\n");
check("approximate_press",    @() n4m.approximate_press(X, y, 8));
check("one_se_rule",          @() n4m.one_se_rule(rand(10, 5)));

printf("\n=== Tier-2 classdefs via fit() factory ===\n");
check("fit pls",          @() predict(n4m.fit("pls", X, y, "NumComponents", 5), X));
check("fit sparse_simpls", @() predict(n4m.fit("sparse_simpls", X, y, "NumComponents", 5), X));
check("fit cppls",        @() predict(n4m.fit("cppls", X, y, "NumComponents", 5), X));
check("fit ecr",          @() predict(n4m.fit("ecr", X, y, "NumComponents", 5, "Alpha", 0.3), X));
check("fit weighted_pls", @() predict(n4m.fit("weighted_pls", X, y, "NumComponents", 5, "Weights", ones(n, 1)), X));
check("fit robust_pls",   @() predict(n4m.fit("robust_pls", X, y, "NumComponents", 5), X));
check("fit ridge_pls",    @() predict(n4m.fit("ridge_pls", X, y, "NumComponents", 5, "Lambda", 0.1), X));
check("fit mir_pls",      @() predict(n4m.fit("mir_pls", X, y, "NumComponents", 5), X));
check("fit n_pls",        @() predict(n4m.fit("n_pls", X, y, "NumComponents", 3, "ModeJ", 5, "ModeK", 6), X));
check("fit o2pls",        @() assert(isequal( ...
    size(predict(n4m.fit("o2pls", X, Y_o2pls, "NPredictive", 2), X)), size(Y_o2pls))));
check("fit mb_pls",       @() predict(n4m.fit("mb_pls", X, y, "NumComponents", 3, "BlockSizes", [15, 15]), X));
check("fit pls_glm",      @() predict(n4m.fit("pls_glm", X, y, "NumComponents", 5), X));
check("fit bagging_pls",  @() predict(n4m.fit("bagging_pls", X, y, "NumComponents", 5, "NEstimators", 10), X));
check("fit boosting_pls", @() predict(n4m.fit("boosting_pls", X, y, "NumComponents", 5, "NEstimators", 10), X));

printf("\n=== TOTAL: %d passed, %d failed ===\n", ok, fail);
if fail > 0
    for k = 1:length(fail_names)
        printf("  FAILED: %s\n", fail_names{k});
    end
    error("n4m:smoke", "Some smoke tests failed");
end
printf("=== ALL MATLAB FULL-SURFACE SMOKE TESTS PASSED ===\n");
