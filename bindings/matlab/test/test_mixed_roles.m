function test_mixed_roles()
    fit = n4m.Estimator('models.mixed.mixed_model', struct('random', '~ g'));
    y = [1;2;3;4;5;6;8;9;10;12;13;14];
    inputs.factors.g = cellstr('AAABBBCCCDDD'.');
    fit.fit([], y, inputs);
    check(fit);
    check(n4m.Estimator(fit.toN4me()));
    path = getenv('N4M_MIXED_STATE');
    if ~isempty(path)
        file = fopen(path, 'rb');
        state = fread(file, Inf, '*uint8');
        fclose(file);
        check(n4m.Estimator(state));
    end
    v = [2,0.5,1.3,1,0.3,0.8];
    model = n4m.Estimator('models.mixed.mixed_model', struct('fixed','cbind(a,b)~trait',...
        'random','us(trait):g','residual','units:us(trait)','lower',v,'upper',v));
    inputs.factors.g = cellstr('AAAABBBBCCCCDDDD'.');
    inputs.covariates.a = [1;2;3;5;4;5;7;6;8;9;10;10;10;11;13;14];
    inputs.covariates.b = [4;NaN;6;7;5;6;7;6;7;9;10;9;11;12;13;12];
    model.fit([], [], inputs);
    check_traits(model);
    check_traits(n4m.Estimator(model.toN4me()));
    path = getenv('N4M_TRAIT_STATE');
    if ~isempty(path)
        file = fopen(path, 'rb');
        state = fread(file, Inf, '*uint8');
        fclose(file);
        check_traits(n4m.Estimator(state));
    end
end
function check_traits(model)
    out = model.query('predict', struct('classify','g:trait'));
    assert(abs(out.mean(1) - 3.2743191869999486) < 1e-11);
    assert(abs(out.std_error(1) - 0.4786443434262155) < 1e-11);
end
function check(model)
    out = model.query('predict', struct('classify','g'));
    assert(abs(out.mean(1) - 2.07636363636364) < 1e-10);
    assert(abs(out.sed(1,2) - 0.81053667219299) < 1e-10);
    v = model.query('vpredict', struct('formula','h2 ~ V1 / (V1 + V2)'));
    assert(abs(v.estimate - 271/283) < 1e-10);
end
