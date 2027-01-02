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
end
function check(model)
    out = model.query('predict', struct('classify','g'));
    assert(abs(out.mean(1) - 2.07636363636364) < 1e-10);
    assert(abs(out.sed(1,2) - 0.81053667219299) < 1e-10);
    v = model.query('vpredict', struct('formula','h2 ~ V1 / (V1 + V2)'));
    assert(abs(v.estimate - 271/283) < 1e-10);
end
