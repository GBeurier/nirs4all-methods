function test_restore()
X = sin((1:24)' * (1:12) * 0.19);
y = X(:, 1) + X(:, 2);
signal = n4m.procedure('utilities.signal_type_detector', [-1 1]);
assert(signal.signal_type == 9 && signal.confidence == 0.9);
for method = {'mahalanobis','robust_mahalanobis','pca_residual','pca_leverage','isolation_forest','lof'}
    rows = strcmp(method{1}, 'lof');
    fit = n4m.Estimator('filters.x_outlier', struct('method',method{1},'n_components',3));
    fit.fit(X, []);
    assert(fit.containsTrainingRows() == rows);
    bytes = fit.toN4me(rows);
    back = n4m.Estimator(bytes);
    assert(back.containsTrainingRows() == rows && isequal(back.toN4me(rows), bytes));
    for data = {X, X(1:5,:) + 0.25}
        a = fit.query('scores', struct(), data{1});
        b = back.query('scores', struct(), data{1});
        assert(isequal(typecast(a.scores(:),'uint64'), typecast(b.scores(:),'uint64')));
        assert(a.threshold == b.threshold);
        assert(isequal(fit.getMask(data{1}), back.getMask(data{1})));
    end
    delete(fit);
    delete(back);
end
for id = {'pls_da', 'opls_da', 'pls_lda'}
    params = struct();
    if ~strcmp(id{1}, 'pls_lda')
        params.probability = 'bayes';
    end
    pipe = model(['models.classification.' id{1}], params);
    pipe.fit(X, [], struct('labels', int64(mod(0:23, 3)')));
    assert(max(abs(sum(pipe.predictProba(X), 2) - 1)) < 1e-12);
    pipe.close();
end
pipe = model('preprocessing.resampling.crop', struct('start', -4, 'end', -1));
pipe.fit(X, []);
assert(isequal(pipe.transform(X), X(:, 9:11)));
pipe.close();
pipe = model('preprocessing.wavelets.wavelet', struct('family', 'db38'));
pipe.fit(X, []);
assert(all(all(isfinite(pipe.transform(X)))));
pipe.close();
res = n4m.procedure('diagnostics.model_comparison', [(1:6)' zeros(6,1)], struct('test','wilcoxon'));
assert(res.p_value == 1/32);
res = n4m.procedure('splitters.kennard_stone', X, struct('metric','mahalanobis','pca_components',0.75));
assert(numel(res.folds) == 1);
methods = {'selection.interval_select', 'selection.uve', 'selection.cars'};
opts = {struct('scale_x', true, 'interval_width', 4), struct('preset','cai_li_shao_2008'), struct('n_runs',4)};
for i = 1:3
    pipe = model(methods{i}, opts{i});
    pipe.fit(X, y);
    assert(size(pipe.transform(X), 2) > 0);
    pipe.close();
end
res = n4m.procedure('augmentation.scattering.dead_band', X);
assert(any(any(X ~= res.X)));
for id = {'scattering.batch_effect', 'environmental.temperature'}
    res = n4m.procedure(['augmentation.' id{1}], X, struct(), [], [], struct('axis', 1400:10:1510));
    assert(any(any(X ~= res.X)));
end
end

function pipe = model(id, params)
pipe = n4m.RolePipeline({struct('method_id', id, 'params', params)});
end
