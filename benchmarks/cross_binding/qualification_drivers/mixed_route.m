function mixed_route()
disp('N4M_DEDICATED_RUNTIME octave');
i = repelem((0:5).', 4);
j = repmat((0:3).', 6, 1);
x = [ones(24, 1) j - 1];
offsets = [-2; .5; 1.5; -1; 2; 0];
y = 3 + 2 * (j - 1) + offsets(i + 1) + (mod(i * 3 + j * 5, 7) - 3) / 8;
groups = bitshift(int64(1), 53) + int64(i) + int64(1);
ids = {'ml', 'reml', 'rank_deficient'};
for index = 1:numel(ids)
    if index == 3, x(:, 2) = 1; end
    fit = n4m.mixed_effects(x, y, groups, struct('reml', index ~= 1));
    if isfield(fit, 'reason') && strcmp(fit.reason, 'mixed_effects_backend_not_compiled')
        emit('backend_off', 0);
        return;
    end
    if index == 3
        assert(strcmp(fit.state, 'unavailable'));
    else
        assert(strcmp(fit.state, 'ready'));
    end
    emit(ids{index}, [fit.beta; reshape(fit.covariance.', [], 1); fit.standard_errors; ...
        fit.variances; cell2mat(struct2cell(fit.diagnostics))]);
end
end

function emit(id, values)
fprintf('MIXED %s', id);
hex = cellstr(num2hex(double(values(:))));
fprintf(' %s', hex{:});
fprintf('\n');
end
