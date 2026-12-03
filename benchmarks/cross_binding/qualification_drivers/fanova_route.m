function fanova_route()
disp('N4M_DEDICATED_RUNTIME octave');
x = [repmat([0; 0; 1; 1], 8, 1) repmat([0; 1], 16, 1)];
a = x(:, 1);
b = x(:, 2);
targets = {2 * a + b, 2 * a + b + 3 * a .* b, repmat(2, 32, 1)};
ids = {'main_only', 'interaction', 'constant'};
for i = 1:numel(ids)
    y = targets{i};
    if i == 3
        val_x = [];
        val_y = [];
    else
        val_x = x(1:4, :);
        val_y = y(1:4);
    end
    opts = struct('num_trees', 12, 'max_order', 1 + (i > 1), ...
                  'seed', bitshift(uint64(1), 53) + uint64(1));
    fit = n4m.fanova(x, y, [0 2], [0 1; 0 1], val_x, val_y, opts);
    if isfield(fit, 'reason') && strcmp(fit.reason, 'fanova_backend_not_compiled')
        emit('backend_off', 0);
        return;
    end
    if i == 3
        assert(strcmp(fit.state, 'unavailable'));
    else
        assert(strcmp(fit.state, 'ready'));
    end
    emit(ids{i}, [reshape(fit.main_effects.', [], 1); ...
                  reshape(permute(fit.pair_effects, [3 2 1]), [], 1); ...
                  cell2mat(struct2cell(fit.diagnostics))]);
end
end

function emit(id, values)
fprintf('FANOVA %s', id);
hex = cellstr(num2hex(double(values(:))));
fprintf(' %s', hex{:});
fprintf('\n');
end
