function preflight_pca_summary()
disp('N4M_DEDICATED_RUNTIME octave');
for rows = [4 2]
    x = reshape([1 2 0 3 5 6 9 12], 8 / rows, rows).';
    p = n4m.preflight_pca(x, 2);
    id = 'pca_tall';
    if rows == 2, id = 'pca_wide'; end
    emit(id, [reshape(p.scores.', [], 1); reshape(p.loadings.', [], 1); ...
              p.eigenvalues; p.full_moments; p.resolution; p.unresolved]);
end
emit('summary', n4m.preflight_summary([-4 NaN 6 9 0], [true false true false true]));
empty = n4m.preflight_summary([]);
assert(isnan(empty(4)));
refused = false;
try
    n4m.preflight_summary([1 2 3], true);
catch err
    refused = strcmp(err.identifier, 'n4m:diagnostic_statistics');
end
assert(refused);
end

function emit(id, values)
fprintf('PREFLIGHT %s', id);
hex = cellstr(num2hex(double(values(:))));
fprintf(' %s', hex{:});
fprintf('\n');
end
