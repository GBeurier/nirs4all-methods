function preflight_route()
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
x = [1 2 4 6 9; 2 3 5 7 11; 11 12 14 17 18; 12 13 16 20 21];
groups = [0 0 1 1];
valid = true(4, 5);
valid(4, 3) = false;
rep = n4m.preflight_repeatability(x, groups, valid);
emit('repeatability', [rep.pooled_sd; rep.icc; double(rep.n_complete_groups); double(rep.band_status)]);
noise = n4m.preflight_noise_proxy(x, 3, 1, valid);
emit('noise_proxy', [noise.band_noise; double(noise.band_counts); noise.pooled; noise.gain]);
snv = n4m.preflight_snv(x, groups, 2);
emit('grouped_snv', [reshape(snv.matrix.', [], 1); snv.error_bounds]);
near = n4m.preflight_nearest_neighbors(x, x, 3, groups, groups);
emit('nearest_neighbors', [reshape(double(near.indices.'), [], 1); reshape(near.distances.', [], 1)]);
contrast = n4m.preflight_local_contrast([1 4 9 15], near.indices, groups);
emit('contrast_continuous', cell2mat(struct2cell(contrast)));
contrast = n4m.preflight_local_contrast([0 1 1 0], near.indices, groups, true);
emit('contrast_categorical', cell2mat(struct2cell(contrast)));
emit_pairs('pairs_within', n4m.preflight_tolerance_pairs(x, 18, [], 2, groups));
emit_pairs('pairs_across', n4m.preflight_tolerance_pairs(x, 18, x, 2, groups, groups));
empty_pairs = n4m.preflight_tolerance_pairs(x, 18, x);
assert(isequal(size(empty_pairs.pairs), [0, 2]));
factors = [-4 -4 2 2 7 7 7 -4];
seed = bitshift(uint64(1), 53) + uint64(1);
association = n4m.preflight_factor_association(factors, [1 4 9 15 20 25 30 2], false, 31, seed);
emit('factor_continuous', cell2mat(struct2cell(association)));
association = n4m.preflight_factor_association(factors, [1 0 1 1 0 0 0 1], true, 31, seed);
emit('factor_categorical', cell2mat(struct2cell(association)));
end

function emit(id, values)
fprintf('PREFLIGHT %s', id);
hex = cellstr(num2hex(double(values(:))));
fprintf(' %s', hex{:});
fprintf('\n');
end

function emit_pairs(id, pairs)
emit(id, [reshape(double(pairs.pairs.'), [], 1); pairs.distances(:); ...
          double(pairs.query_flags(:)); double(pairs.reference_flags(:)); ...
          double(pairs.total_pairs); double(pairs.candidate_pairs)]);
end
