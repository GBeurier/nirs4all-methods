function ranking_route(fixture)
fid = fopen(fixture, 'r');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fprintf('N4M_DEDICATED_RUNTIME octave\n');
while true
    id = fscanf(fid, '%s', 1);
    if isempty(id), break; end
    setup = fscanf(fid, '%d', 4);
    assert(numel(setup) == 4);
    rows = setup(3);
    cols = setup(4);
    scores = reshape(fscanf(fid, '%f', rows * cols), cols, rows).';
    present = reshape(fscanf(fid, '%d', rows * cols), cols, rows).' == 1;
    scores(~present) = NaN;
    result = n4m.rank_scores(scores, present, setup(1), setup(2) == 1);
    fprintf('N4M_RANKING_ROUTE_ROW {"id":"%s","candidates":%s,"summary":%s}\n', ...
        id, values_json(reshape(result.candidates.', 1, [])), values_json(result.summary));
end
for mask = {1, [1 2]}
    refused = false;
    try
        n4m.rank_scores([1 2], mask{1});
    catch err
        refused = strcmp(err.identifier, 'n4m:ranking');
    end
    assert(refused);
end
end

function output = values_json(values)
parts = arrayfun(@number_json, values, 'UniformOutput', false);
output = ['[' strjoin(parts, ',') ']'];
end

function output = number_json(value)
if isfinite(value)
    output = sprintf('%.17g', value);
else
    output = 'null';
end
end
