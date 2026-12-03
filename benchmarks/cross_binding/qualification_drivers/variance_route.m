function variance_route(fixture)
tokens = strsplit(strtrim(fileread(fixture)));
cursor = 1;
seed = bitshift(uint64(1), 53) + uint64(1);
disp('N4M_DEDICATED_RUNTIME octave');
while cursor <= numel(tokens)
    name = tokens{cursor};
    header = str2double(tokens(cursor + (1:5)));
    rows = header(1);
    cols = header(2);
    width = 2 + 2 * cols;
    first = cursor + 6;
    data = reshape(str2double(tokens(first:first + rows * width - 1)), width, rows).';
    cursor = first + rows * width;
    x = data(:, 4:2:end);
    mask = [];
    clusters = [];
    if header(3), mask = logical(data(:, 3:2:end)); end
    if header(4), clusters = int64(data(:, 2)); end
    groups = int64(data(:, 1));
    result = n4m.variance_components(x, groups, clusters, mask, 0.95, header(5), seed);
    fprintf('VARIANCE %s', name);
    fprintf(' %d', [int64(result.band_status); result.valid_replicates]);
    fprintf(' %s', cellstr(num2hex(reshape(result.estimates.', [], 1))){:});
    fprintf(' %s', cellstr(num2hex(reshape(result.bounds.', [], 1))){:});
    fprintf('\n');
    failed = false;
    try
        n4m.variance_components(x, groups, [], true);
    catch
        failed = true;
    end
    assert(failed);
end
end
