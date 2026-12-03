function hdbscan_route(fixture)
data = jsondecode(fileread(fixture));
disp('N4M_DEDICATED_RUNTIME octave');
for index = 1:numel(data.cases)
    if iscell(data.cases)
        scenario = data.cases{index};
    else
        scenario = data.cases(index);
    end
    x = reshape(hex2num(char(scenario.input_hex)), scenario.cols, scenario.rows).';
    params = scenario.params;
    selection = {'eom', 'leaf'};
    result = n4m.hdbscan(x, params.min_cluster_size, params.min_samples, ...
        selection{params.selection_method + 1}, logical(params.allow_single_cluster));
    sizes = arrayfun(@(label) sum(result.labels == label), 0:numel(result.persistence)-1);
    row.id = scenario.name;
    row.labels = numbers(result.labels);
    row.cluster_sizes = numbers(sizes);
    row.membership = bits(result.membership);
    row.outlier_scores = bits(result.outlier_scores);
    row.persistence = bits(result.persistence);
    row.tree_parent = numbers(result.tree.parent);
    row.tree_size = numbers(result.tree.size);
    row.tree_label = numbers(result.tree.label);
    row.tree_lambda_birth = bits(result.tree.lambda_birth);
    row.tree_lambda_death = bits(result.tree.lambda_death);
    row.tree_stability = bits(result.tree.stability);
    fprintf('N4M_HDBSCAN_ROUTE_ROW %s\n', jsonencode(row));
end
failed = false;
try
    n4m.hdbscan([1; NaN], 2, 1);
catch
    failed = true;
end
assert(failed);
end

function values = numbers(vector)
values = num2cell(double(vector(:).'));
end

function values = bits(vector)
values = cellstr(num2hex(vector(:))).';
if isempty(vector), values = {}; end
end
