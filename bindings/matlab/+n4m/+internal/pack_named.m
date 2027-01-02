function aux = pack_named(aux)
% Package labelled estimator and procedure views for the common MEX adapter.
named = cell(0,5);
groups = {'factors','covariates','tables','kernels','precisions','levels'};
for k = 1:numel(groups)
    key = groups{k};
    if ~isfield(aux,key), continue; end
    group = aux.(key);
    aux = rmfield(aux,key);
    fields = fieldnames(group);
    for j = 1:numel(fields)
        name = fields{j};
        v = group.(name);
        rows = {}; cols = {}; kind = k;
        if k == 1 || k == 6
            kind = 1;
            [rows,~,codes] = unique(cellstr(v));
            v = int64(codes(:) - 1);
        elseif k >= 3
            rows = v{1};
            if numel(v) == 3, cols = v{3}; end
            v = v{2};
        end
        named(end+1,:) = {kind,name,v,rows,cols};
    end
end
for key = {'classify','formula'}
    if isfield(aux,key{1})
        named(end+1,:) = {1,['.' key{1}],int64(0),{aux.(key{1})},{}};
        aux = rmfield(aux,key{1});
    end
end
if ~isempty(named), aux.named = named; end
end
