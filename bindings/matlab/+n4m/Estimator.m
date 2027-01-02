classdef Estimator < handle
    % Single native estimator. Pass a method id and parameters, or N4ME bytes.
    properties (Access = private)
        NativeHandle = uint64(0)
    end
    methods
        function obj = Estimator(id, params)
            if nargin < 2, params = struct(); end
            obj.NativeHandle = n4m.n4m_role_pipeline_mex('estimator', id, params);
        end
        function fit(obj, X, y, inputs)
            if nargin < 4, inputs = struct(); end
            n4m.n4m_role_pipeline_mex('fit', obj.NativeHandle, X, y, pack(inputs));
        end
        function out = query(obj, operation, inputs, X)
            if nargin < 3, inputs = struct(); end
            if nargin < 4, X = []; end
            out = n4m.n4m_role_pipeline_mex('query', obj.NativeHandle, operation, X, pack(inputs));
        end
        function out = fitResult(obj)
            out = n4m.n4m_role_pipeline_mex('result', obj.NativeHandle);
        end
        function out = toN4me(obj, allow)
            if nargin < 2, allow = false; end
            out = n4m.n4m_role_pipeline_mex('export', obj.NativeHandle, allow);
        end
        function delete(obj)
            if obj.NativeHandle ~= 0
                n4m.n4m_role_pipeline_mex('close', obj.NativeHandle);
                obj.NativeHandle = uint64(0);
            end
        end
    end
end

function aux = pack(aux)
named = cell(0,5);
groups = {'factors','covariates','tables','kernels','levels'};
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
        if k == 1 || k == 5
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
aux.named = named;
end
