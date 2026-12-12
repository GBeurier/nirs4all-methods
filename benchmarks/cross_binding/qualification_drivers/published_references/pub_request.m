% Read the request of a published-reference run: [params, inputs] = pub_request(workdir).
% inputs.<name> is the row-major binary64 matrix stored as workdir/<name>.f64 (see common.R for the protocol).
function [params, inputs] = pub_request(workdir)
  request = jsondecode(fileread(fullfile(workdir, 'request.json')));
  params = request.params;
  inputs = struct();
  names = fieldnames(request.inputs);
  for k = 1:numel(names)
    shape = double(request.inputs.(names{k}));
    fid = fopen(fullfile(workdir, [names{k} '.f64']), 'r');
    values = fread(fid, prod(shape), 'double', 0, 'ieee-le');
    fclose(fid);
    inputs.(names{k}) = reshape(values, shape(2), shape(1))';
  end
end
