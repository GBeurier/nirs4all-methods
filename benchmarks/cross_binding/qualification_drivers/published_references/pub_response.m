% Write the outputs of a published-reference run: pub_response(workdir, outputs, versions, notes).
function pub_response(workdir, outputs, versions, notes)
  names = fieldnames(outputs);
  shapes = struct();
  for k = 1:numel(names)
    value = outputs.(names{k});
    fid = fopen(fullfile(workdir, [names{k} '.f64']), 'w');
    fwrite(fid, value', 'double', 0, 'ieee-le');
    fclose(fid);
    shapes.(names{k}) = size(value);
  end
  versions.Octave = version();
  response = struct('outputs', shapes, 'versions', versions, 'notes', notes);
  fid = fopen(fullfile(workdir, 'response.json'), 'w');
  fputs(fid, jsonencode(response, 'ConvertInfAndNaN', false));
  fclose(fid);
end
