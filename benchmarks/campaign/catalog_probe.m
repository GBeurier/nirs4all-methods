function catalog_probe()
% Apply the public Octave SDK refit to an independent evaluation set.
while true
    try, root=input('', 's'); catch, return; end
    if ~ischar(root), return; end
    try
        r=jsondecode(fileread(fullfile(root,'request')));
        file=fopen(fullfile(root,'probe'),'rb','ieee-le');
        x=reshape(fread(file,Inf,'double'),[],numel(r.ids)).';
        fclose(file);
        operands=[];
        if isfield(r,'operands'), operands=nirs4all.internal.fromJSON(r.operands); end
        started=tic;
        model=nirs4all.run(r.pipeline,nirs4all.dataset(r.dataset,[],'operands',operands),'saveArtifacts',false);
        text=nirs4all.nativeJSON(nirs4all.predict(model,x,'sampleIds',r.ids));
        cell=struct('status','pass','elapsed_ns',round(toc(started)*1e9));
        file=fopen(fullfile(root,'result'),'w');
        fprintf(file,'%s',text);
        fclose(file);
    catch err
        cell=struct('status','fail','reason',err.message);
    end
    fprintf('CATALOG %s\n',jsonencode(cell));
    fflush(stdout);
end
end
