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
        args={'save_artifacts',false};
        if isfield(r,'prediction_names'), args=[args {'prediction_names',r.prediction_names}]; end
        started=tic;
        model=nirs4all.run(r.pipeline,nirs4all.dataset(r.dataset,[],'operands',operands),args{:});
        if ~isempty(model.blocks)
            blocks=cells(model.blocks);
            refit=blocks{end};
            assert(isequal(refit.prediction_names(:),r.prediction_names(:)));
            fitted=refit.fitted;
            fitted.states=cells(fitted.states);
            fitted.recipe.pipeline=cells(fitted.recipe.pipeline);
            request=struct('fitted',fitted,'x',x);
            if isfield(r,'probabilities') && r.probabilities, request.probabilities=true; end
            [~,text]=nirs4all.command('role-apply',struct('methods_library',getenv('N4M_LIBRARY_PATH')),request);
        else
            text=nirs4all.native_json(nirs4all.predict(model,x,'sample_ids',r.ids));
        end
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

function v=cells(v)
if ~iscell(v), v=num2cell(v); end
end
