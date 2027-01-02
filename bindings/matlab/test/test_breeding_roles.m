function test_breeding_roles()
i = floor((0:15)' / 4);
j = mod((0:15)', 4);
dose = @(v) 2 * [floor(v/2) mod(v,2)];
y = mod((0:15)', 5);
for hybrid = [true false]
    aux = struct();
    if hybrid
        model = n4m.Estimator('models.genomic.hybrid_gblup',struct('variance',[1 2 .5 1]));
        X = [dose(i) dose(j)];
        aux.factors.mother = cellstr(char(65+i));
        aux.factors.father = cellstr(char(97+j));
        name = 'hybrid';
    else
        model = n4m.Estimator('models.genomic.two_stage',struct('stage_variance',[.6 1],'variance',1));
        X = dose(i);
        aux.factors.genotype = cellstr(num2str(i));
        aux.factors.trial = cellstr(num2str(floor(j/2)));
        aux.factors.block = cellstr(num2str(mod(j,2)));
        name = 'stage';
    end
    model.fit(X,y,aux);
    ref = model.query('predict',struct(),X);
    assert(max(abs(model.predict(X) - ref.mean)) < 1e-10);
    assert(abs(ref.mean(1) - (1.875 - 6/17 + hybrid*(4/11 - 10/9))) < 1e-10);
    states = {model.toN4me(true)};
    root = getenv('N4M_BREEDING_STATES');
    if ~isempty(root)
        file = fopen(fullfile(root,[name '.n4me']), 'rb');
        states{2} = fread(file, Inf, '*uint8');
        fclose(file);
    end
    for s = 1:numel(states)
        back = n4m.Estimator(states{s});
        q = back.query('predict',struct(),X);
        assert(max(abs(q.mean - ref.mean)) < 1e-10);
        delete(back);
    end
    delete(model);
end
if ~isempty(root)
    file = fopen(fullfile(root,'slopes.n4me'), 'rb');
    state = fread(file, Inf, '*uint8');
    fclose(file);
    back = n4m.Estimator(state);
    q = back.query('predict',struct('classify','g'));
    assert(abs(q.mean(1) - 1.6955042794507595) < 1e-10);
    assert(abs(q.pev(1) - 0.186002274278662) < 1e-10);
    delete(back);
end
aux = struct();
aux.factors.id = {'a','c','b'};
r = n4m.procedure('utilities.genomic.candidate_rank',[1;2;2],struct('cutoff',1),[],[],aux);
assert(isequal(double(r.order(:)),[2;1]));
X = [1 0 1;0 1 1];
aux.factors = struct();
aux.factors.chromosome = {'a','a','a'};
r = n4m.procedure('diagnostics.genomic.panel_stability',X,struct(),[],[],aux);
assert(abs(r.mean - 1/3) < 1e-12);
aux.factors = struct();
aux.factors.mother = {'a','a'};
aux.factors.father = {'b','c'};
r = n4m.procedure('utilities.genomic.inbred_parents',X,struct(),[],[],aux);
assert(all(r.ambiguous(:,3)==1));
r = n4m.procedure('utilities.genomic.parent_probabilities',X,struct(),[],[],aux);
assert(abs(r.probability_0(1,1) - 1076355/1793941) < 1e-12);
aux.factors = struct();
aux.factors.id = {'y','x'};
aux.factors.mother = {'x','a'};
aux.factors.father = {'x','b'};
r = n4m.procedure('utilities.genomic.pedigree',[],struct(),[],[],aux);
assert(max(abs(r.relationship(1,:) - [1.5 1 0.5 0.5])) < 1e-12);
aux = struct();
aux.kernels.A = {{'y','x','a','b'}, r.relationship};
aux.kernels.G = {{'x'}, 1.2};
r = n4m.procedure('utilities.genomic.single_step',[],struct('align',false),[],[],aux);
assert(abs(r.relationship(1,1) - 1.69) < 1e-12);
aux = struct();
aux.factors.id = {'y','x'};
aux.factors.mother = {'x','a'};
aux.factors.father = {'x','b'};
r = n4m.procedure('utilities.genomic.pedigree',[],struct('relationship',false,'inverse',true),[],[],aux);
assert(~isfield(r,'relationship'));
animal = n4m.Estimator('models.mixed.mixed_model', struct('random','vm(id,A)','lower',[1 0.5],'upper',[1 0.5]));
aux = struct();
aux.factors.id = {'y','x','a','b','y','x'};
aux.precisions.A = {{'y','x','a','b'}, r.inverse};
animal.fit([],[3;1;2;5;4;2],aux);
q = animal.query('predict',struct('classify','id'));
assert(max(abs(q.mean(:)' - [2.1 4.1 2.3 3.1])) < 1e-12);
delete(animal);
field = n4m.Estimator('models.mixed.mixed_model', struct('residual','ar1(column):ar1(row)', ...
    'lower',[2 0.5 0.25],'upper',[2 0.5 0.25]));
aux = struct();
aux.factors.row = {'1','2','4','1','2','4'};
aux.factors.column = {'1','1','1','2','2','2'};
field.fit([],[3;1;2;5;4;2],aux);
r = field.fitResult();
assert(abs(r.blue(1) - 2.7938388625592414) < 1e-12);
assert(isequal(r.variogram_axes(:)', {'column','row'}));
delete(field);
end
