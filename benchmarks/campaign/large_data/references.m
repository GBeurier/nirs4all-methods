% Read row-major doubles before starting the process CPU clock.
args = argv();
method = args{1};
n = str2double(args{2});
p = str2double(args{3});
limit = str2double(args{4});
root = args{5};
warning('off', 'all');
more off;
rng(0);
set(0, 'defaultfigurevisible', 'off');
file = fopen('x', 'rb');
X = fread(file, [p n], 'double')';
fclose(file);
file = fopen('y', 'rb');
y = fread(file, [n 1], 'double');
fclose(file);

sources = getenv('N4M_PUBLISHED_SOURCES');
selectors = getenv('N4M_SELECTOR_REFERENCES');
addpath(genpath(pwd));
addpath(fullfile(root, 'bindings/octave/libPLS_1.95'));
switch method
    case 'preprocessing.alignment.cow_align'
        addpath(fullfile(root, 'benchmarks/cross_binding/qualification_drivers/published_references'));
    case 'preprocessing.alignment.icoshift_align'
        starts = 1:32:p;
        bounds = reshape([starts; min(starts + 31, p)], 1, []);
    case 'preprocessing.baselines.airpls'
        addpath(fullfile(sources, 'airpls'));
    case 'preprocessing.scatter.localized_msc'
        addpath(getenv('N4M_S17A_PSNV_MATLAB'));
        reference = mean(X);
    case 'selection.sipls'
        addpath(fullfile(selectors, 'itoolbox'));
        folds = {(1:3:n)', (2:3:n)', (3:3:n)'};
    case 'selection.spa'
        addpath(fullfile(selectors, 'gui_spa'));
        test = (0:n-1)' * 5 < n;
    case 'splitters.spxy'
        addpath(fullfile(sources, 'ios'));
end
if any(strcmp(method, {'selection.iriv', 'selection.spa'}))
    pkg load statistics;
end
file = fopen('ready', 'w');
fprintf(file, '%s', args{6});
fclose(file);
best = Inf;
start = cputime();
for repeat = 1:5
    before = cputime();
    switch method
        case 'models.specialized.ecr'
            z = ecrpred(ecr(X, y, 2, 'center', .5), X, y);
        case 'preprocessing.alignment.cow_align'
            [w, z] = cow(mean(X), X, 32, 5, [0 1 0 0 0]);
        case 'preprocessing.alignment.icoshift_align'
            [z, t, u] = icoshift(mean(X), X, bounds, 5, [0 1 0 NaN 0 0]);
        case 'preprocessing.baselines.airpls'
            z = zeros(n, p);
            for j = 1:n
                [z(j,:), d] = airPLS(X(j,:), 1e6, 2, .1, .05, 50);
            end
        case 'preprocessing.scatter.localized_msc'
            z = pmsc(X, 5, reference);
        case 'selection.iriv'
            z = iriv(X, y, 1, 2, 'center');
        case 'selection.sipls'
            z = sipls(X, y, 2, 'mean', ceil((1:p)/10), 2, [], 'manual', folds);
        case 'selection.spa'
            [z, phase2] = spa(X(~test,:), y(~test), X(test,:), y(test), 1, 6, 0);
        case 'selection.stability'
            z = mcuvepls(X, y, 2, 'center', 1000, .75);
        case 'splitters.spxy'
            [z, xt, yt, yq] = spxy(X, y, floor(.75*n));
        otherwise
            error('Unknown Octave reference');
    end
    elapsed = cputime() - before;
    used = cputime() - start;
    if used > limit
        fclose(fopen('expired', 'w'));
        break;
    end
    best = min(best, elapsed);
    file = fopen('cpu', 'w');
    fprintf(file, '%.12g', best);
    fclose(file);
    if used + 1.5 * elapsed > limit
        break;
    end
end
