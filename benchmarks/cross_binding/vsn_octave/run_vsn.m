% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args = argv();
addpath(args{1});
global vsn_original_randi vsn_draw_file;
vsn_original_randi = @randi;
warning("off", "Octave:shadowed-function");
addpath(fileparts(mfilename("fullpath")), "-begin");

X = dlmread("train.csv", ",");
query = dlmread("held-out.csv", ",");
opt = struct("ncouples", str2double(args{4}), "niterations", str2double(args{5}));
if str2double(args{2}) == 0
    opt.nparameters = "auto";
    opt.tolerance = "auto";
else
    opt.nparameters = str2double(args{2});
    opt.tolerance = str2double(args{3});
end

rng(str2double(args{6}), "twister");
vsn_draw_file = fopen("draws.txt", "w");
assert(vsn_draw_file >= 0);
[training, fitted] = vsn(X, opt);
% Leave logging active across application to detect unexpected random calls.
held_out = vsn(query, fitted);
fclose(vsn_draw_file);
vsn_draw_file = [];

dlmwrite("training-result.csv", training, "precision", "%.17g");
dlmwrite("held-out-result.csv", held_out, "precision", "%.17g");
dlmwrite("weights.csv", fitted.weights, "precision", "%.17g");
dlmwrite("resolved.csv", [fitted.nparameters, fitted.tolerance], "precision", "%.17g");
fprintf("Octave %s\n", version());
