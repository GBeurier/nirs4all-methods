function test_relative_gain()
baseline = [2 2 NaN];
candidate = [1 1 NaN];
present = [true true false];
gain = n4m.paired_relative_gain(baseline, candidate, present, [1e-16 1 NaN]);
assert(isequal([gain.n gain.mean_gain gain.sample_sd gain.pooled_gain ...
    gain.tau_squared gain.q gain.i_squared], [2 .5 0 .5 0 0 0]));
assert(abs(gain.standard_error / 1e-8 - 1) < 1e-14);
gain = n4m.paired_relative_gain(baseline, candidate, present);
assert(isnan(gain.pooled_gain));
for mask = {[1 1 1], [1 2 0], 1}
    refused = false;
    try
        n4m.paired_relative_gain(baseline, candidate, mask{1});
    catch err
        refused = strcmp(err.identifier, 'n4m:relative_gain');
    end
    assert(refused);
end
fprintf('GNU Octave/MATLAB paired relative gain: mask, variance and refusal OK\n');
end
