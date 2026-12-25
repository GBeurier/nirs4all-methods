% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function test_synthesis()
% Mixtures, samplers, detector noise, ATR and the normal law of the augmenters.
% The stored references come from SciPy, NumPy and tmm (parity/synthesis_reference.py).
here = fileparts(mfilename('fullpath'));
path = fullfile(here, '..', '..', '..', 'parity', 'fixtures', 'synthesis_v1.json');
fixture = jsondecode(fileread(path));
names = fieldnames(fixture.cases);
for i = 1:numel(names)
    c = fixture.cases.(names{i});
    aux = struct();
    if isfield(c, 'axis'), aux.axis = c.axis; end
    if strcmp(c.output, 'transform')
        actual = n4m.fit_transform(c.method_id, c.X, c.X, c.params, [], aux);
    else
        result = n4m.procedure(c.method_id, c.X, c.params, [], [], aux);
        if strcmp(c.output, 'augment'), result.augment = result.X; end
        actual = double(result.(c.output));
    end
    allowed = c.tolerance(1) + c.tolerance(2) * abs(c.expected(:));
    assert(numel(actual) == numel(c.expected), names{i});
    assert(all(abs(actual(:) - c.expected(:)) <= allowed), names{i});
end
try
    n4m.procedure('augmentation.noise.detector_noise', 0.1, struct('adc_bits', 8));
catch failure
    assert(~isempty(strfind(failure.message, 'full_well')), failure.message);
    printf("synthesis: %d references of SciPy, NumPy and tmm\n", numel(names));
    return;
end
error('n4m_test:expectedRefusal', 'A converter without a range was accepted.');
end
