% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function test_transfer_choice()
% The stored rankings come from NumPy, SciPy and PyWavelets (parity/transfer_choice_reference.py).
here = fileparts(mfilename('fullpath'));
path = fullfile(here, '..', '..', '..', 'parity', 'fixtures', 'transfer_choice_v1.json');
fixture = jsondecode(fileread(path));
names = fieldnames(fixture.cases);
for i = 1:numel(names)
    c = fixture.cases.(names{i});
    result = n4m.procedure('utilities.transfer_choice', c.source, c.params, c.target);
    assert(numel(result.scores) == numel(c.scores), names{i});
    assert(all(abs(result.scores(:) - c.scores(:)) <= fixture.tolerance), names{i});
    first = 1:c.chain_offsets(2);
    assert(isequal(double(result.chain_steps(first))(:), c.chain_steps(first)(:)), names{i});
    assert(isequal(double(result.left_out(:)), c.left_out(:)) || (isempty(result.left_out) && isempty(c.left_out)), names{i});
    assert(numel(result.candidates) == 18, names{i});
end
try
    n4m.procedure('utilities.transfer_choice', ones(4, 3), struct(), ones(1, 3));
catch failure
    assert(~isempty(strfind(failure.message, 'two rows of each')), failure.message);
    printf("transfer choice: %d rankings of NumPy, SciPy and PyWavelets\n", numel(names));
    return;
end
error('n4m_test:expectedRefusal', 'One row of the second instrument was accepted.');
end
