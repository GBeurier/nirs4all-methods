% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function test_paired_bootstrap()
% The stored cases come from scipy.stats.bootstrap (parity/paired_bootstrap_reference.py).
here = fileparts(mfilename('fullpath'));
path = fullfile(here, '..', '..', '..', 'parity', 'fixtures', 'paired_bootstrap_v1.json');
fixture = jsondecode(fileread(path));
names = fieldnames(fixture.cases);
for i = 1:numel(names)
    c = fixture.cases.(names{i});
    y = [];
    options = struct();
    if isfield(c, 'y'), y = c.y(:); end
    if isfield(c, 'groups'), options.groups = int64(c.groups(:)); end
    result = n4m.procedure('diagnostics.paired_bootstrap', c.X, c.params, [], y, options);
    found = [result.difference; result.interval(:); result.standard_error];
    expected = [c.difference; c.interval(:); c.standard_error];
    assert(all(abs(found - expected) <= fixture.tolerance), names{i});
end
try
    n4m.procedure('diagnostics.paired_bootstrap', ones(4, 3));
catch failure
    assert(~isempty(strfind(failure.message, 'two columns')), failure.message);
    printf("paired bootstrap: %d intervals of scipy.stats.bootstrap\n", numel(names));
    return;
end
error('n4m_test:expectedRefusal', 'Three models were accepted.');
end
