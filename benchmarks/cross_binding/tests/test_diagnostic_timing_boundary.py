# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Check that each diagnostic clock evaluates only the selected prepared profile."""

import numpy as np
import pytest

pytest.importorskip("n4m")
pytest.importorskip("nirs4all")

from benchmarks.cross_binding import remeasure_diagnostic_timings as timing


def test_prepared_profile_runs_only_selected_callable_within_scope(monkeypatch):
    namespace = timing.diagnostic.sdk_diagnostic_profiles
    x = np.arange(6.0).reshape(3, 2)
    generated = []
    calls = []

    def cases(factory):
        for label in ("earlier", "selected", "later"):
            generated.append(label)

            def reference(label=label):
                calls.append(label)
                return x.sum()

            yield factory(
                "diagnostics.test",
                label,
                x,
                "reference",
                ("numpy",),
                reference,
                {},
                atol=0,
                rtol=0,
            )

    monkeypatch.setattr(namespace.live, "cases", cases)
    monkeypatch.setattr(namespace, "profiles", dict)
    recipe = {"pipeline": [{"entry": "diagnostics.test", "label": "selected"}]}
    with timing.prepared_profile(recipe):
        [selected] = list(namespace.live.cases(namespace.make_profile))
        assert selected.reference() == 15
        assert selected.reference() == 15
    assert generated == ["earlier", "selected"]
    assert calls == ["selected", "selected"]
