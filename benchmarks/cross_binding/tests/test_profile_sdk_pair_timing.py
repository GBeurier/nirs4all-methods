# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The public SDK owns its profiled frames in a wheel and in a checkout."""

import cProfile

import pytest

from benchmarks.cross_binding.profile_sdk_pair_timing import _sdk_profile


def test_sdk_frames_use_paths_relative_to_the_loaded_package():
    pytest.importorskip("nirs4all")
    from nirs4all.pipeline.engine import resolve_engine

    profile = cProfile.Profile()
    profile.runcall(resolve_engine, "dag-ml")
    report = _sdk_profile(profile, limit=10)

    assert "nirs4all" in report["exclusive_ms_by_package"]
    assert any(
        row["function"].startswith("nirs4all/pipeline/engine.py:")
        and row["function"].endswith("(resolve_engine)")
        and row["calls"] == 1
        for row in report["top_sdk_functions"]
    )
