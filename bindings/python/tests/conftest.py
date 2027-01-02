# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""``N4M_REQUIRE_REFERENCES=1`` turns every skipped test into a failure.

A missing reference package otherwise hides the comparison behind a green run.
GitHub Actions and the local qualification set it, see docs/dev/testing.md.
"""

from __future__ import annotations

import os

import pytest

STRICT = os.environ.get("N4M_REQUIRE_REFERENCES") == "1"


def _refuse(report) -> None:
    if STRICT and report.skipped and not hasattr(report, "wasxfail"):
        report.outcome = "failed"
        report.longrepr = f"skipped although every reference is required: {report.longrepr}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport():
    outcome = yield
    _refuse(outcome.get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report():
    outcome = yield
    _refuse(outcome.get_result())
