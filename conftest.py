# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Apply the Python suite's skip policy to every Methods test directory."""

from bindings.python.tests.conftest import (
    pytest_make_collect_report,
    pytest_runtest_makereport,
)

__all__ = ["pytest_make_collect_report", "pytest_runtest_makereport"]
