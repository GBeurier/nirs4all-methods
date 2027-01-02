# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Collect the whole suite, then run each case with its reference interpreter."""

from __future__ import annotations

import os
import subprocess
from collections import defaultdict

import pytest

from benchmarks.cross_binding.family_evidence import _profile_runtime


def main() -> int:
    batches: dict[tuple[str, str], list[str]] = defaultdict(list)

    class Collection:
        def pytest_collection_finish(self, session: pytest.Session) -> None:
            for item in session.items:
                batches[_profile_runtime(item.nodeid)].append(item.nodeid)

    result = pytest.main(
        ["--collect-only", "-qq", "benchmarks/cross_binding/tests"],
        plugins=[Collection()],
    )
    if result:
        return int(result)
    failed = False
    for (python, library), nodes in batches.items():
        env = os.environ.copy()
        if library:
            env["R_LIBS"] = library
        print(
            f"Running {len(nodes)} tests with {python} and R_LIBS={env.get('R_LIBS', '')}",
            flush=True,
        )
        run = subprocess.run(
            [python, "-m", "pytest", "-q", "-rfE", "--tb=short", *nodes],
            env=env,
            check=False,
        )
        failed |= run.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
