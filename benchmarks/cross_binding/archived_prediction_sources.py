# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Select archived Python SDK regressions for a host replay and attest their estimator inputs.

The matched cohort seals a portable ``python-dev-release`` archive that records the
effective estimator inputs and is bound to a matched receipt. A staged SDK archive such as
an original AOM or POP role records neither. A host replay of such an archive keeps the
archive byte for byte and names it by SHA-256, so the two things a host runner needs are:

* the cases of an index whose source archive carries a given run name, with or without a
  matched receipt, and
* the proof that the matrices the host receives are the ones the Python SDK fitted. When
  the archive recorded them they must match. When it did not, the Python SDK reproduces the
  archived result exactly in its recorded runtime and the matrices of that refit are the
  proof; the host receipt then carries that replay.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

PORTABLE_RUN = "python-dev-release"
# The SDK's refit recorder is process-global: replays must not overlap, whatever the host worker pool does.
REPLAY_LOCK = threading.Lock()


def archived_cases(index: dict, *, methods=None, cases=None, source_run: str = PORTABLE_RUN,
                   matched: bool = True, kinds=("prediction",)) -> Iterator[tuple[str, dict]]:
    """Yield (method, case) for the indexed cases whose primary archive is ``<source_run>.n4a``."""
    requested = set(cases or ())
    for method, entry in sorted(index.items()):
        if methods and method not in methods:
            continue
        for case in entry["cases"]:
            if case.get("kind") not in kinds or Path(case["native"]).stem != source_run:
                continue
            if matched and not case.get("matchedReceipt"):
                continue
            if requested and f"{method}/{case['id']}" not in requested:
                continue
            yield method, case


def attest_effective_inputs(source: dict, data: dict, sdk_runtime: dict | None, effective: dict) -> dict | None:
    """Prove that ``effective`` are the matrices of the archived Python final fit.

    Returns None when the archive recorded them and they match, else the Python refit receipt
    of the exact archived run. Raises when they differ or when no proof is available.
    """
    from benchmarks.cross_binding.cpp_pipeline_prediction import (
        replay_sdk_prediction_source,
    )
    from benchmarks.cross_binding.pipeline_qualification import (
        prediction_runtime_identity,
    )

    recorded = prediction_runtime_identity(source["run"]["runtime"]).get("effective_input_sha256")
    refit = None
    if recorded is None:
        if sdk_runtime is None:
            raise ValueError(f"{source['run']['scenario']}: the archive recorded no effective inputs; "
                             "provide the pinned Python SDK runtime to replay its refit")
        with REPLAY_LOCK:
            recorded = replay_sdk_prediction_source(source, data, sdk_runtime)["effective_input_sha256"]
        refit = {"source_archive_sha256": source["sha256"], "sdk_git_commit": sdk_runtime["sdk_git_commit"],
                 "dataset_sha256": source["datasetSha256"], "effective_input_sha256": recorded}
    if recorded != effective:
        raise ValueError("The archive did not record the same estimator inputs" if refit is None
                         else f"{source['run']['scenario']}: the host inputs differ from the archived Python refit")
    return refit
