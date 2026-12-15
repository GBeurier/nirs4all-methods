# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Dispatch named AOM recipes through the pinned Core lowering and generic DAG."""

import json
import os
import subprocess


def lower(payload: str, environment=os.environ) -> str:
    """Return Core's serialized StagedSelectionRequest for the public recipe."""
    return subprocess.check_output(
        [environment["N4M_AOM_HOST"], "--lower"],
        input=payload,
        text=True,
        env=environment,
    )


def execute_staged_selection_json(payload, controller):
    from dag_ml import execute_staged_selection_json as execute

    return execute(lower(payload), controller)


def host_fixtures(fixtures, environment):
    """Keep the original public recipe alongside the exact request sent to DAG."""
    return [
        {
            **row,
            "recipe": row["request"],
            "request": json.loads(lower(json.dumps(row["request"]), environment)),
        }
        for row in fixtures
    ]
