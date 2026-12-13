# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

"""Run an installed selector with its package RNG and collect draw records."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


class ReferenceUnavailable(RuntimeError):
    """The live R reference is unavailable."""


def run(
    script: str,
    package: str,
    x: np.ndarray,
    y: np.ndarray,
    options: dict[str, Any],
    seed: int,
    directory: Path,
) -> dict[str, Any]:
    rscript = os.environ.get("N4M_RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        raise ReferenceUnavailable("Rscript unavailable")
    probe = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            f'quit(status=if (nzchar(system.file(package="{package}"))) 0 else 31)',
        ],
        check=False,
    )
    if probe.returncode == 31:
        raise ReferenceUnavailable(f"R {package} unavailable")
    probe.check_returncode()

    source = Path(__file__).with_name(f"{script}.R")
    request = directory / "request.json"
    response = directory / "response.json"
    request.write_text(
        json.dumps(
            {"x": x.ravel().tolist(), "y": y.tolist(), "options": options, "seed": seed}
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [rscript, "--vanilla", str(source), str(request), str(response)],
        cwd=directory,
        check=True,
    )
    result = json.loads(response.read_text(encoding="utf-8"))
    result["draws"] = [np.atleast_1d(record) for record in result["draws"]]
    return result
