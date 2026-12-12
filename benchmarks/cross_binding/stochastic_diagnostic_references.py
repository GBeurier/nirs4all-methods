# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""R reference subprocesses returning the random draws used by the package."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.qualify_draws_published import HERE, RSCRIPT, SkipCell


def run_draw_reference(script: str, inputs: dict) -> dict:
    if shutil.which(RSCRIPT) is None:
        raise SkipCell(f"{RSCRIPT} not found")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "in.json"
        target = Path(directory) / "out.json"
        source.write_text(json.dumps(inputs))
        process = subprocess.run(
            [RSCRIPT, str(HERE / script), str(source), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if process.returncode:
            if "there is no package called" in process.stderr:
                raise SkipCell(process.stderr.strip())
            raise RuntimeError(process.stderr.strip())
        return json.loads(target.read_text())
