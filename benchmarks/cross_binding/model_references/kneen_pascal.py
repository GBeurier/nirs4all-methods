# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compile and run the Kneen–Annegarn FitBack variants using Free Pascal."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, SkipCell

LISTING = Path(__file__).with_name("kneen_fitback.pas")
WIDTH = "Width :=Round((((WidthE-Cenergy)/menergy)+fitconst)/2);"


def spectrum() -> np.ndarray:
    """Nonnegative counts whose largest possible 16-bit smoothing sum fits."""
    i = np.arange(1024)
    values = 12 + i // 32 + 28 * (i % 137 < 19) + ((i * 13) % 17)
    return values.astype(np.float64).reshape(1, -1)


def run_pascal(
    x: np.ndarray, *, corrected: bool, clamp_width: bool
) -> subprocess.CompletedProcess:
    compiler = shlex.split(os.environ.get("N4M_FPC", "fpc"))
    if not shutil.which(compiler[0]):
        raise SkipCell("Free Pascal is not installed")
    listing = LISTING.read_text()
    if corrected:
        # Reverse only the two comparisons. The sentinels and loops are unchanged.
        listing = listing.replace("T1[i] <Spec[i+j]", "T1[i] >Spec[i+j]")
        listing = listing.replace("T2[i] >T1[i+j]", "T2[i] <T1[i+j]")
    if clamp_width:
        # Optional domain extension for negative widths in the printed calibration.
        listing = listing.replace(WIDTH, WIDTH + "\n      if Width < 0 then Width := 0;")
    with TemporaryDirectory(prefix="n4m-kneen-") as work:
        directory = Path(work)
        source = directory / LISTING.name
        source.write_text(listing)
        subprocess.run(
            [*compiler, f"-FE{work}", f"-FU{work}", str(source)],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        )
        return subprocess.run(
            [str(directory / source.stem)],
            input="".join(f"{int(value)}\n" for value in x.ravel()),
            capture_output=True,
            text=True,
            check=False,
        )


def cases():
    compiler = shlex.split(os.environ.get("N4M_FPC", "fpc"))
    x = spectrum()
    params = {"profile": "kneen_1996"}

    def reference():
        result = run_pascal(x, corrected=True, clamp_width=True)
        result.check_returncode()
        background = np.fromstring(result.stdout, sep=" ").reshape(x.shape)
        version = subprocess.check_output([*compiler, "-iV"], text=True).strip()
        return {"outputs": {"corrected": x - background}, "versions": {"fpc": version}}

    def native():
        from n4m import roles

        return {"corrected": roles.RollingBall(**params).fit_transform(x)}

    yield Case(
        "preprocessing.baselines.rolling_ball",
        "pascal-kneen-annegarn-fitback-corrected",
        "secondary",
        "Kneen and Annegarn FitBack / SetWidth with corrected comparisons",
        "1024-channel-integer-counts",
        reference,
        native,
        {"corrected": "corrected"},
        params,
        "Reverse the two printed comparisons and clamp negative widths to zero.",
    )
