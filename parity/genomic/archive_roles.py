"""Run with the installed Python SDK and the Methods build under test."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def exercise(directory: Path, replay: bool) -> None:
    import nirs4all as sdk
    from n4m.roles import GBLUP, RKHS, LDPrune, MarkerQC

    rng = np.random.default_rng(375)
    x = rng.binomial(2, 0.45, (24, 8)).astype(float)
    x[12:] = x[:12]
    x[:, 1] = x[:, 0]
    y = x[:, 0] - 1.5 * x[:, 2] + rng.normal(0, 0.5, len(x))
    names = [f"f{i}" for i in range(8)]
    chrom = [i // 4 for i in range(8)]
    query = rng.binomial(2, 0.45, (4, 8)).astype(float)
    for leaf, cls in (("gblup", GBLUP), ("rkhs", RKHS)):
        path = directory / (leaf + ".n4a")
        if not replay:
            data = sdk.dataset(
                x,
                y,
                feature_names=names,
                operands={"feature_groups": dict(zip(names, chrom, strict=True))},
            )
            steps = [
                {
                    "preprocessing": {
                        "class": "n4m:selection.genomic.marker_qc",
                        "params": {},
                    }
                },
                {
                    "preprocessing": {
                        "class": "n4m:selection.genomic.ld_prune",
                        "params": {},
                    },
                    "fit_inputs": {"feature_groups": {"source": True}},
                },
                {
                    "model": {"class": "n4m:models.genomic." + leaf, "params": {}},
                    "allow_training_rows_in_artifact": leaf == "rkhs",
                },
            ]
            result = sdk.run(
                steps,
                data,
                workspace_path=directory / "workspace",
                save_charts=False,
                verbose=0,
            )
            result.export(str(path))
            qc = MarkerQC().fit(x)
            ld = LDPrune().fit(qc.transform(x), feature_groups=chrom)
            est = cls().fit(ld.transform(qc.transform(x)), y)
            np.save(
                path.with_suffix(".npy"), est.predict(ld.transform(qc.transform(query)))
            )
        else:
            prediction = sdk.predict(
                str(path), sdk.dataset(query, feature_names=names), verbose=0
            )
            np.testing.assert_array_equal(
                np.asarray(prediction.values).ravel(), np.load(path.with_suffix(".npy"))
            )
            print(leaf, "archive replay passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        exercise(Path(sys.argv[1]), True)
    else:
        with tempfile.TemporaryDirectory() as work:
            exercise(Path(work), False)
            subprocess.run([sys.executable, __file__, work], check=True)
