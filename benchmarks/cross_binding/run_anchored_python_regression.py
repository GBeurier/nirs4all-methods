# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the staged regression recipes in the Python binding and public SDK."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json


def direct(train, query, recipe):
    from n4m.roles import RolePipeline

    calibration, evaluation = (
        json.loads(path.read_bytes())["dataset"] for path in (train, query)
    )
    [step] = json.loads(recipe.read_bytes())["steps"]
    params = dict(step["params"])
    fit_inputs = params.pop("fit_inputs_v1", {})
    params.pop("unsafe_flags", None)
    x_train, x_eval = (
        np.asarray(partition["sources"][0]["array"]["values"], dtype=np.float64)
        for partition in (calibration, evaluation)
    )
    y = np.asarray(calibration["y"]["values"], dtype=np.float64)
    started = perf_counter()
    pipeline = RolePipeline.from_steps(
        [{"class": "n4m:" + step["method_id"], "params": params}]
    )
    values = pipeline.fit(x_train, y, **fit_inputs).predict(x_eval).tolist()
    return {
        "sample_ids": evaluation["sample_ids"],
        "target_names": calibration["target_names"],
        "values": values,
        "elapsed_ms": (perf_counter() - started) * 1000,
    }


def sdk(train, query, recipe, archive, library):
    import nirs4all

    started = perf_counter()
    fitted = nirs4all.run(
        pipeline=recipe,
        dataset=train,
        source_id="spectra",
        engine="native",
        native_profile="nirs4all.n4a.container.v1",
        methods_library_path=str(library),
        verbose=0,
    )
    try:
        fitted.export(archive)
        predicted = nirs4all.predict(
            model=archive,
            data={"record": query, "partition": "predict"},
            engine="native",
            methods_library_path=str(library),
            verbose=0,
        )
        if predicted.metadata["training_performed"] is not False:
            raise RuntimeError("Archive prediction unexpectedly refit the pipeline")
        [result] = predicted.metadata["replay"]["outputs"][0]["predictions"]
        return {
            "sample_ids": predicted.sample_ids,
            "target_names": result["target_names"],
            "values": predicted.y_pred.tolist(),
            "archive_sha256": predicted.metadata["archive_sha256"],
            "elapsed_ms": (perf_counter() - started) * 1000,
        }
    finally:
        fitted.close()


def main():
    from n4m._ffi import library_path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "out", "library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mode", choices=("cli", "sdk"), required=True)
    args = parser.parse_args()
    library = Path(library_path()).resolve(strict=True)
    if library != args.library.resolve(strict=True):
        raise ValueError(f"Python loaded {library}, expected {args.library}")
    args.out.mkdir(parents=True, exist_ok=True)
    with library.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.out / "native-library.sha256").write_text(f"{digest}\n")
    cases = json.loads((args.inputs / "cases.json").read_bytes())
    write_json(args.out / "cases.json", cases)
    for i, case in enumerate(cases):
        prefix = f"{i:03d}"
        paths = [
            args.inputs / f"{prefix}-{suffix}.json"
            for suffix in ("train", "test", "recipe")
        ]
        try:
            if args.mode == "cli":
                result = direct(*paths)
            else:
                result = sdk(*paths, args.out / f"{prefix}-model.n4a", library)
        except (
            ArithmeticError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            record = {"status": "refused", "reason": str(error)}
        else:
            record = {"status": "executed", **result}
        write_json(args.out / f"{prefix}-result.json", {**case, **record})


if __name__ == "__main__":
    main()
