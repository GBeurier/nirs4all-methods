# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Seal compatible SDK alternatives on an existing, exact spectral scope."""

import json
import shutil
from collections.abc import Callable, Iterable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)


def stage_libraries(
    preview: Path, out: Path, core: Path, node: str, methods: Iterable[str], tested_node: str,
    measure: Callable[[dict, dict, dict, float], tuple[dict, dict] | None],
    replay: Callable[[Path], None],
) -> None:
    """Produce an independently projectable stage with the original host receipts."""
    from benchmarks.cross_binding.stage_spectral_sdk_preview import spectral_pair

    index = json.loads((preview / "index.json").read_bytes())
    entries = {method: index[method] for method in methods}
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as work:
        root = Path(work) / "preview"
        shutil.copytree(preview / "runtime", root / "runtime")
        for method, entry in entries.items():
            source = preview / method
            destination = root / method
            shutil.copytree(source, destination)
            recorded = json.loads((source / "comparison-index.json").read_bytes())
            runs = []
            for case in entry["cases"]:
                reference_path = preview / case["reference"]
                reference, binding = read_archives([reference_path, preview / case["native"]], core, node)
                with ZipFile(reference_path) as bundle:
                    raw = bundle.read("dataset.json")
                if sha256(raw).hexdigest() != reference["datasetSha256"]:
                    raise ValueError(f"{method}/{case['id']}: dataset changed during measurement")
                dataset = json.loads(raw)
                measured = measure(reference, binding, dataset, case["tolerance"])
                if measured is not None:
                    run, comparison = measured
                    runs.append({"id": case["id"], "inputs": dataset, "runs": [run], "comparisons": [comparison]})
            if not runs:
                raise ValueError(f"{method}: no compatible alternative for the staged cases")
            sealed = Path(work) / method
            collect({"method_id": method, "cases": runs}, tested_node, sealed, core, node)
            receipts = {case["id"]: case for case in json.loads((sealed / "comparison-index.json").read_bytes())["cases"]}
            for case in entry["cases"]:
                identifier = case["id"]
                if identifier not in receipts:
                    continue
                added = receipts[identifier]
                existing = next(row for row in recorded["cases"] if row["id"] == identifier)
                (alternate,) = added["runs"]
                if any(run["id"] == alternate["id"] for run in existing["runs"]):
                    raise ValueError(f"{method}/{identifier}: the alternative is already attached")
                for file in (sealed / identifier).iterdir():
                    shutil.copy2(file, destination / identifier / file.name)
                replay(destination / alternate["archive"])
                existing["comparisons"][0].setdefault("left", "python-binding")
                existing["comparisons"][0].setdefault("right", "python-reference")
                existing["comparisons"].extend(added["comparisons"])
                existing["runs"].extend(added["runs"])
                projected, verified = spectral_pair(destination, method, existing, core, node)
                if verified["comparison"] != case["comparison"]:
                    raise ValueError(f"{method}/{identifier}: the original parity result changed")
                scenario = next(row for row in entry["scenarios"] if row["id"] == identifier)
                scenario["libraries"] = projected["libraries"]
                case["libraryArchives"] = verified["libraryArchives"]
            write_json(destination / "comparison-index.json", recorded)
        write_json(root / "index.json", entries)
        root.rename(out)
