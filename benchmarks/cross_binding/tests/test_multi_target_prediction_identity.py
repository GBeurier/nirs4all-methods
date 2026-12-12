"""Keep two-target WASM replay predictions bound to their sample and target identity."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding.run_sdk_prediction_variants import compare

ROOT = Path(__file__).resolve().parents[1]


def modern_node():
    """Return a Node.js executable with ES module top-level await, if available."""
    node = os.environ.get("N4M_NODE") or shutil.which("node")
    if node is None:
        return None
    version = subprocess.run(
        [node, "--version"], capture_output=True, text=True, check=False
    ).stdout
    major = version.lstrip("v").split(".")[0]
    return node if major.isdigit() and int(major) >= 18 else None


NODE = modern_node()

# Row-major output of a fake two-target role pipeline. A column-major reading
# would yield [[1, 3], [5, 2], [4, 6]] and must not compare equal.
SCRIPT = r"""
import { pathToFileURL } from "node:url";
const [root] = process.argv.slice(1);
const { compare } = await import(pathToFileURL(`${root}/pipeline_archive_evidence.mjs`));
const { sdkPredictions } = await import(pathToFileURL(`${root}/sdk_pipeline_prediction.mjs`));

const partition = (ids, offset) => ({
  x_dtype: "float32", sample_ids: ids,
  x: ids.map((_, i) => [offset + i, 0.5, -0.25]),
});
const dataset = {
  fit: { ...partition(["a", "b", "c", "d"], 0), y: [[1, 10], [2, 20], [3, 30], [4, 40]] },
  evaluate: partition(["e1", "e2", "e3"], 10),
};
const recipe = {
  language: "JavaScript", inputProfile: "matched-float32-storage-v1",
  pipeline: [{ class: "n4m:models.pls.pcr", params: { n_components: 1 } }],
};
const fake = (cols, fitted = {}) => ({
  async fit(config, input) {
    Object.assign(fitted, { config, y: input.y });
    return {
      predict: ({ rows }) => ({ rows, cols, data: Float64Array.from([1, 2, 3, 4, 5, 6].slice(0, rows * cols)) }),
      dispose() { fitted.disposed = true; },
    };
  },
});
const attempt = (f) => { try { return f(); } catch (error) { return `error: ${error.message}`; } };
const stored = (ids, values) => ({ result: { outputs: [{ name: "prediction", sample_ids: ids, values }] } });

const fitted = {};
const observed = await sdkPredictions(fake(2, fitted), {}, recipe, dataset);
const ids = dataset.evaluate.sample_ids;
const exact = stored(ids, [[1, 2], [3, 4], [5, 6]]);
let singleColumn;
try { await sdkPredictions(fake(1), {}, recipe, dataset); } catch (error) { singleColumn = error.message; }
console.log(JSON.stringify({
  observed, fittedTargets: fitted.y, disposed: fitted.disposed, singleColumn,
  exact: compare(ids, observed, exact, 0),
  permutedStorage: compare(ids, observed, stored(["e3", "e1", "e2"], [[5, 6], [1, 2], [3, 4]]), 0),
  swappedTargets: compare(ids, observed, stored(ids, [[2, 1], [4, 3], [6, 5]]), 0),
  swappedSamples: compare(ids, observed, stored(ids, [[3, 4], [1, 2], [5, 6]]), 0),
  columnMajor: compare(ids, observed, stored(ids, [[1, 3], [5, 2], [4, 6]]), 0),
  secondTarget: compare(ids, observed, stored(ids, [[1, 2], [3, 4.5], [5, 6]]), 0),
  droppedTarget: attempt(() => compare(ids, observed.map(([first]) => [first]), exact, 0)),
  scalarRows: attempt(() => compare(ids, observed.map(([first]) => first), exact, 0)),
  extraTarget: attempt(() => compare(ids, observed.map(row => [...row, 0]), exact, 0)),
  missingRow: attempt(() => compare(ids, observed.slice(1), exact, 0)),
  missingIdentity: attempt(() => compare(ids, observed, stored(["e1", "e2", "x"], [[1, 2], [3, 4], [5, 6]]), 0)),
}));
"""


@pytest.mark.skipif(
    NODE is None, reason="Node.js 18+ is required for the replay modules"
)
def test_two_target_replay_compares_each_target_by_sample_identity():
    completed = subprocess.run(
        [NODE, "--input-type=module", "-e", SCRIPT, str(ROOT)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result["observed"] == [[1, 2], [3, 4], [5, 6]]
    assert result["fittedTargets"] == [[1, 10], [2, 20], [3, 30], [4, 40]]
    assert result["disposed"] is True
    assert "columns do not match" in result["singleColumn"]
    for key in ("exact", "permutedStorage"):
        assert result[key] == {"maxAbsoluteDifference": 0, "passed": True}
    assert result["secondTarget"] == {"maxAbsoluteDifference": 0.5, "passed": False}
    for key in ("swappedTargets", "swappedSamples", "columnMajor"):
        assert (
            result[key]["passed"] is False and result[key]["maxAbsoluteDifference"] > 0
        )
    for key in ("droppedTarget", "scalarRows", "extraTarget"):
        assert "inconsistent prediction columns" in result[key]
    assert "row count differs" in result["missingRow"]
    assert "Missing or invalid prediction for e3" in result["missingIdentity"]


def test_python_route_comparison_rejects_a_broadcast_single_target():
    ids = ["e1", "e2", "e3"]
    two = {
        "outputs": [{"sample_ids": ids, "values": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}]
    }
    one = {"outputs": [{"sample_ids": ids, "values": [[1.0], [3.0], [5.0]]}]}
    swapped = {
        "outputs": [{"sample_ids": ids, "values": [[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]]}]
    }
    assert compare(two, two, 1e-12, "left", "right")["status"] == "pass"
    # A different array shape has no elementwise difference to record, so it is refused outright.
    with pytest.raises(ValueError, match="different output shapes"):
        compare(one, two, 1e-12, "left", "right")
    assert compare(swapped, two, 1e-12, "left", "right")["status"] == "fail"
    reordered = {"outputs": [{**two["outputs"][0], "sample_ids": ids[::-1]}]}
    with pytest.raises(ValueError, match="different sample identities"):
        compare(reordered, two, 1e-12, "left", "right")
    assert np.isfinite(compare(swapped, two, 1e-12, "left", "right")["value"])
