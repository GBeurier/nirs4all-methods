"""Check the identity checks and comparisons of the R and Octave transform hosts."""

import json

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_matched_transform_hosts import (
    DIRECT,
    LIVE,
    SOURCE,
    WASM,
    comparisons,
    host_run,
    run_host,
    stage,
)
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL, digest
from benchmarks.cross_binding.run_transform_qualification import spectra

IDS = ["evaluate-1", "evaluate-2"]
AXIS = [4100.0, 4101.0, 4102.0]
FIT = np.asarray([[0.1, 0.2, 0.3], [1.5, -2.25, 3.0]])
EVALUATE = np.asarray([[0.5, 0.25, -1.0], [2.0, 4.0, 8.0]])
Y = [[1.0], [2.5]]
STEPS = [
    {"class": "n4m:preprocessing.smoothing.gaussian", "params": {"sigma": 0.6}},
    WASM_TERMINAL,
]


def case() -> dict:
    dataset = {
        "fit": {
            "sample_ids": ["fit-1", "fit-2"],
            "x": FIT.tolist(),
            "y": Y,
            "axis": AXIS,
        },
        "evaluate": {"sample_ids": IDS, "x": EVALUATE.tolist(), "y": Y, "axis": AXIS},
    }
    values = EVALUATE * 2.0
    operand = {"outputs": [spectra(IDS, AXIS, values, "test")]}
    inputs = {"x_train": FIT, "y_train": np.asarray(Y), "x_eval": EVALUATE}
    return {
        "method": "preprocessing.smoothing.gaussian",
        "id": "case",
        "dataset": dataset,
        "steps": STEPS,
        "source": {
            "sha256": "a",
            "datasetSha256": "b",
            "result": {
                "outputs": [spectra(IDS, AXIS, values.astype(np.float32), "test")]
            },
        },
        "wasm": {"sha256": "c", "result": operand},
        "direct": {"id": DIRECT, **operand},
        "live": {"id": LIVE, **operand},
        "inputs": {
            "sha256": {key: digest(value) for key, value in inputs.items()},
            "shapes": {key: list(value.shape) for key, value in inputs.items()},
        },
    }


def result(values: np.ndarray, prediction: str = "p") -> dict:
    item = case()
    return {
        "effective_input_raw_f64le_sha256": item["inputs"]["sha256"],
        "effective_input_shapes": item["inputs"]["shapes"],
        "sample_ids": IDS,
        "shape": [2, 3],
        "steps": [
            {"method_id": "preprocessing.smoothing.gaussian", "role": "transformer"},
            {"method_id": "models.regularized.ridge", "role": "regressor"},
        ],
        "fitted_state_replay_exact": True,
        "terminal_prediction_raw_f64le_sha256": prediction,
        "values": [f"{value:.17g}" for value in values.ravel()],
    }


class Args:
    revision = "r"
    library_sha = "l"


def test_hosts_pass_exactly_and_detect_one_ulp():
    item = case()
    exact = EVALUATE * 2.0
    runs = {
        "r": host_run("r", item, result(exact), {}, Args),
        "octave": host_run("octave", item, result(exact), {}, Args),
    }
    checks = comparisons(item, runs)
    assert {check["status"] for check in checks} == {"pass"}
    assert {(check["left"], check["right"]) for check in checks} >= {
        ("r-sdk-role-pipeline", DIRECT),
        ("octave-mex-role-pipeline", WASM),
        (SOURCE, "r-sdk-role-pipeline"),
        ("r-sdk-role-pipeline", LIVE),
    }
    by_kind = {check["comparison_kind"]: check for check in checks}
    portable = by_kind["portable_python_sdk_vs_r"]
    assert (portable["left_role"], portable["right_role"]) == (
        "portable_python_sdk",
        "r_sdk_role_pipeline",
    )
    assert portable["left_archive_sha256"] == "a"
    assert "right_archive_sha256" not in portable
    wasm = by_kind["octave_vs_core_wasm_sdk"]
    assert (wasm["left_role"], wasm["right_role"]) == (
        "octave_standalone_role_pipeline",
        "core_wasm_sdk",
    )
    assert wasm["right_archive_sha256"] == wasm["recipe_archive_sha256"] == "c"
    assert by_kind["r_vs_standalone"]["right_role"] == "standalone_c_abi"
    assert by_kind["r_vs_live_reference"]["right_role"] == "live_third_party_reference"
    assert "recipe_archive_sha256" not in by_kind["r_vs_standalone"]
    r, octave = runs["r"]["runtime"], runs["octave"]["runtime"]
    assert r["input_archive_sha256"] == r["source_archive_sha256"] == "a"
    assert r["recipe_archive_sha256"] == "c"
    assert (r["engine"], r["semantic_role"]) == (
        "nirs4all-r-sdk",
        "r_sdk_role_pipeline",
    )
    assert (octave["engine"], octave["semantic_role"]) == (
        "standalone",
        "octave_standalone_role_pipeline",
    )
    shifted = exact.copy()
    shifted[0, 0] = np.nextafter(shifted[0, 0], np.inf)
    runs["octave"] = host_run("octave", item, result(shifted), {}, Args)
    failed = {
        c["comparison_kind"] for c in comparisons(item, runs) if c["status"] != "pass"
    }
    assert failed == {"octave_vs_standalone", "octave_vs_core_wasm_sdk", "r_vs_octave"}


def test_terminal_prediction_control_and_input_identity():
    item = case()
    values = EVALUATE * 2.0
    runs = {
        "r": host_run("r", item, result(values, "p"), {}, Args),
        "octave": host_run("octave", item, result(values, "q"), {}, Args),
    }
    (cross,) = [
        c for c in comparisons(item, runs) if c["comparison_kind"] == "r_vs_octave"
    ]
    assert cross["status"] == "fail" and not cross["terminal_prediction_digest_equal"]
    perturbed = result(values)
    perturbed["effective_input_raw_f64le_sha256"] = {
        **perturbed["effective_input_raw_f64le_sha256"],
        "x_eval": digest(np.nextafter(EVALUATE, np.inf)),
    }
    with pytest.raises(ValueError, match="host inputs"):
        host_run("r", item, perturbed, {}, Args)
    echoed = {
        **result(values),
        "numeric_parameters": [{"sigma": "0.60000000000000009"}, {}],
    }
    with pytest.raises(ValueError, match="parsed parameters"):
        host_run("octave", item, echoed, {}, Args)


def test_octave_stage_writes_exact_binary64_inputs(tmp_path):
    long_decimal = 0.10636458545923233
    dataset = case()["dataset"]
    dataset["fit"]["x"][0][0] = long_decimal
    data, recipe = stage(
        tmp_path, "case", "octave", json.dumps(dataset).encode(), STEPS
    )
    staged = np.fromfile(data.parent / "x_train.f64", "<f8").reshape(FIT.shape)
    assert staged[0, 0] == long_decimal
    assert np.array_equal(staged[1], FIT[1])
    assert json.loads(recipe.read_text())["language"] == "Octave"


def test_archived_runtime_keeps_basenames_and_hashes(tmp_path, monkeypatch):
    library = tmp_path / "libn4m.so.2.25.0"
    payload = {
        "runtime": {
            "loaded_libn4m": str(library),
            "mex": str(tmp_path / "+n4m" / "n4m_role_pipeline_mex.mex"),
            "mex_sha256": "m",
            "native_sha256": "l",
        },
        "results": [{"id": "case"}],
    }

    class Done:
        returncode = 0
        stderr = ""

    def fake_run(command, **kwargs):
        (tmp_path / "octave-output.json").write_text(json.dumps(payload))
        return Done()

    monkeypatch.setattr(
        "benchmarks.cross_binding.run_matched_transform_hosts.subprocess.run", fake_run
    )
    args = Args()
    args.native_library, args.octave = library, "octave"
    args.methods_octave = tmp_path
    result = run_host("octave", tmp_path, [("case", tmp_path, tmp_path)], args)
    assert result["runtime"]["loaded_libn4m"] == "libn4m.so.2.25.0"
    assert result["runtime"]["mex"] == "n4m_role_pipeline_mex.mex"
    assert result["runtime"]["mex_sha256"] == "m"
    assert result["verified_paths"]["loaded_libn4m"] == str(library)
    payload["runtime"]["loaded_libn4m"] = str(tmp_path / "other" / "libn4m.so.2.25.0")
    with pytest.raises(ValueError, match="exactly the requested libn4m"):
        run_host("octave", tmp_path, [("case", tmp_path, tmp_path)], args)
