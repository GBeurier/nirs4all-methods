"""Qualify paired R SDK and direct prediction, then rerun the Core archives."""

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
if __package__:
    from . import pipeline_qualification
else:
    import pipeline_qualification

TOLERANCE = 1e-8
PROFILES = {
    "models.pls.pls_regression": ("pls_simpls", "pls::plsr", "simpls"),
    "models.pls.pcr": ("pcr_svd", "pls::pcr", "svdpc"),
}
SCENARIOS = (
    ("tall-normal", 41, 12, 11, 3, False, 0, "normal"),
    ("wide-heavy-tail", 16, 43, 7, 4, True, 1, "heavy-tail"),
    ("near-square-bounded", 21, 20, 9, 1, True, 0, "bounded"),
)


def prediction_preview(method, cases):
    """Project the freshly compared R runs into the shared SDK catalog input."""
    scenarios, paths = [], []
    for case in cases:
        identifier = case["id"]
        label = f"r-{identifier}"
        sdk_runs = {row["role"]: row for row in case["runs"] if row["mode"] == "in-n4a"}
        methods, reference = sdk_runs["methods"], sdk_runs["reference"]
        (check,) = (row for row in case["comparisons"] if row["id"] == "in-n4a")
        difference = check["max_absolute_difference"]
        status = "pass" if check["passed"] else "fail"
        scenarios.append({
            "id": label, "label": label, "comparisonProtocol": "r-sdk-prediction-v1",
            "basisNote": "Both R SDK recipes fit the same calibration rows after shared SNV and predict the same held-out rows.",
            "native": {
                "referenceCheck": status,
                "referenceDelta": {"metric": "Maximum absolute error", "value": difference, "tolerance": TOLERANCE},
                "score": {"metric": "Held-out RMSE", "value": methods["metrics"]["rmse"]},
            },
            "reference": {"score": {"metric": "Held-out RMSE", "value": reference["metrics"]["rmse"]}},
            "libraries": [], "variants": [],
        })
        paths.append({
            "id": label, "label": label, "kind": "prediction", "language": "R",
            "archiveScenario": identifier,
            "native": f"{method}/{identifier}/{methods['id']}.n4a",
            "reference": f"{method}/{identifier}/{reference['id']}.n4a",
            "comparison": {"metric": "max_abs", "value": difference, "tolerance": TOLERANCE,
                           "status": status, "max_absolute_difference": difference},
            "tolerance": TOLERANCE,
        })
    return {"name": method, "scenarios": scenarios, "cases": paths}


def make_case(scenario, profile, seed):
    label, n_fit, width, n_eval, rank, scale, ddof, distribution = scenario
    rng = np.random.default_rng(seed)
    n = n_fit + n_eval
    z = {
        "normal": rng.normal,
        "heavy-tail": lambda **kwargs: rng.standard_t(5, **kwargs),
        "bounded": lambda **kwargs: rng.uniform(-2, 2, **kwargs),
    }[distribution](size=(n, 5))
    axis = np.linspace(0.15, 2.8, width)
    curves = np.cos(np.arange(1, 6)[:, None] * axis)
    x = (z @ curves + np.sin(axis) + rng.normal(0, 0.13, size=(n, width)))
    x = x * rng.uniform(0.6, 1.8, size=(n, 1)) + rng.normal(size=(n, 1))
    y = z @ np.array([0.8, -0.5, 0.25, 0.4, -0.1]) + rng.normal(0, 0.12, size=n)

    def partition(indices):
        return {
            "sample_ids": [f"{label}:{i:03d}" for i in indices],
            "feature_names": [f"band-{i:02d}" for i in range(width)],
            "x": x[indices].tolist(), "y": y[indices].tolist(),
        }

    inputs = {
        "fit": partition(np.arange(n_fit)),
        "evaluate": partition(rng.permutation(np.arange(n_fit, n))),
    }
    template = {"language": "R", "preprocessing": "legacy", "pipeline": [
        {"id": "input", "kind": "input", "inputs": []},
        {"id": "snv", "kind": "transform", "inputs": ["input"], "call": "nirs4all_snv",
         "library": "n4m", "library_version": "1.6.0",
         "params": {"ddof": ddof, "with_mean": True, "with_std": True}},
        {"id": "learner", "kind": "model", "inputs": ["snv"]},
    ]}
    algo, call, method = profile
    plan = pipeline_qualification.recipe_alternatives(template, "learner", [
        {"id": "r-methods", "role": "methods", "implementation": {
            "call": "nirs4all_pls", "library": "n4m", "library_version": "1.6.0",
            "params": {"algo": algo, "n_components": rank, "center_x": True,
                       "center_y": True, "scale_x": scale, "scale_y": False}}},
        {"id": "r-reference", "role": "reference", "implementation": {
            "call": call, "library": "pls", "library_version": "2.8.5",
            "params": {"ncomp": rank, "center": True, "scale": scale,
                       "validation": "none", "method": method}}},
    ])
    return label, inputs, plan


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha256(source):
    files = sorted([source / "DESCRIPTION", source / "NAMESPACE", *(source / "R").glob("*.R")])
    manifest = "\n".join(f"{sha256(path)}  {path.relative_to(source).as_posix()}" for path in files)
    return hashlib.sha256(manifest.encode()).hexdigest()


def run_r(rscript, env, inputs, plan, method, label, with_direct=False):
    with TemporaryDirectory(prefix="r-qualification-") as directory:
        dataset, recipe = [Path(directory) / name for name in ("dataset.json", "plan.json")]
        pipeline_qualification.write_json(dataset, inputs)
        pipeline_qualification.write_json(recipe, plan)
        driver = Path(__file__).with_name("run_pipeline_qualification.R")
        command = [rscript, "--vanilla", str(driver), str(recipe), str(dataset), method, label]
        if with_direct:
            command.append("--with-direct")
        result = json.loads(subprocess.check_output(command, text=True, env=env))
    if result["method_id"] != method or result["cases"][0]["id"] != label:
        raise ValueError(f"{label}: R driver returned a different qualification identity")
    return result["cases"][0]["runs"]


def compare(label, ids, left, right, tolerance=TOLERANCE):
    a, b = left["outputs"], right["outputs"]
    for outputs in (a, b):
        if len(outputs) != 1 or outputs[0]["name"] != "prediction" or outputs[0]["sample_ids"] != ids:
            raise ValueError(f"{label}: prediction identities differ from the ordered holdout")
        values = np.asarray(outputs[0]["values"])
        if values.shape != (len(ids),) or not np.isfinite(values).all():
            raise ValueError(f"{label}: expected one finite prediction per held-out sample")
    delta = np.asarray(a[0]["values"]) - np.asarray(b[0]["values"])
    maximum = float(np.max(np.abs(delta)))
    return {"id": label, "max_absolute_difference": maximum,
            "rmse_difference": float(np.sqrt(np.mean(delta**2))), "tolerance": tolerance,
            "passed": maximum <= tolerance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rscript", "r-sdk-revision", "node"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("r-sdk-source", "native-library", "core-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    source = args.r_sdk_source.resolve(strict=True)
    native = args.native_library.resolve(strict=True)
    core = args.core_sdk.resolve(strict=True)
    source_hash = source_sha256(source)
    native_hash = sha256(native)
    library = ctypes.CDLL(str(native))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    native_revision = library.n4m_get_git_revision().decode()
    env = os.environ | {
        "LD_PRELOAD": str(native),
        "N4M_QUALIFICATION_R_SDK_SOURCE": str(source),
        "N4M_QUALIFICATION_R_SDK_REVISION": args.r_sdk_revision,
        "N4M_QUALIFICATION_R_SDK_HASH": source_hash,
        "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(native),
    }
    args.out.mkdir(parents=True)
    campaign = {"native_revision": native_revision, "native_sha256": native_hash,
                "r_sdk_base_revision": args.r_sdk_revision, "r_sdk_source_sha256": source_hash,
                "numpy": np.__version__, "node": subprocess.check_output(
                    [args.node, "--version"], text=True).strip(),
                "core_sdk_version": json.loads((core.parent.parent / "package.json").read_text())["version"],
                "core_sdk_entry_sha256": sha256(core), "models": {}}
    outcomes, preview = [], {}
    for method, profile in PROFILES.items():
        cases = []
        destination = args.out / method
        for seed, scenario in enumerate(SCENARIOS, start=20261203):
            label, inputs, plan = make_case(scenario, profile, seed)
            runs = run_r(args.rscript, env, inputs, plan, method, label, with_direct=True)
            index = {(run["mode"], run["role"]): run for run in runs}
            expected_keys = {(mode, role) for mode in ("in-n4a", "out-n4a")
                             for role in ("methods", "reference")}
            if len(runs) != 4 or set(index) != expected_keys:
                raise ValueError(f"{method}/{label}: expected exactly one run per role and mode")
            for run in runs:
                runtime = run["runtime"]
                expected = {"language_version": "4.3.3", "n4m": "1.6.0+abi.2.25.0",
                            "native_sha256": native_hash, "sdk_source_sha256": source_hash,
                            "sdk_revision": args.r_sdk_revision}
                if run["mode"] == "in-n4a":
                    expected["sdk_version"] = "0.7.5"
                if any(runtime.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"{method}/{label}: unexpected R runtime {runtime}")
            ids = inputs["evaluate"]["sample_ids"]
            comparisons = [
                compare(mode, ids, index[mode, "methods"], index[mode, "reference"])
                for mode in ("in-n4a", "out-n4a")
            ] + [
                compare(f"{role}-sdk-vs-direct", ids, index["in-n4a", role], index["out-n4a", role])
                for role in ("methods", "reference")
            ]
            cases.append({"id": label, "seed": seed, "inputs": inputs, "runs": runs,
                          "comparisons": comparisons})
            outcomes.extend(comparisons)
        pipeline_qualification.write_json(args.out / f"{method}.observations.json", {"method_id": method, "cases": cases})
        pipeline_qualification.collect({"method_id": method, "cases": cases}, "learner", destination, core, args.node)
        replays = []
        for case in cases:
            for run in case["runs"]:
                if run["mode"] != "in-n4a":
                    continue
                path = destination / case["id"] / f"{run['id']}.n4a"
                archived = pipeline_qualification.read_archive(path, core, args.node)
                receipt, data = archived["run"], archived["dataset"]
                if (receipt["method"], receipt["scenario"], receipt["role"], receipt["runtime"]) != (
                    method, case["id"], run["role"], run["runtime"]
                ) or data != case["inputs"] or archived["recipe"] != run["recipe"] or archived["result"]["metrics"] != run["metrics"]:
                    raise ValueError(f"{path}: archive identity, input, recipe or runtime changed")
                plan = [{"id": run["id"], "role": receipt["role"], "recipe": archived["recipe"]}]
                replay, = run_r(args.rscript, env, data, plan, method, case["id"])
                if (replay["runtime"], replay["mode"], replay["role"], replay["recipe"]) != (
                    receipt["runtime"], receipt["mode"], receipt["role"], archived["recipe"]
                ):
                    raise ValueError(f"{path}: replay runtime differs from archive")
                ids = data["evaluate"]["sample_ids"]
                fresh = compare("fresh-replay", ids, archived["result"], replay, tolerance=0.0)
                original = compare("original-read-back", ids, run, archived["result"], tolerance=0.0)
                outcomes.extend((fresh, original))
                replays.append({"archive": str(path.relative_to(args.out)),
                                "archive_sha256": archived["sha256"],
                                "read_back": original, "replay": fresh, "observation": replay})
        campaign["models"][method] = {"cases": len(cases), "archives": replays}
        preview[method] = prediction_preview(method, cases)
    if source_sha256(source) != source_hash or sha256(native) != native_hash:
        raise ValueError("R SDK or Methods runtime source changed during qualification")
    campaign["passed"] = all(outcome["passed"] for outcome in outcomes)
    pipeline_qualification.write_json(args.out / "campaign.json", campaign)
    if not campaign["passed"]:
        raise SystemExit("One or more R comparisons or archive replays failed")
    pipeline_qualification.write_json(args.out / "index.json", preview)


if __name__ == "__main__":
    main()
