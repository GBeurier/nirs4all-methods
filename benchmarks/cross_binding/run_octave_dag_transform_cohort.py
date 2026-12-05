# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived Python SDK spectra cases through the DAG typed transform output of the Octave controller.

The manifest names the staged preview, the pinned environment and the cases. For each case
the runner reopens the portable ``python-binding`` archive with Core, plans it
by the rules of the Core WASM archived-spectra route and, for an admitted
single-transform recipe:

1. REFITs ``[transform, terminal Ridge]`` as one ``N4mRolePipeline`` model node
   through ``dag_ml.execute_phase_in_process`` in a GNU Octave worker. The node
   declares the typed data port ``x_transformed``; the adapter returns the
   Methods ``RolePipeline.transform`` buffer of the fitted state as a DAG data
   output for the calibration rows.
2. Replays the REFIT package with ``replay_initial_full_refit_in_process`` in a
   separate Octave process that holds no targets and no calibration rows, with
   the held-out rows in reversed physical order. The package hydrates the
   exported Methods state, and the DAG typed output carries the held-out
   spectra with their sample IDs.
3. Compares those spectra, rounded to the binary32 storage of the archive,
   with the archived spectra exactly, on the archived sample IDs, axis and unit.

Every numerical step is the Methods Octave MEX; this module only orchestrates
the owner DAG phases and the owner Octave controller and does no numerical work
of its own. Each measured run is sealed as a results-only Core archive that
holds the source dataset bytes, then reopened and verified.

The preview stager verifies the seals and projects the Octave checks from the recorded spectra.

A case normally states its expected outcome. ``"expect": "observed"`` accepts any explained one: measured,
refused by the owner controller or one of the gap classes. It is for a campaign that schedules cases from
an SDK matrix and cannot know which of them the owner planner admits. A failed comparison, a failure of
the route and a seal failure still fail the run.

Named axis (opt-in, ``"fit_input_profiles": ["axis"]``): a single-step recipe whose only required fit
input is the spectral ``axis`` (resampler, axis-unit conversion, splice) runs with the archived axis and
its declared unit as that fit input, through an owner driver that takes ``feature_axis``. REFIT passes the
fit axis; the cold replay declares the held-out axis without fitting; the typed output carries the axis and
unit Methods states. The archive publishes that axis as the SDK publishes headers (12 significant digits)
and keeps the unrounded binary64 as ``raw_fitted_axis`` when rounding changes it; it must equal the
archived axis bit for bit. A second cold replay declaring the other unit must be refused by the owner.
Without the opt-in every case keeps the same-axis profile above.

Required environment: the interpreter needs ``dag_ml`` from the pinned wheel
and the Methods Python sources (``N4M_LIB_PATH`` naming the pinned library
and ``bindings/python/src`` on ``PYTHONPATH``) because the owner planner
modules import them.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import dag_ml
import numpy as np
from dag_ml import _dag_ml as dag_native

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import edge, verify_host_receipt
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    GAPS,
    OBSERVER,
    plan,
    role_methods,
    source_cases,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import (
    SOURCE as ARCHIVED_SOURCE,
)
from benchmarks.cross_binding.run_matched_transform_routes import (
    EXACT,
)
from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
    OWNER_ADAPTER,
    OWNER_DRIVER,
    attest_worker,
    file_sha256,
    phase_inputs,
    prepared_worker,
)
from benchmarks.cross_binding.rust_pls_qualification.collect_rust_transforms import (
    archived_dataset,
    axis_basis,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_DAG_ENTRYPOINTS as ENTRYPOINTS,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_ENGINE as ENGINE,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_REPLAY_LIFECYCLE as REPLAY_LIFECYCLE,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_ROUTE as ROUTE,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_SOURCE_BUILD as SOURCE_BUILD,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_TABLE as TABLE,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_TRANSFORM_API as TRANSFORM_API,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    WASM_TERMINAL,
    archived_inputs,
    digest,
    verify_octave_typed_transform,
)

PROFILE = "archived-python-sdk-transforms-dag-octave-typed-v1"
MANIFEST_SCHEMA = 1
NODE = "model:octave-transform"
SCOPE = "calibration fit and ordered held-out spectra"
ENVIRONMENT_KEYS = {
    "octave", "octave_home", "methods_octave", "native_library", "core_sdk", "node",
    "dag_python", "dag_wheel", "dag_source",
}
PIN_KEYS = {
    "native_library_sha256", "native_library_revision", "dag_wheel_sha256", "dag_extension_sha256",
    "dag_source_base_revision", "dag_octave_adapter_sha256", "dag_octave_driver_sha256",
    "methods_octave_mex_sha256",
}
# The owner's Python driver raises AssertionError from require(); Octave error frames arrive as
# RuntimeError, wrapped by DAG-ML as DagMlRuntimeError inside a phase callback. Anything else
# is a defect of this runner or of the route and is reported as a failure.
OWNER_REFUSALS = (AssertionError, RuntimeError, dag_native.DagMlRuntimeError)
GAP_CLASSES = dict(GAPS)
OBSERVED = "observed"
# Optional manifest opt-in. Without it every case keeps the same-axis profile; with
# ``"fit_input_profiles": ["axis"]`` a recipe whose only required fit input is the named
# spectral axis runs with the archived axis and its declared unit as that fit input.
FIT_INPUT_PROFILES = {"axis"}
NAMED_AXIS_PROFILE = "archived-python-sdk-named-axis-spectra-v1"
# The qualification SDK adapters (run_transform_qualification.MethodsSdk*) forward the archived
# parameters unchanged to one Methods role and pass the SDK wavelengths as its ``axis`` fit input.
SDK_AXIS_ADAPTERS = {
    "MethodsSdkResampler": "preprocessing.resampling.resampler",
    "MethodsSdkSplice": "preprocessing.signal_conversion.splice_correction",
}
# The splice options every archived MethodsSdkSplice recipe must state (run_transform_qualification.SPLICE_OPTIONS);
# an archive that leaves one implicit ran a native default it does not attest.
SPLICE_OPTIONS = ("splices", "reference_segment", "method", "window", "taper")
# The SDK publishes spectral headers as f"{value:.12g}" (run_domain_transform_qualification);
# a host axis is published the same way and its unrounded binary64 kept as raw_fitted_axis.
PUBLISHED_AXIS_RULE = "float(format(value, '.12g'))"
NAMED_AXIS_PROVENANCE = "Methods-stated output axis of the Octave typed transform (DAG typed data output, binary64)"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(path: Path) -> dict:
    """Read and validate the cohort manifest; unknown keys and duplicate cases are refused."""
    manifest = json.loads(path.read_bytes())
    required = {"schema_version", "profile", "source", "environment", "pins", "typed_port", "cases"}
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or manifest.get("profile") != PROFILE
        or not required <= set(manifest) <= required | {"fit_input_profiles"}
    ):
        raise ValueError(f"{path}: not a {PROFILE} manifest of schema {MANIFEST_SCHEMA}")
    profiles = manifest.get("fit_input_profiles", [])
    if (not isinstance(profiles, list) or len(set(profiles)) != len(profiles)
            or not set(profiles) <= FIT_INPUT_PROFILES or ("fit_input_profiles" in manifest and not profiles)):
        raise ValueError(f"{path}: fit_input_profiles must list some of {sorted(FIT_INPUT_PROFILES)}")
    if set(manifest["environment"]) != ENVIRONMENT_KEYS or set(manifest["pins"]) != PIN_KEYS:
        raise ValueError(f"{path}: environment or pins keys differ from the profile")
    if set(manifest["source"]) != {"preview", "index_sha256", "methods_revision"}:
        raise ValueError(f"{path}: source must name preview, index_sha256 and methods_revision")
    port = manifest["typed_port"]
    if set(port) != {"name", "representation"} or port["representation"] != TABLE:
        raise ValueError(f"{path}: the typed port must be a {TABLE} data port with a name")
    seen, expected = set(), {"measured", *GAP_CLASSES, "refused", OBSERVED}
    for case in manifest["cases"]:
        key = (case["method"], case["case"])
        if set(case) - {"method", "case", "expect"} or key in seen or case.get("expect", "measured") not in expected:
            raise ValueError(f"{path}: invalid or duplicate case {key}")
        seen.add(key)
    if not manifest["cases"]:
        raise ValueError(f"{path}: no cases")
    return manifest


def owner_message(error: BaseException) -> str:
    """The owner's own refusal line: an Octave ``error:`` line, else the last traceback line."""
    lines = [line.strip() for line in str(error).strip().splitlines() if line.strip()]
    owned = (line[line.index("error:"):] for line in lines if "error:" in line and not line.endswith("called from"))
    return next(owned, lines[-1] if lines else type(error).__name__)


def methods_library(path: Path) -> tuple[str, dict[str, dict]]:
    """Return the Git revision and the method manifest of the attested Methods library."""
    library = ctypes.CDLL(str(path))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    export = library.n4m_method_manifest_json
    export.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    size = ctypes.c_size_t()
    if export(None, 0, ctypes.byref(size)):
        raise RuntimeError("Methods manifest size query failed")
    buffer = ctypes.create_string_buffer(size.value + 1)
    if export(buffer, size.value + 1, ctypes.byref(size)):
        raise RuntimeError("Methods manifest export failed")
    document = json.loads(buffer.raw[: size.value])
    return library.n4m_get_git_revision().decode(), {entry["method_id"]: entry for entry in document["methods"]}


def check_environment(manifest: dict) -> SimpleNamespace:
    """Resolve the pinned environment and refuse any component that differs from its pin."""
    env = {key: Path(value) for key, value in manifest["environment"].items()}
    pins = manifest["pins"]
    args = SimpleNamespace(
        octave=env["octave"].resolve(strict=True),
        methods_octave=env["methods_octave"].resolve(strict=True),
        native_library=env["native_library"].resolve(strict=True),
        core_sdk=env["core_sdk"].resolve(strict=True),
        node=str(env["node"].resolve(strict=True)),
        dag_source=env["dag_source"].resolve(strict=True),
        octave_home=env["octave_home"].resolve(strict=True),
    )
    library_sha = file_sha256(args.native_library)
    selected = os.environ.get("N4M_LIB_PATH")
    mex = args.methods_octave / "+n4m" / "n4m_role_pipeline_mex.mex"
    if library_sha != pins["native_library_sha256"] or file_sha256(mex) != pins["methods_octave_mex_sha256"]:
        raise ValueError("The Methods library or Octave MEX differs from the manifest pins")
    if selected is None or file_sha256(Path(selected)) != library_sha:
        raise ValueError("N4M_LIB_PATH must name the pinned Methods library")
    revision, methods = methods_library(args.native_library)
    if revision != pins["native_library_revision"] or revision != manifest["source"]["methods_revision"]:
        raise ValueError(f"The Methods library is revision {revision}, not the pinned one")
    # The wheel's own members must equal the unpacked package that this process imported.
    wheel = env["dag_wheel"].resolve(strict=True)
    if file_sha256(wheel) != pins["dag_wheel_sha256"]:
        raise ValueError("The DAG-ML wheel differs from the manifest pin")
    package = Path(dag_ml.__file__).resolve().parent
    if package != (env["dag_python"].resolve(strict=True) / "dag_ml"):
        raise ValueError(f"dag_ml was imported from {package}, not the pinned wheel contents")
    extension = Path(dag_native.__file__).resolve()
    members = {}
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("dag_ml/") and not name.endswith("/"):
                with archive.open(name) as stream:
                    members[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    for name, expected in members.items():
        if name != f"dag_ml/{extension.name}" and file_sha256(package.parent / name) != expected:
            raise ValueError(f"{name}: the imported DAG-ML differs from the pinned wheel")
    extension_sha = file_sha256(extension)
    if extension_sha != members[f"dag_ml/{extension.name}"] or extension_sha != pins["dag_extension_sha256"]:
        raise ValueError("The DAG-ML native extension differs from the pinned wheel")
    preview = Path(manifest["source"]["preview"]).resolve(strict=True)
    if sha((preview / "index.json").read_bytes()) != manifest["source"]["index_sha256"]:
        raise ValueError("The staged preview index differs from the manifest")
    args.preview, args.library_sha, args.revision, args.methods = preview, library_sha, revision, methods
    args.wheel_sha, args.extension_sha = pins["dag_wheel_sha256"], extension_sha
    args.mex_sha = pins["methods_octave_mex_sha256"]
    os.environ["OCTAVE_HOME"] = str(args.octave_home)
    os.environ["PATH"] = f"{args.octave_home / 'bin'}{os.pathsep}{os.environ['PATH']}"
    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    return args


def load_owner_driver(args, pins: dict, named_axis: bool = False) -> tuple[object, dict]:
    """Load the pinned owner Octave driver; the typed output is uncommitted owner work, pinned by content.

    ``named_axis`` additionally requires the owner's declared feature-axis input.
    """
    root = args.dag_source
    driver, adapter = root / OWNER_DRIVER, root / OWNER_ADAPTER
    observed = {"dag_octave_driver_sha256": file_sha256(driver), "dag_octave_adapter_sha256": file_sha256(adapter)}
    if any(observed[key] != pins[key] for key in observed):
        raise ValueError(f"The owner Octave driver or adapter differs from the manifest pins: {observed}")
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != pins["dag_source_base_revision"]:
        raise ValueError(f"The owner source is at {revision}, not the pinned base revision")
    uncommitted = subprocess.check_output(
        ["git", "-C", str(root), "diff", "HEAD", "--", OWNER_DRIVER, OWNER_ADAPTER]
    )
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("dag_octave_typed_output_driver", driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module.OctaveWorker, "data_output") or "data_output_port" not in inspect.signature(
        module.prepare_octave
    ).parameters:
        raise ValueError("The owner Octave driver has no typed data-output port")
    if named_axis and "feature_axis" not in inspect.signature(module.prepare_octave).parameters:
        raise ValueError("The owner Octave driver has no declared feature-axis input for the named-axis profile")
    return module, {
        **observed,
        "dag_source_base_revision": revision,
        "dag_source_uncommitted_diff_sha256": sha(uncommitted),
        "dag_source_dirty": bool(uncommitted),
        "dag_version": importlib.metadata.version("dag-ml"),
    }


def role_steps(recipe: dict) -> list[dict]:
    """The Methods role steps of a planned Core recipe, as the Octave RolePipeline names them."""
    return [{"methodId": step["class"].removeprefix("n4m:"), "params": step["params"]} for step in recipe["pipeline"]]


def partitions(data: dict, inputs: dict) -> tuple[dict, dict]:
    """The DAG tables of the archived calibration and held-out rows; the axis stays with the archive."""
    names = [f"x{index}" for index in range(inputs["x_train"].shape[1])]
    fit = {"sample_ids": data["fit"]["sample_ids"], "x": inputs["x_train"].tolist(),
           "y": inputs["y_train"].tolist(), "feature_names": names}
    evaluate = {"sample_ids": data["evaluate"]["sample_ids"], "x": inputs["x_eval"].tolist(), "feature_names": names}
    return fit, evaluate


def decode_typed(worker, typed: dict) -> dict:
    """Decode a typed output; a mismatch with the DAG record is a route defect, never an owner refusal."""
    try:
        return worker.data_output(typed)
    except (AssertionError, RuntimeError) as error:
        raise ValueError(f"The Octave data buffer differs from the DAG typed output: {error}") from error


class Route:
    """The pinned owner pieces shared by every case."""

    def __init__(self, args, driver, port: str, work: Path, provenance: dict):
        self.args, self.driver, self.port, self.work, self.provenance = args, driver, port, work, provenance
        # prepared_worker forwards no data-port option, so bind it on the owner's prepare function.
        self.adapter = SimpleNamespace(prepare_octave=partial(driver.prepare_octave, data_output_port=port))

    def adapter_for(self, feature_axis: dict | None) -> SimpleNamespace:
        """The owner prepare function, with the case's declared feature axis bound when it has one."""
        if feature_axis is None:
            return self.adapter
        return SimpleNamespace(prepare_octave=partial(
            self.driver.prepare_octave, data_output_port=self.port, feature_axis=feature_axis))

    def refit(self, case: dict) -> dict:
        """REFIT the case's role pipeline over DAG and decode the typed output of the calibration rows."""
        fit, evaluate, operator, label = (case[key] for key in ("fit", "evaluate", "operator", "label"))
        dsl, envelope, predict_envelope = phase_inputs(fit, evaluate, operator, {}, label, NODE)
        dsl["steps"][0]["data_output_ports"] = [{"name": self.port, "representation": TABLE}]
        targets = {"sample_ids": fit["sample_ids"], "values": fit["y"]}
        named = case.get("named_axis")
        adapter = self.adapter_for(named and named["fit"])
        capture = prepared_worker(adapter, self.args, self.work, f"{label}-capture", fit, operator, targets, NODE)
        exported = []

        with self.driver.OctaveWorker(capture) as worker:
            runtime = attest_worker(worker, self.args)

            def callback(message):
                result = worker.artifact(message)
                if message["operation"] == "export":
                    exported.append(bytes(result))
                return result

            result = json.loads(dag_ml.execute_phase_in_process(
                dsl, envelope, [capture["manifest"]], worker.operator, "REFIT",
                training_sample_ids=fit["sample_ids"], package_id=f"package:{label}", artifact_callback=callback))
            (typed,) = result["data_outputs"]
            fitted = decode_typed(worker, typed)
            worker.release_data(typed["handle"])
            calls = [call["operation"] for call in worker.calls]
            declared = worker.refit_tasks[0].get("terminal_data_outputs")
        return {"dsl": dsl, "predict_envelope": predict_envelope, "capture": capture, "runtime": runtime,
                "result": result, "typed": typed, "fitted": fitted, "calls": calls, "declared": declared,
                "exported": exported}

    def replay(self, case: dict, refit: dict, axis: str = "replay", tag: str = "holdout") -> dict:
        """Replay the REFIT package in a new worker that has no targets and only the held-out rows.

        ``axis`` selects the case's declared held-out axis (``replay``) or its negative control;
        ``tag`` names the DAG run and the worker directory of a replay other than the held-out one.
        """
        evaluate, operator, label = case["evaluate"], case["operator"], case["label"]
        named = case.get("named_axis")
        adapter = self.adapter_for(named and named[axis])
        package = refit["result"]["initial_full_refit_package"]
        (prediction,) = package["outputs"]
        (binding,) = package["data_outputs"]
        # Reverse the physical rows of the host lookup to exercise DAG identity alignment.
        reversed_query = {**evaluate, "x": evaluate["x"][::-1], "sample_ids": evaluate["sample_ids"][::-1]}
        stage = f"{label}-replay" if tag == "holdout" else f"{label}-{tag}"
        prepared = prepared_worker(adapter, self.args, self.work, stage, reversed_query, operator, None, NODE)
        with self.driver.OctaveWorker(prepared) as worker:
            runtime = attest_worker(worker, self.args)
            replayed = dag_ml.replay_initial_full_refit_in_process(
                package, refit["predict_envelope"], worker.operator, {},
                [prediction["output_id"], binding["output_id"]], f"run:{label}:{tag}",
                artifact_callback=worker.artifact)
            (typed,) = replayed["data_outputs"]
            applied = decode_typed(worker, typed)
            worker.release_data(typed["handle"])
            calls = [call["operation"] for call in worker.calls]
            retained = bool(worker.hydrated)
        return {"prepared": prepared, "runtime": runtime, "replayed": replayed, "typed": typed, "applied": applied,
                "calls": calls, "retained": retained}


def attested_inputs(route: Route, case: dict, refit: dict, replay: dict) -> dict:
    """Check the owner lifecycle audit and that Octave received the archived binary64 values."""
    driver, inputs = route.driver, case["inputs"]
    fit_events, replay_events = driver.audit(refit["capture"]), driver.audit(replay["prepared"])
    (fit_record,) = [row for row in fit_events if row["operation"] == "fit"]
    (predict_record,) = [row for row in replay_events if row["operation"] == "PREDICT"]
    ids = case["evaluate"]["sample_ids"]
    capture_ops, replay_ops = (Counter(row["operation"] for row in rows) for rows in (fit_events, replay_events))
    if (
        fit_record["sample_ids"] != case["fit"]["sample_ids"]
        or sorted(predict_record["sample_ids"]) != sorted(ids)
        or capture_ops["fit"] != 1 or capture_ops["REFIT"] != 1 or capture_ops["export"] != 1
        or capture_ops["data_output"] != 1
        or replay_ops != REPLAY_LIFECYCLE
    ):
        raise ValueError(
            "The Octave workers did not run one calibration REFIT and one target-free replay: "
            f"capture {dict(capture_ops)}, replay {dict(replay_ops)}")
    rows = dict(zip(ids, inputs["x_eval"], strict=True))
    expected = {
        "x_train": digest(inputs["x_train"]),
        "y_train": digest(inputs["y_train"]),
        "x_eval": digest(np.asarray([rows[sample] for sample in predict_record["sample_ids"]])),
    }
    observed = {"x_train": fit_record["x_sha256"], "y_train": fit_record["y_sha256"],
                "x_eval": predict_record["x_sha256"]}
    if expected != observed:
        raise ValueError("The Octave controller inputs differ from the archived binary64 values")
    return {"attested_input_sha256": observed, "effective_replay_sample_ids": predict_record["sample_ids"],
            "fit_events": dict(Counter(row["operation"] for row in fit_events)),
            "replay_events": dict(Counter(row["operation"] for row in replay_events))}


def check_typed_outputs(case: dict, refit: dict, replay: dict) -> None:
    """The DAG typed records, package bindings and worker call sequences must describe the audited route."""
    fit_ids, ids = case["fit"]["sample_ids"], case["evaluate"]["sample_ids"]
    package = refit["result"]["initial_full_refit_package"]
    (binding,) = package["data_outputs"]
    output, applied = refit["typed"]["output"], replay["typed"]["output"]
    (block,) = replay["replayed"]["replay_outcome"]["outputs"]
    (artifact,) = package["artifacts"]
    wanted = {"node_id": NODE, "port_name": case["port"], "representation": TABLE}
    if (
        len(refit["exported"]) != 1
        or artifact["load_mode"] != "native_portable"
        or artifact["record"]["artifact"]["content_fingerprint"] != sha(refit["exported"][0])
        or refit["calls"] != ["REFIT", "export"]
        or replay["calls"] != ["hydrate", "PREDICT", "release"]
        or refit["declared"] != [case["port"]]
        or replay["retained"]
        or {key: output[key] for key in wanted} != wanted
        or {key: applied[key] for key in wanted} != wanted
        or (output["phase"], applied["phase"]) != ("REFIT", "PREDICT")
        or output["sample_ids"] != fit_ids
        or sorted(applied["sample_ids"]) != sorted(ids)
        or applied["sample_ids"] != block["prediction"]["sample_ids"]
        or binding["output_id"] != output["output_id"]
        or replay["replayed"]["replay_outcome"]["data_outputs"] != [replay["typed"]["output"]]
        or refit["runtime"]["worker_pid"] == replay["runtime"]["worker_pid"]
        or refit["runtime"]["mex_sha256"] != replay["runtime"]["mex_sha256"]
    ):
        raise ValueError("The DAG typed output or the Octave worker lifecycle differs from the expected route")


def held_out_spectra(applied: dict, evaluate: dict, data: dict) -> dict:
    """The typed held-out matrix in archive order, on the archived evaluation axis (same-axis profile)."""
    rows = dict(zip(applied["sample_ids"], applied["values"], strict=True))
    ids = evaluate["sample_ids"]
    if set(rows) != set(ids) or len(rows) != len(ids):
        raise ValueError("The typed output does not hold exactly the held-out sample IDs")
    values = [rows[sample] for sample in ids]
    axis = data["evaluate"]["axis"]
    if applied["shape"] != [len(ids), len(axis)]:
        raise ValueError(f"The typed output is {applied['shape']}, not one value per row and archived axis position")
    return {"name": "spectra", "sample_ids": ids, "axis": axis, "axis_unit": data["evaluate"]["axis_unit"],
            "shape": [len(ids), len(axis)], "values": values}


def named_axis_spectra(applied: dict, evaluate: dict) -> dict:
    """The typed held-out matrix in archive order, on the axis and unit that Methods states for it.

    The axis is published as the SDK publishes spectral headers; when that rounding changes it,
    the unrounded binary64 coordinates are kept as ``raw_fitted_axis``.
    """
    rows = dict(zip(applied["sample_ids"], applied["values"], strict=True))
    ids = evaluate["sample_ids"]
    if set(rows) != set(ids) or len(rows) != len(ids):
        raise ValueError("The typed output does not hold exactly the held-out sample IDs")
    raw = applied.get("axis")
    if raw is None or applied["shape"] != [len(ids), len(raw)]:
        raise ValueError("The typed output does not state one Methods coordinate per transformed column")
    output = {"name": "spectra", "sample_ids": ids, "axis": published_axis(raw), "axis_unit": applied["axis_unit"],
              "axis_provenance": NAMED_AXIS_PROVENANCE, "shape": [len(ids), len(raw)],
              "values": [rows[sample] for sample in ids]}
    if output["axis"] != raw:
        output["raw_fitted_axis"] = raw
    return output


def named_axis_evidence(route: Route, case: dict, refit: dict, replay: dict) -> dict:
    """Attest the declared axis through both workers and run the cold other-unit negative control."""
    named, driver = case["named_axis"], route.driver
    fitted, applied = refit["fitted"], replay["applied"]
    if "axis" not in fitted or "axis" not in applied:
        raise ValueError("The Octave typed output carries no axis for a declared named axis")
    bits = partial(np.asarray, dtype="<f8")
    (fit_record,) = [row for row in driver.audit(refit["capture"]) if row["operation"] == "fit"]
    (hot_record,) = [row for row in driver.audit(refit["capture"]) if row["operation"] == "data_output"]
    (cold_record,) = [row for row in driver.audit(replay["prepared"]) if row["operation"] == "data_output"]
    if (
        fit_record.get("axis_sha256") != digest(bits(named["fit"]["values"]))
        or bits(fitted["axis"]).tobytes() != bits(applied["axis"]).tobytes()
        or fitted["axis_unit"] != applied["axis_unit"]
        or fitted["axis_steps"] != applied["axis_steps"]
        or (hot_record.get("axis_sha256"), hot_record.get("axis_unit")) != (fitted["axis_sha256"], fitted["axis_unit"])
        or (cold_record.get("axis_sha256"), cold_record.get("axis_unit")) != (applied["axis_sha256"], applied["axis_unit"])
        or applied["axis_sha256"] != digest(bits(applied["axis"]))
    ):
        raise ValueError("The declared axis, the REFIT axis and the cold replay axis are not one attested axis")
    other = named["other_unit"]["unit"]
    try:
        wrong = route.replay(case, refit, axis="other_unit", tag="other-unit")
    except OWNER_REFUSALS as error:
        refusal = owner_message(error)
    else:
        raise ValueError(f"The owner labeled a cold replay declared in {other}: {wrong['applied'].get('axis_unit')}")
    if other not in refusal or named["fit"]["unit"] not in refusal:
        raise ValueError(f"The other-unit replay was refused for another reason: {refusal}")
    return {
        "profile": NAMED_AXIS_PROFILE,
        "fit_input": "axis",
        "fit_axis_unit": named["fit"]["unit"],
        "fit_axis_raw_f64le_sha256": fit_record["axis_sha256"],
        "replay_axis_unit": named["replay"]["unit"],
        "replay_axis_raw_f64le_sha256": digest(bits(named["replay"]["values"])),
        "output_axis_unit": applied["axis_unit"],
        "output_axis_raw_f64le_sha256": applied["axis_sha256"],
        "refit_output_axis_raw_f64le_sha256": fitted["axis_sha256"],
        "axis_steps": applied["axis_steps"],
        "published_axis_rule": PUBLISHED_AXIS_RULE,
        "negative_controls": [{"replay": "cold", "declared_axis_unit": other, "status": "refused",
                               "message": refusal}],
    }


def measure(route: Route, case: dict, source: dict, manifest_entry: dict) -> dict:
    """Run one admitted case end to end and return the matched case of the receipt."""
    method, data = case["method"], source["dataset"]
    if data["fit"]["axis"] != data["evaluate"]["axis"] or data["fit"]["axis_unit"] != data["evaluate"]["axis_unit"]:
        raise ValueError("The same-axis profile needs one feature axis and unit for the fit and held-out rows")
    refit = route.refit(case)
    replay = route.replay(case, refit)
    check_typed_outputs(case, refit, replay)
    attested = attested_inputs(route, case, refit, replay)
    named = None
    if case.get("named_axis") is None:
        output = held_out_spectra(replay["applied"], case["evaluate"], data)
        basis = axis_basis(method, case["steps"][0]["params"], manifest_entry, False)
    else:
        named = named_axis_evidence(route, case, refit, replay)
        output = named_axis_spectra(replay["applied"], case["evaluate"])
        basis = "owner_stated_named_axis"
    inputs = case["inputs"]
    args, owner = route.args, route.provenance
    shapes = {key: list(value.shape) for key, value in inputs.items()}
    fitted, applied = refit["fitted"], replay["applied"]
    runtime = {
        "engine": ENGINE,
        "semantic_role": "dag_octave_typed_transform",
        "build_profile": SOURCE_BUILD,
        "methods_version": refit["runtime"]["methods_version"],
        "methods_revision": args.revision,
        "library_revision": args.revision,
        "native_library_sha256": args.library_sha,
        "execution_api": TRANSFORM_API,
        "entrypoints": list(ENTRYPOINTS),
        "scope": SCOPE,
        "input_archive_sha256": source["sha256"],
        "source_archive_sha256": source["sha256"],
        "dataset_sha256": source["datasetSha256"],
        "source_dataset_sha256": source["datasetSha256"],
        "capture": refit["runtime"],
        "replay": replay["runtime"],
        "refit_calls": refit["calls"],
        "replay_calls": replay["calls"],
        "capture_lifecycle": attested["fit_events"],
        "replay_lifecycle": attested["replay_events"],
        "fit_sample_ids": case["fit"]["sample_ids"],
        "replay_sample_ids": case["evaluate"]["sample_ids"],
        "effective_replay_sample_ids": attested["effective_replay_sample_ids"],
        "replay_targets_supplied": False,
        "replay_calibration_rows_supplied": False,
        "input_transport": "binary64 little-endian",
        "attested_input_sha256": attested["attested_input_sha256"],
        "effective_input_raw_f64le_sha256": {key: digest(value) for key, value in inputs.items()},
        "effective_input_shapes": shapes,
        "calibration_target": "archived_binary32" if "y" in data["fit"] else "row_ordinal",
        "spectra_axis_basis": basis,
        "typed_output": {
            "port": case["port"], "representation": TABLE, "node_id": NODE,
            "output_id": refit["typed"]["output"]["output_id"],
            "refit": {"phase": "REFIT", "shape": fitted["shape"], "sha256": fitted["sha256"]},
            "replay": {"phase": "PREDICT", "shape": applied["shape"], "sha256": applied["sha256"],
                       "dag_sample_ids": applied["sample_ids"]},
        },
        "fitted_state_artifact_sha256": sha(refit["exported"][0]),
        "dag_version": owner["dag_version"],
        "dag_wheel_sha256": args.wheel_sha,
        "dag_extension_sha256": args.extension_sha,
        "dag_source_base_revision": owner["dag_source_base_revision"],
        "dag_source_dirty": owner["dag_source_dirty"],
        "dag_source_uncommitted_diff_sha256": owner["dag_source_uncommitted_diff_sha256"],
        "dag_octave_adapter_sha256": owner["dag_octave_adapter_sha256"],
        "dag_octave_driver_sha256": owner["dag_octave_driver_sha256"],
    }
    if named is not None:
        runtime["named_axis"] = named
    run = {
        "id": ROUTE, "role": "binding", "mode": "in-n4a", "runtime": runtime,
        "recipe": {
            "language": "Octave",
            "pipeline": [{
                "id": "transform", "kind": "model", "inputs": [], "operator": "n4m.RolePipeline",
                "steps": case["steps"],
                "data_output": {"port": case["port"], "representation": TABLE,
                                "source": "Methods RolePipeline.transform of the fitted state"},
            }],
            "dag_recipe": refit["dsl"],
        },
        "outputs": [output],
    }
    operands = {ARCHIVED_SOURCE: {"outputs": source["result"]["outputs"]}, ROUTE: run}
    # The Python SDK stores its spectra in binary32; the Octave spectra are rounded to it.
    check = edge(operands, ARCHIVED_SOURCE, ROUTE, "pipeline_binding_vs_portable", EXACT, binary32_right=True)
    (stored,) = source["result"]["outputs"]
    check.update(
        left_archive_sha256=source["sha256"],
        left_role="portable_python_sdk",
        right_role="dag_octave_typed_transform",
        max_abs_error_unrounded=float(np.max(np.abs(np.subtract(output["values"], stored["values"])))),
    )
    if named is not None:
        # The published axes agree by edge(); the unrounded Methods axis must equal the archived one bit for bit.
        check["raw_axis_bits_equal"] = raw_axis_bits(output) == raw_axis_bits(stored)
        if not check["raw_axis_bits_equal"]:
            check["status"] = "fail"
    return {"id": case["id"], "inputs": data, "runs": [run], "comparisons": [check]}


def raw_axis_bits(output: dict) -> bytes:
    """The unrounded binary64 axis of a spectra output: raw_fitted_axis when published rounded, else axis."""
    return np.asarray(output.get("raw_fitted_axis", output["axis"]), dtype="<f8").tobytes()


def verify_octave_named_axis(method: str, native: dict, archived: dict, comparison: dict) -> None:
    """Check the named-axis evidence of a sealed Octave archive against its Core-verified source.

    Complements ``verify_octave_typed_transform``, which does not look at axes: the published axis
    must be the SDK publication of the unrounded Methods axis, that axis must equal the source
    archive's bit for bit, its digest the owner's, the declared fit and held-out axes the archived
    ones, and the cold other-unit replay must have been refused by the owner.
    """
    runtime = archived["run"]["runtime"]
    named = runtime.get("named_axis", {})
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    data = native["dataset"]
    raw = sealed.get("raw_fitted_axis", sealed["axis"])
    controls = named.get("negative_controls", [])
    checks = {
        "the named-axis profile": (named.get("profile") == NAMED_AXIS_PROFILE and named.get("fit_input") == "axis"
                                   and runtime.get("spectra_axis_basis") == "owner_stated_named_axis"),
        "the declared fit and held-out axes": (
            named.get("fit_axis_unit") == data["fit"]["axis_unit"] == data["evaluate"]["axis_unit"]
            == named.get("replay_axis_unit")
            and named.get("fit_axis_raw_f64le_sha256") == digest(np.asarray(data["fit"]["axis"]))
            and named.get("replay_axis_raw_f64le_sha256") == digest(np.asarray(data["evaluate"]["axis"]))),
        "the published axis": (
            sealed["axis"] == published_axis(raw) and ("raw_fitted_axis" in sealed) == (sealed["axis"] != raw)
            and sealed.get("axis_provenance") == NAMED_AXIS_PROVENANCE
            and named.get("published_axis_rule") == PUBLISHED_AXIS_RULE),
        "the owner axis": (
            named.get("output_axis_raw_f64le_sha256") == digest(np.asarray(raw))
            == named.get("refit_output_axis_raw_f64le_sha256")
            and named.get("output_axis_unit") == sealed["axis_unit"] == stored["axis_unit"]
            and isinstance(named.get("axis_steps"), list) and len(named["axis_steps"]) >= 1),
        "the archived raw axis": raw_axis_bits(sealed) == raw_axis_bits(stored) and comparison.get("raw_axis_bits_equal") is True,
        "the cold other-unit refusal": (
            len(controls) == 1 and controls[0].get("status") == "refused" and controls[0].get("replay") == "cold"
            and controls[0].get("declared_axis_unit") not in {None, named.get("fit_axis_unit")}
            and bool(controls[0].get("message"))),
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"{method}: the Octave named-axis receipt differs from its verified source: {failed}")


def observe(route: Route, case: dict) -> dict:
    """Record what the owner controller does with a recipe that the planner does not admit; never compared."""
    try:
        refit = route.refit(case)
    except OWNER_REFUSALS as error:
        return {"status": "refused", "message": owner_message(error)}
    except ValueError as error:
        return {"status": "failed", "message": str(error)}
    return {"status": "completed", "typed_output_shape": refit["fitted"]["shape"], "compared": False}


def unexpected_outcomes(outcomes: list[dict], expected: dict) -> list[dict]:
    """The outcomes that differ from the manifest; an ``observed`` case accepts any outcome."""
    return [
        {"case": f"{row['method']}/{row['case']}", "expected": expected[row["method"], row["case"]],
         "observed": row["status"]}
        for row in outcomes if expected[row["method"], row["case"]] not in {row["status"], OBSERVED}
    ]


def group_outcomes(outcomes: list[dict]) -> dict:
    """Group the per-case outcomes by what was measured, refused by the owner controller or not run."""
    groups: dict = {"measured": [], "refused": defaultdict(list), "failed": [], "not_run": defaultdict(list)}
    for row in outcomes:
        label = f"{row['method']}/{row['case']}"
        if row["status"] == "measured":
            groups["measured"].append(label)
        elif row["status"] == "refused":
            groups["refused"][row["message"]].append(label)
        elif row["status"] == "failed":
            groups["failed"].append({"case": label, "message": row["message"]})
        else:
            entry = {"case": label}
            if "observed" in row:
                entry["observed"] = row["observed"]
            groups["not_run"][row["status"]].append(entry)
    return {
        "measured": groups["measured"],
        "refused_by_octave_controller": [
            {"reason": reason, "cases": cases} for reason, cases in sorted(groups["refused"].items())],
        "failed": groups["failed"],
        "not_run": [
            {"gap": gap, "reason": GAP_CLASSES[gap], "cases": cases}
            for gap, cases in sorted(groups["not_run"].items())],
    }


def classify(args, manifest: dict, roles: dict, only: set | None) -> list[tuple]:
    """Select the manifest's cases, verify their archives with Core and plan each one."""
    wanted: dict[str, list] = defaultdict(list)
    for entry in manifest["cases"]:
        if only is None or f"{entry['method']}/{entry['case']}" in only:
            wanted[entry["method"]].append(entry)
    available = {(method, case["id"]): archive for method, case, archive in source_cases(
        SimpleNamespace(evidence=args.preview, method=sorted(wanted)))}
    selected = []
    for method, entries in wanted.items():
        missing = [entry["case"] for entry in entries if (method, entry["case"]) not in available]
        if missing:
            raise ValueError(f"{method}: the staged preview has no archived Python SDK spectra case {missing}")
        archives = [available[method, entry["case"]] for entry in entries]
        records = read_archives(archives, args.core_sdk, args.node)
        for entry, archive, source in zip(entries, archives, records, strict=True):
            source["dataset"] = archived_dataset(archive, source)
            recorded = source["run"]["runtime"]
            if (
                source["run"]["method"] != method or source["run"]["mode"] != "in-n4a"
                or source["run"]["role"] != "binding"
                or recorded["native_library_sha256"] != args.library_sha
                or recorded["library_revision"] != args.revision
            ):
                raise ValueError(f"{method}/{entry['case']}: not the portable Python SDK operand of the pinned library")
            gap, detail = plan(method, source, args.methods, roles)
            if "axis" in manifest.get("fit_input_profiles", []):
                gap, detail = named_axis_plan(method, source, args.methods[method], roles, gap, detail)
            selected.append((entry, source, gap, detail))
    order = {(e["method"], e["case"]): i for i, e in enumerate(manifest["cases"])}
    return sorted(selected, key=lambda row: order[row[0]["method"], row[0]["case"]])


def published_axis(axis: list[float]) -> list[float]:
    """The axis as the SDK publishes spectral headers; the unrounded values are kept separately."""
    return [float(format(value, ".12g")) for value in axis]


def named_axis_plan(method: str, source: dict, entry: dict, roles: dict, gap: str | None,
                    detail: dict) -> tuple[str | None, dict]:
    """Admit a recipe whose only required fit input is the archived named axis; else keep the plan.

    Only one Methods step on the fit and held-out partitions qualifies, either a generated role
    class or an SDK adapter that forwards its parameters unchanged, with one axis and one declared
    unit for both partitions. Nothing is inferred: a splice recipe must state every native option.
    """
    if gap != "unsupported_fit_input_profile" or detail.get("inputs") != ["axis"]:
        return gap, detail
    data = source["dataset"]
    steps = [step for step in source["recipe"]["pipeline"] if step.get("operator") != OBSERVER]
    if len(steps) != 1 or set(data) != {"fit", "evaluate"}:
        return gap, detail
    (step,) = steps
    operator, params = step.get("operator"), step.get("params") or {}
    if method not in {roles.get(operator), SDK_AXIS_ADAPTERS.get(operator)}:
        return gap, detail
    if unknown := set(params) - {param["name"] for param in entry["params"]}:
        raise ValueError(f"{method}: parameters {sorted(unknown)} are not in the manifest")
    if operator == "MethodsSdkSplice" and [name for name in SPLICE_OPTIONS if name not in params]:
        return gap, detail
    fit, evaluate = data["fit"], data["evaluate"]
    unit = fit.get("axis_unit")
    if not (isinstance(unit, str) and unit.strip() and fit.get("axis") and fit["axis"] == evaluate.get("axis")
            and unit == evaluate.get("axis_unit") and len(fit["axis"]) == len(fit["x"][0])):
        return gap, detail
    return None, {"recipe": {"inputProfile": NAMED_AXIS_PROFILE,
                             "pipeline": [{"class": f"n4m:{method}", "params": params}, WASM_TERMINAL]}}


def case_state(entry: dict, source: dict, detail: dict, port: str) -> dict:
    """The DAG tables, role recipe and archived inputs of one planned case."""
    method, data = entry["method"], source["dataset"]
    paired = detail["recipe"].get("inputProfile", "").endswith("paired-spectra-v1")
    inputs = archived_inputs(data, paired)
    steps = role_steps(detail["recipe"])
    fit, evaluate = partitions(data, inputs)
    label = "tx-" + sha(f"{method}/{entry['case']}".encode())[:12]
    state = {"method": method, "id": entry["case"], "port": port, "inputs": inputs, "steps": steps,
             "operator": {"type": "N4mRolePipeline", "steps": steps}, "fit": fit, "evaluate": evaluate,
             "label": label, "named_axis": None}
    if detail["recipe"].get("inputProfile") == NAMED_AXIS_PROFILE:
        # The archived axis and declared unit: the fit input of REFIT, then the held-out axis of
        # the target-free replay. The negative control declares the same values in another unit.
        axis, unit = data["fit"]["axis"], data["fit"]["axis_unit"]
        state["named_axis"] = {
            "fit": {"values": axis, "unit": unit, "fit_input": True},
            "replay": {"values": data["evaluate"]["axis"], "unit": data["evaluate"]["axis_unit"], "fit_input": False},
            "other_unit": {"values": data["evaluate"]["axis"], "unit": "cm-1" if unit == "nm" else "nm",
                           "fit_input": False},
        }
    return state


def seal(args, out: Path, measured: dict[str, list], sources: dict) -> tuple[list, list]:
    """Seal each method's runs as results-only Core archives, reopen them and verify the route."""
    checks, reopened = [], []
    (out / "evidence").mkdir()
    for method, cases in measured.items():
        directory = out / "evidence" / method
        collect({"method_id": method, "cases": cases}, "transform", directory, args.core_sdk, args.node)
        index = json.loads((directory / "comparison-index.json").read_bytes())
        for case, indexed in zip(cases, index["cases"], strict=True):
            source = sources[method, case["id"]]
            primary = {"dataset_sha256": source["datasetSha256"], "records": {ARCHIVED_SOURCE: source},
                       "outputs": {ARCHIVED_SOURCE: {"outputs": source["result"]["outputs"]}}}
            verified = verify_host_receipt(directory, method, indexed, primary, args.core_sdk, args.node)
            (run,) = case["runs"]
            sealed = verified["records"][run["id"]]
            if (sealed["datasetSha256"] != source["datasetSha256"] or sealed["result"]["outputs"] != run["outputs"]
                    or sealed["run"]["runtime"] != run["runtime"] or sealed["recipe"] != run["recipe"]):
                raise ValueError(f"{method}/{case['id']}: the sealed Octave archive differs from the verified run")
            (comparison,) = verified["comparisons"]
            verify_octave_typed_transform(method, source, sealed, verified["runs"][run["id"]], comparison)
            if "named_axis" in sealed["run"]["runtime"]:
                verify_octave_named_axis(method, source, sealed, comparison)
            checks.extend(case["comparisons"])
            reopened.append({"method": method, "case": case["id"],
                             "archive": str((directory / indexed["runs"][0]["archive"]).relative_to(out)),
                             "archive_sha256": sealed["sha256"], "dataset_sha256": sealed["datasetSha256"],
                             "source_archive_sha256": source["sha256"]})
    return checks, reopened


def campaign(manifest_path: Path, out: Path, only: set | None) -> int:
    manifest = load_manifest(manifest_path)
    args = check_environment(manifest)
    driver, provenance = load_owner_driver(args, manifest["pins"], "axis" in manifest.get("fit_input_profiles", []))
    roles = role_methods(args.revision)
    expected = {(entry["method"], entry["case"]): entry.get("expect", "measured") for entry in manifest["cases"]}
    out.mkdir(parents=True)
    measured: dict[str, list] = defaultdict(list)
    sources, outcomes = {}, []
    with TemporaryDirectory(prefix="octave-transform-cohort-", dir=out) as temp:
        route = Route(args, driver, manifest["typed_port"]["name"], Path(temp), provenance)
        for entry, source, gap, detail in classify(args, manifest, roles, only):
            method, name = entry["method"], entry["case"]
            row = {"method": method, "case": name, "source_archive_sha256": source["sha256"], "status": gap}
            print(f"{method}/{name}: planned as {gap or 'measured'}", flush=True)
            if gap is not None:
                row["message"] = f"{gap}: {GAP_CLASSES[gap]}"
                if detail.get("recipe"):
                    row["observed"] = observe(route, case_state(entry, source, detail, route.port))
                    if row["observed"]["status"] == "failed":
                        row.update(status="failed", message=row["observed"]["message"])
                outcomes.append(row)
                continue
            case = case_state(entry, source, detail, route.port)
            try:
                matched = measure(route, case, source, args.methods[method])
            except OWNER_REFUSALS as error:
                message = f"{type(error).__name__}: {owner_message(error)}"
                outcomes.append({**row, "status": "refused", "message": message})
            except ValueError as error:
                outcomes.append({**row, "status": "failed", "message": str(error)})
            else:
                (check,) = matched["comparisons"]
                row.update(status="measured" if check["status"] == "pass" else "failed",
                           max_abs_error=check["max_abs_error"],
                           max_abs_error_unrounded=check["max_abs_error_unrounded"])
                if row["status"] == "failed":
                    row["message"] = f"held-out spectra differ from the archive by {check['max_abs_error']:.3g}"
                else:
                    measured[method].append(matched)
                    sources[method, name] = source
                outcomes.append(row)
            print(f"{method}/{name}: {outcomes[-1]['status']}", flush=True)
    if file_sha256(args.native_library) != args.library_sha:
        raise ValueError("The Methods runtime changed during the cohort")
    shutil.copyfile(manifest_path, out / "manifest.json")
    seal_failure = None
    try:
        checks, reopened = seal(args, out, measured, sources) if measured else ([], [])
    except ValueError as error:
        checks, reopened, seal_failure = [], [], str(error)
    unexpected = unexpected_outcomes(outcomes, expected)
    summary = {
        "schema_version": 1,
        "profile": PROFILE,
        "revision": args.revision,
        "host": execution_host(),
        "source_evidence": str(args.preview),
        "source_index_sha256": manifest["source"]["index_sha256"],
        "manifest_sha256": sha(manifest_path.read_bytes()),
        "environment": {
            "python": sys.version.split()[0],
            "native_library": str(args.native_library), "native_library_sha256": args.library_sha,
            "methods_octave": str(args.methods_octave), "methods_octave_mex_sha256": args.mex_sha,
            "octave": str(args.octave), "dag_wheel_sha256": args.wheel_sha, "dag_extension_sha256": args.extension_sha,
            **provenance,
            "runner_sha256": file_sha256(Path(__file__)),
        },
        "comparison_rule": "Held-out spectra from the DAG typed output of a cold-replayed Octave worker, rounded to "
        "binary32, equal the archived binary32 Python SDK spectra exactly on the same ordered sample IDs, axis "
        "and unit. A named-axis case labels them with the axis and unit Methods states, published as the SDK "
        "publishes headers, whose unrounded binary64 equals the archived axis bit for bit; its cold replay in "
        "another unit must be refused by the owner.",
        "fit_input_profiles": manifest.get("fit_input_profiles", []),
        "counts": {
            "cases": len(outcomes),
            "measured": sum(row["status"] == "measured" for row in outcomes),
            "refused_by_octave_controller": sum(row["status"] == "refused" for row in outcomes),
            "failed": sum(row["status"] == "failed" for row in outcomes),
            "not_run": sum(row["status"] not in {"measured", "refused", "failed"} for row in outcomes),
            "comparisons": Counter(check["status"] for check in checks),
        },
        "max_abs_error": max((check["max_abs_error"] for check in checks), default=None),
        "max_abs_error_unrounded": max((check["max_abs_error_unrounded"] for check in checks), default=None),
        "groups": group_outcomes(outcomes),
        "outcomes": outcomes,
        "unexpected_outcomes": unexpected,
        "seal_failure": seal_failure,
        "reopened_archives": reopened,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({"counts": summary["counts"], "max_abs_error": summary["max_abs_error"],
                      "unexpected_outcomes": unexpected}, indent=2))
    return 1 if unexpected or summary["counts"]["failed"] or seal_failure else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory; an existing one is refused")
    parser.add_argument("--case", action="append", metavar="METHOD/CASE",
                        help="Restrict to these manifest cases (repeatable)")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    only = set(args.case) if args.case else None
    if only is not None:
        known = {f"{case['method']}/{case['case']}" for case in load_manifest(args.manifest)["cases"]}
        if only - known:
            parser.error(f"not in the manifest: {sorted(only - known)}")
    return campaign(args.manifest.resolve(strict=True), args.out, only)


if __name__ == "__main__":
    raise SystemExit(main())
