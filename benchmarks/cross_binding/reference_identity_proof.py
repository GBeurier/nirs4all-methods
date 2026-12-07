# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Prove which third-party callable a sealed SDK reference archive stands for, or report that none can be proven.

The composition names one canonical third-party reference per method (callable, language, package version). A sealed
SDK reference archive carries only the label of the harness function that produced it and the versions of the SDK
interpreter, so its own row can differ from the canonical identity in version or label without the numbers being
different. This module closes that gap only by execution: the pinned interpreter calls exactly the canonical callable
on the archived input bits with the archived options, and the row inherits the canonical identity when, and only when,

* the archive is intact and its sealed dataset, recipe options and reference output are the ones the proof names,
* the options map onto the callable without glue beyond a declared scalar, a tuple concatenation or a unit,
* every package behind the callable is installed at the pinned version and its loaded file matches its install record,
* the callable computed the sealed output exactly after rounding to the archive precision, and
* the identity so established equals the method's canonical measurement, field for field.

A sealed reference may also be the augmenter of a generated calibration batch. The archive then has to declare the
callable it stands for (``reference_symbol``), carry the one-generated-row-per-calibration-row batch control and
the recorded seed, and hold the generated rows, origin identities and inherited targets in calibration order.

Anything else is reported with its reason (mismatch, missing claim, native canonical reference) and keeps the
existing canonical control. Nothing here times a run, edits an archive or reads an external result file.

Two different facts are kept apart. The proof is a *standalone witness*: a fresh call in a separate interpreter shows
what the callable computes on the archived bits, not what the archived pipeline ran. A sealed row is labelled with the
canonical identity (and may become the canonical operand of an n4a row) only when the archive's own SDK execution
receipt also attests it: the run recorded, while it executed, the same callables with call counts and the same
install-record-verified package versions. A witness without that attestation stays attached to the row as provenance
and never relabels it, so a fresh prospectr, R or newer-SciPy call is never reported as what the archive executed.
"""

import argparse
import functools
import hashlib
import importlib.util
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
from array import array
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

SCHEMA = "nirs4all-methods.reference-identity-proof.v1"
PROOF_NAME = "reference-identity.json"
WORKER = Path(__file__).with_name("reference_identity_worker.py")
DEFAULT_LOCK = Path(__file__).resolve().parents[2] / "parity/environments/spectral-live-python.lock"
TRANSFORM = "transform"
AUGMENTER = "augmenter"
CONTROL = "sample-control"
GENERATED = "generated_calibration"
# The SDK control that draws one generated row for every calibration row, as one batch.
BATCH_CONTROL = {"count": 1, "selection": "all", "variation_scope": "batch"}
REPRODUCED = "reproduced"
REPRODUCED_DEFINED_ROWS = "reproduced_defined_rows"
EXECUTED = {REPRODUCED, REPRODUCED_DEFINED_ROWS}
# What an archived run must say about itself to be the canonical operand: written by the recorder while nirs4all.run ran
# (``sdk_execution_attestation``), under the run's runtime next to the SDK identity. Archives sealed without it attest nothing.
ATTESTATION = "execution_attestation"
ATTESTATION_SCHEMA = "nirs4all-methods.sdk-execution-attestation.v1"
SDK_HOST = {"sdk": "nirs4all", "entrypoint": "nirs4all.run"}


class ProofError(ValueError):
    """A reference identity receipt does not match its archive or its proof."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_sealed(path):
    """Read one sealed archive after checking every member against its manifest."""
    path = Path(path)
    data = path.read_bytes()
    with ZipFile(BytesIO(data)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        members = {}
        for member in manifest["members"]:
            payload = archive.read(member["path"])
            if len(payload) != member["byte_length"] or sha256_bytes(payload) != member["sha256"]:
                raise ProofError(f"{path.name}: member {member['path']} differs from its manifest")
            members[member["path"]] = payload
    return {"sha256": sha256_bytes(data), "dataset_sha256": sha256_bytes(members["dataset.json"]),
            "dataset": json.loads(members["dataset.json"]), "recipe": json.loads(members["recipe.json"]),
            "result": json.loads(members["result.json"]), "run": json.loads(members["run.json"])}


def constant_rows(rows):
    """Indices of the rows without spread, where a function that divides by the row standard deviation is 0 / 0."""
    return [i for i, row in enumerate(rows) if all(value == row[0] for value in row)]


# A claim may declare rows where its callable has no value by definition. Every rule is re-derived from the archive.
UNDEFINED_RULES = {"constant_rows": constant_rows}


def matrix_digest(rows):
    """Digest of a rectangular matrix as little-endian binary64. The worker computes the same value with NumPy."""
    flat = array("d", itertools.chain.from_iterable(rows))
    if sys.byteorder == "big":
        flat.byteswap()
    shape = [len(rows), len(rows[0]) if rows else 0]
    return sha256_bytes(json.dumps(shape).encode() + b"\0" + flat.tobytes())


def rounded_digest(rows, dtype):
    """Digest of the matrix after storage at ``dtype`` (binary32 archives hold float32 values)."""
    if dtype == "float64":
        return matrix_digest(rows)
    if dtype != "float32":
        raise ProofError(f"unsupported archive dtype {dtype}")
    stored = array("f", itertools.chain.from_iterable(rows))
    if not all(math.isfinite(value) for value in stored):
        raise ProofError("archived output does not hold finite binary32 values")
    width = len(rows[0]) if rows else 0
    return matrix_digest([list(stored[i * width:(i + 1) * width]) for i in range(len(rows))])


def reference_node(recipe):
    """The one node that produced the sealed reference: a transform, or the augmenter of a generated batch."""
    nodes = [node for node in recipe.get("pipeline", ()) if node.get("id") in {TRANSFORM, AUGMENTER}]
    return nodes[0] if len(nodes) == 1 else None


def generated_refusal(sealed, node):
    """Why the sealed output of an augmenter is not the one-to-one image of the calibration batch, or None.

    A claim maps each calibration row to one generated row. That holds only for the batch-scope control that
    makes one row per calibration row, with the generated rows, their origin identities and inherited targets in
    calibration order, and the seed the augmenter was given equal to the seed the run recorded.
    """
    fit = sealed["dataset"]["fit"]
    output = sealed["result"]["outputs"][0]
    controls = [item for item in sealed["recipe"]["pipeline"] if item.get("id") == CONTROL]
    if len(controls) != 1 or controls[0].get("operator") != "sample_augmentation" or controls[0].get("params") != BATCH_CONTROL:
        return "the sample control is not one generated row per calibration row drawn as one batch"
    if output.get("partition") != GENERATED or output["shape"][0] != len(fit["x"]):
        return "the sealed output is not one generated calibration row per calibration row"
    if (output.get("origin_sample_indices") != list(range(len(fit["x"]))) or output.get("origin_ids") != fit["sample_ids"]
            or output.get("y") != fit["y"]):
        return "the generated rows do not follow the calibration rows, identities and targets in order"
    seed = (node.get("params") or {}).get("seed")
    if type(seed) is not int or seed != sealed["run"]["runtime"].get("seed"):
        return "the augmenter seed is not the seed the run recorded"
    return None


def _normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path):
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            name, _, version = line.partition("==")
            pins[_normalize(name.strip())] = version.strip()
    return pins


def canonical_measurements(composition):
    """Canonical reference per method from the composition: ``(kind, name, language, symbol, version)``."""
    result = {}
    for method in composition["methods"]:
        reference = method.get("canonicalReference")
        if reference:
            measurement = reference["measurement"]
            result[method["id"]] = {"kind": reference["kind"], **{
                key: measurement.get(key) for key in ("name", "language", "symbol", "version")}}
    return result


def _identity(claim_id, claim, environment):
    versions = {dist: environment[dist]["version"] for dist in claim["dists"]}
    return {"name": claim_id, "language": claim["language"], "symbol": claim_id,
            "version": claim["version"].format(**versions)}


def _environment_refusal(claim, environment, pins):
    for dist in claim["dists"]:
        record = environment.get(dist)
        if record is None:
            return f"{dist} was not measured"
        if claim["language"] == "Python":
            if not record.get("record_verified"):
                return f"the loaded {dist} files do not match its install record"
            pinned = pins.get(_normalize(dist))
            if pinned is None or pinned != record["version"]:
                return f"{dist} {record['version']} is not the pinned {pinned}"
        elif not record.get("file_sha256") and dist != "R":
            return f"{dist} has no digest of its installed code"
    return None


def _judge(claim_id, claim, canonical, outcome, environment, pins):
    """Return ``(eligible, reason)`` for one executed case."""
    if outcome["status"] not in EXECUTED:
        return False, {"differs": outcome.get("detail") or "the callable's output differs from the sealed reference output",
                       "parameter_mapping_refused": outcome.get("detail"),
                       "execution_error": outcome.get("detail")}[outcome["status"]]
    if reason := _environment_refusal(claim, environment, pins):
        return False, reason
    if set(outcome["calls"]) != set(claim["trace"]) or any(count < 1 for count in outcome["calls"].values()):
        return False, "the declared callables were not the ones called"
    identity = _identity(claim_id, claim, environment)
    expected = {key: canonical.get(key) for key in ("name", "language", "symbol", "version")}
    if identity != expected:
        return False, f"the proven identity {identity} is not the canonical reference {expected}"
    return True, None


def plan_cases(index, methods=None, *, only_missing=True):
    """Yield ``(method, case)`` for the cases to examine: those without a C++ row unless told otherwise."""
    for method in sorted(index if methods is None else set(methods) & index.keys()):
        for case in index[method]["cases"]:
            if only_missing and (case.get("cppNative") or case.get("cppReference")):
                continue
            yield method, case


def _source_case(preview, method, case, canonical, claims):
    """The sealed reference facts and either a job for the worker or the reason there is none."""
    sealed = read_sealed(preview / case["reference"])
    node = reference_node(sealed["recipe"])
    entry = {"referenceArchiveSha256": sealed["sha256"], "datasetSha256": sealed["dataset_sha256"],
             "node": node and node["id"], "label": node and node.get("operator"), "params": node and node.get("params"),
             "sdkRuntime": {key: sealed["run"]["runtime"].get(key) for key in (
                 "python", "numpy", "scipy", "sdk", "sdk_version", "sdk_git_commit", "sdk_source_dirty")}}
    if node is not None and node["id"] == AUGMENTER:
        # The harness records the callable it stands for; the recorded seed is the run's own.
        entry.update(referenceSymbol=node.get("reference_symbol"), seed=sealed["run"]["runtime"].get("seed"))
    canon = canonical.get(method)
    if canon is None:
        return entry, None, "native_reference", "the method has no canonical reference in the composition"
    if canon["kind"] == "native":
        return entry, None, "native_reference", "the canonical reference is the native C++ implementation"
    claim = claims.get(canon["symbol"])
    if node is None:
        return entry, None, "no_claim", "the sealed recipe has no single transform or augmenter node"
    if claim is None:
        return entry, None, "no_claim", (
            f"no single-call executable claim for {canon['symbol']}: the sealed reference ran the harness "
            f"function labelled {node['operator']}")
    if node["operator"] not in claim["labels"]:
        return entry, None, "label_not_claimed", (
            f"{canon['symbol']} does not attest the sealed reference labelled {node['operator']}")
    outputs = sealed["result"]["outputs"]
    if (len(outputs) != 1 or outputs[0].get("dtype") not in {"float32", "float64"}
            or not {"shape", "values"} <= outputs[0].keys()):
        return entry, None, "unsupported_output", "this proof requires one shaped floating-point output"
    (output,) = outputs
    dataset = sealed["dataset"]
    if any("x" not in dataset.get(partition, {}) for partition in ("fit", "evaluate")):
        return entry, None, "unsupported_input", "this proof requires archived fit and evaluation matrices"
    entry.update(dtype=output["dtype"], shape=output["shape"],
                 expectedSha256=rounded_digest(output["values"], output["dtype"]),
                 inputSha256={part: matrix_digest(dataset[part]["x"]) for part in ("fit", "evaluate")})
    if node["id"] == AUGMENTER:
        if node.get("reference_symbol") != canon["symbol"]:
            return entry, None, "label_not_claimed", (
                f"the sealed reference declares the callable {node.get('reference_symbol')!r}, not {canon['symbol']}")
        if reason := generated_refusal(sealed, node):
            return entry, None, "provenance_refused", reason
    job = {"id": f"{method}/{case['id']}", "claim": canon["symbol"], "params": node["params"],
           "fit": sealed["dataset"]["fit"]["x"], "evaluate": sealed["dataset"]["evaluate"]["x"],
           "dtype": output["dtype"], "expected": output["values"]}
    return entry, job, None, None


def _load_worker():
    """The claim table, loaded from its file so that it is the very source the pinned interpreter runs."""
    spec = importlib.util.spec_from_file_location("reference_identity_worker", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def worker_module():
    """The worker module, loaded once: its claim table, call tracing and install-record verification."""
    return _load_worker()


def _claims():
    return worker_module().CLAIMS


def attestation_refusal(recipe, runtime, entry, environment):
    """Why the archive's own SDK execution receipt does not attest what the standalone witness proved, or None.

    ``entry`` is the proof of one case and ``environment`` the packages the witness ran against. The archive attests the
    identity only when it was recorded by a Python SDK run of the same language as the callable, and that run recorded the
    callables it called (exactly the claim's, each at least once) and every package of the claim at the witness's version,
    each verified against its install record. A different package version, language or callable is refused, never mapped.
    """
    identity = entry["identity"]
    if recipe.get("language") != identity["language"]:
        return (f"the proof called {identity['symbol']} ({identity['language']}) in a separate process; the archived run "
                f"executed in the {recipe.get('language')} SDK and never called it")
    if any(runtime.get(key) != value for key, value in SDK_HOST.items()):
        return "the archive was not recorded by a nirs4all.run execution"
    attested = runtime.get(ATTESTATION)
    if not isinstance(attested, dict) or attested.get("schema") != ATTESTATION_SCHEMA:
        recorded = ", ".join(f"{name} {runtime[key]}" for key, name in (
            ("numpy", "numpy"), ("scipy", "scipy"), ("scikit_learn", "scikit-learn")) if key in runtime)
        return ("the archived SDK execution receipt attests no callable or package execution"
                + (f" (it records {recorded})" if recorded else "") + ": the proof is a standalone witness")
    calls, packages = attested.get("callables"), attested.get("packages")
    if (not isinstance(calls, dict) or set(calls) != set(entry["trace"])
            or not all(type(count) is int and count >= 1 for count in calls.values())):
        return f"the archived run called {sorted(calls) if isinstance(calls, dict) else calls}, not the proof's {sorted(entry['trace'])}"
    claim = _claims()[entry["claim"]]
    for dist in claim["dists"]:
        record = (packages or {}).get(dist)
        if not isinstance(record, dict) or record.get("record_verified") is not True:
            return f"the archived run did not record {dist} verified against its install record"
        if record.get("version") != environment[dist]["version"]:
            return (f"the archived run executed {dist} {record.get('version')}; the standalone witness ran "
                    f"{dist} {environment[dist]['version']}")
    archived = _identity(entry["claim"], claim, packages)
    if archived != identity:
        return f"the archived run executed {archived}, not the proven {identity}"
    return None


def prove(preview, composition, out, python, *, lock=DEFAULT_LOCK, methods=None, only_missing=True, env=None,
          revision=None):
    """Run every claim in one worker process and write one proof file per method below ``out``."""
    worker = _load_worker()
    preview, out = Path(preview).resolve(), Path(out)
    index = json.loads((preview / "index.json").read_bytes())
    canonical = canonical_measurements(json.loads(Path(composition).read_bytes()))
    pins = read_lock(lock)
    entries, jobs = {}, []
    for method, case in plan_cases(index, methods, only_missing=only_missing):
        entry, job, status, reason = _source_case(preview, method, case, canonical, worker.CLAIMS)
        entries[(method, case["id"])] = entry
        entry["canonical"] = canonical.get(method)
        if job is None:
            entry.update(status=status, eligible=False, reason=reason)
        else:
            jobs.append(job)
    results = {"results": {}, "environment": {}}
    if jobs:
        work = out.parent / f".{out.name}.work"
        work.mkdir(parents=True, exist_ok=False)
        (work / "jobs.json").write_text(json.dumps(jobs, allow_nan=False), encoding="utf-8")
        process = subprocess.run([str(python), "-I", str(WORKER), str(work / "jobs.json"), str(work / "results.json")],
                                 check=True, env=env, capture_output=True, text=True)
        results = json.loads((work / "results.json").read_bytes())
        for name in ("jobs.json", "results.json"):
            (work / name).unlink()
        work.rmdir()
        if process.stderr.strip():
            results["stderr"] = process.stderr.strip()[-2000:]
    executable = Path(results.get("executable", sys.executable)).resolve()
    header = {
        "schema": SCHEMA, "revision": revision,
        "worker": {"sha256": sha256_bytes(WORKER.read_bytes()), "python": results.get("python"),
                   "interpreter": str(Path(results["executable"])) if "executable" in results else None,
                   "interpreter_sha256": sha256_bytes(executable.read_bytes()) if "executable" in results else None},
        "lock": {"path": str(Path(lock)), "sha256": sha256_bytes(Path(lock).read_bytes())},
        "composition_sha256": sha256_bytes(Path(composition).read_bytes()),
        "preview_index_sha256": sha256_bytes((preview / "index.json").read_bytes()),
        "environment": results["environment"],
    }
    for (method, case_id), entry in entries.items():
        outcome = results["results"].get(f"{method}/{case_id}")
        if outcome is not None:
            claim = worker.CLAIMS[entry["canonical"]["symbol"]]
            eligible, reason = _judge(entry["canonical"]["symbol"], claim, entry["canonical"], outcome,
                                      results["environment"], pins)
            entry.update(status=outcome["status"], eligible=eligible, reason=reason, claim=outcome["claim"],
                         calls=outcome.get("calls"), trace=list(claim["trace"]), warnings=outcome.get("warnings", {}),
                         maxAbs=outcome.get("max_abs"), differing=outcome.get("differing"),
                         directSha256=outcome.get("direct_sha256"), roundedSha256=outcome.get("rounded_sha256"),
                         excluded=outcome.get("excluded"))
            if outcome.get("input_sha256") not in (None, entry["inputSha256"]):
                entry.update(eligible=False, reason="the worker received different input bits than the archive holds")
            if eligible:
                entry["identity"] = _identity(entry["claim"], claim, results["environment"])
    summary = {}
    for (method, case_id), entry in sorted(entries.items()):
        document = out / method / PROOF_NAME
        proof = json.loads(document.read_bytes()) if document.exists() else {**header, "method": method, "cases": {}}
        proof["cases"][case_id] = entry
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(json.dumps(proof, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        row = summary.setdefault(method, {})
        key = "eligible" if entry["eligible"] else entry["status"]
        row[key] = row.get(key, 0) + 1
        if entry["eligible"] and entry.get("excluded"):
            row["eligible_defined_rows"] = row.get("eligible_defined_rows", 0) + 1
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return summary, entries


# --- verification ------------------------------------------------------------------------------------------------

def verify_receipt(root, method, case, *, proof_path=None, proof_sha256=None, archive=None):
    """Return the proven identity of one case after re-reading its archive. Raise ProofError otherwise.

    ``root`` is the preview that holds the case's archives. The receipt names the proof by path and digest.
    """
    root = Path(root).resolve()
    receipt = case.get("referenceIdentity")
    if proof_path is None:
        if not receipt:
            raise ProofError(f"{method}/{case['id']}: no reference identity receipt")
        proof_path = (root / receipt["proof"]).resolve()
        proof_sha256 = receipt["sha256"]
        if not proof_path.is_relative_to(root):
            raise ProofError(f"{method}/{case['id']}: proof leaves the evidence directory")
    data = Path(proof_path).read_bytes()
    if proof_sha256 and sha256_bytes(data) != proof_sha256:
        raise ProofError(f"{method}/{case['id']}: the proof file changed after it was recorded")
    proof = json.loads(data)
    entry = proof.get("cases", {}).get(case["id"])
    if proof.get("schema") != SCHEMA or proof.get("method") != method or entry is None:
        raise ProofError(f"{method}/{case['id']}: the proof does not describe this case")
    if not entry.get("eligible") or entry.get("status") not in EXECUTED or not entry.get("identity"):
        raise ProofError(f"{method}/{case['id']}: the proof does not attest an identity ({entry.get('reason')})")
    sealed = read_sealed(archive or root / case["reference"])
    node = reference_node(sealed["recipe"])
    output = sealed["result"]["outputs"][0]
    excluded = entry.get("excluded")
    undefined = None
    if excluded:
        rule = UNDEFINED_RULES.get(excluded.get("rule"))
        evaluate = sealed["dataset"]["evaluate"]["x"]
        rows = rule(evaluate) if rule else None
        undefined = bool(rows) and excluded["rows"] == rows and excluded["of"] == len(evaluate) and all(
            output["values"][i][j] == excluded["sealed"] for i in rows for j in range(len(output["values"][i])))
    checks = {
        "archive": entry["referenceArchiveSha256"] == sealed["sha256"],
        "dataset": entry["datasetSha256"] == sealed["dataset_sha256"],
        "node": node is not None and entry.get("node", TRANSFORM) == node["id"],
        "label": node is not None and entry["label"] == node["operator"],
        "options": node is not None and entry["params"] == node["params"],
        "inputs": entry["inputSha256"] == {"fit": matrix_digest(sealed["dataset"]["fit"]["x"]),
                                           "evaluate": matrix_digest(sealed["dataset"]["evaluate"]["x"])},
        "output": entry["expectedSha256"] == rounded_digest(output["values"], output["dtype"])
        == entry["roundedSha256"] and entry["dtype"] == output["dtype"],
        "execution": entry["maxAbs"] == 0.0 and entry["differing"] == 0 and set(entry["calls"]) == set(entry["trace"])
        and all(count >= 1 for count in entry["calls"].values()),
        # Rows outside the callable's domain are listed, re-derived from the archive and never hidden.
        "excluded": undefined if excluded else entry["status"] == REPRODUCED,
    }
    if node is not None and node["id"] == AUGMENTER:
        # The proof is bound to the callable the harness declared, the run's own seed and the calibration order.
        checks["generation"] = (entry.get("referenceSymbol") == node.get("reference_symbol") == entry["claim"]
                                and entry.get("seed") == sealed["run"]["runtime"].get("seed")
                                and generated_refusal(sealed, node) is None)
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ProofError(f"{method}/{case['id']}: the proof does not match its archive ({', '.join(failed)})")
    refusal = attestation_refusal(sealed["recipe"], sealed["run"]["runtime"], entry, proof["environment"])
    # ``attested`` decides whether the archive may carry the identity. The witness above is always kept as provenance.
    return {**entry["identity"], "attested": refusal is None, "attestationRefusal": refusal,
            "proof": {"sha256": sha256_bytes(data), "maxAbs": entry["maxAbs"], "sdkRuntime": entry["sdkRuntime"],
                      "claim": entry["claim"], "interpreter": proof["worker"]["python"], "excluded": excluded,
                      "calls": entry["calls"], "warnings": entry.get("warnings", {})}}


def proven_cases(proof_dir, preview, method, *, attested_only=False):
    """Verified receipts of every eligible case of ``method`` in ``proof_dir`` against the archives in ``preview``.

    With ``attested_only`` a case whose archive does not attest the identity is left out: its witness proves what the
    callable computes, not what the archived run executed, so it cannot make the archive the canonical operand.
    """
    document = Path(proof_dir) / method / PROOF_NAME
    if not document.exists():
        return {}
    proof = json.loads(document.read_bytes())
    index = json.loads((Path(preview) / "index.json").read_bytes())
    cases = {case["id"]: case for case in index[method]["cases"]}
    receipts = {case_id: verify_receipt(preview, method, cases[case_id], proof_path=document,
                                        proof_sha256=sha256_bytes(document.read_bytes()))
                for case_id, entry in proof["cases"].items() if entry.get("eligible") and case_id in cases}
    return {case_id: receipt for case_id, receipt in receipts.items() if receipt["attested"] or not attested_only}


def attach_receipts(preview, proofs, out, methods=None):
    """Write ``out``, a hardlinked copy of ``preview``, whose cases that already hold a native C++ row carry the receipt.

    The C++ archive and its comparison are untouched: the receipt only says that the canonical third-party callable,
    called afresh, reproduces the sealed reference output the C++ run was compared with. It relabels the row only where
    the archive also attests the execution (see ``attestation_refusal``); elsewhere it is a visible standalone witness.
    Every receipt is verified against its archive before it is written; a case without a C++ row, an ineligible case or
    one that already has a receipt is left alone.
    """
    preview, proofs, out = Path(preview).resolve(), Path(proofs).resolve(), Path(out)
    if out.exists():
        raise ProofError(f"{out} exists")
    index = json.loads((preview / "index.json").read_bytes())
    attached = {}
    for method in sorted(index if methods is None else set(methods) & index.keys()):
        document = proofs / method / PROOF_NAME
        if not document.exists():
            continue
        verified = proven_cases(proofs, preview, method)
        for case in index[method]["cases"]:
            if case["id"] in verified and case.get("cppNative") and not case.get("referenceIdentity"):
                case["referenceIdentity"] = {"proof": f"{method}/{PROOF_NAME}", "sha256": sha256_bytes(document.read_bytes())}
                attached.setdefault(method, []).append(case["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    link = os.link if preview.stat().st_dev == out.parent.stat().st_dev else shutil.copy2
    shutil.copytree(preview, out, copy_function=link)
    for method in attached:
        shutil.copyfile(proofs / method / PROOF_NAME, out / method / PROOF_NAME)
    (out / "index.json").unlink()
    (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return attached


def _attach_main(argv):
    parser = argparse.ArgumentParser(prog="reference_identity_proof.py attach", description=attach_receipts.__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--proofs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", action="append")
    args = parser.parse_args(argv)
    attached = attach_receipts(args.preview, args.proofs, args.out, args.method)
    print(json.dumps({method: len(cases) for method, cases in attached.items()}, indent=1, sort_keys=True))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["attach"]:
        return _attach_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spectral-python", type=Path, required=True, help="interpreter of the pinned live environment")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--r-env", type=Path, help="prefix of the R installation that runs the R claims")
    parser.add_argument("--revision")
    parser.add_argument("--method", action="append")
    parser.add_argument("--all-cases", action="store_true", help="also prove cases that already hold a C++ row")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new directory")
    env = {"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if args.r_env:
        env.update(PATH=f"{args.r_env}/bin:{env['PATH']}", LD_LIBRARY_PATH=f"{args.r_env}/lib")
    args.out.mkdir(parents=True)
    summary, _ = prove(args.preview, args.composition, args.out, args.spectral_python, lock=args.lock,
                       methods=args.method, only_missing=not args.all_cases, env=env, revision=args.revision)
    totals = {}
    for row in summary.values():
        for key, value in row.items():
            totals[key] = totals.get(key, 0) + value
    print(json.dumps({"methods": len(summary), "cases": totals}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
