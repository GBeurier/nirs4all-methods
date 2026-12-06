# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Read a Core Rust results-only procedure chart and check what it attests, without trusting the driver that wrote it.

The Core Rust host (``nirs4all::procedure_charts``) seals each chart as a ``nirs4all.n4a.container.v1`` with the DAG-ML
procedure record, the recipe that reproduces it, a reference to the raw dataset by its ``sha256.raw.v1`` identity and the
effective-input artifact: the ``n4a.procedure-chart.effective-input.v1`` digest of the rows the chart sent to Methods.
This module recomputes that digest from the archived dataset, opens the container with the standard library and compares
the signed Methods runtime, the dataset identity, the training sample IDs and the outputs with what the driver reported.
Nothing here computes a scientific number.
"""

import hashlib
import json
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

EFFECTIVE_INPUT_PROFILE = "n4a.procedure-chart.effective-input.v1"
EFFECTIVE_INPUT_SCHEMA = "nirs4all.procedure-chart.effective-input"
EFFECTIVE_INPUT_OWNER = "nirs4all-core"
CONTROLLER_ID = "controller:methods.rust.diagnostic-chart"
CONTAINER_SCHEMA = "nirs4all.n4a.container.v1"
RAW_PROFILE = "sha256.raw.v1"
RECORD, MANIFESTS, SAMPLE_IDS = ("dagml/procedure_record.json", "recipe/controller_manifests.json",
                                 "recipe/training_sample_ids.json")


def effective_input_digest(sample_ids: list[str], x) -> str:
    """The digest of the rows of ``x`` in the order of ``sample_ids``.

    The preimage is the ASCII profile and a NUL byte, the little-endian ``u64`` row and column counts, each sample ID in row
    order as a little-endian ``u64`` byte length and its UTF-8 bytes, then every binary64 bit pattern row-major in
    little-endian order (NaN payloads and signed zeros kept).
    """
    rows = np.ascontiguousarray(x, dtype="<f8")
    if rows.ndim != 2 or rows.shape[0] != len(sample_ids) or rows.shape[1] == 0:
        raise ValueError(f"the effective input needs one row per sample ID, got {rows.shape} for {len(sample_ids)} IDs")
    digest = hashlib.sha256(EFFECTIVE_INPUT_PROFILE.encode() + b"\0")
    digest.update(int(rows.shape[0]).to_bytes(8, "little") + int(rows.shape[1]).to_bytes(8, "little"))
    for sample_id in sample_ids:
        encoded = sample_id.encode()
        digest.update(len(encoded).to_bytes(8, "little") + encoded)
    digest.update(rows.tobytes())
    return digest.hexdigest()


def archived_effective_input(dataset: dict) -> str:
    """The effective-input digest of the rows an archived dataset declares (its own sample IDs, in order)."""
    x = dataset["fit"]["x"]
    return effective_input_digest(dataset["fit"]["sample_ids"], np.asarray(x["values"], dtype=x["dtype"]).reshape(x["shape"]))


def operands_beyond_x(dataset: dict) -> list[str]:
    """The operands of an archived case other than the input matrix and its sample IDs: a chart binds none of them."""
    return sorted((set(dataset["fit"]) - {"sample_ids", "x"}) | set(dataset.get("auxiliary") or {})
                  | (set(dataset) - {"fit", "auxiliary"}))


def read_chart(path: Path, sha256: str | None = None) -> dict:
    """The verified members and artifacts of one sealed chart; a member that differs from its manifest digest is refused."""
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} is not the sealed chart of the evidence")
    with zipfile.ZipFile(BytesIO(data)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("schema") != CONTAINER_SCHEMA:
            raise ValueError(f"{path}: not a {CONTAINER_SCHEMA} container")
        members = {item["path"]: archive.read(item["path"]) for item in manifest["members"]}
    for item in manifest["members"]:
        raw = members[item["path"]]
        if hashlib.sha256(raw).hexdigest() != item["sha256"] or len(raw) != item["byte_length"]:
            raise ValueError(f"{path}: member {item['path']} differs from its manifest")
    artifacts = {artifact["id"]: artifact for artifact in manifest["artifacts"]}
    return {"sha256": hashlib.sha256(data).hexdigest(), "manifest": manifest, "artifacts": artifacts,
            "record": json.loads(members[RECORD]), "controllers": json.loads(members[MANIFESTS]),
            "training_sample_ids": json.loads(members[SAMPLE_IDS]),
            "recipe": {name: json.loads(members[f"recipe/{name}.json"])
                       for name in ("dsl", "training_envelope") if f"recipe/{name}.json" in members}}


def attest(chart: dict, *, controller_version: str, controller_id: str, effective_input: str, dataset_sha256: str,
           sample_ids: list[str], package_id: str, result_fingerprint: str, record_fingerprint: str) -> dict[str, bool]:
    """Compare a chart with the facts it must carry; every value is an independent expectation, not the driver's report."""
    artifacts, record = chart["artifacts"], chart["record"]
    effective = (artifacts.get("effective_input") or {}).get("identity") or {}
    dataset = (artifacts.get("input.dataset") or {}).get("identity") or {}
    (result,) = record["procedure_results"]
    return {
        "chart_signs_the_executing_runtime": bool(chart["controllers"]) and all(
            item["controller_version"] == controller_version and item["controller_id"] == controller_id
            for item in chart["controllers"]),
        "chart_binds_the_effective_input": effective == {
            "owner": EFFECTIVE_INPUT_OWNER, "schema": EFFECTIVE_INPUT_SCHEMA, "schema_version": 1,
            "fingerprint_profile": EFFECTIVE_INPUT_PROFILE, "fingerprint": effective_input},
        "chart_references_the_archived_dataset": (
            dataset.get("fingerprint_profile") == RAW_PROFILE and dataset.get("fingerprint") == dataset_sha256
            and {item["data_content_fingerprint"] for item in record["input_data_identities"]} == {dataset_sha256}),
        "chart_trains_on_the_archived_sample_ids": (
            record["training_sample_ids"] == sample_ids == chart["training_sample_ids"]),
        "chart_is_the_scope_package": record["package_id"] == package_id,
        "chart_carries_the_reported_results": (
            result["result_fingerprint"] == result_fingerprint and record["record_fingerprint"] == record_fingerprint),
    }
