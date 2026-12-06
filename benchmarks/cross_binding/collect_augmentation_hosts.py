# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Write host receipts for sealed host-SDK sample-augmentation archives.

Each host SDK seals its runs itself, under its owner's wire (see ``augmentation_host_evidence``). This tool
pairs every sealed run with the Python SDK binding archive of the same method and scenario in a staged
preview, opens both through Core (each under its own wire), computes the shared elementwise comparison of
their generated rows by origin lineage, and writes one ``comparison-index.json`` per scope beside a byte copy
of the archive. ``stage_spectral_sdk_preview --spectral-host-replays`` then verifies and attaches the
receipts. Nothing is re-sealed, rewritten or computed again: the host rows are the SDK's and the comparator
is the shared one.

Before a receipt is written, the collector holds the run to the stager's own structural contract and also
checks facts that need the whole scope, not one archive: the
exact SDK commit and Methods build it was told to expect (a host whose build is not named in full is
refused), the declared axis forwarding against the Methods catalog, the scenario's partition and tolerance,
and that the same rows equal the independent reference (scenario tolerance) and the C++ pipeline reference
(exactly), by origin. A scope that fails any check gets no receipt and is listed as refused. The float64 rows
of the host are also compared with those of every other host the preview already holds. That is recorded in
the report only: hosts store binary64 rows and are compared at their storage precision, so a sub-ULP
difference between two hosts' libm is not a failure and is never hidden.

``--profile mixture`` collects the supervised two-parent profile (Mixup, LocalMixup) instead: the scopes are the
preview's mixed-calibration scopes, each host row is matched by parents, weights and mixed target, and the receipt also
holds the host to the very C++ call the same-SDK C++ reference made (parameters with ``return_lineage``, calibration
rows and targets by digest). The report adds the float64 distance to the binary32 SDK rows and, between hosts, the bit
identity of rows, mixed targets and weights.
"""

from __future__ import annotations

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml

from benchmarks.cross_binding.augmentation_host_evidence import (
    GENERATED_PARTITION,
    HOSTS,
    MIXTURE_HOSTS,
    WIRES,
    Context,
    forwarded_axis,
    verify_augmentation_host_run,
)
from benchmarks.cross_binding.matched_route_evidence import (
    GENERATED_ROWS_KIND,
    comparable_outputs,
    edge,
)
from benchmarks.cross_binding.matched_typed_evidence import GENERATED_PROTOCOL
from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    MIXED_CALIBRATION,
    path_key,
    read_archives,
    write_json,
)

PROTOCOL = "python-sdk-generated-calibration-v1"
MIXTURE_PROTOCOL = "python-sdk-generated-mixture-v1"  # the supervised two-parent profile of a host (``MIXTURE_HOSTS``)
CATALOG = Path(__file__).resolve().parents[2] / "catalog" / "methods"


def declared_axis(method: str) -> str:
    """The owner's axis input of an augmenter: ``required``, ``optional`` or ``none``."""
    entry = yaml.safe_load((CATALOG / f"{method}.yaml").read_text(encoding="utf-8"))
    return ((entry.get("estimator") or {}).get("inputs") or {}).get("axis", "none")


def sealed_archives(host, runs: list[Path]) -> dict[tuple[str, str], Path]:
    """Sealed runs by (method, scenario), from ``<run dir>/<method>/<scenario>/<run id>.n4a``."""
    found: dict[tuple[str, str], Path] = {}
    for root in runs:
        for archive in sorted(root.glob(f"*/*/{host.run_id}.n4a")):
            key = (path_key(archive.parent.parent.name), path_key(archive.parent.name))
            if key in found:
                raise ValueError(f"{key[0]}/{key[1]}: sealed twice ({found[key]} and {archive})")
            found[key] = archive
    return found


def _outputs(record: dict) -> dict:
    return {"outputs": comparable_outputs(record)}


def _peers(preview: Path, case: dict, host) -> list[tuple[dict, Path]]:
    """The runs of other hosts the preview already holds for the scope, with their archive paths."""
    receipt = case.get("spectralHostReceipt")
    if not receipt:
        return []
    entries = json.loads((preview / receipt).read_bytes())
    peers = []
    for _, item in entries:
        for run in item["runs"]:
            if run.get("wire") in WIRES:
                if run["id"] == host.run_id:
                    raise ValueError(f"{item['id']}: the preview already holds a {host.label} run")
                peers.append((run, preview / Path(receipt).parent / run["archive"]))
    return peers


def collect(preview: Path, runs: list[Path], out: Path, sdk: Path, node: str, *, host, sdk_commit: str,
            library_sha256: str, revision: str, expect: dict[str, str], only: set[tuple[str, str]] | None = None) -> dict:
    """Write the receipts and return the report: attached scopes, refusals and the audit of each."""
    missing = sorted(set(host.expected_keys) - set(expect))
    if missing:
        raise ValueError(f"the exact {host.label} build is not named: give --expect for {missing}")
    index = json.loads((preview / "index.json").read_bytes())
    sealed = sealed_archives(host, runs)
    partition = MIXED_CALIBRATION if host.mixture else GENERATED_PARTITION
    indexed = {(method, case["id"]): case for method, entry in index.items() for case in entry["cases"]
               if case.get("kind") == "spectra" and str(method).startswith("augmentation.")
               and case.get("partition") == partition}
    selected = sorted(only) if only is not None else sorted(indexed)
    if only is None and set(sealed) != set(indexed):
        raise ValueError(f"{host.label} runs and indexed scopes differ: only sealed {sorted(set(sealed) - set(indexed))[:3]}, "
                         f"only indexed {sorted(set(indexed) - set(sealed))[:3]}")
    report = {"host": host.route, "attached": [], "refused": []}
    for method, scenario in selected:
        try:
            outcome = _collect_scope(preview, out, sdk, node, index, indexed[method, scenario], method, scenario,
                                     sealed.get((method, scenario)), host, sdk_commit, library_sha256, revision, expect)
        except ValueError as error:
            outcome = f"refused by the host evidence: {error}"
        if isinstance(outcome, str):
            report["refused"].append({"method": method, "scenario": scenario, "reason": outcome})
        else:
            report["attached"].append(outcome)
    return report


def _bits(values) -> bytes:
    return np.asarray(values, dtype="<f8").tobytes()


def _float64_against(archived: dict, peer: dict) -> dict:
    """The binary64 rows of two hosts of the same scope: bits, largest difference and cells that differ."""
    (ours,), (theirs,) = _outputs(archived)["outputs"], _outputs(peer)["outputs"]
    a, b = np.asarray(ours["values"], dtype="<f8"), np.asarray(theirs["values"], dtype="<f8")
    if a.shape != b.shape:
        raise ValueError("generated rows have different shapes")
    difference = np.abs(a - b)
    result = {"bit_identical": a.tobytes() == b.tobytes(), "max_abs": float(difference.max()),
              "cells_differing": int(np.count_nonzero(a != b)), "cells": int(a.size),
              "binary32_identical": bool(np.array_equal(a.astype(np.float32), b.astype(np.float32)))}
    if ours.get("partition") == MIXED_CALIBRATION:  # the mixed targets, both weights and parents of the same rows
        result.update(parent_ids_equal=ours["parent_ids"] == theirs["parent_ids"],
                      y_bit_identical=_bits(ours["y"]) == _bits(theirs["y"]),
                      parent_weights_bit_identical=_bits(ours["parent_weights"]) == _bits(theirs["parent_weights"]))
    return result


def _cpp_call_problems(host, method, native, archived, cpp_record) -> list[str]:
    """A mixture host ran the owner call the same-SDK C++ reference ran: its parameters and the very rows and targets."""
    calls = cpp_record["run"]["runtime"].get("estimator_calls")
    context = Context(host, method, native, archived)
    try:
        params, received = host.step(context)["params"], host.augment_input(context)
    except (KeyError, TypeError, ValueError):
        return ["the host's augmenter call cannot be read"]
    if not (isinstance(calls, list) and len(calls) == 1 and calls[0].get("call") == "mixture"
            and calls[0].get("params") == {**params, "return_lineage": True}
            and received == (calls[0].get("x_shape"), calls[0].get("x_raw_f64le_sha256"), calls[0].get("y_raw_f64le_sha256"))):
        return ["the C++ reference called the owner with other parameters, rows or targets than the host"]
    return []


def _collect_scope(preview, out, sdk, node, index, case, method, scenario, source, host, sdk_commit, library_sha256,
                   revision, expect):
    if source is None:
        return f"no sealed {host.label} run"
    scenario_row = next(row for row in index[method]["scenarios"] if row["id"] == scenario)
    native_path = preview / case["native"]
    reference_path = preview / case["reference"]
    cpp = case.get("cppReference") or case.get("cppNative")
    peers = _peers(preview, case, host)
    paths = [native_path, reference_path, *([preview / cpp["archive"]] if cpp else []), *(path for _, path in peers),
             source]
    wires = [METHODS_WIRE] * (len(paths) - len(peers) - 1) + [run["wire"] for run, _ in peers] + [host.wire]
    records = read_archives(paths, sdk, node, wires=wires)
    native, reference, archived = records[0], records[1], records[-1]
    cpp_record = records[2] if cpp else None
    peer_records = records[3 if cpp else 2:-1]
    runtime = archived["run"]["runtime"]
    route = native["run"].get("id", native_path.stem)
    primary_runtime = native["run"]["runtime"]
    problems = []
    if runtime.get(host.commit_key) != sdk_commit or not host.source_clean(runtime):
        problems.append(f"{host.label} commit differs from the expected exact clean commit")
    host_revision, host_library = host.library(runtime)
    # A host names its Methods build by revision, by the sha256 of its libn4m, or by both. It must name one, and whatever it
    # names must be the expected one.
    if (primary_runtime.get("native_library_sha256") != library_sha256 or primary_runtime.get("library_revision") != revision
            or (host_revision is None and host_library is None)
            or host_revision not in (None, revision) or host_library not in (None, library_sha256)):
        problems.append("Methods build or revision differs from the expected candidate")
    problems += [f"{host.label} runtime {key} differs from the expected value" for key, value in expect.items()
                 if runtime.get(key) != value]
    partition, protocols = (
        (MIXED_CALIBRATION, (MIXTURE_PROTOCOL,)) if host.mixture
        else (GENERATED_PARTITION, (PROTOCOL, GENERATED_PROTOCOL))
    )
    if (case.get("partition") != partition or case.get("language") != "Python"
            or case["comparison"]["status"] != "pass" or scenario_row.get("comparisonProtocol") not in protocols):
        problems.append(f"the indexed scope is not a passing Python {'mixed' if host.mixture else 'generated'}-calibration scope")
    if scenario_row["native"]["referenceDelta"].get("tolerance") != case.get("tolerance"):
        problems.append("the scenario and the case record different tolerances")
    forwarded = forwarded_axis(host, method, native, archived)
    declared = declared_axis(method)
    if (declared == "required" and not forwarded) or (declared == "none" and forwarded):
        problems.append(f"axis forwarding contradicts the catalog ({declared})")
    comparison = edge({route: _outputs(native), host.run_id: _outputs(archived)}, route, host.run_id, GENERATED_ROWS_KIND,
                      {"atol": 0.0, "rtol": 0.0}, binary32_right=True)
    comparison["left_archive_sha256"] = native["sha256"]
    verified = {}
    try:  # the stager's own contract; a refusal lists every reason, so a scope that fails only the build proof says so
        verified = verify_augmentation_host_run(host, method, native, archived, comparison, route)
    except ValueError as error:
        problems.append(str(error))
    audit = {"reference_max_abs": None, "cpp_max_abs": None}
    tolerance = case["tolerance"]
    label = "reference" if host.mixture else "python-reference"  # a mixture's reference is the same-SDK C++ run
    reference_check = edge({label: _outputs(reference), host.run_id: _outputs(archived)}, label,
                           host.run_id, GENERATED_ROWS_KIND, {"atol": tolerance, "rtol": 0.0}, binary32_right=True)
    audit["reference_max_abs"] = reference_check["max_abs_error"]
    checks = [comparison, reference_check]
    if cpp_record is not None:
        cpp_check = edge({"cpp": _outputs(cpp_record), host.run_id: _outputs(archived)}, "cpp", host.run_id,
                         GENERATED_ROWS_KIND, {"atol": 0.0, "rtol": 0.0}, binary32_right=True)
        audit["cpp_max_abs"] = cpp_check["max_abs_error"]
        checks.append(cpp_check)
        if host.mixture:
            problems += _cpp_call_problems(host, method, native, archived, cpp_record)
    elif host.mixture:
        problems.append("the scope has no same-SDK C++ reference")
    if any(check["status"] != "pass" for check in checks):
        problems.append("generated rows differ: " + ", ".join(f"{c['left']}={c['max_abs_error']:.3g}" for c in checks
                                                              if c["status"] != "pass"))
    if problems:
        return "; ".join(problems)
    audit["float64_vs_hosts"] = {run["id"]: _float64_against(archived, record)
                                 for (run, _), record in zip(peers, peer_records, strict=True)}
    if host.mixture:  # the host's float64 rows against the binary32 rows of the Python SDK, at their stored precision
        (ours,), (theirs,) = _outputs(archived)["outputs"], _outputs(native)["outputs"]
        audit["float64_vs_binary32_sdk_max_abs"] = float(np.max(np.abs(np.asarray(ours["values"], dtype="<f8")
                                                                         - np.asarray(theirs["values"], dtype="<f8"))))
    directory = out / method / scenario
    if directory.exists():
        raise FileExistsError(directory)
    folder = f"{host.run_id.removesuffix('-binding')}"
    (directory / folder).mkdir(parents=True)
    target = directory / folder / f"{host.run_id}.n4a"
    shutil.copyfile(source, target)
    if sha256(target.read_bytes()).hexdigest() != archived["sha256"]:
        raise RuntimeError(f"{method}/{scenario}: the archive copy differs from the sealed run")
    entry = {"id": scenario,
             "runs": [{"id": host.run_id, "mode": "in-n4a", "role": "binding", "wire": host.wire, "runtime": runtime,
                       "archive": f"{folder}/{host.run_id}.n4a"}],
             "comparisons": [comparison]}
    write_json(directory / "comparison-index.json", {"method_id": method, "cases": [entry]})
    return {"method": method, "scenario": scenario, "seed": verified["seed"], "archive_sha256": archived["sha256"],
            "python_binding_sha256": native["sha256"], "forwarded_axis": forwarded, "declared_axis": declared,
            "binding_max_abs": comparison["max_abs_error"], "tolerance": tolerance, **audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=sorted(HOSTS), required=True, help="the host SDK route that sealed the runs")
    parser.add_argument("--profile", choices=("origin", "mixture"), default="origin",
                        help="the single-parent generated-calibration profile, or the supervised two-parent mixture")
    parser.add_argument("--preview", type=Path, required=True, help="staged preview that holds the Python scopes")
    parser.add_argument("--runs", type=Path, action="append", required=True,
                        help="run directory of <method>/<scenario>/<run id>.n4a (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--sdk-commit", required=True, help="the exact SDK source commit the run must record")
    parser.add_argument("--library-sha256", required=True, help="sha256 of the libn4m the Python and C++ lanes ran")
    parser.add_argument("--revision", required=True, help="the Methods revision of the library")
    parser.add_argument("--expect", action="append", default=[], metavar="KEY=VALUE",
                        help="an exact value the host runtime must record (required for every key the host names)")
    parser.add_argument("--scope", action="append", default=[], metavar="METHOD/SCENARIO",
                        help="restrict to these scopes (otherwise every indexed augmentation scope must have a run)")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.report.exists():
        raise FileExistsError(args.out if args.out.exists() else args.report)
    expect = dict(item.split("=", 1) for item in args.expect)
    only = {tuple(item.split("/", 1)) for item in args.scope} or None
    args.out.mkdir(parents=True)
    report = collect(args.preview, args.runs, args.out, args.core_sdk, args.node,
                     host=(MIXTURE_HOSTS if args.profile == "mixture" else HOSTS)[args.host],
                     sdk_commit=args.sdk_commit, library_sha256=args.library_sha256, revision=args.revision,
                     expect=expect, only=only)
    write_json(args.report, report)
    print(json.dumps({"attached": len(report["attached"]), "refused": len(report["refused"])}))
    raise SystemExit(1 if report["refused"] else 0)


if __name__ == "__main__":
    main()
