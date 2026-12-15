# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Bind high-precision controls to paired raw CLI and SDK observations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from campaign import read
from measure import project_scope
from project_sdk import join, load

from benchmarks.cross_binding.method_verdict import comparison_digest, comparison_row
from benchmarks.cross_binding.qualification_validation import observation_fields

VSN = "preprocessing.scatter.vsn"
LANES = {
    "compat-models": {"models.heads.pls_cox", "models.multiblock.rosa"},
    "s17a": {"preprocessing.scatter.localized_msc"},
    "archived-spectra": {
        "preprocessing.baselines." + m for m in ("arpls", "asls", "iasls")
    }
    | {"preprocessing.wavelets.wavelet_pca"},
    "vsn-mba": {VSN},
    "vsn-fruitnir": {VSN},
}
for name in ("compat-models", "s17a", "vsn-mba"):
    LANES["reflectance-" + name] = LANES[name]


def sdk_pairs(root, lane, methods):
    observations = {
        r["key"]: r for path in (root / "hosts").glob(lane + ".*") for r in load(path)
    }
    pairs = {}
    for record in load(root / "pairs" / (lane + ".references")):
        if record["method"] not in methods or record["reference_role"] != "primary":
            continue
        if any(
            observations[step["key"]]["status"] != "measured"
            for step in record["steps"]
        ):
            continue
        pairs[record["method"], record["scenario"], record["fixture_sha256"]] = (
            record,
            observations,
        )
    return pairs


def check_pair(row, record, observations):
    """Reuse a control only when each observed tensor is identical on both hosts."""
    for role in ("native", "reference"):
        run = next(r for r in row["runs"]["cli"] if r["role"] == role)
        fields = observation_fields(run["output"])
        if role == "reference":
            other = observation_fields(record["output"])
        else:
            other = {
                f["name"]: {"values": observations[step["key"]]["output"][f["source"]]}
                for step in record["steps"]
                for f in step["fields"]
            }
        if len(fields) != len(other):
            raise ValueError(f"Different outputs for {row['scenario']}")
        for key, field in fields.items():
            value = next(iter(other.values())) if len(other) == 1 else other[key]
            np.testing.assert_array_equal(
                np.ravel(field["values"]),
                np.ravel(value["values"]),
                err_msg=f"{row['scenario']} {role}",
            )


def cases(cli, sdk, refresh, *, vsn_only=False):
    for lane, methods in LANES.items():
        fresh = VSN in methods
        if vsn_only and not fresh:
            continue
        pairs = sdk_pairs(refresh if fresh else sdk, lane, methods)
        batch = read((refresh if fresh else cli) / "raw" / (lane + ".json"))
        if fresh:
            for control in batch["controls"]:
                q1, q2 = control["resolved_parameters"]
                if q1 != q2 or any(
                    control[name]["max_abs"]
                    for name in ("raw_weights", "effective_weights")
                ):
                    raise ValueError("VSN consensus differs")
        for row in batch["cases"]:
            if row["method"] not in methods:
                continue
            scope = project_scope(
                row, validate_outputs=True, preserve_retired_controls=True
            )
            if not any(e["relation"] == "primary" for e in scope["comparisons"]):
                continue
            scopes = [scope]
            key = row["method"], row["scenario"], row["fixture_sha256"]
            if key in pairs:
                record, observations = pairs.pop(key)
                check_pair(row, record, observations)
                scopes.append(join(record, observations, row["revision"]))
            yield row, scopes
        if pairs:
            raise ValueError(f"Unpaired measurements: {list(pairs)}")


def refresh_vsn(scopes, root):
    """Replace only the remeasured primary with its own revision and library hash."""

    def key(scope):
        return scope["scenario"], scope["fixture_sha256"], scope.get("sdk")

    old = {
        key(s): s
        for s in scopes
        if s["method"] == VSN
        and any(e["relation"] == "primary" for e in s["comparisons"])
    }
    digest = (root / "library.sha256").read_text().strip()
    revisions = set()
    count = len(old)
    for row, measured in cases(None, None, root, vsn_only=True):
        if row["runs"]["cli"][0]["native_library_sha256"] != digest:
            raise ValueError("VSN library changed")
        revisions.add(row["revision"])
        for new in measured:
            target = old.pop(key(new))

            def refs(scope):
                return [
                    (r["reference_id"], r["output_sha256"])
                    for r in scope["runs"]
                    if r["role"] == "reference"
                ]

            if refs(target) != refs(new) or target.get("input_sha256") != new.get(
                "input_sha256"
            ):
                raise ValueError("VSN reference or SDK operands changed")
            target.update(new, native_library_sha256=digest)
    if old or len(revisions) != 1:
        raise ValueError("Incomplete VSN requalification")
    return {
        "method": VSN,
        "revision": revisions.pop(),
        "native_library_sha256": digest,
        "scopes": count,
    }


def qualify(cli, sdk, refresh):
    from rounding_controls import evaluate

    controls = defaultdict(list)
    for row, scopes in cases(cli, sdk, refresh):
        rows = [
            comparison_row(s, e)
            for s in scopes
            for e in s["comparisons"]
            if e["relation"] == "primary"
        ]
        print(row["method"], row["scenario"], len(rows), flush=True)
        proof = evaluate(row)
        controls[row["method"]].append(
            dict(
                scenario=row["scenario"],
                fixture_sha256=row["fixture_sha256"],
                comparison_sha256=comparison_digest(rows),
                digits=[50, 80],
                matched=True,
                **proof,
            )
        )
    return controls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "sdk", "refresh", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(qualify(args.cli, args.sdk, args.refresh), indent=2, allow_nan=False)
        + "\n"
    )
