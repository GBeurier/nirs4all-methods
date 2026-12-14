"""Re-verify installed catalog evidence, independently of stock scientific scores."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def sha(value):
    return hashlib.sha256(value).hexdigest()


def values(obj):
    """Preserve signed zeros while allowing equivalent JSON integer spellings."""
    if type(obj) is int and abs(obj) > 2**53:
        return obj
    if type(obj) in (float, int):
        return float(obj).hex()
    if isinstance(obj, dict):
        return {k: values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [values(v) for v in obj]
    return obj


def digest(obj):
    return sha(json.dumps(values(obj), sort_keys=True, separators=(",", ":")).encode())


def check(root, revision, transfer=None):
    evidence = {
        line.split()[1]: line.split()[0]
        for line in (root / "evidence-sha.log").read_text().splitlines()
        if len(line.split()) == 2
    }
    native = {}
    result = {}
    for sdk in ("rust", "python", "r", "octave", "wasm"):
        name = ("python-final" if sdk == "python" else sdk) + "/records.jsonl"
        data = (root / name).read_bytes()
        if sha(data) != evidence[name]:
            raise ValueError(name + ": evidence changed")
        rows = []
        for line in data.splitlines():
            r = json.loads(line)
            if r["build"]["revision"] != revision or r["sdk"] != sdk:
                raise ValueError(f"{name}: wrong host or Methods revision")
            if r["tolerance"] != "exact" or any(
                r[k]["status"] != "pass" for k in ("parity", "cli", "n4a")
            ):
                raise ValueError(f"{name}: unsuccessful catalog measurement")
            key = r["fixture"]
            direct = digest(r["direct"])
            output = digest(r["cli"]["output"])
            if sdk == "rust":
                native[key] = (direct, output)
            if direct != native[key][0]:
                raise ValueError("unmatched catalog inputs")
            cell = {
                k: r.get(k)
                for k in (
                    "method_id",
                    "role",
                    "fixture",
                    "route",
                    "operation",
                    "fold_locality",
                    "library_sha256",
                    "sdk_revision",
                    "core",
                    "platform",
                )
            }
            cell.update(
                direct_sha256=direct,
                recipe_sha256=digest(r["request"]),
                cli_sha256=output,
                n4a_sha256=digest(r["n4a"]["output"]),
                cli_ns=r["cli"]["elapsed_ns"],
                n4a_ns=r["n4a"]["elapsed_ns"],
                matches_native=output == native[key][1],
                parity=r["parity"]["status"],
            )
            rows.append(cell)
        if len(set(r["fixture"] for r in rows)) != len(rows) or len(rows) != len(
            native
        ):
            raise ValueError(f"{sdk} fixture set differs from Core")
        result[sdk] = dict(source_sha256=evidence[name], cells=rows)
    if transfer:
        # Keep the original B8 matrix intact. An extra fixture is a direct host
        # measurement only, never a new stock comparison.
        data = transfer.read_bytes()
        additional = []
        by_id = {r["fixture"]: r for r in result["wasm"]["cells"]}
        for line in data.splitlines():
            row = json.loads(line)
            method = row["method"]
            fixture = row["fixture"]
            base = by_id[fixture.rsplit(".", 1)[0]]
            if base["method_id"] != method or row["revision"] != revision:
                raise ValueError(f"{fixture}: transfer identity differs")
            outputs = {}
            for host in ("rust", "wasm"):
                direct = row[host]["cli"]
                outputs[host] = (
                    digest(direct["output"]) if direct["status"] == "pass" else None
                )
            matches = outputs["rust"] is not None and outputs["rust"] == outputs["wasm"]
            if matches != row["matches_native"]:
                raise ValueError(f"{fixture}: incorrect native parity claim")
            additional.append(
                dict(
                    method_id=method,
                    fixture=fixture,
                    input_sha256=row["input_sha256"],
                    source_sha256=sha(data),
                    matches_native=matches,
                    outputs=outputs,
                )
            )
        result["wasm"]["additional_direct"] = additional
    return dict(revision=revision, cohort=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("out", type=Path)
    parser.add_argument("--transfer", type=Path)
    args = parser.parse_args()
    report = check(args.root, args.revision, args.transfer)
    for sdk, group in report["cohort"].items():
        rows = group["cells"]
        print(
            sdk,
            len(rows),
            sum(r["cli_sha256"] == r["n4a_sha256"] for r in rows),
            sum(r["matches_native"] for r in rows),
        )
    args.out.write_bytes(
        gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0)
    )


def host_proofs(catalog, cases, wanted):
    """One exact direct fixture per method and host. Retain the complete build audit."""
    from benchmarks.cross_binding.campaign_binding_matrix import NO_DIRECT_ROLE
    from benchmarks.cross_binding.qualification_validation import observation_fields

    matched = {m: {} for m in wanted}
    hosts = {"r", "python", "octave", "rust", "wasm"}
    if catalog:
        for host, group in catalog["cohort"].items():
            for r in group["cells"]:
                m = r["method_id"]
                if r["matches_native"] and m in wanted:
                    matched[m].setdefault(
                        host,
                        dict(
                            fixture=r["fixture"],
                            source_sha256=group["source_sha256"],
                            values_sha256=r["cli_sha256"],
                            anchor="Core Rust direct",
                        ),
                    )
        for r in catalog["cohort"]["wasm"].get("additional_direct", []):
            m = r["method_id"]
            if r["matches_native"] and m in wanted:
                matched[m].setdefault(
                    "wasm",
                    dict(
                        fixture=r["fixture"],
                        source_sha256=r["source_sha256"],
                        values_sha256=r["outputs"]["wasm"],
                        anchor="Core Rust direct",
                    ),
                )
    for (m, scenario, fixture), row in cases.items():
        if m not in wanted or hosts <= matched[m].keys():
            continue
        runs = row["runs"]["cli"]
        anchor = next((x for x in runs if x["role"] == "native"), None)
        if not anchor:
            continue

        def body(run):
            fs = observation_fields(run["output"])
            return {
                k: [v.get("sample_ids"), v["values"]]
                for k, v in fs.items()
                if "values" in v
            }

        for obs in runs:
            if obs["role"] != "binding":
                continue
            route = obs.get("binding_route", "").replace("_", "-")
            host = {
                "rust-linked": "rust",
                "rust-dynamic": "rust",
                "js-wasm": "wasm",
            }.get(route, route)
            if host not in hosts or host in matched[m]:
                continue
            values = body(obs)
            expected = body(anchor)
            if (
                values
                and values.keys() == expected.keys()
                and digest(values) == digest(expected)
            ):
                matched[m][host] = dict(
                    fixture=fixture,
                    scenario=scenario,
                    anchor=anchor["id"],
                    observation=obs["id"],
                    values_sha256=digest(values),
                )
    missing = []
    for m, proofs in sorted(matched.items()):
        for host in sorted(hosts - proofs.keys()):
            exempt = NO_DIRECT_ROLE.get(m, {})
            if {"rust": "rust-linked", "wasm": "js-wasm"}.get(host, host) not in exempt:
                missing.append(dict(method=m, host=host))
    return matched, missing
