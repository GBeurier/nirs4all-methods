"""Write reproducible array-free site inputs and a full declaration census."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from campaign import ROOT, read, sha
from reference_routes import specifications
from reference_tasks import host

from benchmarks.cross_binding import method_verdict
from benchmarks.cross_binding import reference_model as model


def save(path, data):
    with (
        path.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped,
    ):
        zipped.write(
            (
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                + "\n"
            ).encode()
        )
    return sha(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def census(scopes, coverage):
    register = read(ROOT / "parity/discrepancy_register.json")
    links = defaultdict(set)
    for entry in register["entries"]:
        if rid := entry.get("reference_id"):
            links[entry["method_id"], rid].add(entry["id"])
    all_refs = {}
    for m, spec, role in specifications():
        rid = spec["id"]
        links[m, rid].update(spec.get("register_ids", []))
        sdk = host(spec)
        if rid == "matlab-wden":
            sdk = "matlab"
        all_refs[m, rid] = dict(
            method=m,
            reference_id=rid,
            role=role,
            sdk=sdk or "cli-only",
            language=spec["language"],
            cli=Counter(),
            in_n4a=Counter(),
        )
    by_method = defaultdict(list)
    realistic = defaultdict(set)
    failures = []
    modes = defaultdict(Counter)
    for scope in scopes:
        m = scope["method"]
        model.document_reference_discrepancies(scope)
        if scope.get("fixture_domain") == "nirs":
            realistic[m].add(scope["fixture_sha256"])
        runs = {x["id"]: x for x in scope["runs"]}
        for edge in scope["comparisons"]:
            row = dict(edge, fixture_sha256=scope["fixture_sha256"])
            by_method[m].append(row)
            if edge["relation"] not in (model.PRIMARY, model.SECONDARY):
                continue
            ref = runs[
                edge["right"] if edge["relation"] == model.PRIMARY else edge["left"]
            ]
            rid = ref["reference_id"]
            category = edge["status"]
            if edge.get("reference_discrepancy_ids"):
                category = "documented"
            if edge["validation"]["rule"] == "measurement-only":
                category = "measurement-only"
            if edge.get("equivalence") == "outside" and category != "documented":
                category = "fail"
            item = all_refs[m, rid]
            if edge["mode"] == "sdk" and item["sdk"] != scope["sdk"]:
                raise ValueError("unmatched SDK language")
            mode = "cli" if edge["mode"] == "cli" else "in_n4a"
            item[mode][category] += 1
            modes[m][category] += 1
            if category in ("fail", "documented"):
                failures.append(
                    dict(
                        method=m,
                        reference_id=rid,
                        role=item["role"],
                        mode=scope.get("sdk", "cli"),
                        fixture_sha256=scope["fixture_sha256"],
                        scenario=scope["scenario"],
                        metric=edge["metric"],
                        status=category,
                        delta=edge.get("delta"),
                        rule=edge["validation"]["rule"],
                        register_ids=sorted(links[m, rid]),
                        witnessed=edge.get("reference_discrepancy_ids", []),
                    )
                )
    counts = {}
    missing = defaultdict(list)
    for row in all_refs.values():

        def scored(mode, row=row):
            return sum(row[mode][k] for k in ("pass", "fail", "documented", "warning"))

        row.update(cli_scored=scored("cli"), sdk_scored=scored("in_n4a"))
        if not row["cli_scored"] or (
            row["sdk"] != "cli-only" and not row["sdk_scored"]
        ):
            missing[row["method"]].append(row["reference_id"])
    incomplete = {gap["method"] for gap in coverage.get("host_identity_missing", [])}
    incomplete.update(
        gap["method"]
        for gap in coverage.get("gaps", [])
        if gap.get("required") and gap.get("method")
    )
    for m, declaration in model.load()["methods"].items():
        rows = by_method[m]
        status, evidence = method_verdict.method_status(
            rows,
            has_primary=bool(declaration["primary"]),
            realistic=realistic[m],
            probes=model.probe_fixtures(m),
            complete=bool(rows) and not missing[m] and m not in incomplete,
        )
        counts[m] = dict(
            status=status,
            comparisons=modes[m],
            evidence=evidence,
            unmeasured=missing[m],
            cli_only=sum(
                r["sdk"] == "cli-only" and r["method"] == m for r in all_refs.values()
            ),
        )
    return dict(
        methods=counts,
        references=list(all_refs.values()),
        discrepancies=failures,
        register=register,
    )


def publish(cli, root, out):
    out.mkdir(parents=True, exist_ok=True)
    file = cli / "anchored-campaign.json.gz"
    if not file.exists():
        file = cli / "anchored-campaign.candidate.json.gz"
    campaign = load(file)
    campaign.pop("pending_modes", None)
    catalog = load(root / "catalog.json.gz")
    coverage = read(cli / "coverage.json")
    if catalog["revision"] != coverage["revision"]:
        raise ValueError("owner mismatch")
    if campaign["reference_model_sha256"] != sha(model.PATH):
        raise ValueError("reference declarations changed")
    from measure import project_scope

    for extra in sorted((root / "supplement").glob("*.json")):
        for row in read(extra)["cases"]:
            if row["revision"] != catalog["revision"]:
                raise ValueError("supplement owner mismatch")
            campaign["scopes"].append(
                project_scope(
                    row, validate_outputs=True, preserve_retired_controls=True
                )
            )
    companions = {}
    for sdk, proof in catalog["cohort"].items():
        path = root / (sdk + ".json.gz")
        measured = load(path) if path.exists() else []
        companions[sdk] = dict(
            sdk=sdk, revision=catalog["revision"], catalog=proof, scopes=measured
        )
        campaign["scopes"].extend(measured)
    summary = census(campaign["scopes"], coverage)
    complete = file.name == "anchored-campaign.json.gz" and not any(
        m["unmeasured"] for m in summary["methods"].values()
    )
    campaign["complete"] = complete
    summary["complete"] = complete
    manifest = {}

    def write(name, data):
        manifest[name] = save(out / name, data)

    write("anchored-campaign.json.gz", campaign)
    campaign_hash = manifest["anchored-campaign.json.gz"]
    for sdk, doc in companions.items():
        doc.update(campaign_sha256=campaign_hash)
        write(f"reference-{sdk}.json.gz", doc)
    write(
        "reference-problems.json.gz",
        dict(
            campaign_sha256=campaign_hash,
            register_sha256=sha(ROOT / "parity/discrepancy_register.json"),
            **summary,
        ),
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{h}  {name}\n" for name, h in sorted(manifest.items()))
    )
    (root / "summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "register"}, indent=2)
        + "\n"
    )
    print(Counter(x["status"] for x in summary["methods"].values()))
    print(
        "declarations",
        len(summary["references"]),
        Counter(r["sdk"] for r in summary["references"] if r["sdk_scored"]),
    )
    print(
        "unlinked",
        Counter(
            r["reference_id"] for r in summary["discrepancies"] if not r["register_ids"]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    publish(args.cli, args.root, args.out)
