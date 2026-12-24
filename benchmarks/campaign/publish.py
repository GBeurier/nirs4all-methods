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


def original_profile(method, declaration, coverage):
    """Require the equation test declaration, a native operand and all five host proofs."""
    return (
        not declaration["primary"]
        and not declaration.get("additional_primaries")
        and declaration.get("no_reference")
        and method in coverage["equation_controls"]
        and coverage["coverage"][method]["native"] > 0
        and {"rust", "python", "r", "octave", "wasm"}
        <= coverage["host_identity"][method].keys()
    )


def census(scopes, coverage, proofs=()):
    presets = defaultdict(dict)
    for proof in proofs:
        presets[proof["method"], proof["reference_id"]][
            proof["scenario"], proof["fixture_sha256"]
        ] = proof
    observations = defaultdict(list)
    summaries = defaultdict(dict)
    register = read(ROOT / "parity/discrepancy_register.json")
    links = defaultdict(set)
    for entry in register["entries"]:
        if rid := entry.get("reference_id"):
            links[entry["method_id"], rid].add(entry["id"])
    entries = {entry["id"]: entry for entry in register["entries"]}
    excluded = {
        (e["method_id"], e.get("reference_id"))
        for e in entries.values()
        if e.get("problem_only")
    }
    all_refs = {}
    for m, spec, role in specifications():
        rid = spec["id"]
        if (m, rid) in excluded:
            continue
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
            implementation=spec["implementation"],
            cli=Counter(),
            in_n4a=Counter(),
        )
    by_method = defaultdict(list)
    realistic = defaultdict(set)
    failures = []
    modes = defaultdict(Counter)
    transfers = {e["method_id"]: e for e in register["entries"] if "reassignment" in e}
    for scope in scopes:
        m = scope["method"]
        retired = {
            run["id"]
            for run in scope["runs"]
            if (m, run.get("reference_id")) in excluded and run.get("reference_id")
        }
        if entry := transfers.get(m):
            if scope.get("kernel") == entry["reassignment"]["profile"]:
                retired.update(
                    run["id"]
                    for run in scope["runs"]
                    if run.get("reference_id") == entry["reference_id"]
                )
        if retired:
            removed = {r["reference_id"] for r in scope["runs"] if r["id"] in retired}
            scope["references"] = [
                ref for ref in scope.get("references", []) if ref["id"] not in removed
            ]
            scope["runs"] = [run for run in scope["runs"] if run["id"] not in retired]
            scope["comparisons"] = [
                e
                for e in scope["comparisons"]
                if not retired.intersection((e["left"], e["right"]))
            ]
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
            if category != "measurement-only":
                observations[m, rid].append((scope, edge))
                value = method_verdict.difference(edge)
                peak = summaries[m].setdefault(
                    edge["mode"], dict(value=0.0, comparisons=0, outputs=set())
                )
                peak["value"] = max(peak["value"], value)
                peak["comparisons"] += 1
                peak["outputs"].add(edge["metric"])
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
    unavailable = {
        (gap["method"], gap["reference"]): gap["reason"]
        for gap in coverage["additional_reference_gaps"]
        if gap["accepted_measurement_gap"]
    }
    for row in all_refs.values():

        def scored(mode, row=row):
            return sum(row[mode][k] for k in ("pass", "fail", "documented", "warning"))

        key = row["method"], row["reference_id"]
        cells = observations[key]
        scored_rows = [method_verdict.comparison_row(s, e) for s, e in cells]
        row.update(
            method_verdict.reference_status(
                scored_rows,
                [entries[i] for i in links[key]],
                presets[key],
            )
        )
        for (_, edge), result in zip(cells, scored_rows, strict=True):
            edge["display_status"] = result["display_status"]
        row.update(cli_scored=scored("cli"), sdk_scored=scored("in_n4a"))
        if not row["cli_scored"] or (
            row["sdk"] != "cli-only" and not row["sdk_scored"]
        ):
            reason = unavailable.get((row["method"], row["reference_id"]))
            if reason and row["role"] == "secondary" and not row["cli_scored"]:
                row["unavailable"] = reason
                row["note"] = reason
                row["explained"] = sorted(links[key])
            else:
                missing[row["method"]].append(row["reference_id"])
    incomplete = {gap["method"] for gap in coverage.get("host_identity_missing", [])}
    incomplete.update(
        gap["method"]
        for gap in coverage.get("gaps", [])
        if gap.get("required") and gap.get("method")
    )
    for m, declaration in model.load()["methods"].items():
        rows = by_method[m]
        original = original_profile(m, declaration, coverage)
        status, evidence = method_verdict.method_status(
            rows,
            has_primary=bool(declaration["primary"]),
            realistic=realistic[m],
            probes=model.probe_fixtures(m),
            complete=(bool(rows) or original)
            and not missing[m]
            and m not in incomplete,
        )
        if original:
            evidence["qualification"] = declaration["no_reference"]
            evidence["equation_control"] = coverage["equation_controls"][m]
        coverage_status = status
        status, note, explained = method_verdict.published_status(
            coverage_status,
            [ref for (name, _), ref in all_refs.items() if name == m],
            original=original,
        )
        for peak in summaries[m].values():
            peak["outputs"] = sorted(peak["outputs"])
        counts[m] = dict(
            status=status,
            note=note,
            explained=explained,
            largest=summaries[m],
            coverage_status=coverage_status,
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
        preset_proofs=proofs,
        conditioning_aware=True,
    )


def remove_clocks(data):
    """Omit measurements and timing annotations at the artifact boundary."""
    if isinstance(data, dict):
        for key in list(data):
            if key.startswith(("timing", "elapsed_", "speed")) or key.endswith(
                ("_ns", "_ms")
            ):
                del data[key]
            else:
                remove_clocks(data[key])
    elif isinstance(data, list):
        for item in data:
            remove_clocks(item)


def hosted_references(root):
    """Judgements of the host-controllers lane, without its outputs."""
    return [
        dict(
            sdk=sdk,
            method=pair["method"],
            reference_id=pair["reference_id"],
            errors=pair["errors"],
            judgement=pair["judgement"],
        )
        for sdk in ("python", "r")
        if (path := root / f"nodes-{sdk}.json").exists()
        for pair in read(path)["pairs"]
    ]


def publish(cli, root, out, *, refresh=None):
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
        for scope in measured:
            if scope.get("sdk") != sdk or scope["revision"] != catalog["revision"]:
                raise ValueError(f"mismatched {sdk} companion")
        companions[sdk] = dict(
            sdk=sdk, revision=catalog["revision"], catalog=proof, scopes=measured
        )
        campaign["scopes"].extend(measured)
    if refresh is not None:
        from qualify_rounding import refresh_vsn

        campaign["requalification"] = refresh_vsn(campaign["scopes"], refresh)
    summary = census(
        campaign["scopes"],
        coverage,
        read(root / "presets/proofs.json"),
    )
    campaign["register_sha256"] = sha(ROOT / "parity/discrepancy_register.json")
    campaign["conditioning_aware"] = True
    # Keep every detailed per-build matrix in the CLI scopes. Carry the
    # per-method acceptance evidence once, independently of fixture order.
    grouped = defaultdict(list)
    for scope in campaign["scopes"]:
        grouped[scope["method"]].append(scope)
    for method, scopes in grouped.items():
        required = [
            gap["reason"]
            for gap in coverage["gaps"]
            if gap.get("required") and gap.get("method") == method
        ]
        if not any(scope["comparisons"] for scope in scopes) and not summary["methods"][
            method
        ]["evidence"].get("qualification"):
            required.append("No comparison edge was recorded for this method.")
        scopes[0]["method_coverage"] = dict(
            host_identity=coverage["host_identity"][method],
            missing_hosts=[
                row["host"]
                for row in coverage["host_identity_missing"]
                if row["method"] == method
            ],
            unmeasured=summary["methods"][method]["unmeasured"],
            required_gaps=required,
        )

    summary["host_identity_missing"] = coverage["host_identity_missing"]
    summary["additional_reference_gaps"] = coverage["additional_reference_gaps"]
    summary["hosted"] = hosted_references(root)
    complete = (
        file.name == "anchored-campaign.json.gz"
        and not coverage["host_identity_missing"]
        and not any(gap.get("required") for gap in coverage["gaps"])
        and all(
            not m["unmeasured"] and m["status"] in method_verdict.PUBLISHED
            for m in summary["methods"].values()
        )
        and all(
            r["state"] != "fail" and (r["state"] in {"pass", "unmeasured"} or r["note"])
            for r in summary["references"]
        )
        and all(row["register_ids"] for row in summary["discrepancies"])
    )
    campaign["complete"] = complete
    summary["complete"] = complete
    manifest = {}

    def write(name, data):
        remove_clocks(data)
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

    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--refresh", type=Path, help="Paired requalification of the VSN primary"
    )
    args = parser.parse_args()
    if not publish(args.cli, args.root, args.out, refresh=args.refresh):
        raise SystemExit(2)
