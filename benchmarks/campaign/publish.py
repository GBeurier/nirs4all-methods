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
    unavailable = {
        (gap["method"], gap["reference"]): gap["reason"]
        for gap in coverage["additional_reference_gaps"]
        if gap["accepted_measurement_gap"]
    }
    for row in all_refs.values():

        def scored(mode, row=row):
            return sum(row[mode][k] for k in ("pass", "fail", "documented", "warning"))

        row.update(cli_scored=scored("cli"), sdk_scored=scored("in_n4a"))
        if not row["cli_scored"] or (
            row["sdk"] != "cli-only" and not row["sdk_scored"]
        ):
            reason = unavailable.get((row["method"], row["reference_id"]))
            if reason and row["role"] == "secondary" and not row["cli_scored"]:
                row["unavailable"] = reason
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


def paired_cli(source, original, scopes, target_sha256, clock_root=None):
    """Carry paired clocks forward only for the exact declared CLI operands."""
    timings = load(source)
    if timings["campaign_sha256"] != sha(original):
        raise ValueError("timing measurements belong to a different campaign")
    if clock_root:
        from paired_cli import merge

        timings = merge(timings, original.parent, clock_root, scopes)
    checked = {}
    for scope in scopes:
        for run in scope["runs"]:
            if run["mode"] != "cli":
                continue
            key = (
                scope["method"],
                scope["scenario"],
                scope["fixture_sha256"],
                run["id"],
            )
            if key in checked:
                raise ValueError(f"duplicate CLI timing operand {key}")
            checked[key] = run
    methods = defaultdict(list)
    for method, pairs in timings["methods"].items():
        for pair in pairs:
            prefix = (method, pair["fixture"], pair["fixture_sha256"])
            native, reference = (
                checked[(*prefix, pair[arm])] for arm in ("native", "reference")
            )
            if (
                native["output_sha256"] != pair["native_output"]
                or reference["output_sha256"] != pair["reference_output"]
            ):
                raise ValueError(f"timing operand changed for {prefix}")
            if reference.get("reference_role") in (model.PRIMARY, model.SECONDARY):
                methods[method].append(pair)
    return dict(
        timings,
        methods=methods,
        campaign_sha256=target_sha256,
        source_campaign_sha256=sha(original),
    )


def publish(cli, root, out, cli_timings=None, clock_root=None):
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
            for arm in ("native", "reference"):
                clocks = scope["timings_ns"][arm]
                if (
                    not clocks["operator"]
                    or not clocks["pipeline"]
                    or not 0 < clocks["operator"] <= clocks["pipeline"]
                ):
                    raise ValueError(f"invalid {arm} clock for {scope['scenario']}")
        companions[sdk] = dict(
            sdk=sdk, revision=catalog["revision"], catalog=proof, scopes=measured
        )
        campaign["scopes"].extend(measured)
    summary = census(campaign["scopes"], coverage)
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
    complete = (
        file.name == "anchored-campaign.json.gz"
        and not coverage["host_identity_missing"]
        and not any(gap.get("required") for gap in coverage["gaps"])
        and all(
            not m["unmeasured"]
            and m["status"] in {"pass", method_verdict.PASS_DOCUMENTED, "warning"}
            for m in summary["methods"].values()
        )
        and all(row["register_ids"] for row in summary["discrepancies"])
    )
    campaign["complete"] = complete
    summary["complete"] = complete
    manifest = {}

    def write(name, data):
        manifest[name] = save(out / name, data)

    write("anchored-campaign.json.gz", campaign)
    campaign_hash = manifest["anchored-campaign.json.gz"]
    if cli_timings:
        write(
            "reference-cli-timings.json.gz",
            paired_cli(
                cli_timings, file, campaign["scopes"], campaign_hash, clock_root
            ),
        )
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
    parser.add_argument("--cli-timings", type=Path)
    parser.add_argument("--clock-root", type=Path)
    args = parser.parse_args()
    if not publish(args.cli, args.root, args.out, args.cli_timings, args.clock_root):
        raise SystemExit(2)
