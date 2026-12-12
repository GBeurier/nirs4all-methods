"""Withdraw legacy pipeline archives from an already verified publication copy."""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile


METHOD_SUMMARY = re.compile(
    r'(<div data-comparison-summary="[^"]+">)(.*?)(<script type="application/json">)(.*?)(</script>)',
    re.S,
)
SDK_FRAME = re.compile(r'<section class="n4-comparison-frame" data-mode="n4a"[^>]*>.*?</section>', re.S)
NOTICE = "Pipeline results that used the Python legacy engine have been withdrawn."


def is_legacy(archive: ZipFile) -> bool:
    members = set(archive.namelist())
    recipe = json.loads(archive.read("recipe.json")) if "recipe.json" in members else {}
    python_recipe = (recipe.get("language") or "python").lower() == "python"
    for name in ("run.json", "recipe.json"):
        if name not in members:
            continue
        data = recipe if name == "recipe.json" else json.loads(archive.read(name))
        runtime = data.get("runtime") or {}
        route = runtime.get("route") or {}
        route_engine = route.get("engine") if isinstance(route, dict) else None
        execution_engine = runtime.get("execution_engine")
        receipt_engine = (runtime.get("engine_receipt") or {}).get("engine")
        recorded = (data.get("engine"), runtime.get("engine"), route_engine, execution_engine, receipt_engine)
        if "legacy" in recorded:
            return True
        if python_recipe and data.get("mode") == "in-n4a" and (
            runtime.get("entrypoint") == "nirs4all.run" or runtime.get("sdk") in {"nirs4all", "nirs4all.run"}
        ):
            engine = next((value for value in (execution_engine, receipt_engine, route_engine, runtime.get("engine"),
                                               data.get("engine")) if value is not None), None)
            if engine not in {"dag-ml", "native"}:
                return True
    return False


def legacy_archives(root: Path) -> set[str]:
    def inspect(path):
        with ZipFile(path) as archive:
            return path.relative_to(root).as_posix() if is_legacy(archive) else None

    with ThreadPoolExecutor(max_workers=4) as executor:
        return {name for name in executor.map(inspect, root.rglob("*.n4a")) if name}


def filter_links(case, scenarios, row_key, link_key, retired):
    links = case.get(link_key, [])
    paths = [link["path"] for link in links]
    for scenario in scenarios:
        rows = scenario.get(row_key, [])
        implicit = [row for row in rows if not row.get("archivePath")]
        if len(implicit) != len(paths) and any(path in retired for path in paths):
            # A row without a reliable archive association cannot qualify as a retained result.
            scenario[row_key] = [row for row in rows if row.get("archivePath") and row["archivePath"] not in retired]
            continue
        assigned = dict(zip(map(id, implicit), paths)) if len(implicit) == len(paths) else {}
        scenario[row_key] = [row for row in rows if (row.get("archivePath") or assigned.get(id(row))) not in retired]
    if link_key in case:
        case[link_key] = [link for link in links if link["path"] not in retired]
        for link in case[link_key]:
            if link.get("sourcePath") in retired:
                del link["sourcePath"]


def filter_pipeline(index, composition, retired):
    by_method = {m["id"]: m for m in composition["methods"]}
    removed = 0
    for method, entry in index.items():
        published = by_method[method]
        composed = {s["id"]: s for s in published.get("pipelineScenarios", [])}
        indexed = {s["id"]: s for s in entry["scenarios"]}
        retained = []
        for case in entry["cases"]:
            ident = case["id"]
            cpp = (case.get("cppNative") or {}).get("archive")
            if retired.intersection((case.get("native"), case.get("reference"), cpp)):
                removed += 1
                continue
            scenarios = [s for rows in (indexed, composed) if (s := rows.get(ident)) is not None]
            filter_links(case, scenarios, "variants", "variantArchives", retired)
            filter_links(case, scenarios, "libraries", "libraryArchives", retired)
            for key in ("classificationBuilds", "buildConformance"):
                if key in case:
                    case[key] = [row for row in case[key] if row.get("archive") not in retired]
                    if not case[key]:
                        del case[key]
            if case.get("wasmReplay") in retired:
                del case["wasmReplay"]
            retained.append(case)
        ids = {case["id"] for case in retained}
        entry["cases"] = retained
        entry["scenarios"] = [s for s in indexed.values() if s["id"] in ids]
        if "pipelineScenarios" in published:
            published["pipelineScenarios"] = [s for s in composed.values() if s["id"] in ids]
        published.pop("pipelineValidation", None)
    if removed:
        labels = [label for label in composition["caption"].split(" · ") if "shared CLI/n4a fixtures" not in label]
        composition["caption"] = " · ".join([*labels, NOTICE])
        composition["sources"] = [source for source in composition.get("sources", [])
                                  if not source["path"].startswith("pipeline-preview/")]
    return removed


def replace_method_summaries(site: Path, methods: dict):
    def replace(match):
        opening, html, script, payload, closing = match.groups()
        old = json.loads(payload)
        refreshed = methods[old["id"]]
        n4a = refreshed.get("pipelineScenarios", [])
        if old.get("pipelineScenarios", []) == n4a:
            return match.group()
        old["pipelineScenarios"] = n4a
        old.pop("pipelineValidation", None)
        html = SDK_FRAME.sub("", html)
        payload = json.dumps(old, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
        return opening + html + script + payload + closing

    for page in (site / "methods").glob("*.html"):
        source = page.read_text(encoding="utf-8")
        refreshed = METHOD_SUMMARY.sub(replace, source)
        if refreshed != source:
            page.write_text(refreshed, encoding="utf-8")


def withdraw_sdk_matrix(site: Path):
    # The qualified matrix described the complete frozen archive and cannot describe a public subset.
    page = site / "validation.html"
    html = page.read_text(encoding="utf-8")
    html = re.sub(r'<section class="n4-validation-frame" aria-label="n4a validation">.*?</section>',
                  f'<p>{NOTICE} Individual available runs are listed on method pages.</p>', html, flags=re.S)
    html = re.sub(r'<th scope="colgroup"[^>]*>n4a</th>', "", html)
    html = re.sub(r'<th scope="col" class="n4-validation-mode-start"[^>]*>.*?(?=</tr>)', "", html, flags=re.S)
    html = re.sub(r'<td data-evidence-mode="n4a"[^>]*>.*?</td>', "", html, flags=re.S)
    html = html.replace("in either mode. The CSV reports open standalone binding checks and open pipeline checks separately.",
                        "in CLI mode. The CSV reports standalone binding checks.")
    page.write_text(html, encoding="utf-8")
    report = site / "_static" / "method-validation.csv"
    with report.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = [k for k in reader.fieldnames or [] if not k.startswith("sdk_") and k not in {"both_modes_covered", "n4a"}]
        result = io.StringIO(newline="")
        writer = csv.DictWriter(result, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reader)
    report.write_text(result.getvalue(), encoding="utf-8", newline="")
    (site / "_static" / "sdk-release-matrix-v1.json").unlink(missing_ok=True)
    (site / "_static" / "sdk-pipeline-site-v1.json").unlink(missing_ok=True)


def withdraw(site: Path):
    static = site / "_static"
    root = static / "pipeline-preview"
    retired = legacy_archives(root)
    if not retired:
        return 0, 0
    index_path = root / "index.json"
    compose_path = static / "comparison-predict.json"
    index, composition = (json.loads(path.read_bytes()) for path in (index_path, compose_path))
    removed = filter_pipeline(index, composition, retired)
    replace_method_summaries(site, {m["id"]: m for m in composition["methods"]})
    for path, data in ((index_path, index), (compose_path, composition)):
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    withdraw_sdk_matrix(site)
    for name in retired:
        archive = root / name
        archive.unlink()
        archive.with_suffix(".n4a.gz").unlink(missing_ok=True)
    return len(retired), removed


if __name__ == "__main__":
    archives, scenarios = withdraw(Path(sys.argv[1]))
    print(f"Withdrew {archives} legacy archives and {scenarios} pipeline comparisons from the Pages copy.")
