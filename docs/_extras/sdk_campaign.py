"""Join language-matched reference clocks and five independent host catalogues."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SDK_NAMES = {
    "rust": "Rust/Core",
    "python": "Python",
    "r": "R",
    "wasm": "WASM",
    "octave": "Octave",
}


def self_reference(*names):
    """True for the nirs4all SDK or n4m itself, which is never an independent reference."""
    return any(
        name and (name.startswith(("nirs4all", "n4m")) or "-nirs4all-" in name)
        for name in names
    )


def hosted_row(pair: dict) -> dict:
    """One table row: a reference run by a pipeline of its SDK and by a direct call."""
    judged, errors = pair["judgement"], pair["errors"]

    def same(arm: str) -> str:
        result = judged.get(f"{arm} direct = pipeline")
        if result is None:
            return "Not measured"
        return f"Differs by {result['max_abs']:.2g}" if result["max_abs"] else "Identical"

    # A transform is judged on its spectra. The ridge that follows amplifies the difference.
    predictions = judged.get("n4m = reference, pipeline")
    result = judged.get("n4m = reference, spectra") or predictions
    detail = "; ".join(errors.values())
    if result is None:
        agreement = "Not measured"
        detail = detail or judged.get("n4m = reference", {}).get("unscored", "")
    else:
        agreement = f"Δ {result['max_abs']:.2g}, {'within' if result['within'] else 'outside'} budget"
        if result is not predictions and predictions:
            detail = detail or f"Spectra. The predictions of the ridge after them differ by {predictions['max_abs']:.2g}."
    return {
        "sdk": SDK_NAMES[pair["sdk"]],
        "reference_id": pair["reference_id"],
        "reference": same("reference"),
        "n4m": same("n4m"),
        "agreement": agreement,
        "detail": detail,
    }


def load_companions(campaign: Path) -> tuple[dict, dict]:
    """Bind the host observations and problem projection to the selected measurements."""
    digest = hashlib.sha256(campaign.read_bytes()).hexdigest()

    def read(name: str) -> dict:
        path = campaign.with_name(f"reference-{name}.json.gz")
        data = json.loads(gzip.decompress(path.read_bytes()))
        if data["campaign_sha256"] != digest:
            raise ValueError(f"{path} belongs to a different campaign")
        return data

    problems = read("problems")
    register = Path(__file__).resolve().parents[2] / "parity/discrepancy_register.json"
    if problems["register_sha256"] != hashlib.sha256(register.read_bytes()).hexdigest():
        raise ValueError("The campaign and discrepancy register differ")
    methods = defaultdict(lambda: {"hosts": [], "comparators": [], "hosted": []})
    for ref in problems["references"]:
        methods[ref["method"]]["comparators"].append(ref)
    # Campaigns before 1.11 have no such lane.
    for pair in problems.get("hosted", ()):
        methods[pair["method"]]["hosted"].append(hosted_row(pair))
    for sdk, name in SDK_NAMES.items():
        host = read(sdk)
        if host["sdk"] != sdk:
            raise ValueError(f"Expected {sdk} companion")
        for cell in host["catalog"]["cells"]:
            methods[cell["method_id"]]["hosts"].append({"sdk": name, **cell})
    for name, result in problems["methods"].items():
        methods[name]["verdict"] = result
    return dict(methods), problems


def sdk_clocks(cases: list, comparators: list) -> list:
    """Keep the two clocks of each scored scope once, regardless of output count."""
    hosts = {ref["reference_id"]: ref["sdk"] for ref in comparators}
    pairs = []
    for case in cases:
        if not case.get("sdk"):
            continue
        sdk = case["sdk"]
        native, reference = sorted(
            case["runs"], key=lambda run: run["role"] != "native"
        )
        if native["language"] != sdk or hosts[reference["reference_id"]] != sdk:
            raise ValueError(f"SDK mismatch for {case['method']}/{case['scenario']}")
        clocks = case["timings_ns"]

        def clock(key: str) -> dict:
            left, right = (clocks[arm][key] for arm in ("native", "reference"))
            return {
                "binding_ms": left / 1e6,
                "reference_ms": right / 1e6,
                "ratio": right / left,
                "samples": 1,
            }

        name = f"{SDK_NAMES[sdk]} · {reference['implementation']}"
        pairs.append(
            {
                "fixture": case["scenario"],
                "fixture_sha256": case["fixture_sha256"],
                "reference": reference["id"],
                "reference_id": reference["reference_id"],
                "binding": native["id"],
                "language": SDK_NAMES[sdk],
                "scope": f"{name} · pipeline",
                **clock("pipeline"),
                "operator": {"scope": f"{name} · operator", **clock("operator")},
            }
        )
    return pairs


def campaign_totals(campaign: Path) -> dict[str, str]:
    """Numbers of the published campaign, for the text of the protocol pages."""
    data = json.loads(gzip.decompress(campaign.read_bytes()))
    problems = json.loads(gzip.decompress(campaign.with_name("reference-problems.json.gz").read_bytes()))
    status = Counter(method["status"] for method in problems["methods"].values())
    revisions = Counter(scope["revision"] for scope in data["scopes"]).most_common()
    values = {
        "methods": len(problems["methods"]),
        "references": len(problems["references"]),
        "primaries": len({ref["method"] for ref in problems["references"] if ref["role"] == "primary"}),
        "comparisons": len(data["scopes"]),
        "native_comparisons": sum(not scope.get("sdk") for scope in data["scopes"]),
        **{key: status[key] for key in ("pass", "deviates", "faulty", "original")},
    }
    return {
        **{f"campaign_{key}": f"{value:,}" for key, value in values.items()},
        "campaign_revisions": " and ".join(
            f"`{revision[:9]}` ({count:,} comparisons)" for revision, count in revisions
        ),
    }
