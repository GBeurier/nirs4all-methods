"""Re-verify installed catalog evidence, independently of stock scientific scores."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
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


# Core direct outputs only. These budgets never apply to stock reference
# comparisons, within-host CLI/SDK parity, or a method's other operations.
# Both builds disable FP contraction. The dyadic transfer rules out decimal
# input conversion as the sole cause. Independent binary64 probes of native
# libm and the linked Emscripten musl on the initial catalog build give the
# following one-ulp examples (native first, then WASM).
_QL = "QL rotations, libm hypot(153/128, 1) = 0x1.8ef6b241e7f2bp+0 vs 0x1.8ef6b241e7f2ap+0"
_STRAY = "Stray-light pow/log10, libm log10(21/128) = -0x1.91ea4c38d73bep-1 vs -0x1.91ea4c38d73bfp-1"
# The same draws on the intensity scale, without the last log10, are equal to the bit.
_ELECTRONS = _STRAY.replace("Stray-light pow/log10", "Absorbance of the counted electrons")
_RUNTIME = {
    "aom_pop.aom_chain_scores": ("procedure", "Ridge moments, " + _QL, 1e-12, 0),
    "utilities.sweep": ("procedure", "Ridge moments, " + _QL, 1e-14, 0),
    "diagnostics.pca_reference_qc": ("procedure", "Gram PCA, " + _QL, 1e-13, 1e-13),
    "augmentation.edge_artifacts.stray_light": ("cv_refit_data", _STRAY, 1e-15, 0),
    "augmentation.edge_artifacts.edge_artifacts": ("cv_refit_data", _STRAY, 1e-15, 0),
    "augmentation.noise.detector_noise": ("cv_refit_data", _ELECTRONS, 1e-15, 0),
    "models.transfer.di_pls": (
        "cv_refit_predict",
        "Correction covariance, " + _QL,
        1e-14,
        1e-13,
    ),
    "preprocessing.feature_selection.spectral_encoding": (
        "cv_refit_data",
        "Gram SVD, " + _QL,
        1e-14,
        0,
    ),
    "preprocessing.baselines.saps": (
        "cv_refit_data",
        "Score augmentation, " + _QL,
        1e-12,
        1e-10,
    ),
}
_QC = ("pca_q", "pca_t2", "reference_q", "reference_t2")
_QC_SCALARS = {"eigenvalue_resolution"} | {
    f"{field}_{stat}" for field in _QC for stat in ("median", "p95")
}
_QC_MATRICES = {"eigenvalues", "loadings", "scores", "reference_scores"} | {
    f"{field}_values" for field in _QC
}


def _partition(method, operation, output):
    """Separate measured floats from the exact schema, identifiers and decisions."""
    skeleton = copy.deepcopy(output)
    numbers = []

    def take(container, key):
        value = container[key]
        if (
            type(value) not in (int, float)
            or (type(value) is int and abs(value) > 2**53)
            or not math.isfinite(value)
        ):
            raise ValueError("expected finite measurement")
        numbers.append(value)
        container[key] = None

    def matrix(data, scores=False):
        for row in data:
            if scores:
                # Earlier columns include candidate IDs and hyperparameters.
                width = 4 if method == "utilities.sweep" else 5
                if len(row) != width:
                    raise ValueError("unexpected score layout")
                take(row, -1)
            else:
                for j in range(len(row)):
                    take(row, j)

    for block in skeleton:
        if operation != "procedure":
            matrix(block["values"])
            if method.startswith("preprocessing."):
                matrix(block["validation"]["values"])
            continue
        qc = method == "diagnostics.pca_reference_qc"
        scalars = _QC_SCALARS if qc else {"selected_cv_rmse"}
        matrices = _QC_MATRICES if qc else {"candidate_scores"}
        if method == "utilities.sweep":
            matrices = matrices | {"oof_predictions"}
        for field in block["outputs"]:
            name = field["name"]
            if field["kind"] == "scalar" and name in scalars:
                take(field, "value")
            if field["kind"] == "double_matrix" and name in matrices:
                matrix(field["values"], scores=name == "candidate_scores")
    return digest(skeleton), numbers


def runtime_comparison(method, operation, native, wasm):
    """Report a separate WASM witness, leaving the exact digest verdict intact."""
    if method not in _RUNTIME or operation != _RUNTIME[method][0]:
        return None
    _, mechanism, atol, rtol = _RUNTIME[method]
    try:
        schema, expected = _partition(method, operation, native)
        other, observed = _partition(method, operation, wasm)
    except (KeyError, TypeError, IndexError, ValueError):
        return None
    if schema != other or not expected or len(expected) != len(observed):
        return None
    changes = []
    for a, b in zip(expected, observed, strict=True):
        if a != b:
            changes.append((abs(b - a), abs(b - a) / (atol + rtol * abs(a))))
        elif a == 0 and math.copysign(1, a) != math.copysign(1, b):
            return None
    worst = max((ratio for _, ratio in changes), default=0.0)
    return {
        "mechanism": mechanism,
        "atol": atol,
        "rtol": rtol,
        "changed": len(changes),
        "max_abs_diff": max((delta for delta, _ in changes), default=0.0),
        "max_ratio": worst,
        "within_budget": worst <= 1,
    }


def check(root, revision, transfer=None):
    evidence = {
        line.split()[1]: line.split()[0]
        for line in (root / "evidence-sha.log").read_text().splitlines()
        if len(line.split()) == 2
    }
    native = {}
    controls = {}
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
                if r["method_id"] in _RUNTIME:
                    controls[key] = r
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
            if sdk == "wasm" and key in controls and not cell["matches_native"]:
                anchor = controls[key]
                if any(anchor[k] != r[k] for k in ("method_id", "operation", "role")):
                    raise ValueError(f"{key}: unmatched operation")
                cell["native_sha256"] = native[key][1]
                cell["cross_runtime"] = runtime_comparison(
                    r["method_id"],
                    r["operation"],
                    anchor["cli"]["output"],
                    r["cli"]["output"],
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
        seen = set()
        for line in data.splitlines():
            row = json.loads(line)
            method = row["method"]
            fixture = row["fixture"]
            parent, design = fixture.rsplit(".", 1)
            base = by_id[parent]
            if fixture in seen:
                raise ValueError(f"{fixture}: duplicate transfer witness")
            seen.add(fixture)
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
            comparison = None
            if parent in controls and all(outputs.values()):
                from host_transfer import materialize

                if (
                    design not in ("bands", "dyadic")
                    or any(row[h]["fixture"] != fixture for h in outputs)
                    or digest(materialize(controls[parent], design))
                    != row["input_sha256"]
                ):
                    raise ValueError(f"{fixture}: unmatched transfer design")
                comparison = runtime_comparison(
                    method,
                    base["operation"],
                    row["rust"]["cli"]["output"],
                    row["wasm"]["cli"]["output"],
                )
            additional.append(
                {
                    "method_id": method,
                    "fixture": fixture,
                    "input_sha256": row["input_sha256"],
                    "source_sha256": sha(data),
                    "matches_native": matches,
                    "outputs": outputs,
                    "cross_runtime": comparison,
                }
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
    """Prefer exact direct proofs. Require three paired designs for numeric WASM proofs."""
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
    if catalog:
        group = catalog["cohort"]["wasm"]
        transfer = {r["fixture"]: r for r in group.get("additional_direct", [])}
        for cell in group["cells"]:
            method = cell["method_id"]
            if (
                method not in _RUNTIME
                or method not in wanted
                or "wasm" in matched[method]
                or cell["operation"] != _RUNTIME[method][0]
            ):
                continue
            comparison = cell.get("cross_runtime")
            if not comparison or not comparison["within_budget"]:
                continue
            fixtures = [cell["fixture"] + "." + d for d in ("bands", "dyadic")]
            if all(
                (transfer.get(key, {}).get("cross_runtime") or {}).get("within_budget")
                for key in fixtures
            ):
                matched[method]["wasm"] = {
                    "fixture": cell["fixture"],
                    "source_sha256": group["source_sha256"],
                    "values_sha256": cell["cli_sha256"],
                    "native_sha256": cell["native_sha256"],
                    "anchor": "Core Rust direct",
                    "comparison": "cross-runtime tolerance",
                    "cross_runtime": comparison,
                    "witnesses": [transfer[key] for key in fixtures],
                }
    missing = []
    for m, proofs in sorted(matched.items()):
        for host in sorted(hosts - proofs.keys()):
            exempt = NO_DIRECT_ROLE.get(m, {})
            if {"rust": "rust-linked", "wasm": "js-wasm"}.get(host, host) not in exempt:
                missing.append(dict(method=m, host=host))
    return matched, missing
