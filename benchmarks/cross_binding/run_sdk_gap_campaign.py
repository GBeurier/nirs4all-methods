# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Plan and run the unmeasured routes of an SDK release matrix through the existing runners.

Inputs are a ``scripts/sdk_release_matrix.py`` JSON and the staged preview evidence
root whose ``index.json`` it audited (the SHA-256 must match). ``plan`` writes the
method x scenario x route jobs that an executable runner family can answer, grouped
into one shard per (family, method), and the grouped gaps nothing can answer, each
with its reason. ``run`` executes the shards through the unchanged runners over a copy
of the evidence that holds only the planned cases.
A matched spectral shard instead gets the cohort root that the Rust collector's ``--evidence``
mode reads, built from the matched receipts of its cases. An Octave spectra shard gets the manifest
of the typed Octave cohort: the environment pins of the explicit ``--octave-spectral-manifest``
profile with the shard's view and the shard's cases, each reported as observed. ``stage`` hands the verified results
to ``stage_spectral_sdk_preview`` on a separate root and, when the native receipts are given,
audits the staged preview again.

The input evidence is never written. Every shard keeps its outcome beside its result
tree. A rerun with ``--resume`` keeps a shard only when the matrix, the evidence index,
the plan, its command and every result file still have the recorded digests; otherwise
it deletes the shard and redoes the experiment. A refused, failed or unproduced job is
never counted as measured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "nirs4all-methods.sdk-gap-campaign.v1"
MATRIX_SCHEMA = "nirs4all-methods.sdk-release-matrix.v1"
PACKAGE = "benchmarks.cross_binding"
CPU_BUILDS = ("blas-on", "omp-on", "blas-omp")
PORTABLE = "dev-release"
MATCHED_SCHEMA = "nirs4all-methods.matched-route-case.v1"  # the stager's matched receipt wrapper
MATCHED_SOURCE = f"python-binding-{PORTABLE}"  # the portable Python SDK operand of a matched spectral case
PATH_OPTIONS = ("core_sdk", "methods_sdk", "build_root", "native_library", "r_sdk_source", "octave",
                "methods_octave", "dag_source", "dag_python", "rust_executable", "rust_dynamic_executable",
                "octave_spectral_manifest")
OCTAVE_SPECTRA = "octave_spectra"
OBSERVED = "observed"  # a typed Octave cohort expectation: whatever the owner planner and controller decide, explained


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(f"{path.relative_to(root).as_posix()}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def dump(value) -> str:
    return json.dumps(value, indent=1, sort_keys=True) + "\n"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(dump(value), encoding="utf-8")
    temporary.replace(path)


def strict_json(data: bytes):
    def reject(token):
        raise ValueError(f"non-finite JSON number {token}")

    def unique(pairs):
        keys = [key for key, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate JSON object key")
        return dict(pairs)

    return json.loads(data, parse_constant=reject, object_pairs_hook=unique)


# --- runner families -------------------------------------------------------------------------


def _stem(case: dict) -> str:
    return PurePosixPath(case["native"]).stem


def _spectral_python(method: str, case: dict, scope: dict) -> str | None:
    if case.get("kind") != "spectra":
        return f"case kind is {case.get('kind')!r}, not 'spectra'"
    if _stem(case) != "python-binding":
        return f"source archive is {_stem(case)!r}, not 'python-binding'"
    if case.get("language") != "Python":
        return f"case host is {case.get('language')!r}, not Python"
    if case.get("matchedReceipt") or case.get("variantArchives"):
        return "case already carries matched or variant host archives"
    return None


def _cpu_spectral(method: str, case: dict, scope: dict) -> str | None:
    if case.get("spectralHostReceipt"):
        # The staging verifier combines independently sealed receipts.
        case = {**case, "variantArchives": []}
    return _spectral_python(method, case, scope)


def _host_spectral(method: str, case: dict, scope: dict) -> str | None:
    if case.get("partition"):
        return "generated calibration rows require a dedicated augmentation replay"
    return _cpu_spectral(method, case, scope)



def _portable_prediction(method: str, case: dict, scope: dict) -> str | None:
    if case.get("kind") != "prediction":
        return f"case kind is {case.get('kind')!r}, not 'prediction'"
    if _stem(case) != "python-dev-release":
        return f"source archive is {_stem(case)!r}, not 'python-dev-release'"
    return None


def _portable_rust(method: str, case: dict, scope: dict) -> str | None:
    if (case.get("kind") not in {"prediction", "classification"} or not case.get("matchedReceipt")
            or _stem(case) != "python-dev-release"):
        return "the Rust host needs a matched portable prediction or classification archive"
    return None


def _rust_spectral(method: str, case: dict, scope: dict) -> str | None:
    """Archived Python SDK spectra, which may already carry spectral host receipts of other bindings.

    The matched spectral cohort carries a matched receipt. The Rust collector measures it in its
    ``--evidence`` mode, which the matched spectra families run, not this one.
    """
    if case.get("kind") == "spectra" and case.get("matchedReceipt"):
        return "matched cohort receipts are measured by the matched spectra families, not by this family"
    return _host_spectral(method, case, scope)


def _octave_spectral(method: str, case: dict, scope: dict) -> str | None:
    """Archived Python SDK spectra, which the typed Octave collector reads as their ``python-binding`` run.

    A matched cohort case keeps its portable archive under another run name that the collector cannot find.
    """
    if case.get("kind") == "spectra" and case.get("matchedReceipt"):
        return "the typed Octave collector reads archived python-binding spectra, not matched cohort receipts"
    return _host_spectral(method, case, scope)


def _rust_matched_spectral(method: str, case: dict, scope: dict) -> str | None:
    """A matched spectral transform cohort case: its portable Python SDK archive and matched receipt."""
    if case.get("kind") != "spectra" or not case.get("matchedReceipt"):
        return "the matched spectra collector needs a spectral case with a matched receipt"
    if _stem(case) != MATCHED_SOURCE:
        return f"source archive is {_stem(case)!r}, not {MATCHED_SOURCE!r}"
    return None


def _matched_receipt(method: str, case: dict, scope: dict) -> str | None:
    if case.get("kind") != "prediction":
        return "the R library runner needs an archived regression prediction"
    if not case.get("matchedReceipt"):
        return "case has no matched receipt for the runner's peer and recipe discovery"
    return None


def _matched_rosa(method: str, case: dict, scope: dict) -> str | None:
    if method != "models.multiblock.rosa":
        return "this multiblock runner measures canonical ROSA"
    return _matched_receipt(method, case, scope)

def _matched_sgpls(method: str, case: dict, scope: dict) -> str | None:
    if method != "models.sparse.group_sparse_pls":
        return "the sgPLS runner measures the group-sparse external variant"
    return _matched_receipt(method, case, scope)


def _positional(args) -> bool:
    """Whether the campaign also takes the Python SDK's positional outputs (component scores, wavelet coefficients, ...)."""
    return bool(getattr(args, "positional_outputs", False))


def _argv(module: str, *pairs) -> list[str]:
    argv = ["-m", f"{PACKAGE}.{module}"]
    for flag, value in pairs:
        if value is True:
            argv.append(flag)
        elif value not in (None, False):
            argv += [flag, str(value)]
    return argv


def _wasm(a, view, result, shard):
    return _argv("run_archived_wasm_transforms", ("--evidence", view), ("--revision", a.revision),
                 ("--core-sdk", a.core_sdk), ("--methods-sdk", a.methods_sdk), ("--node", a.node),
                 ("--named-axis", True),
                 ("--positional-outputs", _positional(a)), ("--output", result),
                 ("--method", shard["method"])), {}


def _r_spectra(a, view, result, shard):
    return _argv("run_archived_r_transforms", ("--preview", view), ("--methods-sdk", a.methods_sdk),
                 ("--native-library", a.native_library), ("--r-sdk-source", a.r_sdk_source),
                 ("--core-sdk", a.core_sdk), ("--out", result), ("--revision", a.revision),
                 ("--r-sdk-revision", a.r_sdk_revision), ("--rscript", a.rscript), ("--node", a.node),
                 ("--named-axis", True),
                 ("--positional-outputs", _positional(a)), ("--method", shard["method"])), {}


def _cpu(a, view, result, shard):
    return _argv("replay_transform_builds", ("--preview", view), ("--build-root", a.build_root),
                 ("--core-sdk", a.core_sdk), ("--out", result), ("--revision", a.revision),
                 ("--node", a.node), ("--method", shard["method"])), {}


def _r_predictions(a, view, result, shard):
    return _argv("run_r_matched_predictions", ("--preview", view), ("--r-sdk-source", a.r_sdk_source),
                 ("--r-sdk-revision", a.r_sdk_revision), ("--rscript", a.rscript),
                 ("--native-library", a.native_library), ("--core-sdk", a.core_sdk), ("--node", a.node),
                 ("--out", result), ("--method", shard["method"])), {}


def _octave(a, view, result, shard):
    return _argv("run_octave_matched_predictions", ("--preview", view), ("--dag-source", a.dag_source),
                 ("--dag-adapter-revision", a.dag_adapter_revision), ("--octave", a.octave),
                 ("--methods-octave", a.methods_octave), ("--native-library", a.native_library),
                 ("--core-sdk", a.core_sdk), ("--node", a.node), ("--out", result),
                 ("--method", shard["method"]),
                 ("--allow-transient-training-rows", a.allow_transient_training_rows)), {"PYTHONPATH": str(a.dag_python)}


def _octave_spectra(a, view, result, shard):
    """The runner reads the manifest that ``_octave_inputs`` writes beside the shard's view."""
    return _argv("run_octave_dag_transform_cohort", ("--manifest", view.parent / "manifest.json"),
                 ("--out", result)), {}


def _octave_profile(a) -> dict:
    return strict_json(Path(a.octave_spectral_manifest).read_bytes())


def _octave_pending(a) -> list[str]:
    """Why the explicit profile cannot serve this campaign. Relative paths resolve from the repository, as the runner does."""
    if getattr(a, "octave_spectral_manifest", None) is None or not Path(a.octave_spectral_manifest).is_file():
        return []  # reported as a missing option
    try:
        profile = _octave_profile(a)
        environment, revision = profile["environment"], profile["source"]["methods_revision"]
        missing = [key for key in ("dag_python", "native_library") if key not in environment]
    except (ValueError, KeyError, TypeError) as error:
        return [f"--octave-spectral-manifest is not a typed Octave profile ({type(error).__name__}: {error})"]
    if missing:  # the paths that ``_octave_inputs`` puts in the runner's environment
        return [f"--octave-spectral-manifest is not a typed Octave profile (environment lacks {missing})"]
    reasons = [f"profile environment {key} {value!r} does not exist" for key, value in sorted(environment.items())
               if not (isinstance(value, str) and (REPO / value).exists())]
    if revision != a.revision:
        reasons.append(f"the profile pins Methods revision {revision}, not the campaign revision {a.revision}")
    return reasons


def _octave_inputs(a, view, shard) -> dict:
    """Write the shard's manifest and return the environment the runner needs.

    The manifest is the explicit profile, with its environment, pins and typed port unchanged, over this
    shard's actual view (named by the digest of its index) and this shard's cases. The campaign cannot know
    which case the owner planner or controller refuses, so each case is expected to be ``observed``: its
    outcome is reported and counts only if it measured and sealed. A failure or a seal failure still fails
    the runner.
    """
    profile = _octave_profile(a)
    write_json(view.parent / "manifest.json", {
        **profile,
        **({"output_profiles": ["positional"]} if _positional(a) else {}),
        "source": {"preview": str(view), "index_sha256": sha256_file(view / "index.json"),
                   "methods_revision": profile["source"]["methods_revision"]},
        "cases": [{"method": shard["method"], "case": folder, "expect": OBSERVED} for folder in shard["cases"]]})
    environment = profile["environment"]
    return {"PYTHONPATH": os.pathsep.join((str(REPO / environment["dag_python"]), str(REPO / "bindings/python/src"))),
            "N4M_LIB_PATH": str(REPO / environment["native_library"])}


def _rust_linkage(a, shard) -> tuple[str, Path]:
    """The Core linkage of a Rust shard and the executable that was built for it."""
    if shard["family"].startswith("rust_dynamic_"):
        return "dynamic", a.rust_dynamic_executable
    return "linked", a.rust_executable


def _rust_predictions(a, view, result, shard):
    linkage, executable = _rust_linkage(a, shard)
    return _argv("rust_pls_qualification.replay_preview", ("--preview", view), ("--out", result),
                 ("--core-sdk", a.core_sdk), ("--native-library", a.native_library),
                 ("--rust-executable", executable), ("--revision", a.revision),
                 ("--linkage", linkage), ("--node", a.node), ("--method", shard["method"])), {}


def _rust_spectra(a, view, result, shard, source="--preview"):
    linkage, executable = _rust_linkage(a, shard)
    return _argv("rust_pls_qualification.collect_rust_transforms", (source, view),
                 ("--rust-executable", executable), ("--native-library", a.native_library),
                 ("--revision", a.revision), ("--core-sdk", a.core_sdk), ("--node", a.node),
                 ("--linkage", linkage), ("--positional-outputs", _positional(a) and source == "--preview"),
                 ("--named-axis", source == "--preview"),
                 ("--output", result), ("--method", shard["method"])), {}


def _rust_matched_spectra(a, view, result, shard):
    return _rust_spectra(a, view, result, shard, "--evidence")


def _r_libraries(a, view, result, shard):
    argv = _argv("run_r_matched_libraries", ("measure", True))  # `measure` is the subcommand
    argv += ["--preview", str(view), "--r-sdk-source", str(a.r_sdk_source), "--r-sdk-revision", a.r_sdk_revision,
             "--r-sdk-version", a.r_sdk_version, "--native-library", str(a.native_library),
             "--core-sdk", str(a.core_sdk), "--rscript", a.rscript, "--node", a.node,
             "--method", shard["method"], "--out", str(result)]
    for folder in shard["cases"]:
        argv += ["--case", folder]
    library = {"r_mixomics_libraries": "mixOmics", "r_rosa_library": "multiblock",
               "r_sgpls_library": "sgPLS"}.get(shard["family"])
    if library:
        argv += ["--library", library]
    return argv, {}


@dataclass(frozen=True)
class Family:
    name: str
    routes: tuple          # (kind, route) pairs the runner measures, as named by the matrix gaps
    requires: tuple        # options that must be supplied to run it
    accepts: object        # (method, case, scope) -> reason the runner cannot take the case, or None
    command: object        # (args, view, result, shard) -> (argv after the interpreter, extra environment)
    stage_flag: str | None  # stage_spectral_sdk_preview option that attaches its results
    owner: str
    profile: str | None = None  # case_profile it takes when several families measure one route
    prepare: object = None  # (args, view, shard) -> environment; writes the inputs the command names after the view
    check: object = None  # (args) -> reasons the supplied options cannot serve this campaign


def case_profile(case: dict) -> str:
    """The archive profile that picks among families measuring the same route.

    The stager treats a case without a kind as a prediction.
    """
    if case.get("kind") == "spectra":
        return "matched_spectra" if case.get("matchedReceipt") else "spectra"
    return "prediction"


FAMILIES = {family.name: family for family in (
    Family("wasm_transforms", (("binding", "js_wasm"),), ("core_sdk", "methods_sdk"), _host_spectral, _wasm,
           "--spectral-host-replays", "Core WASM N4mRolePipeline over archived Python SDK spectra"),
    Family("cpu_transforms", tuple(("compute", build) for build in CPU_BUILDS), ("core_sdk", "build_root"),
           _cpu_spectral, _cpu, "--spectral-host-replays",
           "Python SDK replay of archived spectral recipes on the documented CPU builds"),
    Family("r_predictions", (("binding", "r"),),
           ("core_sdk", "native_library", "r_sdk_source", "r_sdk_revision"), _portable_prediction,
           _r_predictions, "--matched-hosts", "nirs4all R SDK role refit of archived portable regressions"),
    Family("r_spectra", (("binding", "r"),),
           ("core_sdk", "methods_sdk", "native_library", "r_sdk_source", "r_sdk_revision"), _host_spectral,
           _r_spectra, "--spectral-host-replays",
           "nirs4all R SDK role pipeline over archived Python SDK spectra", "spectra"),
    Family("octave_predictions", (("binding", "octave"),),
           ("core_sdk", "native_library", "octave", "methods_octave", "dag_source", "dag_python",
            "dag_adapter_revision"), _portable_prediction, _octave, "--matched-hosts",
           "DAG-ML Octave RolePipeline controller over archived portable regressions", "prediction"),
    Family(OCTAVE_SPECTRA, (("binding", "octave"),), ("octave_spectral_manifest",), _octave_spectral,
           _octave_spectra, "--spectral-host-replays",
           "DAG-ML Octave RolePipeline typed transform output over archived Python SDK spectra", "spectra",
           _octave_inputs, _octave_pending),
    Family("rust_linked_predictions", (("binding", "rust_linked"),),
           ("core_sdk", "native_library", "rust_executable"), _portable_rust, _rust_predictions,
           "--matched-hosts", "Linked Core Rust SDK role replay of portable predictions and classifications",
           "prediction"),
    Family("rust_dynamic_predictions", (("binding", "rust_dynamic"),),
           ("core_sdk", "native_library", "rust_dynamic_executable"), _portable_rust, _rust_predictions,
           "--matched-hosts", "Dynamic Core Rust SDK role replay of portable predictions and classifications",
           "prediction"),
    Family("rust_linked_spectra", (("binding", "rust_linked"),),
           ("core_sdk", "native_library", "rust_executable"), _rust_spectral, _rust_spectra,
           "--spectral-host-replays", "Linked Core Rust SDK N4mRolePipeline over archived Python SDK spectra",
           "spectra"),
    Family("rust_dynamic_spectra", (("binding", "rust_dynamic"),),
           ("core_sdk", "native_library", "rust_dynamic_executable"), _rust_spectral, _rust_spectra,
           "--spectral-host-replays", "Dynamic Core Rust SDK N4mRolePipeline over archived Python SDK spectra",
           "spectra"),
    Family("rust_linked_matched_spectra", (("binding", "rust_linked"),),
           ("core_sdk", "native_library", "rust_executable"), _rust_matched_spectral, _rust_matched_spectra,
           "--matched-hosts", "Linked Core Rust SDK N4mRolePipeline over the matched spectral transform cohort",
           "matched_spectra"),
    Family("rust_dynamic_matched_spectra", (("binding", "rust_dynamic"),),
           ("core_sdk", "native_library", "rust_dynamic_executable"), _rust_matched_spectral, _rust_matched_spectra,
           "--matched-hosts", "Dynamic Core Rust SDK N4mRolePipeline over the matched spectral transform cohort",
           "matched_spectra"),
    Family("r_libraries", (("third_party", "r:pls"),),
           ("core_sdk", "native_library", "r_sdk_source", "r_sdk_revision", "r_sdk_version"),
           _matched_receipt, _r_libraries, "--matched-hosts", "R pls learner in the nirs4all R SDK on matched regressions"),
    Family("r_mixomics_libraries", (("third_party", "r:mixOmics"),),
           ("core_sdk", "native_library", "r_sdk_source", "r_sdk_revision", "r_sdk_version"),
           _matched_receipt, _r_libraries, "--matched-hosts",
           "mixOmics::pls learner in the nirs4all R SDK on matched regressions"),
    Family("r_rosa_library", (("third_party", "r:multiblock"),),
           ("core_sdk", "native_library", "r_sdk_source", "r_sdk_revision", "r_sdk_version"),
           _matched_rosa, _r_libraries, "--matched-hosts",
           "multiblock::rosa learner in the nirs4all R SDK on matched regressions"),
    Family("r_sgpls_library", (("third_party", "r:sgPLS"),),
           ("core_sdk", "native_library", "r_sdk_source", "r_sdk_revision", "r_sdk_version"),
           _matched_sgpls, _r_libraries, "--matched-hosts",
           "sgPLS::gPLS learner in the nirs4all R SDK on matched regressions"),
)}
# Route -> the families that measure it, in registry order.
ANSWERS = {route: tuple(family for family in FAMILIES.values() if route in family.routes)
           for route in sorted({route for family in FAMILIES.values() for route in family.routes})}
# Families whose runner reads archived Python SDK spectra through ``run_archived_wasm_transforms.source_cases``,
# which takes the single output ``spectra`` and, with --positional-outputs, one positional output of the SDK's kinds.
SPECTRA_RUNNERS = {"wasm_transforms": "WASM", "r_spectra": "R", "rust_linked_spectra": "Rust",
                   "rust_dynamic_spectra": "Rust", OCTAVE_SPECTRA: "Octave"}
# Families that run the collector's --evidence mode on a cohort view built from the matched receipts.
MATCHED_RUNNERS = {"rust_linked_matched_spectra", "rust_dynamic_matched_spectra"}


def choose_family(candidates: tuple, method: str, case: dict, scope: dict) -> Family | str:
    """The first family of the case's profile, in registry order, that takes the case.

    When none does, the reasons of the families of that profile, as a string. A family without a
    profile always counts.
    """
    profile = case_profile(case)
    eligible = [family for family in candidates if family.profile in (None, profile)] or candidates
    reasons = []
    for family in eligible:
        if (reason := family.accepts(method, case, scope)) is None:
            return family
        reasons.append(f"{family.name}: {reason}")
    return "; ".join(reasons)


def pending_reasons(family: Family, args) -> list[str]:
    reasons = []
    for option in family.requires:
        value = getattr(args, option, None)
        if value is None:
            reasons.append(f"--{option.replace('_', '-')} not supplied")
        elif option in PATH_OPTIONS and not Path(value).exists():
            reasons.append(f"--{option.replace('_', '-')} does not exist")
    if shutil.which(args.node) is None:
        reasons.append(f"node executable {args.node!r} not found")
    if family.check:
        reasons += family.check(args)
    return reasons


# --- plan ------------------------------------------------------------------------------------


def load_inputs(matrix_path: Path, evidence: Path) -> tuple[dict, dict, dict]:
    raw = matrix_path.read_bytes()
    matrix = strict_json(raw)
    required = {"schema", "release_sha", "sdk_index_sha256", "summary", "methods", "errors"}
    if not isinstance(matrix, dict) or required - set(matrix) or matrix["schema"] != MATRIX_SCHEMA:
        raise ValueError(f"{matrix_path}: not an {MATRIX_SCHEMA} document")
    if matrix["errors"]:
        raise ValueError(f"{matrix_path}: the matrix records {len(matrix['errors'])} audit errors")
    for method, row in matrix["methods"].items():
        if not isinstance(row, dict) or {"scopes", "gaps"} - set(row):
            raise ValueError(f"{matrix_path}: method {method} lacks scopes or gaps")
    index_bytes = (evidence / "index.json").read_bytes()
    if sha256_bytes(index_bytes) != matrix["sdk_index_sha256"]:
        raise ValueError(f"{evidence}/index.json is not the SDK index that the matrix audited")
    identity = {"path": str(matrix_path), "sha256": sha256_bytes(raw), "release_sha": matrix["release_sha"],
                "sdk_index_sha256": matrix["sdk_index_sha256"]}
    return matrix, strict_json(index_bytes), identity


def matched_refusal(evidence: Path, method: str, case: dict, digest: str) -> str | None:
    """Why the case's matched receipt does not describe the planned archive, or None.

    A same-named case of an older campaign holds another recording. Only the receipt whose portable
    archive has the planned digest is accepted.
    """
    stored = read_json(evidence / case["matchedReceipt"])
    if stored.get("schema") != MATCHED_SCHEMA or "type" in stored:
        return "the matched receipt is not a route cohort of spectral transforms"
    archive = next((run["archive"] for run in stored["case"]["runs"] if run["id"] == MATCHED_SOURCE), None)
    if archive is None or sha256_file(evidence / method / archive) != digest:
        return f"the matched receipt records another {MATCHED_SOURCE} archive than the planned one"
    return None


def _runner_outputs(outputs: list[dict], args) -> bool:
    """Whether the spectra runners can compare the archived outputs.

    The single output ``spectra``, or with ``--positional-outputs`` one output of the Python SDK's positional
    kinds that states its unit, one-based order provenance and axis ``1..width``.
    """
    if [output.get("name") for output in outputs] == ["spectra"]:
        return True
    if not _positional(args) or len(outputs) != 1:
        return False
    from benchmarks.cross_binding.spectral_replay_evidence import positional_kind

    return positional_kind(outputs[0]) is not None


def build_plan(matrix: dict, index: dict, evidence: Path, identity: dict, args) -> dict:
    jobs, shards, groups, hashed = [], {}, defaultdict(lambda: defaultdict(list)), {}

    def unanswered(kind, route, reason, method, scope):
        groups[(kind, str(route), reason)][method].append(scope)

    for method in sorted(matrix["methods"]):
        row = matrix["methods"][method]
        scopes = {scope["id"]: scope for scope in row["scopes"]}
        cases = {case["id"]: case for case in index.get(method, {}).get("cases", [])}
        for gap in sorted(row["gaps"], key=lambda g: (g["scope"] or "", g["kind"], str(g["route"]))):
            kind, route, scope_id = gap["kind"], gap["route"], gap["scope"]
            scope, candidates = scopes.get(scope_id), ANSWERS.get((kind, route))
            if kind == "canonical_reference":
                unanswered(kind, route, gap["status"], method, scope_id)
            elif scope is None:
                unanswered(kind, route, "method has no qualifying SDK scope", method, scope_id)
            elif scope["primary"] is None:
                unanswered(kind, route, "scope has no readable primary archive", method, scope_id)
            elif gap["status"] != "missing":
                unanswered(kind, route, f"recorded evidence has matrix status {gap['status']}; "
                           "a rerun needs a scientific decision", method, scope_id)
            elif candidates is None:
                unanswered(kind, route, "no executable runner family measures this route", method, scope_id)
            elif (case := cases.get(scope_id)) is None:
                unanswered(kind, route, "scope has no case in the evidence index", method, scope_id)
            elif isinstance(chosen := choose_family(candidates, method, case, scope), str):
                unanswered(kind, route, chosen, method, scope_id)
            else:
                family = chosen
                source = scope["primary"]["path"]
                if source != case["native"]:
                    raise ValueError(f"{method}/{scope_id}: matrix primary archive differs from the index")
                if family.name == "cpu_transforms":
                    from benchmarks.cross_binding.replay_transform_builds import (
                        supports_capture,
                    )

                    with ZipFile(evidence / source) as archive:
                        recipe = json.loads(archive.read("recipe.json"))
                    if not supports_capture(recipe):
                        unanswered(kind, route, "the CPU replay does not implement this spectral capture recipe",
                                   method, scope_id)
                        continue
                if family.name in SPECTRA_RUNNERS:
                    with ZipFile(evidence / source) as archive:
                        outputs = json.loads(archive.read("result.json"))["outputs"]
                    if not _runner_outputs(outputs, args):
                        unanswered(kind, route, f"the {SPECTRA_RUNNERS[family.name]} spectra runner "
                                   f"cannot compare outputs {[output['name'] for output in outputs]}",
                                   method, scope_id)
                        continue
                sources = [source] + ([scope["reference"]["archive"]] if kind == "third_party"
                                      and scope["reference"]["archive"] else [])
                digests = []
                for relative in sources:
                    if relative not in hashed:
                        hashed[relative] = sha256_file(evidence / relative)
                    digests.append(hashed[relative])
                if digests[0] != scope["primary"]["sha256"]:
                    raise ValueError(f"{source}: archive differs from the matrix digest")
                if family.name in MATCHED_RUNNERS and (
                        reason := matched_refusal(evidence, method, case, digests[0])):
                    unanswered(kind, route, reason, method, scope_id)
                    continue
                cell = scope["bindings"].get(route) if kind == "binding" else None
                prior = next(({"archive": c["archive"], "status": c["status"]} for c in
                              ((cell or {}).get("matched_binding_check"), (cell or {}).get("primary_sdk_run"))
                              if c and c.get("archive")), None)
                folder = PurePosixPath(case["native"]).parent.name
                jobs.append({"id": f"{method}/{scope_id}/{kind}:{route}", "family": family.name,
                             "method": method, "scope": scope_id, "case_folder": folder, "kind": kind,
                             "route": route, "archive": source, "sources": digests, "prior": prior})
                shard = shards.setdefault(f"{family.name}/{method}", {
                    "id": f"{family.name}/{method}", "family": family.name, "method": method,
                    "scopes": set(), "cases": set(), "routes": set(), "jobs": 0})
                shard["scopes"].add(scope_id)
                shard["cases"].add(folder)
                shard["routes"].add(f"{kind}:{route}")
                shard["jobs"] += 1
    shard_list = [{**shard, **{key: sorted(shard[key]) for key in ("scopes", "cases", "routes")}}
                  for _, shard in sorted(shards.items())]
    gaps = [{"kind": kind, "route": route, "reason": reason, "scopes": sum(map(len, by_method.values())),
             "methods": len(by_method), "by_method": {m: sorted(set(s)) for m, s in sorted(by_method.items(), key=lambda i: i[0])}}
            for (kind, route, reason), by_method in sorted(groups.items())]
    body = {"matrix_sha256": identity["sha256"], "evidence_index_sha256": identity["sdk_index_sha256"],
            "jobs": jobs, "shards": shard_list, "unanswered": gaps}
    plan_sha = sha256_bytes(dump(body).encode())
    families = {name: {"owner": family.owner, "routes": [list(route) for route in family.routes],
                       "jobs": sum(job["family"] == name for job in jobs),
                       "pending": pending_reasons(family, args)} for name, family in sorted(FAMILIES.items())}
    return {"schema": SCHEMA, "plan_sha256": plan_sha, "matrix": identity,
            "evidence": {"root": str(evidence), "index_sha256": identity["sdk_index_sha256"]},
            "families": families, **body}


def plan_summary(plan: dict) -> dict:
    return {"plan_sha256": plan["plan_sha256"], "jobs": len(plan["jobs"]), "shards": len(plan["shards"]),
            "jobs_by_family": {name: row["jobs"] for name, row in plan["families"].items()},
            "pending_families": {name: row["pending"] for name, row in plan["families"].items()
                                 if row["pending"] and row["jobs"]},
            "unanswered_scopes_by_kind_route": _tally(plan), "unanswered_groups": len(plan["unanswered"])}


def _tally(plan: dict) -> dict:
    total = Counter()
    for group in plan["unanswered"]:
        total[f"{group['kind']}:{group['route']}"] += group["scopes"]
    return dict(sorted(total.items()))


# --- views and shards ------------------------------------------------------------------------


def make_view(view: Path, evidence: Path, index: dict, shard: dict) -> Path:
    """Materialize the planned cases inside the directory the runner is allowed to read."""
    method, scopes, folders = shard["method"], set(shard["scopes"]), set(shard["cases"])
    entry = index[method]
    write_json(view / "index.json", {method: {**entry,
               "scenarios": [row for row in entry["scenarios"] if row["id"] in scopes],
               "cases": [row for row in entry["cases"] if row["id"] in scopes]}})
    source, target = evidence / method, view / method
    target.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        if item.name == "comparison-index.json":
            continue
        if item.is_file():
            shutil.copy2(item, target / item.name)
        elif item.name in folders:
            shutil.copytree(item, target / item.name)
    if (source / "comparison-index.json").is_file():
        receipt = json.loads((source / "comparison-index.json").read_bytes())
        write_json(target / "comparison-index.json",
                   {**receipt, "cases": [row for row in receipt["cases"] if row["id"] in folders]})
    return view


def make_matched_view(view: Path, evidence: Path, index: dict, shard: dict, revision: str, library_sha: str) -> Path:
    """Write the cohort root that ``collect_rust_transforms --evidence`` reads, for the shard's matched cases.

    Each case is the ``case`` entry of its own matched receipt with every comparator, never a same-named
    case of the method's comparison index. It links the folder of the planned archive under the entry's
    ID. The summary names the matrix's release and the library digest; the collector still checks both
    against the recorded runtime of every archive.
    """
    from benchmarks.cross_binding.pipeline_qualification import path_key

    method, scopes = shard["method"], set(shard["scopes"])
    target = view / "evidence" / path_key(method)
    target.mkdir(parents=True)
    entries = []
    for case in index[method]["cases"]:
        if case["id"] in scopes:
            entry = read_json(evidence / case["matchedReceipt"])["case"]
            (target / path_key(entry["id"])).symlink_to((evidence / case["native"]).parent.resolve())
            entries.append(entry)
    write_json(target / "comparison-index.json", {"method_id": method, "cases": entries})
    write_json(view / "summary.json", {
        "revision": revision, "environment": {"builds": {PORTABLE: {"library_sha256": library_sha}}},
        "methods": {method: {"cases": [entry["id"] for entry in entries]}}})
    return view


def runtime_digests(args, family: str) -> dict:
    """Fingerprint the selected runtime files, including binaries behind SDK entry points."""
    paths = {}
    if family != OCTAVE_SPECTRA:
        for name in ("native_library", "methods_sdk", "core_sdk", "octave", "rust_executable", "rust_dynamic_executable"):
            if value := getattr(args, name, None):
                paths[name] = Path(value)
        if args.methods_sdk:
            paths["methods_wasm"] = args.methods_sdk.with_name("n4m.wasm")
    if family == "cpu_transforms":
        paths.update({preset: args.build_root / preset / "cpp/src/libn4m.so"
                      for preset in ("dev-release", *CPU_BUILDS)})
    if family in {"r_predictions", "r_libraries", "r_mixomics_libraries", "r_rosa_library", "r_sgpls_library", "r_spectra"}:
        paths.update({str(path.relative_to(args.r_sdk_source)): path
                      for path in (args.r_sdk_source / "R").glob("*.R")})
        paths.update({name: args.r_sdk_source / name for name in ("DESCRIPTION", "NAMESPACE")})
        if executable := shutil.which(args.rscript):
            paths["rscript"] = Path(executable)
    for name in ("node", "python"):
        if executable := shutil.which(getattr(args, name)):
            paths[name] = Path(executable)
    if family == "octave_predictions":
        paths.update({str(path.relative_to(args.methods_octave)): path
                      for path in args.methods_octave.rglob("*") if path.suffix in {".m", ".mex"}})
    if family == OCTAVE_SPECTRA:
        # Typed replay uses the profile's SDK, not the SDK provided to the documentation stager.
        paths["octave_spectral_manifest"] = Path(args.octave_spectral_manifest)
        paths.update({f"profile_{key}": REPO / value
                      for key, value in _octave_profile(args)["environment"].items()})
    return {key: sha256_file(path) for key, path in paths.items() if path.is_file()}


def identity_of(plan: dict, shard: dict, argv: list[str], inputs: dict) -> dict:
    runner = REPO / (argv[argv.index("-m") + 1].replace(".", "/") + ".py") if "-m" in argv else None
    return {"plan_sha256": plan["plan_sha256"], "matrix_sha256": plan["matrix"]["sha256"],
            "evidence_index_sha256": plan["evidence"]["index_sha256"], "shard": shard["id"],
            "command_sha256": sha256_bytes(json.dumps(argv).encode()), "input_files": inputs,
            "runner_sha256": sha256_file(runner) if runner and runner.is_file() else None}


def named_sources(result: Path) -> dict[str, list[tuple[dict, str]]]:
    """Index comparisons whose new operand has a local result archive."""
    named = defaultdict(list)
    for path in sorted(result.rglob("comparison-index.json")):
        for case in json.loads(path.read_bytes()).get("cases", []):
            archived = {}
            for run in case.get("runs", []):
                if run.get("mode") != "in-n4a" or not run.get("archive"):
                    continue
                archive = (path.parent / run["archive"]).resolve()
                if archive.is_relative_to(result.resolve()) and archive.suffix == ".n4a" and archive.is_file():
                    archived[run["id"]] = run
            for comparison in case.get("comparisons", []):
                for side, peer in (("left", "right"), ("right", "left")):
                    digest = comparison.get(f"{side}_archive_sha256")
                    if digest and (run := archived.get(comparison.get(peer))):
                        named[digest].append((run, comparison["status"]))
    return named


def read_json(path: Path):
    return json.loads(path.read_bytes())


def summary_rows(summary: dict) -> list[dict]:
    rows = []
    for key, kind in (("failures", "failure"), ("execution_errors", "failure"),
                      ("refusals", "refusal"), ("rejected", "refusal"),
                      ("not_run", "refusal")):
        for row in summary.get(key) or []:
            if not isinstance(row, dict):
                continue
            detail = row.get("comparison") if isinstance(row.get("comparison"), dict) else {}
            reason = "; ".join(str(row[name]) for name in ("status", "reason", "error", "observed_refusal", "stage", "comparison_kind")
                               if row.get(name)) or (
                f"comparison {detail.get('status')} ({detail.get('comparison_kind')})" if detail else key)
            rows.append({"kind": kind, "case": row.get("case") or row.get("scenario") or row.get("id"),
                         "build": row.get("build"), "reason": reason[:300]})
    # The typed Octave cohort lists one outcome per case: measured, failed, refused by the owner controller,
    # or one of the runner's gap classes. Only a measured case may be answered by a sealed comparison.
    for row in summary.get("outcomes") or []:
        if row["status"] != "measured":
            rows.append({"kind": "failure" if row["status"] == "failed" else "refusal", "case": row["case"],
                         "build": None, "reason": (row.get("message") or row["status"])[:300]})
    return rows


def classify(jobs: list[dict], result: Path, rows: list[dict], error: str | None) -> dict:
    named = named_sources(result) if result.is_dir() else {}
    outcomes = {}
    for job in jobs:
        role = "variant" if job["kind"] == "compute" else job["kind"]
        observed = [(run, status) for digest in job["sources"] for run, status in named.get(digest, [])
                    if run["role"] == role]
        if job["kind"] == "compute":
            observed = [(run, status) for run, status in observed
                        if run["runtime"]["build_profile"] == job["route"]]
        own = [row for row in rows if row["case"] in (job["scope"], job["case_folder"])
               and row["build"] in (None, job["route"])]
        failures = [row for row in own if row["kind"] == "failure"]
        if failures:
            outcomes[job["id"]] = {"status": "fail", "reason": failures[0]["reason"]}
        elif observed and any(status != "pass" for _, status in observed):
            outcomes[job["id"]] = {"status": "fail", "reason": "a sealed comparison did not pass"}
        elif observed and error:
            outcomes[job["id"]] = {"status": "unaccounted", "reason": error}
        elif observed:
            outcomes[job["id"]] = {"status": "pass", "reason": None}
        elif own:
            outcomes[job["id"]] = {"status": "refused", "reason": own[0]["reason"]}
        else:
            outcomes[job["id"]] = {"status": "unaccounted",
                                   "reason": error or "the runner produced and reported nothing for this job"}
    return outcomes


def run_shard(plan: dict, shard: dict, jobs: list[dict], index: dict, evidence: Path, args, root: Path,
              inputs: dict) -> dict:
    family = FAMILIES[shard["family"]]
    folder = root / "shards" / shard["family"] / shard["method"]
    view, result = folder / "view", folder / "result"
    outcome_path = folder / "outcome.json"
    argv, extra = family.command(args, view, result, shard)
    expected = identity_of(plan, shard, argv, inputs)
    if outcome_path.is_file():
        recorded = read_json(outcome_path)
        intact = (recorded.get("identity") == expected and recorded.get("result_tree_sha256")
                  == (tree_sha256(result) if result.is_dir() else None))
        if intact and (recorded["status"] == "done" or not args.retry_failed):
            return {**recorded, "reused": True}
    if folder.exists():
        shutil.rmtree(folder)
    if shard["family"] in MATCHED_RUNNERS:
        make_matched_view(view, evidence, index, shard, plan["matrix"]["release_sha"], inputs["native_library"])
    else:
        make_view(view, evidence, index, shard)
    if family.prepare:
        extra = {**extra, **family.prepare(args, view, shard)}
    environment = {**os.environ, **extra}
    if "PYTHONPATH" in extra and os.environ.get("PYTHONPATH"):
        environment["PYTHONPATH"] = os.pathsep.join((extra["PYTHONPATH"], os.environ["PYTHONPATH"]))
    try:
        with (folder / "stdout.log").open("w") as out, (folder / "stderr.log").open("w") as err:
            process = subprocess.run([args.python, *argv], cwd=REPO, env=environment,
                                     timeout=args.timeout, stdout=out, stderr=err, check=False)
        status, code = ("done" if process.returncode == 0 else "failed"), process.returncode
    except subprocess.TimeoutExpired:
        status, code = "timeout", None
    summary_path = result / "summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    rows = summary_rows(summary)
    tail = (folder / "stderr.log").read_text(errors="replace").strip().splitlines()[-1:] or [""]
    error = None
    if status == "timeout":
        error = f"timeout after {args.timeout}s"
    elif status == "failed":
        error = tail[0][:300] or f"runner exited with status {code}"
    outcome = {"shard": shard["id"], "status": status, "returncode": code, "command": [args.python, *argv],
               "identity": expected, "result_tree_sha256": tree_sha256(result) if result.is_dir() else None,
               "paths": {"shard": str(folder), "result": str(result), "stdout": str(folder / "stdout.log"),
                         "stderr": str(folder / "stderr.log"), "summary": str(summary_path)},
               "rows": rows, "error": error, "jobs": classify(jobs, result, rows, error)}
    write_json(outcome_path, outcome)
    return {**outcome, "reused": False}


# --- campaign --------------------------------------------------------------------------------


def init_root(root: Path, plan: dict, args) -> None:
    campaign = root / "campaign.json"
    if campaign.is_file():
        if not args.resume and args.command != "plan":
            raise FileExistsError(f"{root} holds a campaign; pass --resume to continue it")
        recorded = read_json(campaign)
        for key, value in (("matrix", plan["matrix"]["sha256"]), ("index", plan["evidence"]["index_sha256"]),
                           ("plan", plan["plan_sha256"])):
            if recorded["identity"][key] != value:
                raise ValueError(f"{root}: recorded {key} identity differs from the current inputs")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty and holds no campaign")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "plan.json", plan)
    write_json(campaign, {"schema": SCHEMA, "identity": {"matrix": plan["matrix"]["sha256"],
               "index": plan["evidence"]["index_sha256"], "plan": plan["plan_sha256"]}})


def selected(plan: dict, args) -> list[dict]:
    chosen = []
    for shard in plan["shards"]:
        if args.family and shard["family"] not in args.family:
            continue
        if args.shard and shard["id"] not in args.shard:
            continue
        chosen.append(shard)
    return chosen


def run(plan: dict, index: dict, evidence: Path, args, root: Path) -> dict:
    by_shard = defaultdict(list)
    for job in plan["jobs"]:
        by_shard[f"{job['family']}/{job['method']}"].append(job)
    outcomes, inputs = {}, {}
    for shard in selected(plan, args):
        family = shard["family"]
        pending = plan["families"][family]["pending"]
        if pending:
            outcomes[shard["id"]] = {"shard": shard["id"], "status": "pending", "error": "; ".join(pending),
                                     "jobs": {job["id"]: {"status": "pending", "reason": "; ".join(pending)}
                                              for job in by_shard[shard["id"]]}, "rows": [], "paths": {}}
            continue
        if family not in inputs:
            inputs[family] = runtime_digests(args, family)
        outcomes[shard["id"]] = run_shard(
            plan, shard, by_shard[shard["id"]], index, evidence, args, root, inputs[family]
        )
        print(f"{shard['id']}: {outcomes[shard['id']]['status']}"
              f"{' (kept)' if outcomes[shard['id']].get('reused') else ''}", flush=True)
    return outcomes


def report(plan: dict, outcomes: dict, root: Path) -> dict:
    counts, groups = Counter(), defaultdict(lambda: {"count": 0, "jobs": [], "paths": set()})
    for shard_id, outcome in outcomes.items():
        for job_id, result in outcome["jobs"].items():
            counts[result["status"]] += 1
            if result["status"] != "pass":
                key = (shard_id.split("/", 1)[0], result["status"], result["reason"])
                group = groups[key]
                group["count"] += 1
                group["jobs"] = (group["jobs"] + [job_id])[:5]
                group["paths"] |= {value for name, value in outcome.get("paths", {}).items()
                                   if name in ("stderr", "summary")}
    planned = len(plan["jobs"])
    counts["not_selected"] = planned - sum(counts.values())
    data = {"schema": SCHEMA, "plan_sha256": plan["plan_sha256"], "planned_jobs": planned,
            "jobs": dict(sorted(counts.items())),
            "shards": {shard_id: {"status": outcome["status"], "error": outcome.get("error"),
                                  "outcome": str(Path(outcome["paths"]["shard"]) / "outcome.json")
                                  if outcome.get("paths") else None}
                       for shard_id, outcome in sorted(outcomes.items())},
            "groups": [{"family": family, "status": status, "reason": reason, "count": group["count"],
                        "example_jobs": group["jobs"], "paths": sorted(group["paths"])}
                       for (family, status, reason), group in sorted(groups.items())],
            "unanswered": [{key: group[key] for key in ("kind", "route", "reason", "scopes", "methods")}
                           for group in plan["unanswered"]]}
    write_json(root / "report.json", data)
    return data


# --- staging ---------------------------------------------------------------------------------


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def stage(plan: dict, outcomes: dict, evidence: Path, args, root: Path) -> dict:
    from scripts.sdk_release_matrix import NATIVE_BUILD_RECEIPTS

    stage_root = Path(args.stage_root) if args.stage_root else root / "stage"
    source = args.stage_preview.resolve(strict=True) if args.stage_preview else evidence
    for forbidden in (evidence, source, Path(plan["matrix"]["path"]).resolve(), root / "shards"):
        resolved = stage_root.resolve()
        if resolved == forbidden or forbidden in resolved.parents or resolved in forbidden.parents:
            raise ValueError(f"stage root {stage_root} overlaps the input {forbidden}")
    flags, withheld = defaultdict(list), []
    for shard_id, outcome in sorted(outcomes.items()):
        family = FAMILIES[shard_id.split("/", 1)[0]]
        states = {row["status"] for row in outcome["jobs"].values()}
        result = Path(outcome["paths"].get("result", ""))
        if outcome["status"] != "done" or "pass" not in states or states & {"fail", "unaccounted"}:
            withheld.append({"shard": shard_id, "reason": outcome.get("error") or f"job states {sorted(states)}"})
        elif tree_sha256(result) != outcome["result_tree_sha256"]:
            withheld.append({"shard": shard_id, "reason": "result tree differs from its recorded digest"})
        elif family.stage_flag is None:
            withheld.append({"shard": shard_id, "reason": "no verified stager path merges this family; "
                             "its results stay in the shard"})
        else:
            flags[family.stage_flag].append(str(result))
    result = {"withheld": withheld, "staged_roots": {flag: len(paths) for flag, paths in sorted(flags.items())}}
    if not flags:
        return {**result, "status": "pending", "reason": "no verified shard results to stage"}
    if args.core_sdk is None:
        return {**result, "status": "pending", "reason": "--core-sdk not supplied"}
    if source != evidence:
        measured = read_json(source / "index.json")
        for method, entry in read_json(evidence / "index.json").items():
            cases = {case["id"]: case for case in measured.get(method, {}).get("cases", [])}
            for case in entry["cases"]:
                original = cases.get(case["id"], {})
                for role in ("native", "reference"):
                    if path := case.get(role):
                        audited = (evidence / path).resolve(strict=True)
                        raw = (source / original.get(role, "")).resolve()
                        if (not audited.is_relative_to(evidence) or not raw.is_relative_to(source)
                                or not raw.is_file() or sha256_file(audited) != sha256_file(raw)):
                            raise ValueError(f"{method}/{case['id']}: staging preview has a different {role} archive")
    argv = _argv("stage_spectral_sdk_preview", ("--preview", source), ("--out", stage_root / "preview"),
                 ("--core-sdk", args.core_sdk), ("--node", args.node), ("--methods-sdk", args.methods_sdk),
                 ("--matched-report", stage_root / "matched-report.json"),
                 ("--refresh-hosts", "--matched-hosts" in flags))
    for flag, paths in sorted(flags.items()):
        for path in paths:
            argv += [flag, path]
    audit_paths = [args.composition] if args.composition else []
    if args.native_evidence:
        audit_paths += [args.native_evidence / name for name in ("catalog-execution-v1.json", *NATIVE_BUILD_RECEIPTS)]
    identity = {"plan": plan["plan_sha256"], "argv": sha256_bytes(json.dumps(argv).encode()),
                "source_tree": tree_sha256(source), "runtime": runtime_digests(args, "stage"),
                "audit": {str(path): sha256_file(path) for path in audit_paths if path.is_file()},
                "results": {shard: outcomes[shard]["result_tree_sha256"] for shard in sorted(outcomes)
                            if outcomes[shard].get("result_tree_sha256")}}
    marker = stage_root / "outcome.json"
    if marker.is_file():
        recorded = read_json(marker)
        preview = stage_root / "preview"
        if (recorded.get("status") == "staged" and not recorded.get("audit_returncode")
                and recorded.get("identity") == identity and preview.is_dir()
                and tree_sha256(preview) == recorded.get("staged_tree_sha256")):
            return {**result, **recorded, "reused": True}
    elif stage_root.exists():
        raise FileExistsError(f"{stage_root} exists and is not a staged campaign output")
    needed = int(directory_bytes(source) * 1.2)
    free = shutil.disk_usage(next(path for path in (stage_root, *stage_root.parents) if path.exists())).free
    if free < needed:
        return {**result, "status": "pending", "reason": f"the stager copies the preview: {needed} bytes needed, "
                f"{free} free"}
    if marker.is_file():
        shutil.rmtree(stage_root)
    write_json(marker, {"status": "running", "identity": identity})
    with (stage_root / "stdout.log").open("w") as out, (stage_root / "stderr.log").open("w") as err:
        process = subprocess.run([args.python, *argv], cwd=REPO, stdout=out, stderr=err, timeout=args.timeout, check=False)
    staged = {"status": "staged" if process.returncode == 0 else "failed", "returncode": process.returncode,
              "identity": identity, "command": [args.python, *argv], "stderr": str(stage_root / "stderr.log"),
              "preview": str(stage_root / "preview")}
    if process.returncode == 0:
        staged["staged_tree_sha256"] = tree_sha256(stage_root / "preview")
        if args.composition and args.native_evidence:
            with (stage_root / "audit.log").open("w") as log:
                staged["audit_returncode"] = subprocess.run(
                    [args.python, str(REPO / "scripts" / "sdk_release_matrix.py"), "--sdk",
                     str(stage_root / "preview"), "--composition", str(args.composition), "--native-evidence",
                     str(args.native_evidence), "--out", str(stage_root / "matrix.json")],
                    cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
            if (stage_root / "matrix.json").is_file():
                staged["gaps_after"] = read_json(stage_root / "matrix.json")["summary"]["gaps"]
    write_json(marker, staged)
    return {**result, **staged}


# --- command line ----------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("command", choices=("plan", "run", "stage"))
    cli.add_argument("--matrix", type=Path, required=True, help="sdk_release_matrix.py JSON")
    cli.add_argument("--evidence", type=Path, required=True, help="staged preview evidence root (holds index.json)")
    cli.add_argument("--out", type=Path, required=True, help="campaign root (never inside the evidence)")
    cli.add_argument("--resume", action="store_true", help="continue a campaign after verifying its identities")
    cli.add_argument("--retry-failed", action="store_true", help="redo intact shards whose runner failed")
    cli.add_argument("--family", action="append", choices=sorted(FAMILIES), help="restrict to a family")
    cli.add_argument("--shard", action="append", help="restrict to a shard id such as wasm_transforms/<method>")
    cli.add_argument("--timeout", type=int, default=3600, help="seconds allowed per runner")
    cli.add_argument("--python", default=sys.executable)
    cli.add_argument("--node", default="node")
    cli.add_argument("--rscript", default="Rscript")
    cli.add_argument("--revision", help="Methods revision of the archives (default: the matrix release SHA)")
    for option in PATH_OPTIONS:
        cli.add_argument(f"--{option.replace('_', '-')}", type=Path)
    for option in ("r_sdk_revision", "r_sdk_version", "dag_adapter_revision"):
        cli.add_argument(f"--{option.replace('_', '-')}")
    cli.add_argument("--allow-transient-training-rows", action="store_true")
    cli.add_argument("--positional-outputs", action="store_true",
                     help="also plan the Python SDK's positional outputs (component scores, wavelet coefficients, "
                     "filter-bank and positional features) on the spectra hosts, compared by one-based position")
    cli.add_argument("--stage-root", type=Path, help="separate root for the staged preview (default: <out>/stage)")
    cli.add_argument("--stage-preview", type=Path,
                     help="raw measured preview to extend when --evidence is the rendered site index")
    cli.add_argument("--composition", type=Path, help="comparison-predict.json for the post-stage audit")
    cli.add_argument("--native-evidence", type=Path, help="native receipts directory for the post-stage audit")
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    evidence, root = args.evidence.resolve(strict=True), args.out.resolve()
    for forbidden in (evidence, args.matrix.resolve(strict=True)):
        if root == forbidden or forbidden in root.parents or root in forbidden.parents:
            parser().error(f"--out {args.out} overlaps the input {forbidden}")
    matrix, index, identity = load_inputs(args.matrix.resolve(), evidence)
    args.revision = args.revision or matrix["release_sha"]
    plan = build_plan(matrix, index, evidence, identity, args)
    init_root(root, plan, args)
    print(dump(plan_summary(plan)), end="")
    if args.command == "plan":
        return 0
    outcomes = run(plan, index, evidence, args, root)
    summary = report(plan, outcomes, root)
    print(dump({"jobs": summary["jobs"], "groups": len(summary["groups"])}), end="")
    if args.command == "stage":
        staged = stage(plan, outcomes, evidence, args, root)
        write_json(root / "stage-report.json", staged)
        print(dump({key: staged.get(key) for key in ("status", "reason", "staged_roots", "gaps_after")}), end="")
        return 0 if staged["status"] in {"staged", "pending"} and not staged.get("audit_returncode") else 1
    return 0 if not any(group["status"] in {"fail", "unaccounted"} for group in summary["groups"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
