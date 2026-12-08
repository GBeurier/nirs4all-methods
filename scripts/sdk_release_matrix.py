#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Audit the SDK pipeline release matrix against the native qualification record.

Each qualifying case in the SDK index is a declared test scope: one method, one
operation, one dataset. Every scope must hold an archive-backed SDK pipeline
for each required route: the paired external reference, the method's portable
baseline build, each binding route, each applicable accelerated CPU build and
each comparable third-party package. A route is covered only by a sealed `.n4a`
archive whose run records an SDK engine, on the primary's dataset, with an
accepted comparison. Unmeasured routes stay missing, and the audit never
matches evidence by display labels or scenario names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from benchmarks.cross_binding import sdk_recipes
from benchmarks.cross_binding.build_conformance import FIELD as CONFORMANCE
from benchmarks.cross_binding.build_conformance import (
    build_row,
    rows_agree,
    typed,
    well_formed,
)
from benchmarks.cross_binding.diagnostics_live_evidence import FANOVA, MIXED
from benchmarks.cross_binding.method_operations import (
    OPERATIONS,
    describe,
    excused,
    proven_operation,
)
from benchmarks.cross_binding.pipeline_qualification import (
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
)
from benchmarks.cross_binding.r_external_transform_evidence import scope_refusal
from benchmarks.cross_binding.scope_identity import Side, partition
from benchmarks.cross_binding.sdk_cpu_build_evidence import typed_row
from benchmarks.parity_timing.reference_identity import (
    internal_prediction_control,
    pls_cox_numpy_control,
)

SCHEMA = "nirs4all-methods.sdk-release-matrix.v1"
MATRIX_RECEIPT = "sdk-release-matrix-v1.json"
PORTABLE = "dev-release"
BINDING_ROUTES = ("python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
HOST_ROUTES = {"python": "python", "r": "r", "javascript": "js_wasm", "octave": "octave"}
BINDING_LANGUAGES = {route: language for language, route in HOST_ROUTES.items()} | {
    "rust_linked": "rust", "rust_dynamic": "rust",
}
RUST_LINKAGE = {"rust_linked": "linked", "rust_dynamic": "dynamic"}
# A sealed Core Rust sample-augmentation run records its Methods library linkage as `methods_runtime_linkage`, not as the
# matched-route field `methods_binding_linkage`; these are the run records that carry it (the single-parent augmentation wire
# and the supervised-mixture wire that the Core JS/WASM and Core Rust hosts share). A Core Rust SDK fold run (the Methods
# splitter inside the DAG-ML holdout or CV pipeline) names it the same way on its runtime and attestation, and on the one
# recipe step that calls the Methods library.
RUST_AUGMENTATION_RUN = frozenset({"nirs4all-core.rust-sample-augmentation-qualification.run",
                                   "nirs4all-core.sample-mixture-qualification.run"})
RUST_FOLD_RUN = frozenset({"nirs4all-core.sdk-fold-qualification.run"})
# A sealed Octave DAG-ML augmentation run names its engine `dag_ml_version` and `dag_source_commit`, not `dag_version`; the
# single-parent augmentation wire and the supervised-mixture wire both do.
OCTAVE_AUGMENTATION_RUN = frozenset({"dag-ml.octave-sample-augmentation-qualification.run",
                                     "dag-ml.octave-supervised-mixture-qualification.run"})
CAPABILITY_BUILDS = {
    (False, False, False): PORTABLE,
    (True, False, False): "blas-on",
    (False, True, False): "omp-on",
    (True, True, False): "blas-omp",
    (False, False, True): "cuda-on",
}
CONTROL_BASES = {
    "standalone-owner-conformance": "standalone_owner_conformance",
    "analytical-witness": "analytical_witness",
}
NATIVE_WITNESS_STATUSES = {"Executed witness"}
# In-repository NumPy ports of a published algorithm (``benchmarks/parity_timing/registry.py``). The project wrote the
# port and the C++ it is compared with; the port is no installable package and its version is a literal of the
# registry class, so a matching result is not independent evidence and a missing one is not an owed third party.
# A port stays in the composition as an analytical control with its provenance (``private_ports``); it is neither an
# obligation nor a covered third party. Add a package here only after checking that it is defined in this repository.
PRIVATE_PORTS = {
    "python:iriv_numpy_port": "registry NumPy port of libPLS iriv.m (Yun 2014); libPLS iriv stays the independent counterpart",
    "python:scars_numpy_port": "registry NumPy port of Stability CARS (Zheng 2014); no independent implementation is declared",
    "python:chun_keles_splsda": "registry NumPy port of sparse SIMPLS on dummy-coded labels with class argmax "
                                "(Chun and Keles 2010); R spls stays the independent counterpart",
    "python:chun_keles_spls": "registry NumPy port of R spls::spls with SIMPLS; the stock R package is measured separately",
    "python:sgpls_numpy_port": "registry NumPy port of sgPLS::gPLS (Liquet 2016); the R package is measured separately",
    "python:stone-brooks-1990-py": "registry NumPy implementation of the Stone and Brooks (1990) equations; "
                                  "R JICO::continuum is the stock library comparison",
}
PLS_COX_PORT = "python:pls_cox_numpy_control"
PLS_COX_PORT_DESCRIPTION = (
    "Registry NumPy implementation for inspecting calibration risks. It does not predict on held-out rows. "
    "The independent reference is the stock R pls and survival chain."
)
PYTHON_IMPORT_PACKAGES = {"sklearn": "scikit-learn", "pywt": "pywavelets"}
ROLE_CPU_RECEIPT = "role-cpu-builds-evidence-v1.json"
NATIVE_BUILD_RECEIPTS = (
    "spectral-cpu-variants-evidence-v1.json",
    "native-variant-registry-diagnostics-v1.json",
    "compute-variants-evidence-v1.json",
    "compute-variants-cuda-evidence-v1.json",
    "diagnostics-live-evidence-v1.json",
    ROLE_CPU_RECEIPT,
)
CUDA = "cuda-on"
ACCELERATED = {"blas-on", "omp-on", "blas-omp", CUDA}
# A native receipt names the operation it ran; an SDK scope names its own. A witnessed CUDA run
# establishes applicability only for the SDK scopes of the operation it exercised.
CUDA_SCOPE_OPERATIONS = {"fit_predict": "prediction"}
ARCHIVE_PATH = re.compile(r"[a-zA-Z0-9_./-]+")
POLICY = {
    "scopes": "Each qualifying case in the SDK index is a declared SDK scope. Every catalog "
              "method needs at least one, and every declared scope must cover all required routes.",
    "analysis_scopes": "Scopes of one method whose sealed archives prove one analysis share one set of "
                       "route obligations: the same exact dataset bytes and held-out identity, owner "
                       "recipe and Methods library, external reference callable, version and role, and "
                       "outputs that agree under the scope's tolerance. A suffix, an identifier or a "
                       "shared dataset alone never qualifies, and an unproven or ambiguous pair stays "
                       "separate. Every measured scope and archive is kept. A route that no member "
                       "covers is one gap; a member's failed or rejected cell keeps the gap open "
                       "whatever its siblings cover.",
    "coverage": "A route is covered for a scope only by an archive whose run.json records "
                "mode in-n4a and an SDK engine, whose manifest-verified dataset.json digest "
                "equals the primary archive's, and whose declared comparison passed or carries "
                "a reviewed limit.",
    "reference": "Standalone-owner conformance, analytical witnesses, standalone engines and "
                 "independent scientific references are controls, not paired SDK external "
                 "references. Original methods have no external reference obligation.",
    "canonical_reference": "The catalog and SDK index identify the same language, implementation and "
                           "version. Each mode needs measured evidence for that reference.",
    "bindings": "A binding can agree with the independent reference or the portable Methods pipeline "
                "on the same inputs. Standalone binding checks are reported separately from SDK coverage.",
    "builds": "Build identities come from libn4m SHA-256 digests in published native receipts. "
              "A recorded profile that disagrees is an error; an unknown digest is unidentified. "
              "The portable baseline is dev-release unless every unaccelerated native "
              "measurement of the method used one other build, such as analysis-all for "
              "optional backends. Each identified accelerated CPU build is required for methods it ships. "
              "The standard accelerated presets omit the fANOVA and mixed-effects backends. "
              "For those analyses, require an accelerated build when native evidence records it. The CUDA "
              "build is identified by its own untimed native receipt but is required only for a "
              "method and operation whose receipt cell holds an observed cuBLAS or cuSOLVER "
              "call. Any other scope keeps its CUDA conformance as assessed and reports "
              "applicability_unproven, which neither requires nor excludes CUDA.",
    "build_conformance": "A build is covered by a displayed variant row or by a build conformance "
                         "record of the same scope. A record names the build archive and the "
                         "portable archive of the scope by SHA-256. The audit recomputes its "
                         "comparison from both archives' digest-verified outputs (predictions, "
                         "or the typed comparison of a fold, selection, retention or diagnostic "
                         "scope), and the inputs, recipe, owner revision and build identity "
                         "must match. The "
                         "record proves numerical agreement only; it makes no claim that the "
                         "build's backend was dispatched. A failed or unreplayable record is not "
                         "coverage and an absent archive stays missing.",
    "third_parties": "Third-party obligations come from the native composition's comparators, "
                     "keyed by package: the R package of `pkg::fn`, the Python import root of a "
                     "dotted symbol, or a single package name. Descriptions and composite "
                     "comparators are listed as unidentified and are not required.",
    "operations": "A public Method id can group separate C ABI operations. `selection.interval` holds the "
                  "`interval_generator` transform (`n4m_feature_selection_interval_generator_*`, "
                  "`n4m.roles.IntervalGenerator`: ordered interval slicing, no response, no scoring, independent "
                  "reference NumPy concatenation) and the `interval_select` selector "
                  "(`n4m_feature_selection_interval_select`: cross-validated PLS window scan against the response). "
                  "`mdatools::ipls` and `pls::simpls.fit` are cross-validated interval selectors and support "
                  "`interval_select` only. Preflight's centered NumPy SVD supports its two PCA operations. "
                  "Its other procedures each have their own mathematical comparisons. "
                  "SciPy's trapezoidal integration covers the trapezoidal area mode. The signed and absolute sums "
                  "have their own NumPy calculations. "
                  "A scope's operation is proven by its primary archive alone: a live SDK "
                  "pipeline run of the Methods binding whose digest-verified recipe holds the operation's exact "
                  "pipeline step, under the operation's own comparison protocol. A declared comparator that does not "
                  "support the proven operation is `missing_not_applicable` on that scope: no archive is owed and "
                  "none is credited, an archive that exists keeps its raw status, and no gap is raised. A scope whose "
                  "operation is not proven, a comparator the declaration does not name and an operation the "
                  "comparator supports stay required. The declaration is published as `operation_boundaries`.",
    "sdk_recipes": "A method declared in `benchmarks/cross_binding/sdk_recipes.py` is an SDK recipe when the composition "
                   "publishes that declaration and the catalog still declares no C ABI operation for it. It owes no "
                   "canonical C++ reference, because it names no single native operation. It owes instead, for each "
                   "declared scope, a qualifying SDK archive whose recorded recipe step, outputs and partitions are the "
                   "declared role, and its own control on the same dataset. Every other route the matrix lists for the "
                   "method stays required and missing until an archive measures it. Routes that existing profiles state "
                   "are published as declarations and credit nothing. Running the owner fits directly in C++ is "
                   "constituent evidence and credits no scope. Any other method, an unpublished or altered declaration "
                   "and a catalog that gained an ABI symbol keep the native canonical obligation.",
    "native_scopes": "Native scenario identifiers equal to SDK scope identifiers are reported as "
                     "a diagnostic only. Equal names do not prove an equivalent design, and "
                     "differently named designs can be equivalent.",
    "unavailability": "Absent evidence is missing. The audited evidence holds no versioned owner "
                      "refusal or capability proof that a route is unsupported, so none is applied.",
    "exploratory": "Informational or exploratory SDK cases neither cover nor create obligations.",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _language(value: str | None) -> str:
    name = (value or "").strip().lower()
    return {"js-wasm": "javascript", "js/wasm": "javascript", "gnu octave": "octave"}.get(name, name)


def _capability_build(value) -> str | None:
    if isinstance(value, dict):
        if value.get("schema_version") != 1:
            return None
        key = tuple(value.get(name) is True for name in ("blas", "openmp", "cuda"))
    elif isinstance(value, str) and "n4m-build-capabilities-v1" in value:
        fields = dict(part.split("=", 1) for part in value.strip().split(";")[1:] if "=" in part)
        key = tuple(fields.get(name) == "1" for name in ("blas", "openmp", "cuda"))
    else:
        return None
    return CAPABILITY_BUILDS.get(key)


def _canonical_ids(cell: dict) -> list[str]:
    return cell.get("catalog_ids") or [cell.get("catalog_id") or cell["method"]]


def _find(directory: Path, name: str) -> Path | None:
    for candidate in (directory / name, directory / "cpu-roles-verified" / name):
        if candidate.is_file():
            return candidate
    return None


def native_builds(directory: Path | None) -> tuple[dict, dict, list[str], dict]:
    """Map libn4m digests to named builds, then attribute native measurements by digest.

    The fourth result holds, per catalog method, the CUDA profiles a native receipt witnessed:
    a passing cell whose operand is the identified CUDA build and carries an observed
    cuBLAS or cuSOLVER call from a provider fingerprint.
    """
    identities: dict[str, dict] = {}
    errors: list[str] = []
    receipts = {}
    for name in NATIVE_BUILD_RECEIPTS if directory else ():
        if path := _find(directory, name):
            receipts[name] = json.loads(path.read_bytes())

    def identify(sha, build, capabilities, source):
        if not (isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha) and build):
            return
        # Capability stamps describe the BLAS/OpenMP/CUDA axis of the named CPU presets only.
        if capabilities and build in CAPABILITY_BUILDS.values() and _capability_build(capabilities) != build:
            errors.append(f"{source}: build {build} records capabilities of {_capability_build(capabilities)}")
        record = identities.setdefault(sha, {"build": build, "sources": []})
        if record["build"] != build:
            errors.append(f"{source}: libn4m {sha} is recorded as {record['build']} and {build}")
        if source not in record["sources"]:
            record["sources"].append(source)

    def operands(data):
        for cell in data.get("cells", ()):
            for key, operand in (cell.get("operands") or {}).items():
                if isinstance(operand, dict) and operand.get("status") in {"measured", "pass"}:
                    versions = operand.get("versions") or {}
                    sha = (operand.get("library_sha256") or operand.get("native_library_sha256")
                           or versions.get("native_library_sha256"))
                    yield cell, key, operand, sha, operand.get("build_capabilities") or versions.get("build")

    role_fixture_builds = {}
    for name, data in receipts.items():
        for build, fixture in (data.get("fixtures") or {}).items():
            sha = fixture["library_sha256"]
            capabilities = fixture.get("capabilities")
            # The role fixture labels the compute axis. Diagnostics can additionally
            # identify the same unaccelerated binary as the optional analysis build.
            if (name == ROLE_CPU_RECEIPT and build == "dev-release" and _capability_build(capabilities) == build
                    and identities.get(sha, {}).get("build") == "analysis-all"):
                role_fixture_builds[build] = "analysis-all"
                build = "analysis-all"
            identify(sha, build, capabilities, name)
        for build, sha in (data.get("builds") or {}).items():
            identify(sha, build, None, name)
        for build, row in (data.get("native_builds") or {}).items():
            identify(row["library"]["sha256"], build, None, name)
        for _, key, operand, sha, capabilities in operands(data):
            build = operand.get("build_preset") or (key.split("@")[0] if "@" in key else None)
            if build is None and capabilities and operand.get("language") == "C++":
                build = _capability_build(capabilities)
            identify(sha, build, capabilities, name)

    measured: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    witnessed: dict[str, list[dict]] = defaultdict(list)
    for name, data in receipts.items():
        for method, builds in (data.get("methods") or {}).items():
            for build, row in builds.items():
                if row.get("status") == "pass":
                    measured_build = role_fixture_builds.get(build, build) if name == ROLE_CPU_RECEIPT else build
                    measured[method][measured_build].add(name)
        for cell, _, operand, sha, _ in operands(data):
            if sha in identities:
                build = identities[sha]["build"]
                for method in _canonical_ids(cell):
                    measured[method][build].add(name)
                witness = operand.get("kernel_witness") or {}
                if (build == CUDA and cell.get("status") == "pass" and isinstance(cell.get("operation"), str)
                        and witness.get("status") == "observed"
                        and str(witness.get("symbol", "")).startswith(("cublas", "cusolver"))
                        and re.fullmatch(r"[a-f0-9]{64}", str(witness.get("provider_sha256")))):
                    for method in _canonical_ids(cell):
                        witnessed[method].append({
                            "operation": cell["operation"], "scenario": (cell.get("scenario") or {}).get("id"),
                            "symbol": witness["symbol"], "provider_sha256": witness["provider_sha256"],
                            "source": name})
    return identities, {method: dict(builds) for method, builds in measured.items()}, errors, dict(witnessed)


def baseline_build(measured: dict) -> str:
    """Use a non-portable baseline only when every unaccelerated native measurement used it."""
    plain = set(measured) - ACCELERATED
    return plain.pop() if len(plain) == 1 and PORTABLE not in plain else PORTABLE


def package_id(name: str, language: str | None) -> str | None:
    """Return `ecosystem:package` for a package name or qualified symbol, else None.

    R symbols `pkg::fn` name their package. Python names are distributions or
    dotted import paths; the import root identifies the package. Descriptions
    and composite comparators (spaces, `+`) have no single package identity.
    """
    name = name.strip()
    ecosystem = _language(language)
    if "::" in name:
        ecosystem, name = "r", name.split("::", 1)[0]
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name) or not ecosystem:
        return None
    if ecosystem == "python":
        root = name.split(".", 1)[0].lower()
        return f"python:{PYTHON_IMPORT_PACKAGES.get(root, root)}"
    return f"{ecosystem}:{name}"


def _third_party(row: dict, method: str) -> tuple[str, dict] | None:
    name = (row.get("name") or "").strip()
    if not name or row.get("status") in NATIVE_WITNESS_STATUSES:
        return None
    identity = package_id(name, row.get("language"))
    if identity in PRIVATE_PORTS or pls_cox_numpy_control(method, row) or internal_prediction_control(method, row):
        return None
    return identity or f"unidentified:{_language(row.get('language'))}:{name}", {
        "name": name, "language": row.get("language"), "identified": identity is not None,
        "versions": [row["version"]] if row.get("version") else [],
    }


def _library_call(row: dict) -> str | None:
    """Keep distinct library callables separate within an otherwise identical fixture."""
    if row.get("composition"):
        return json.dumps(row["composition"], sort_keys=True, separators=(",", ":"))
    symbol = row.get("displaySymbol") or row.get("symbol") or ""
    # Configurations are identified by the sealed fixture. Use the callable
    # when the display label includes a parenthesized description.
    symbol = symbol.split("(", 1)[0].strip()
    return symbol if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*(?:::?[A-Za-z_][A-Za-z0-9_.-]*)?", symbol) else None


def native_obligations(composition: dict, catalog: dict, measured_builds: dict, compute: list[str],
                       cuda: tuple[bool, dict] = (False, {})) -> dict:
    """Collect the routes declared natively for each catalog method.

    ``compute`` lists the accelerated CPU builds of the standard distribution. ``cuda`` says whether the CUDA
    build is identified and which profiles each method's native receipts witnessed.
    """
    cuda_identified, witnessed = cuda
    by_method = {method["id"]: method for method in composition["methods"]}
    obligations = {}
    for method_id in sorted(set(catalog) | set(by_method)):
        report = catalog.get(method_id, {})
        routes = sorted({check["route"] for check in report.get("binding_checks", ())
                         if check.get("verified") and check.get("status") in {"pass", "baseline"}})
        parties: dict[str, dict] = {}
        ports: dict[str, dict] = {}
        scopes = {}
        for scenario in by_method.get(method_id, {}).get("scenarios", ()):
            if scenario.get("executed") is False:
                continue
            scopes[scenario["id"]] = scenario.get("status")
            for row in [scenario.get("reference") or {}, *scenario.get("libraries", ())]:
                port = package_id((row.get("name") or "").strip(), row.get("language"))
                description = PRIVATE_PORTS.get(port)
                if pls_cox_numpy_control(method_id, row):
                    port, description = PLS_COX_PORT, PLS_COX_PORT_DESCRIPTION
                if description:
                    entry = ports.setdefault(port, {"description": description, "native_scopes": 0})
                    entry["native_scopes"] += 1
                    continue
                found = _third_party(row, method_id)
                if found is None:
                    continue
                key, value = found
                entry = parties.setdefault(key, {**value, "versions": [], "native_scopes": 0})
                entry["versions"] = sorted(set(entry["versions"]) | set(value["versions"]))
                entry["native_scopes"] += 1
        builds = measured_builds.get(method_id, {})
        baseline = baseline_build(builds)
        # Standard BLAS and OpenMP presets omit the two optional analysis backends.
        available_compute = [build for build in compute if build != baseline]
        if method_id in {FANOVA, MIXED} and baseline == "analysis-all":
            available_compute = [build for build in available_compute if build in builds]
        obligations[method_id] = {
            "in_catalog": method_id in catalog,
            "in_composition": method_id in by_method,
            "validation_category": (report.get("validation") or {}).get("category"),
            "reference_required": (report.get("validation") or {}).get("category") != "original",
            "binding_routes": list(BINDING_ROUTES),
            "natively_verified_binding_routes": routes,
            "native_missing_bindings": report.get("missing_bindings", []),
            "baseline_build": baseline,
            "native_measured_builds": {build: sorted(sources) for build, sources in sorted(builds.items())},
            "compute_builds": available_compute,
            "cuda_applicability": {
                "identified": cuda_identified,
                "status": "established" if witnessed.get(method_id) else "unproven",
                "profiles": witnessed.get(method_id, []),
            },
            "third_parties": {key: value for key, value in sorted(parties.items()) if value["identified"]},
            "unidentified_third_parties": {key: value for key, value in sorted(parties.items())
                                           if not value["identified"]},
            "private_ports": dict(sorted(ports.items())),
            "native_scopes": sorted(scopes),
            "native_scope_status": scopes,
        }
    return obligations


class Archives:
    """Read each referenced archive once and verify its Core manifest digests."""

    def __init__(self, root: Path, identities: dict, wasm_sha256: str | None):
        self.root = root.resolve()
        self.identities = identities
        self.wasm_sha256 = wasm_sha256
        self.records: dict[str, dict] = {}
        self.errors: list[str] = []
        self._members: dict[str, dict[str, str]] = {}
        # Only a Method id that groups several operations needs its recipe to prove which one a scope ran.
        self._recipes: dict[str, dict] = {}

    def evidence(self, value: str) -> dict | None:
        """Return run, recipe and result of an archive read earlier, re-checked against its manifest."""
        record = self.records.get(value)
        if record is None:
            return None
        return {"datasetSha256": record["dataset_member_sha256"], "sha256": record["sha256"],
                **self.verified_members(value, "run", "recipe", "result")}

    def verified_members(self, value: str, *names: str) -> dict:
        """Reopen the requested JSON members of an already checked archive."""
        members, found = self._members[value], {}
        with ZipFile(self.root / PurePosixPath(value)) as archive:
            for name in names:
                data = archive.read(f"{name}.json")
                if _sha256(data) != members[f"{name}.json"]:
                    raise ValueError(f"{value}: member {name}.json differs from its manifest digest")
                found[name] = json.loads(data)
        return found

    def sealed(self, value: str | None, method: str) -> dict | None:
        """Read an archive when needed and return its re-verified run, recipe and result, or None."""
        if not value or self.read(value, method) is None:
            return None
        try:
            return self.evidence(value)
        except (BadZipFile, KeyError, OSError, ValueError):
            return None

    def recipe(self, value: str) -> dict | None:
        """The digest-verified recipe of an archive read earlier, kept only for a Method id with several operations."""
        return self._recipes.get(value)

    def read(self, value: str, method: str) -> dict | None:
        if value in self.records:
            return self.records[value]
        path = PurePosixPath(value)
        resolved = (self.root / path).resolve()
        if (not ARCHIVE_PATH.fullmatch(value) or path.is_absolute() or ".." in path.parts
                or path.suffix != ".n4a" or not resolved.is_relative_to(self.root) or not resolved.is_file()):
            self.errors.append(f"{method}: missing or invalid SDK archive {value}")
            self.records[value] = None
            return None
        payload = resolved.read_bytes()
        try:
            with ZipFile(BytesIO(payload)) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                members = {item["path"]: item["sha256"] for item in manifest["members"]}
                for member, digest in members.items():
                    if _sha256(archive.read(member)) != digest:
                        self.errors.append(f"{value}: member {member} differs from its manifest digest")
                run = json.loads(archive.read("run.json"))
                recipe = json.loads(archive.read("recipe.json"))
        except (BadZipFile, KeyError, ValueError) as error:
            self.errors.append(f"{value}: unreadable archive ({error})")
            self.records[value] = None
            return None
        if run.get("method") != method:
            self.errors.append(f"{value}: archive records method {run.get('method')}, indexed under {method}")
        runtime = _engine_runtime(manifest, run.get("runtime") or {})
        record = {
            "path": value,
            "method": run.get("method"),
            "sha256": _sha256(payload),
            "container_id": manifest.get("container_id"),
            "scenario": run.get("scenario"),
            "role": run.get("role"),
            "mode": run.get("mode"),
            "language": recipe.get("language"),
            "methods_binding_linkage": _binding_linkage(manifest, runtime, recipe),
            "execution": self._execution({**run, "runtime": runtime}),
            "engine": self._engine(runtime),
            "cpp_pipeline_reference": is_cpp_pipeline_reference(recipe, run),
            "cpp_pipeline_method": is_cpp_pipeline_method(recipe, run),
            "source_archive_sha256": runtime.get("source_archive_sha256"),
            "dataset_member_sha256": members.get("dataset.json"),
            "declared_dataset_sha256": runtime.get("dataset_sha256"),
            "build": self._build(value, runtime),
        }
        self.records[value] = record
        self._members[value] = members
        if method in OPERATIONS:
            self._recipes[value] = recipe
        return record

    @staticmethod
    def _execution(run: dict) -> str:
        runtime = run.get("runtime") or {}
        if run.get("mode") != "in-n4a":
            return "archive_only"
        # The basis names the comparator of a case; the Methods run beside it can still be an SDK run.
        if runtime.get("evidence_basis") in CONTROL_BASES and run.get("role") in {"reference", "third_party"}:
            return CONTROL_BASES[runtime["evidence_basis"]]
        if runtime.get("sdk") == "Independent scientific reference":
            return "independent_scientific_reference"
        if runtime.get("engine") == "standalone":
            return "standalone_engine"
        # A DAG-ML host run records the DAG-ML CLI that executed its FIT_CV, REFIT and PREDICT graph.
        if runtime.get("sdk") or runtime.get("execution_api") or runtime.get("dag_version") or runtime.get("dag_cli_version"):
            return "sdk_pipeline"
        return "unrecorded_engine"

    @staticmethod
    def _engine(runtime: dict) -> dict:
        keys = ("sdk", "sdk_version", "engine", "entrypoint", "execution_api", "core_version",
                "core_revision", "dag_version", "dag_git_commit", "dag_cli_version", "dag_source_commit",
                "sdk_git_commit", "sdk_revision")
        return {key: runtime[key] for key in keys if runtime.get(key) is not None}

    def _build(self, value: str, runtime: dict) -> dict:
        sha = (runtime.get("native_library_sha256") or runtime.get("methods_library_sha256")
               or runtime.get("native_sha256"))
        recorded = runtime.get("build_profile")
        accelerators = _capability_build(runtime.get("build_capabilities") or runtime.get("build_info")
                                         or runtime.get("methods_build_info"))
        if sha:
            identity = self.identities.get(sha)
            computed = identity["build"] if identity else None
            if computed and recorded and computed != recorded:
                self.errors.append(f"{value}: records build {recorded} but loaded the {computed} libn4m")
            if computed in CAPABILITY_BUILDS.values() and accelerators and computed != accelerators:
                self.errors.append(f"{value}: loaded {computed} libn4m with {accelerators} capabilities")
            return {"library_sha256": sha, "computed": computed, "recorded": recorded,
                    "accelerator_profile": accelerators,
                    "basis": "native build receipt" if computed else "unidentified libn4m fingerprint"}
        if wasm := runtime.get("methodsWasmSha256"):
            packaged = wasm == self.wasm_sha256
            return {"wasm_sha256": wasm, "computed": "wasm" if packaged else None, "recorded": recorded,
                    "basis": "packaged Methods WASM runtime" if packaged else "unidentified Methods WASM"}
        return {"computed": None, "recorded": recorded, "basis": "no Methods library fingerprint"}


def _sealed_run(manifest: dict, content_types: frozenset[str]) -> bool:
    """Whether the archive's run record is sealed under one of the given content types."""
    return any(item.get("kind") == "run" and (item.get("content_type") or {}).get("id") in content_types
               for item in manifest.get("artifacts") or ())


def _engine_runtime(manifest: dict, runtime: dict) -> dict:
    """The runtime with the DAG-ML engine of a sealed Octave augmentation run under the keys the matrix reads.

    Added only when that run record is sealed under the Octave augmentation wire and names the DAG-ML version and a clean,
    exact source commit; any other archive keeps the engine fields it recorded.
    """
    version, commit = runtime.get("dag_ml_version"), runtime.get("dag_source_commit")
    if (_sealed_run(manifest, OCTAVE_AUGMENTATION_RUN) and isinstance(version, str) and version
            and isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) and runtime.get("dag_source_dirty") is False):
        return {**runtime, "dag_version": runtime.get("dag_version", version),
                "dag_git_commit": runtime.get("dag_git_commit", commit)}
    return runtime


def _binding_linkage(manifest: dict, runtime: dict, recipe: dict) -> str | None:
    """The Methods library linkage an archive declares for its binding route.

    Matched route archives record it as `methods_binding_linkage`. A Core Rust sample-augmentation or SDK fold run records
    it as `methods_runtime_linkage`; it counts only when that run record is the sealed Rust wire's and the runtime, the
    recipe (on itself, or for a fold run on its one Methods step) and the library attestation all name the same mode.
    Anything else keeps the field it recorded (or none).
    """
    if (declared := runtime.get("methods_binding_linkage")) is not None:
        return declared
    mode = runtime.get("methods_runtime_linkage")
    attestation = runtime.get("attestation")
    recipe_mode = recipe.get("methods_runtime_linkage")
    if recipe_mode is None and _sealed_run(manifest, RUST_FOLD_RUN):
        steps = [step["methods_runtime_linkage"] for step in recipe.get("pipeline") or ()
                 if isinstance(step, dict) and "methods_runtime_linkage" in step]
        recipe_mode = steps[0] if len(steps) == 1 else None
    if (_sealed_run(manifest, RUST_AUGMENTATION_RUN | RUST_FOLD_RUN) and mode in RUST_LINKAGE.values()
            and recipe_mode == mode and isinstance(attestation, dict) and attestation.get("linkage") == mode):
        return mode
    return None


def _accepted(verdict: str | None, reviewed: bool) -> bool:
    return verdict == "pass" or (verdict == "fail" and reviewed)


def _cell(archive: dict | None, verdict: str | None, reviewed: bool, dataset: str | None, **extra) -> dict:
    cell = {"archive": archive["path"] if archive else None, "verdict": verdict, **extra}
    if archive is None:
        cell["status"] = "missing"
    elif archive["execution"] != "sdk_pipeline":
        cell["status"] = archive["execution"]
    elif archive["dataset_member_sha256"] != dataset:
        cell["status"] = "dataset_mismatch"
    elif not _accepted(verdict, reviewed):
        cell["status"] = "comparison_not_accepted"
    else:
        cell["status"] = "covered"
    return cell


def _build_conformance(method: str, case: dict, primary: dict | None, dataset: str | None,
                       archives: Archives, baseline: str) -> tuple[dict, list]:
    """Cells for a case's build conformance records, each replayed from digest-verified archives.

    A record covers its build only when both archives read intact, match the
    recorded digests, hold the same scope and are identified by native receipts
    as the recorded build, and the comparison recomputed from their outputs
    equals the record: predictions for a prediction scope, the typed comparison
    for a fold, selection, retention or diagnostic scope. Dispatch is not
    consulted: a build can conform without it.

    A typed record may also name the method's baseline build, the portable
    operand of a scope whose primary archive ran on an accelerated build. The
    primary archive is then identified as that accelerated build, and the cell
    it fills stands for the scope's baseline.
    """
    claims, cells, unmapped = case.get(CONFORMANCE), {}, []
    if claims is None:
        return cells, unmapped
    where = f"{method}/{case['id']}"
    if not isinstance(claims, list):
        archives.errors.append(f"{where}: build conformance records are not a list")
        return cells, unmapped
    for claim in claims:
        if (not well_formed(claim) or claim["build"] in cells
                or not (claim["build"] in ACCELERATED or (claim["build"] == baseline and typed(claim)))):
            archives.errors.append(f"{where}: invalid or duplicate build conformance record")
            continue
        build, archive = claim["build"], archives.read(claim["archive"], method)
        problems, verdict = [], None
        if archive is not None:
            computed = archive["build"]["computed"]
            if primary is None or primary["sha256"] != claim["sourceArchiveSha256"]:
                problems.append("it does not name the scope's primary archive")
            if build == baseline and (primary is None or primary["build"]["computed"] not in ACCELERATED):
                problems.append("the baseline build is recorded for a primary archive that is not an accelerated build")
            if archive["sha256"] != claim["archiveSha256"]:
                problems.append("the build archive differs from its recorded digest")
            if computed is not None and computed != build:
                problems.append(f"the archive was run on {computed}")
            if not problems and computed is not None:
                try:
                    candidate, portable = archives.evidence(claim["archive"]), archives.evidence(case["native"])
                    row = (typed_row(build, claim["archive"], candidate, portable, case) if typed(claim)
                           else build_row(build, claim["archive"], candidate, portable))
                except (KeyError, TypeError, ValueError, BadZipFile) as error:
                    problems.append(f"it cannot be replayed ({error})")
                else:
                    if rows_agree([row], [claim]):
                        verdict = row["comparison"]["status"]
                    else:
                        problems.append("its comparison does not replay from the archives")
        cell = _cell(archive, verdict, False, dataset, axis="build conformance", label=f"{build} build conformance")
        if problems:
            cell.update(status="build_conformance_mismatch", reason="; ".join(problems))
            archives.errors.append(f"{claim['archive']}: build conformance record rejected: {cell['reason']}")
        elif archive is not None and archive["build"]["computed"] is None:
            cell["status"] = "unidentified_build"
            unmapped.append({"archive": claim["archive"], "label": cell["label"],
                             "reason": "build conformance without an identified build", "build": archive["build"]})
        cells[build] = cell
    return cells, unmapped


def _prospectr_snv_boundary(primary: dict | None, declared: dict, archives: Archives) -> dict | None:
    """Prove why the stock R callable cannot be measured on this sealed SNV scope."""
    if (primary is None or primary["role"] != "binding" or primary["execution"] != "sdk_pipeline"
            or declared["versions"] != ["0.2.8"]):
        return None
    path = primary["path"]
    try:
        members = archives.verified_members(path, "recipe", "dataset")
        steps = [step for step in members["recipe"]["pipeline"] if step.get("id") == "transform"]
        if len(steps) != 1 or steps[0].get("operator") != "n4m.roles.SNV":
            return None
        params = steps[0]["params"]
        if (set(params) != {"with_mean", "with_std", "ddof"}
                or type(params["with_mean"]) is not bool or type(params["with_std"]) is not bool
                or type(params["ddof"]) is not int or params["ddof"] < 0):
            return None
        refusal = scope_refusal("prospectr.standardNormalVariate", params, members["dataset"])
    except (BadZipFile, IndexError, KeyError, OSError, TypeError, ValueError) as error:
        archives.errors.append(f"{path}: unreadable SNV scope ({error})")
        return None
    if refusal is None:
        return None
    return {"reason": "not_applicable", "kind": refusal["kind"], "comparator": "prospectr::standardNormalVariate",
            "version": "0.2.8", "detail": refusal["reason"],
            "proof": {"archive": path, "archive_sha256": primary["sha256"],
                      "dataset_sha256": primary["dataset_member_sha256"], "params": params}}


def _scope(method: str, case: dict, scenario: dict, obligation: dict, archives: Archives) -> dict:
    primary = archives.read(case["native"], method)
    reference = archives.read(case["reference"], method)
    verdict = case["comparison"]["status"]
    reviewed = bool(case.get("reviewedLimit") and case.get("reviewedLimit") == scenario.get("reviewedLimit"))
    dataset = primary["dataset_member_sha256"] if primary else None
    qualifying = not (case.get("exploratory") or verdict == "informational")
    host = _language(primary["language"]) if primary else _language(case.get("language"))
    if primary and host != _language(case.get("language")):
        archives.errors.append(f"{method}/{case['id']}: primary SDK host disagrees with its archived recipe")
    scope = {
        "id": case["id"],
        "operation": case.get("kind") or "prediction",
        "protocol": scenario.get("comparisonProtocol"),
        "host": case.get("language"),
        "qualifying": qualifying,
        "verdict": verdict,
        "reviewed_limit": case.get("reviewedLimit"),
        "dataset_sha256": dataset,
        "scenario_ids": sorted({case["id"], case.get("archiveScenario") or case["id"],
                                *(r["scenario"] for r in (primary, reference) if r and r.get("scenario"))}),
        "primary": primary,
        "unmapped": [],
    }
    baseline = obligation["baseline_build"]
    portable = _cell(primary, verdict, reviewed, dataset, axis="primary SDK run", baseline=baseline)
    if portable["status"] == "covered" and (primary["build"]["computed"] != baseline):
        computed = primary["build"]["computed"]
        portable["status"] = "unidentified_build" if computed is None else f"build_{computed}"
    scope["portable"] = portable

    reference_cell = _cell(reference, verdict, reviewed, dataset, required=obligation["reference_required"])
    if reference and reference["role"] not in {"reference", "third_party"}:
        reference_cell["status"] = "not_an_external_role"
    if case.get("cppReference"):
        native_reference = (
            reference and primary and reference["cpp_pipeline_reference"]
            and reference["source_archive_sha256"] == primary["sha256"]
            and reference["build"]["computed"] == baseline
            and reference["build"]["library_sha256"] == primary["build"].get("library_sha256")
            and case["cppReference"]["archive"] == reference["path"]
        )
        reference_cell["required"] = True
        reference_cell["cpp_pipeline"] = bool(native_reference)
        if not native_reference:
            reference_cell["status"] = "native_pipeline_reference_identity_mismatch"
    scope["reference"] = reference_cell
    external_pipeline = (reference and not reference["cpp_pipeline_reference"]
                         and reference["execution"] == "sdk_pipeline"
                         and reference["dataset_member_sha256"] == dataset
                         and reference["role"] in {"reference", "third_party"})
    independent = obligation["validation_category"] == "reproducible_reference" and external_pipeline

    operation = proven_operation(method, scenario.get("comparisonProtocol"), primary, archives.recipe(case["native"]))
    if operation is not None:
        scope["method_operation"] = operation

    bindings = {route: {"native_verified": route in obligation["natively_verified_binding_routes"],
                        "primary_sdk_run": None, "matched_binding_check": None} for route in BINDING_ROUTES}
    if host_route := HOST_ROUTES.get(host):
        bindings[host_route]["primary_sdk_run"] = _cell(primary, verdict, reviewed, dataset,
                                                        comparator="reference" if independent else "portable")
    elif primary:
        scope["unmapped"].append({"archive": primary["path"], "reason": f"primary host {case.get('language')} "
                                  "does not identify a binding route"})
    compute: dict[str, dict] = {}
    native_receipt = case.get("cppNative")
    native_required = independent and scenario.get("canonicalReferenceOperand") == "reference"
    scope["cpp_native"] = {"status": "missing", "required": native_required}
    rows, links = scenario.get("variants", []), case.get("variantArchives", [])
    if len(rows) != len(links):
        archives.errors.append(f"{method}/{case['id']}: {len(rows)} variant rows and {len(links)} variant archives")
    for row, link in zip(rows, links):
        archive = archives.read(link["path"], method)
        if native_receipt and link["path"] == native_receipt["archive"]:
            cell = _cell(archive, row.get("referenceCheck"),
                         reviewed and row.get("reviewedReferenceLimit") == case["reviewedLimit"], dataset,
                         required=native_required, comparator="reference")
            if not (archive and primary and external_pipeline and archive["cpp_pipeline_method"]
                    and archive["source_archive_sha256"] == primary["sha256"] == native_receipt["sourceArchiveSha256"]
                    and archive["build"]["computed"] == baseline
                    and archive["build"]["library_sha256"] == primary["build"].get("library_sha256")
                    and reference["sha256"] == native_receipt["referenceArchiveSha256"]
                    and row.get("executionRoute") == "native_c_abi"):
                cell["status"] = "native_pipeline_identity_mismatch"
                archives.errors.append(f"{link['path']}: invalid C++ pipeline operand for {baseline}")
            scope["cpp_native"] = cell
            continue
        cell = _cell(archive, row.get("nativeCheck"), False, dataset, label=row.get("name"))
        route = row.get("bindingRoute")
        if row.get("implementationType") == "binding" and route in bindings:
            cell["comparator"] = "portable"
            if independent and row.get("referenceCheck") == "pass":
                cell = _cell(archive, "pass", False, dataset, label=row.get("name"), comparator="reference")
            linkage = archive["methods_binding_linkage"] if archive else None
            expected_linkage = RUST_LINKAGE.get(route)
            bad_linkage = expected_linkage and (linkage is not None or route == "rust_linked") and linkage != expected_linkage
            if archive and (_language(archive["language"]) != BINDING_LANGUAGES[route]
                            or archive["role"] not in {"binding", "methods"} or bad_linkage):
                cell["status"] = "archive_binding_identity_mismatch"
                archives.errors.append(f"{link['path']}: archived language, role or linkage disagrees with binding {route}")
            previous = bindings[route]["matched_binding_check"]
            if previous is None or (previous["status"] != "covered" and cell["status"] == "covered"):
                bindings[route]["matched_binding_check"] = cell
        elif row.get("implementationType") == "build" and archive and archive["build"]["computed"]:
            compute.setdefault(archive["build"]["computed"], {**cell, "comparator": "portable"})
        else:
            scope["unmapped"].append({"archive": link["path"], "label": row.get("name"),
                                      "reason": "variant without a verified binding route or identified build",
                                      "build": archive["build"] if archive else None})
    conformance, unmapped = _build_conformance(method, case, primary, dataset, archives, baseline)
    scope["unmapped"].extend(unmapped)
    for build, cell in conformance.items():
        shown = compute.get(build)
        if shown is None:
            compute[build] = cell
        elif shown["archive"] == cell["archive"] and shown["status"] != cell["status"]:
            archives.errors.append(f"{method}/{case['id']}: variant row and build conformance disagree for {build}")
            compute[build] = {**cell, "status": "build_conformance_mismatch"}
    if scope["portable"]["status"] != "covered" and compute.get(baseline, {}).get("status") == "covered":
        scope["portable"] = {**compute[baseline], "axis": "matched build check", "baseline": baseline,
                             "primary_status": scope["portable"]["status"]}
    elif scope["portable"]["status"] != "covered" and baseline in compute:
        # A baseline run that exists and is not credited stays visible beside the baseline it fails to cover.
        scope["portable"] = {**scope["portable"], "matched_build_check": compute[baseline]}
    compute.pop(baseline, None)
    for cell in bindings.values():
        primary_check = cell["primary_sdk_run"] or {}
        matched_check = cell["matched_binding_check"] or {}
        primary_ok = primary_check.get("status") == "covered"
        matched_ok = matched_check.get("status") == "covered"
        baseline_check = scope["portable"]
        portable_covered = baseline_check["status"] == "covered"
        matched_portable = portable_covered and (baseline_check["axis"] != "matched build check"
                                                 or matched_check.get("archive") == baseline_check["archive"])
        primary_qualified = primary_ok and (primary_check.get("comparator") == "reference" or portable_covered)
        matched_qualified = matched_ok and (matched_check.get("comparator") == "reference" or matched_portable)
        if (primary_ok or matched_ok) and not (primary_qualified or matched_qualified):
            cell["status"] = "missing_direct_baseline_comparison"
            continue
        cell["status"] = {(True, True): "covered_by_both", (True, False): "covered_by_primary_sdk_run",
                          (False, True): "covered_by_matched_check"}.get((primary_qualified, matched_qualified), "missing")
    scope["bindings"] = bindings
    scope["compute"] = {}
    applicability = obligation["cuda_applicability"]
    required = set(obligation["compute_builds"])
    if applicability["identified"] and scope["operation"] in {
            CUDA_SCOPE_OPERATIONS.get(profile["operation"]) for profile in applicability["profiles"]}:
        required.add(CUDA)
    for build in sorted(required | set(compute) | ({CUDA} if applicability["identified"] else set())):
        cell = compute.get(build) or {"archive": None, "verdict": None, "status": "missing"}
        cell = {**cell, "native_measured": build in obligation["native_measured_builds"]}
        if build not in required:
            # A CUDA cell outside a witnessed profile is assessed but neither required nor excluded.
            unproven = build == CUDA and applicability["identified"]
            cell["status"] = f"{cell['status']}_{'applicability_unproven' if unproven else 'not_required'}"
        scope["compute"][build] = cell

    parties: dict[str, dict] = {}
    library_calls: dict[str, set[tuple]] = defaultdict(set)
    found = _third_party(scenario.get("reference") or {}, method) if reference else None
    if found and (reference["execution"] == "sdk_pipeline" or found[0] in obligation["third_parties"]):
        parties[found[0]] = {**_cell(reference, verdict, reviewed, dataset, version=found[1]["versions"]),
                             **({"status": reference_cell["status"]}
                                if reference_cell["status"] == "not_an_external_role" else {})}
    if reference_cell.get("cpp_pipeline") and verdict == "pass" and (control := case.get("scientificControl")):
        # The previous comparison used exactly the same outputs as the verified C++ operand.
        found = _third_party(control.get("measurement", {}), method)
        if found and found[0] in obligation["third_parties"]:
            archive = archives.read(control["archive"], method)
            if archive and archive["role"] == "reference":
                parties[found[0]] = _cell(archive, control["comparison"]["status"], False, dataset,
                                          version=found[1]["versions"], comparator="reference",
                                          axis="scientific control")
    rows, links = scenario.get("libraries", []), case.get("libraryArchives", [])
    if len(rows) != len(links):
        archives.errors.append(f"{method}/{case['id']}: {len(rows)} library rows and {len(links)} library archives")
    for row, link in zip(rows, links):
        archive = archives.read(link["path"], method)
        found = _third_party(row, method)
        if found is None:
            continue
        cell = _cell(archive, row.get("referenceCheck"), False, dataset, version=found[1]["versions"])
        # A documented third-party discrepancy is an external definition; its check stays informational.
        if archive and archive["role"] not in {"reference", "third_party", "third-party-discrepancy"}:
            cell["status"] = "not_an_external_role"
        delta = row.get("referenceDelta")
        value = delta.get("value") if isinstance(delta, dict) else None
        has_measured_delta = type(value) is int or (type(value) is float and math.isfinite(value))
        # The reference is either an independent SDK pipeline or the verified C++ SDK run that is itself canonical:
        # an external library that differs from either is a documented external definition, never an agreement.
        if (cell["status"] == "comparison_not_accepted" and cell["verdict"] == "informational"
                and (independent or reference_cell.get("cpp_pipeline")) and _accepted(verdict, reviewed)
                and row.get("externalWarning") and has_measured_delta and row.get("note")):
            cell.update(status="documented_external_difference", reason=row["note"])
        previous = parties.get(found[0], {}).get("status")
        if previous not in {"covered", "documented_external_difference"} or cell["status"] == "covered":
            parties[found[0]] = cell
        if (cell["status"] in {"covered", "documented_external_difference"}
                and found[1]["identified"] and (call := _library_call(row))):
            library_calls[found[0]].update((call, version) for version in found[1]["versions"])
    scope["third_parties"] = {}
    for key in sorted(set(obligation["third_parties"]) | set(parties)):
        cell = parties.get(key) or {"archive": None, "verdict": None, "status": "missing"}
        declared = obligation["third_parties"].get(key)
        if key.startswith("unidentified:"):
            cell = {**cell, "status": f"{cell['status']}_unidentified"}
        elif declared is None:
            cell = {**cell, "status": f"{cell['status']}_not_declared"}
        else:
            if cell.get("version") and not set(cell["version"]) & set(declared["versions"]):
                cell = {**cell, "native_versions": declared["versions"], "version_differs": True}
            reason = excused(method, key, operation)
            if cell["status"] == "missing" and (method, key) == ("preprocessing.scatter.snv", "r:prospectr"):
                reason = _prospectr_snv_boundary(primary, declared, archives)
            if reason:
                # The raw cell is kept. Only an absent one stops being owed; an archive that exists stays visible as it is.
                cell = {**cell, "applicability": reason,
                        **({"status": "missing_not_applicable"} if cell["status"] == "missing" else {})}
        scope["third_parties"][key] = cell
    scope["third_party_calls"] = {key: sorted(calls) for key, calls in sorted(library_calls.items())}
    return scope


NOT_OBLIGED = ("_not_required", "_applicability_unproven", "_not_declared", "_unidentified", "_not_applicable")


def _scope_gaps(scope: dict) -> list[dict]:
    gaps = []

    def add(kind, route, cell):
        gaps.append({"kind": kind, "scope": scope["id"], "route": route, "status": cell["status"]})

    if scope["portable"]["status"] != "covered":
        add("portable", scope["portable"].get("baseline", PORTABLE), scope["portable"])
    if scope["reference"]["required"] and scope["reference"]["status"] != "covered":
        add("reference", "paired SDK external reference", scope["reference"])
    if scope["cpp_native"]["required"] and scope["cpp_native"]["status"] != "covered":
        add("cpp_native", "portable C++ vs the external reference", scope["cpp_native"])
    for route, cell in scope["bindings"].items():
        if cell["status"] in {"missing", "missing_direct_baseline_comparison"}:
            add("binding", route, cell)
    for build, cell in scope["compute"].items():
        if not cell["status"].endswith(NOT_OBLIGED) and cell["status"] != "covered":
            add("compute", build, cell)
    for key, cell in scope["third_parties"].items():
        if (not cell["status"].endswith(NOT_OBLIGED)
                and cell["status"] not in {"covered", "documented_external_difference"}):
            add("third_party", key, cell)
    return gaps


ABSENT = {"missing", "missing_direct_baseline_comparison"}
# Gap kinds a method carries once, whatever its scopes: they are never scope obligations.
METHOD_LEVEL_GAPS = {"method", "canonical_reference", "canonical_divergence", "variant_divergence", "sdk_recipe"}


def _cell_state(status: str) -> str:
    """Classify a cell as covered, absent (no usable evidence yet), not obliged or failed (rejected evidence)."""
    if status.endswith(NOT_OBLIGED):
        return "not_required"
    if status in ABSENT:
        return "absent"
    if status.startswith("covered") or status == "documented_external_difference":
        return "covered"
    return "failed"


def _cell_of(scope: dict, kind: str, route: str) -> dict | None:
    """The cell of a scope that a gap row names, or None where the scope has no such obligation."""
    if kind == "portable":
        return scope["portable"]
    if kind == "reference":
        return scope["reference"] if scope["reference"]["required"] else None
    if kind == "cpp_native":
        return scope["cpp_native"] if scope["cpp_native"]["required"] else None
    return {"binding": scope["bindings"], "compute": scope["compute"],
            "third_party": scope["third_parties"]}[kind].get(route)


def _group_gaps(members: list[dict], carriers: set[str]) -> list[dict]:
    """Gap rows of one analysis scope: a route that no member covers is one gap.

    A route one member covers stays open when another member holds a failed or rejected cell
    for it, so a sibling's coverage never hides an actual failure. The row names the first
    member that lacks the route and carries a matched receipt (the case the host runners
    extend), else the first member that lacks it, and lists every member of the analysis scope.
    """
    if len(members) == 1:
        return _scope_gaps(members[0])
    rows: dict[tuple, list[dict]] = {}
    for scope in members:
        for gap in _scope_gaps(scope):
            rows.setdefault((gap["kind"], gap["route"]), []).append(gap)
    gaps = []
    for (kind, route), found in rows.items():
        states = {_cell_state(cell["status"]) for scope in members if (cell := _cell_of(scope, kind, route))}
        if "covered" in states and "failed" not in states:
            continue
        holders = [gap["scope"] for gap in found]
        shown = next((gap for gap in found if _cell_state(gap["status"]) == "failed"), found[0])
        gaps.append({**shown, "scope": next((name for name in holders if name in carriers), holders[0]),
                     "members": [scope["id"] for scope in members]})
    return gaps


def _analysis_scopes(method: str, scopes: list[dict], cases: dict, scenarios: dict, archives: Archives) -> dict:
    """Partition a method's scopes by the provenance of their sealed archives.

    Returns the ordered ``groups`` of scope records (one-member groups are unfolded scopes)
    and the ``identity`` record of the method: folded groups with their proofs, refused
    candidate pairs and ambiguous components. Scopes that share no dataset digest with
    another scope are never read.
    """
    datasets = Counter(scope["dataset_sha256"] for scope in scopes)
    sides = {}
    for scope in scopes:
        if scope["dataset_sha256"] and datasets[scope["dataset_sha256"]] > 1:
            case = cases[scope["id"]]
            sides[scope["id"]] = Side(
                id=scope["id"], method=method, operation=scope["operation"], qualifying=scope["qualifying"],
                verdict=scope["verdict"], reviewed_limit=scope["reviewed_limit"], tolerance=case.get("tolerance"),
                displayed_reference=scenarios[scope["id"]].get("reference") or {},
                native=archives.sealed(scope["primary"]["path"] if scope["primary"] else None, method),
                reference=archives.sealed(scope["reference"]["archive"], method))
    found = partition(sides)
    folded = {name: members for members in found["groups"] for name in members}
    groups, seen = [], set()
    for scope in scopes:
        members = folded.get(scope["id"], [scope["id"]])
        if scope["id"] not in seen:
            groups.append([item for item in scopes if item["id"] in members])
            seen.update(members)
    identity = {}
    if found["groups"]:
        identity["folded"] = [{"id": members[0], "members": members, "proofs": [
            {"left": proof["left"], "right": proof["right"], **proof["basis"]}
            for proof in found["proofs"] if proof["left"] in members]} for members in found["groups"]]
    if found["refused"]:
        identity["refused"] = found["refused"]
    if found["ambiguous"]:
        identity["ambiguous"] = found["ambiguous"]
    return {"groups": groups, "identity": identity, "folded": found["groups"]}


def _packaged_wasm(root: Path) -> str | None:
    path = root / "runtime" / "methods" / "n4m.wasm"
    return _sha256(path.read_bytes()) if path.is_file() else None


def _sdk_recipe(method_id: str, method: dict, canonical: dict | None, indexed: dict | None, category: str | None,
                scopes: list[dict], archives: Archives, errors: list[str]) -> tuple[dict | None, list[dict]]:
    """The SDK recipe record of a method and its gaps, or ``(None, [])`` for a method that is not an active recipe.

    A recipe is active only when the composition publishes the declaration that Methods holds, the SDK index agrees, no
    canonical reference is also named and the catalog still declares no C ABI operation. An unpublished declaration is
    ignored, so an older composition keeps the native canonical obligation. A published one that fails any check is an
    error and owes the canonical reference again. Each declared scope then needs its own proof; nothing else is waived.
    """
    published = method.get("sdkRecipe")
    if published is None:
        return None, []
    declaration = sdk_recipes.declared(method_id)
    problem = None
    if declaration is None:
        problem = "the composition publishes an SDK recipe that Methods does not declare for this method"
    elif published != sdk_recipes.public(method_id):
        problem = "the composition's SDK recipe differs from the Methods declaration"
    elif indexed is not None and indexed.get("sdkRecipe") != published:
        problem = "the SDK index and the composition disagree on the SDK recipe"
    elif canonical:
        problem = "the composition names a canonical reference as well as an SDK recipe"
    else:
        problem = sdk_recipes.refusal(method_id, category)
    if problem:
        errors.append(f"{method_id}: SDK recipe refused: {problem}")
        refused = [] if canonical else [
            {"kind": "canonical_reference", "scope": None, "route": mode,
             "status": f"SDK recipe refused ({problem}); the canonical C++ reference is owed"} for mode in ("CLI", "n4a")]
        return {"status": "refused", "reason": problem}, refused
    by_id = {scope["id"]: scope for scope in scopes}
    proofs = {}
    for name in declaration["scopes"]:
        scope = by_id.get(name)
        primary = archives.sealed(scope["primary"]["path"], method_id) if scope and scope["primary"] else None
        control = archives.sealed(scope["reference"]["archive"], method_id) if scope and scope["reference"]["archive"] else None
        proofs[name] = sdk_recipes.prove_scope(method_id, name, scope, primary, control)
    gaps = [{"kind": "sdk_recipe", "scope": name, "route": proof["role"], "status": proof["reason"]}
            for name, proof in proofs.items() if proof["status"] != "proven"]
    return {
        "status": "proven" if not gaps else "unproven",
        "label": declaration["label"],
        "supersedes": "the canonical C++ reference of both execution modes: the method names no single native operation",
        "catalog": sdk_recipes.catalog_surface(method_id),
        "fixture": declaration["fixture"],
        "scopes": proofs,
        "undeclared_scopes": sorted(set(by_id) - set(declaration["scopes"])),
        "profiles": sdk_recipes.public(method_id)["profiles"],
        "profile_note": declaration["profile_note"],
        "constituent_checks": sdk_recipes.public(method_id)["constituentChecks"],
    }, gaps


def gap_message(matrix: dict) -> str:
    summary = matrix["summary"]
    gaps = ", ".join(f"{count} {kind}" for kind, count in summary["gaps"].items()) or "none"
    errors = "; ".join(matrix["errors"][:5]) or "none"
    return (f"The SDK release matrix is incomplete: {summary['complete_methods']} of "
            f"{summary['catalog_methods']} methods complete; gaps: {gaps}; errors: {errors}")


def build_matrix(sdk_root: Path, composition: dict, native_dir: Path | None,
                 catalog: dict, revision: str, source_dirty: bool = False, *, projected_index: bytes | None = None) -> dict:
    """Return the per-scope SDK release matrix and the gaps that block a release."""
    index_bytes = (sdk_root / "index.json").read_bytes() if projected_index is None else projected_index
    index = json.loads(index_bytes)
    identities, measured, errors, witnessed = native_builds(native_dir)
    built = {identity["build"] for identity in identities.values()}
    compute = sorted(built & (ACCELERATED - {CUDA}))
    obligations = native_obligations(composition, catalog, measured, compute, (CUDA in built, witnessed))
    composition_methods = {method["id"]: method for method in composition["methods"]}
    archives = Archives(sdk_root, identities, _packaged_wasm(sdk_root))
    for method_id, obligation in obligations.items():
        if unknown := sorted(set(obligation["natively_verified_binding_routes"]) - set(BINDING_ROUTES)):
            errors.append(f"{method_id}: verified binding routes outside the audited set: {unknown}")
    methods = {}
    cells: dict[str, Counter] = defaultdict(Counter)
    gap_counts: Counter = Counter()
    measured_gap_counts: Counter = Counter()
    for method_id, obligation in obligations.items():
        entry = index.get(method_id, {"cases": [], "scenarios": []})
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        scopes, exploratory, gaps = [], [], []
        for case in entry["cases"]:
            if case["id"] not in scenarios:
                errors.append(f"{method_id}/{case['id']}: SDK case lacks its displayed scenario")
                continue
            scope = _scope(method_id, case, scenarios[case["id"]], obligation, archives)
            if not scope["qualifying"]:
                exploratory.append(scope)
                continue
            scopes.append(scope)
            measured_gap_counts.update(gap["kind"] for gap in _scope_gaps(scope))
            cells["portable"][scope["portable"]["status"]] += 1
            cells["reference" if obligation["reference_required"] else "reference (not required)"][
                scope["reference"]["status"]] += 1
            if scope["cpp_native"]["required"]:
                cells["cpp_native"][scope["cpp_native"]["status"]] += 1
            for route, cell in scope["bindings"].items():
                cells[f"binding:{route}"][cell["status"]] += 1
                for axis in ("primary_sdk_run", "matched_binding_check"):
                    if cell[axis]:
                        cells[f"binding:{route}:{axis}"][cell[axis]["status"]] += 1
            for build, cell in scope["compute"].items():
                cells[f"compute:{build}"][cell["status"]] += 1
            for cell in scope["third_parties"].values():
                cells["third_party"][cell["status"]] += 1
        analysis = _analysis_scopes(method_id, scopes, {case["id"]: case for case in entry["cases"]},
                                    scenarios, archives)
        carriers = {case["id"] for case in entry["cases"] if case.get("matchedReceipt")}
        for group in analysis["groups"]:
            gaps.extend(_group_gaps(group, carriers))
        for members in analysis["folded"]:
            for scope in scopes:
                if scope["id"] in members:
                    scope["analysis_scope"] = {"id": members[0], "members": members}
        linked = sorted({scenario for scope in scopes for scenario in scope["scenario_ids"]}
                        & set(obligation["native_scopes"]))
        unlinked = sorted(set(obligation["native_scopes"]) - set(linked))
        if not scopes:
            gaps.append({"kind": "method", "scope": None, "route": None, "status": "no qualifying SDK scope"})
        method = composition_methods.get(method_id, {})
        canonical = method.get("canonicalReference")
        if canonical:
            if method_id in index and entry.get("canonicalReference") != canonical:
                errors.append(f"{method_id}: the SDK index and CLI catalog disagree on the canonical reference")
            role = "reference" if canonical["kind"] == "external" else "native"
            direct = [case for case in method.get("scenarios", ())
                      if case.get("canonicalReferenceOperand") == role]
            cli = any(row.get("executionRoute") == "native_c_abi"
                      and (role == "native" or row.get("referenceCheck") in {"pass", "fail"})
                      for case in direct for row in (case.get("native") or {}, *case.get("variants", ())))
            sdk = any(scenarios[scope["id"]].get("canonicalReferenceOperand") == "reference"
                      and scope["reference"]["status"] == "covered"
                      and (scope["cpp_native"]["status"] == "covered" if role == "reference"
                           else scope["reference"].get("cpp_pipeline"))
                      for scope in scopes)
            for mode, covered in (("CLI", cli), ("n4a", sdk)):
                if not covered:
                    gaps.append({"kind": "canonical_reference", "scope": None, "route": mode,
                                 "status": "no executed comparison with the canonical reference"})
            for mode, cases in (("CLI", direct), ("n4a", scenarios.values())):
                for case in cases:
                    for row in case.get("variants", ()):
                        if row.get("implementationType") == "build" and row.get("nativeCheck") == "fail":
                            gaps.append({"kind": "variant_divergence", "scope": case["id"], "route": mode,
                                         "status": f"{row['name']} exceeds the portable C++ tolerance"})
                    if case.get("canonicalReferenceOperand") != "reference" or case["reference"].get("standaloneControl"):
                        continue
                    native = case.get("native") or {}
                    for row in (native, *case.get("variants", ()), *case.get("libraries", ())):
                        if (row.get("implementationType") == "build"
                                or (row.get("implementationType") == "binding" and row.get("nativeCheck") == "pass")):
                            continue
                        if row.get("referenceCheck") != "fail":
                            continue
                        limit = case.get("reviewedLimit")
                        if limit and (row is native or row.get("reviewedReferenceLimit") == limit):
                            continue
                        gaps.append({"kind": "canonical_divergence", "scope": case["id"], "route": mode,
                                     "status": f"{row['name']} exceeds the canonical tolerance without a reviewed limit"})
        recipe, recipe_gaps = _sdk_recipe(method_id, method, canonical, index.get(method_id),
                                          obligation["validation_category"], scopes, archives, errors)
        gaps.extend(recipe_gaps)
        if (obligation["validation_category"] == "original" and not canonical and recipe is None
                and method_id in composition_methods):
            # An original method names its canonical reference. An empty field is never a waiver: only an active recipe is.
            gaps.extend({"kind": "canonical_reference", "scope": None, "route": mode,
                         "status": "no canonical reference and no active SDK recipe"} for mode in ("CLI", "n4a"))
        if recipe:
            for proof in recipe.get("scopes", {}).values():
                cells["sdk_recipe"][proof["status"]] += 1
        if not obligation["in_catalog"]:
            errors.append(f"{method_id}: the native composition lists a method outside the catalog report")
        gap_counts.update(gap["kind"] for gap in gaps)
        measured_gap_counts.update(gap["kind"] for gap in gaps if gap["kind"] in METHOD_LEVEL_GAPS)
        methods[method_id] = {
            "obligations": obligation,
            "canonical_reference": canonical,
            "native_scopes": {"basis": "identical scenario identifier (diagnostic only)",
                              "linked_by_identifier": linked, "without_sdk_scope": unlinked},
            "scopes": scopes,
            "exploratory_scopes": exploratory,
            "gaps": gaps,
            "complete": not gaps,
            **({"sdk_recipe": recipe} if recipe else {}),
            **({"scope_identity": analysis["identity"]} if analysis["identity"] else {}),
        }
    for method_id in sorted(set(index) - set(obligations)):
        errors.append(f"{method_id}: SDK evidence lists a method outside the catalog report")
    errors.extend(archives.errors)
    executions = Counter(record["execution"] for record in archives.records.values() if record)
    unidentified: dict[str, dict] = {}
    for record in archives.records.values():
        if record and record["build"].get("library_sha256") and not record["build"]["computed"]:
            entry = unidentified.setdefault(record["build"]["library_sha256"], {
                "accelerator_profile": record["build"].get("accelerator_profile"), "archives": 0, "methods": set()})
            entry["archives"] += 1
            entry["methods"].add(record["method"])
    for entry in unidentified.values():
        entry["methods"] = sorted(entry["methods"])
    summary = {
        "catalog_methods": len(catalog),
        "methods_with_qualifying_sdk_scope": sum(bool(row["scopes"]) for row in methods.values()),
        "complete_methods": sum(row["complete"] for row in methods.values()),
        "qualifying_scopes": sum(len(row["scopes"]) for row in methods.values()),
        "analysis_scopes": sum(len(row["scopes"]) for row in methods.values()) - sum(
            len(group["members"]) - 1 for row in methods.values() for group in row.get("scope_identity", {}).get(
                "folded", ())),
        "scope_identity": {
            "folded_groups": sum(len(row.get("scope_identity", {}).get("folded", ())) for row in methods.values()),
            "folded_scopes": sum(len(group["members"]) for row in methods.values()
                                 for group in row.get("scope_identity", {}).get("folded", ())),
            "refused_pairs": dict(sorted(Counter(pair["status"] for row in methods.values()
                                                 for pair in row.get("scope_identity", {}).get("refused", ())).items())),
            "ambiguous_groups": sum(len(row.get("scope_identity", {}).get("ambiguous", ()))
                                    for row in methods.values()),
        },
        "exploratory_scopes": sum(len(row["exploratory_scopes"]) for row in methods.values()),
        "primary_hosts": dict(Counter(scope["host"] for row in methods.values() for scope in row["scopes"])),
        "native_scopes": sum(len(row["obligations"]["native_scopes"]) for row in methods.values()),
        "native_scopes_linked_by_identifier": sum(len(row["native_scopes"]["linked_by_identifier"])
                                                  for row in methods.values()),
        "native_scopes_without_identical_sdk_id_by_status": dict(sorted(Counter(
            str(row["obligations"]["native_scope_status"][scope_id]) for row in methods.values()
            for scope_id in row["native_scopes"]["without_sdk_scope"]).items())),
        "archives_read": len(archives.records),
        "archives_by_execution": dict(sorted(executions.items())),
        "cells": {route: dict(sorted(counts.items())) for route, counts in sorted(cells.items())},
        "gaps": dict(sorted(gap_counts.items())),
        "gaps_per_measured_scope": dict(sorted(measured_gap_counts.items())),
        "unmapped_sdk_archives": sum(len(scope["unmapped"]) for row in methods.values()
                                     for scope in row["scopes"] + row["exploratory_scopes"]),
        "unidentified_native_third_parties": sum(len(row["obligations"]["unidentified_third_parties"])
                                                 for row in methods.values()),
        "private_ports": dict(sorted(Counter(port for row in methods.values()
                                             for port in row["obligations"]["private_ports"]).items())),
        "sdk_recipes": {
            method: {"status": row["sdk_recipe"]["status"],
                     **dict(sorted(Counter(proof["status"] for proof in row["sdk_recipe"].get("scopes", {}).values()).items()))}
            for method, row in methods.items() if "sdk_recipe" in row},
        "method_operations": {
            method: dict(sorted(Counter((scope["method_operation"]["name"] or "unproven")
                                        for scope in row["scopes"]).items()))
            for method, row in methods.items() if method in OPERATIONS},
        "native_build_identities": {sha: identity for sha, identity in sorted(identities.items())},
        "non_portable_baselines": {method: row["obligations"]["baseline_build"] for method, row in methods.items()
                                   if row["obligations"]["baseline_build"] != PORTABLE},
        "unidentified_sdk_libraries": unidentified,
    }
    return {
        "schema": SCHEMA,
        "release_sha": revision,
        "source_dirty": bool(source_dirty),
        "sdk_index_sha256": _sha256(index_bytes),
        "policy": POLICY,
        "operation_boundaries": describe(),
        "release_ready": not errors and not gap_counts,
        "errors": errors,
        "summary": summary,
        "methods": methods,
    }


def shared_fixture_alignment(composition: dict, matrix: dict) -> dict:
    """Count verified CLI counterparts of each selected, qualified SDK scope."""
    methods = {}
    for method in composition["methods"]:
        if method.get("sdkRecipe"):
            continue
        verdicts = {"pass", "fail", "informational"}
        paired = {(scenario["pairedPipelineCase"], scenario["pairedDatasetSha256"])
                  for scenario in method["scenarios"]
                  if scenario.get("pairedPipelineCase") and scenario.get("pairedDatasetSha256")
                  and (scenario.get("native") or {}).get("executionRoute") == "native_c_abi"
                  and scenario.get("status") in verdicts}
        scopes = {}
        for scope in matrix["methods"].get(method["id"], {}).get("scopes", ()):
            if not scope["qualifying"]:
                continue
            # The matrix sets analysis_scope only after proving identical dataset,
            # parameters, reference, Methods bytes and numerical outputs.
            experiment = scope.get("analysis_scope", {}).get("id", scope["id"])
            digest = scope.get("dataset_sha256")
            scopes.setdefault((experiment, digest), set()).update(scope.get("scenario_ids", (scope["id"],)))
        missing = [experiment for (experiment, digest), aliases in scopes.items() if not digest
                   or all((alias, digest) not in paired for alias in aliases)]
        methods[method["id"]] = {"required": len(scopes), "paired": len(scopes) - len(missing), "missing": missing}
    return {"methods": methods, "required": sum(method["required"] for method in methods.values()),
            "paired": sum(method["paired"] for method in methods.values())}


def missing_cli_routes(composition: dict, matrix: dict) -> list[dict]:
    """Find the admitted bindings, builds and libraries that still need a CLI result on the shared inputs."""
    missing = []
    for method in composition["methods"]:
        if method.get("sdkRecipe"):
            continue
        method_id = method["id"]
        measured = defaultdict(set)
        reference_versions = defaultdict(set)
        measured_calls = defaultdict(set)
        for scenario in method["scenarios"]:
            native = scenario.get("native") or {}
            dataset = scenario.get("pairedDatasetSha256")
            alias = scenario.get("pairedPipelineCase")
            if not (dataset and alias and native.get("executionRoute") == "native_c_abi"):
                continue
            routes = measured[alias, dataset]
            for row in scenario.get("variants", ()):
                kind = row.get("implementationType")
                if kind == "binding" and "pass" in (row.get("nativeCheck"), row.get("referenceCheck")):
                    routes.add(("binding", row["bindingRoute"]))
                if kind == "build" and row.get("nativeCheck") == "pass" and row.get("buildProfile"):
                    routes.add(("compute", row["buildProfile"]))
            for row in ((scenario.get("reference") or {}), *scenario.get("libraries", ())):
                party = _third_party(row, method_id)
                delta = row.get("referenceDelta") or {}
                value = delta.get("value")
                documented = (row.get("externalWarning") and row.get("note")
                              and row.get("referenceCheck") in {"fail", "informational"}
                              and type(value) in {int, float} and math.isfinite(value))
                if (party and party[1]["identified"] and row.get("status") == "measured"
                        and (row is scenario.get("reference") or row.get("referenceCheck") == "pass"
                             or documented)):
                    routes.add(("third_party", party[0]))
                    reference_versions[alias, dataset, party[0]].update(party[1]["versions"])
                    if call := _library_call(row):
                        measured_calls[alias, dataset, party[0]].update((call, version) for version in party[1]["versions"])
        scopes = defaultdict(list)
        for scope in matrix["methods"].get(method_id, {}).get("scopes", ()):
            if scope["qualifying"]:
                id_ = scope.get("analysis_scope", {}).get("id", scope["id"])
                scopes[id_, scope.get("dataset_sha256")].append(scope)
        for (case, digest), members in scopes.items():
            required, covered = set(), set()
            packages = defaultdict(set)
            versions = defaultdict(set)
            calls = defaultdict(set)
            completed = defaultdict(set)
            aliases = set()
            for scope in members:
                for alias in scope.get("scenario_ids", (scope["id"],)):
                    aliases.add(alias)
                    covered.update(measured.get((alias, digest), ()))
                    for party in scope["third_parties"]:
                        versions[party].update(reference_versions.get((alias, digest, party), ()))
                for field, kind in (("bindings", "binding"), ("compute", "compute"), ("third_parties", "third_party")):
                    required.update((kind, name) for name, row in scope[field].items()
                                    if _cell_state(row["status"]) == "covered"
                                    and (kind != "compute" or row.get("comparator") == "portable")
                                    and (kind != "third_party" or name != "c++:n4m"))
                for party, row in scope["third_parties"].items():
                    if _cell_state(row["status"]) == "covered":
                        packages[party].update(row.get("version", ()))
                for party, required_calls in scope.get("third_party_calls", {}).items():
                    calls[party].update(map(tuple, required_calls))
            for party, expected in packages.items():
                if not expected <= versions[party]:
                    covered.discard(("third_party", party))
            missing.extend({"method": method_id, "scope": case, "kind": kind, "route": route}
                           for kind, route in sorted(required - covered))
            for party, expected in calls.items():
                for alias in aliases:
                    completed[party].update(measured_calls.get((alias, digest, party), ()))
                if ("third_party", party) in required - covered:
                    continue
                missing.extend({"method": method_id, "scope": case, "kind": "third_party", "route": party,
                                "callable": call, "version": version}
                               for call, version in sorted(expected - completed[party]))
    return missing


def site_matrix(static: Path, revision: str, composition: dict | None = None) -> dict:
    """Build the matrix from a staged site's native receipts and packaged SDK evidence."""
    if composition is None:
        composition = json.loads((static / "comparison-predict.json").read_bytes())
    catalog = json.loads((static / "catalog-execution-v1.json").read_bytes())["methods"]
    return build_matrix(static / "pipeline-preview", composition, static, catalog, revision)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sdk", type=Path, required=True, help="SDK evidence root containing index.json")
    parser.add_argument("--composition", type=Path, required=True, help="native comparison-predict.json")
    parser.add_argument("--native-evidence", type=Path, required=True,
                        help="directory with catalog-execution-v1.json and native build receipts")
    parser.add_argument("--revision", help="release SHA (defaults to the catalog report)")
    parser.add_argument("--out", type=Path, help="write the detailed matrix as JSON")
    parser.add_argument("--require-ready", action="store_true", help="exit 1 unless the matrix is complete")
    args = parser.parse_args()
    report = json.loads((args.native_evidence / "catalog-execution-v1.json").read_bytes())
    composition = json.loads(args.composition.read_bytes())
    matrix = build_matrix(args.sdk, composition, args.native_evidence, report["methods"],
                          args.revision or report["release_sha"])
    alignment = shared_fixture_alignment(composition, matrix)
    remaining = missing_cli_routes(composition, matrix)
    ready = matrix["release_ready"] and alignment["paired"] == alignment["required"] and not remaining
    if args.out:
        args.out.write_text(json.dumps(matrix, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"release_ready": ready, "sdk_ready": matrix["release_ready"], "errors": matrix["errors"][:50],
                      "error_count": len(matrix["errors"]), **matrix["summary"],
                      "shared_cpp_fixtures": {key: alignment[key] for key in ("paired", "required")},
                      "shared_cli_gaps": dict(sorted(Counter(row["kind"] for row in remaining).items()))}, indent=2))
    return 0 if ready or not (args.require_ready or matrix["errors"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
